/**
 * Full PS-4 browser OCR pipeline module (runs inside the Web Worker).
 *
 * Orchestrates:
 *   1. Loading PS-4 template + ORB cache, bboxes, metadata, priors, and ONNX sessions
 *   2. Image decoding (via createImageBitmap + OffscreenCanvas inside the worker)
 *   3. Page alignment (`alignScanToTemplate`)
 *   4. Species & length cell extraction, preprocessing, and ONNX inference
 *   5. Live prior re-scoring (without re-running ONNX)
 *   6. Automated empty-cell regression verification against `fixtures/empty_lengths/`
 */

import {
  alignDocumentToTemplate,
  decodePrecomputedTemplateFeatures,
  prepareTemplateFeatures,
  snapSampleGrid,
} from './align.js';
import {
  extractGrayCellAsRgb,
  preprocessNumericCell,
  preprocessSpeciesCell,
  toParseqTensor,
} from './preprocess.js';
import { buildSpeciesPriors, decodeNumericLogits, scoreSpeciesLogits } from './scoring.js';

function joinUrl(base, rel) {
  return `${base.replace(/\/+$/, '')}/${rel.replace(/^\/+/, '')}`;
}

async function decodeImageBlobToRgba(blob) {
  const bitmap = await createImageBitmap(blob);
  try {
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(bitmap, 0, 0);
    const imgData = ctx.getImageData(0, 0, bitmap.width, bitmap.height);
    return {
      rgba: imgData.data,
      width: bitmap.width,
      height: bitmap.height,
    };
  } finally {
    bitmap.close();
  }
}

function rgbaToGray(rgba, width, height) {
  const gray = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    // OpenCV RGB2GRAY exact integer-rounded weights
    gray[i] = Math.round(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
  }
  return gray;
}

function rgbaToRgb(rgba, width, height) {
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0, p = 0, d = 0; i < width * height; i++, p += 4) {
    rgb[d++] = rgba[p];
    rgb[d++] = rgba[p + 1];
    rgb[d++] = rgba[p + 2];
  }
  return rgb;
}

export class Ps4OcrPipeline {
  constructor({ cv, ort }) {
    this.cv = cv;
    this.ort = ort;
    this.initialized = false;
    this.config = null;
    this.bboxes = null;
    this.metadata = null;
    this.priorsConfig = null;
    this.templateFeatures = null; // { width, height, generator, algorithms: { orb, brisk } }
    this.speciesSession = null;
    this.numericSession = null;
    this.numThreads = 1;
    this.crossOriginIsolated = Boolean(self.crossOriginIsolated);

    // Cache last scan's raw species scores so user can tweak priors live
    this.lastSpeciesRaw = null;
  }

  async init(config, onProgress = () => {}) {
    if (this.initialized) {
      return this.getRuntimeInfo();
    }

    this.config = config;
    const t0 = performance.now();

    // Configure ONNXRuntime Web WASM EP cleanly for both COOP/COEP and plain static servers
    const ortBase = joinUrl(config.vendorBaseUrl, 'ort') + '/';
    this.ort.env.wasm.wasmPaths = ortBase;
    this.ort.env.wasm.simd = true;
    const hwThreads = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
    const requestedThreads = config.forceThreads
      ? Math.max(1, Math.min(4, Number(config.forceThreads)))
      : this.crossOriginIsolated
        ? Math.min(4, hwThreads)
        : 1;
    this.numThreads = this.crossOriginIsolated ? requestedThreads : 1;
    this.ort.env.wasm.numThreads = this.numThreads;

    onProgress({ stage: 'assets', pct: 10, message: 'Loading precomputed PS-4 features & FAO config...' });

    const [bboxesResp, metaResp, priorsResp, featuresResp] = await Promise.all([
      fetch(joinUrl(config.assetBaseUrl, 'ps4_2018_bboxes.json')),
      fetch(joinUrl(config.modelBaseUrl, 'metadata.json')),
      fetch(joinUrl(config.assetBaseUrl, 'fao_priors.json')),
      fetch(joinUrl(config.assetBaseUrl, 'ps4_2018_template_features.json')),
    ]);

    if (!bboxesResp.ok) throw new Error(`Failed to fetch ps4_2018_bboxes.json (${bboxesResp.status})`);
    if (!metaResp.ok) throw new Error(`Failed to fetch metadata.json (${metaResp.status})`);
    if (!priorsResp.ok) throw new Error(`Failed to fetch fao_priors.json (${priorsResp.status})`);

    this.bboxes = await bboxesResp.json();
    this.metadata = await metaResp.json();
    this.priorsConfig = await priorsResp.json();

    const tFeat = performance.now();
    if (featuresResp.ok) {
      const featuresJson = await featuresResp.json();
      this.templateFeatures = decodePrecomputedTemplateFeatures(featuresJson);
    } else {
      // Fallback if precomputed features JSON is absent: decode template PNG once
      onProgress({ stage: 'template_orb', pct: 25, message: 'Computing PS-4 template features (fallback)...' });
      const templateResp = await fetch(joinUrl(config.assetBaseUrl, 'ps4_2018_template.png'));
      if (!templateResp.ok) {
        throw new Error(`Failed to fetch ps4_2018_template.png (${templateResp.status})`);
      }
      const templateBlob = await templateResp.blob();
      const { rgba: tplRgba, width: tplW, height: tplH } = await decodeImageBlobToRgba(templateBlob);
      const tplGray = rgbaToGray(tplRgba, tplW, tplH);
      this.templateFeatures = {
        width: tplW,
        height: tplH,
        generator: 'runtime-fallback',
        algorithms: {
          orb: prepareTemplateFeatures(this.cv, tplGray, tplW, tplH, 'orb'),
          brisk: prepareTemplateFeatures(this.cv, tplGray, tplW, tplH, 'brisk'),
        },
      };
    }
    const templateFeaturesMs = performance.now() - tFeat;

    const sessionOptions = {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
      intraOpNumThreads: this.numThreads,
    };

    onProgress({ stage: 'species_model', pct: 45, message: 'Loading PARSeq-tiny INT8 species model (6.5 MB)...' });
    const tSpModel = performance.now();
    const spModelResp = await fetch(joinUrl(config.modelBaseUrl, 'parseq_tiny_fao_vocab_int8.onnx'));
    if (!spModelResp.ok) throw new Error(`Failed to fetch species ONNX model (${spModelResp.status})`);
    const spModelBuf = await spModelResp.arrayBuffer();
    this.speciesSession = await this.ort.InferenceSession.create(spModelBuf, sessionOptions);
    const speciesLoadMs = performance.now() - tSpModel;

    onProgress({ stage: 'numeric_model', pct: 75, message: 'Loading PARSeq-tiny INT8 numeric model (9.1 MB)...' });
    const tNumModel = performance.now();
    const numModelResp = await fetch(joinUrl(config.modelBaseUrl, 'parseq_tiny_ar_int8.onnx'));
    if (!numModelResp.ok) throw new Error(`Failed to fetch numeric ONNX model (${numModelResp.status})`);
    const numModelBuf = await numModelResp.arrayBuffer();
    this.numericSession = await this.ort.InferenceSession.create(numModelBuf, sessionOptions);
    const numericLoadMs = performance.now() - tNumModel;

    this.initTimings = {
      templateFeaturesMs: Math.round(templateFeaturesMs),
      speciesLoadMs: Math.round(speciesLoadMs),
      numericLoadMs: Math.round(numericLoadMs),
      totalInitMs: Math.round(performance.now() - t0),
    };
    this.initialized = true;

    onProgress({ stage: 'ready', pct: 100, message: 'OCR engine ready (offline WASM).' });
    return this.getRuntimeInfo();
  }

  getRuntimeInfo() {
    return {
      initialized: this.initialized,
      crossOriginIsolated: this.crossOriginIsolated,
      numThreads: this.numThreads,
      faoVocab: this.metadata ? this.metadata.fao_vocab : [],
      priorsDefaults: this.priorsConfig
        ? {
            alpha: this.priorsConfig.alpha ?? 0.35,
            defaultWeight: this.priorsConfig.default_weight ?? 1.0,
            visualFloor: this.priorsConfig.visual_floor ?? 0.15,
            weights: this.priorsConfig.weights || {},
          }
        : null,
      gridShape: this.bboxes
        ? {
            rows: this.bboxes.rows,
            cols: this.bboxes.cols,
            pairCount: this.bboxes.pairCount,
            width: this.bboxes.width,
            height: this.bboxes.height,
          }
        : null,
      templateFeatures: this.templateFeatures
        ? {
            generator: this.templateFeatures.generator,
            algorithms: Object.fromEntries(
              Object.entries(this.templateFeatures.algorithms).map(([k, v]) => [
                k,
                {
                  scale: v.scale,
                  count: v.count,
                  descCols: v.descCols,
                  precomputed: v.precomputed,
                },
              ])
            ),
          }
        : null,
      initTimings: this.initTimings || null,
    };
  }

  /**
   * Build list of `(formRowNum, gridRow, pairIdx, speciesBbox, lengthBbox)` up to `maxRows`.
   * PS-4 has 20 rows × 6 pairs = 120 sample rows, ordered column-major (pair 0 rows 0..19,
   * then pair 1 rows 0..19, ..., matching PS-4 pre-printed row numbers 1..120).
   */
  _buildRowDescriptors(maxRows, gridOverride = null) {
    const { rows: rowsPerPair, pairCount } = this.bboxes;
    const grid = gridOverride || this.bboxes.grid;
    const totalAvailable = rowsPerPair * pairCount;
    const limit = Math.max(1, Math.min(totalAvailable, maxRows || totalAvailable));
    const list = [];
    for (let idx = 0; idx < limit; idx++) {
      const pairIdx = Math.floor(idx / rowsPerPair);
      const gridRow = idx % rowsPerPair;
      const speciesCol = pairIdx * 2;
      const lengthCol = pairIdx * 2 + 1;
      list.push({
        rowIndex: idx,
        formRowNumber: idx + 1,
        pairIdx,
        gridRow,
        speciesBbox: grid[gridRow][speciesCol],
        lengthBbox: grid[gridRow][lengthCol],
      });
    }
    return list;
  }

  /**
   * Run complete PS-4 alignment + species OCR + numeric OCR.
   */
  async processScan(imageBlobOrBuffer, options = {}, onProgress = () => {}) {
    if (!this.initialized) {
      throw new Error('Pipeline not initialized');
    }

    const tStart = performance.now();
    const maxRows = Number(options.maxRows ?? 15);
    const usePriors = options.usePriors !== false;
    const priorAlpha = usePriors ? options.priorAlpha ?? null : 0.0;
    const visualFloor = options.visualFloor ?? null;
    const topK = Number(options.topK ?? 5);

    onProgress({ stage: 'decode', pct: 5, message: 'Decoding scan image...' });
    const tDecode = performance.now();
    let rgba;
    let width;
    let height;
    if (imageBlobOrBuffer && imageBlobOrBuffer.rgba) {
      ({ rgba, width, height } = imageBlobOrBuffer);
    } else {
      const blob =
        imageBlobOrBuffer instanceof Blob
          ? imageBlobOrBuffer
          : new Blob([imageBlobOrBuffer], { type: options.mimeType || 'image/png' });
      ({ rgba, width, height } = await decodeImageBlobToRgba(blob));
    }
    const decodeMs = performance.now() - tDecode;

    const captureMode = options.captureMode || this.config?.defaultCaptureMode || 'auto';
    const alignAlgorithm = options.alignAlgorithm || this.config?.defaultAlignAlgorithm || 'brisk';
    const templateEntry =
      this.templateFeatures?.algorithms?.[alignAlgorithm] ||
      this.templateFeatures?.algorithms?.brisk ||
      this.templateFeatures?.algorithms?.orb;
    if (!templateEntry) {
      throw new Error(`Template features unavailable for alignment algorithm "${alignAlgorithm}"`);
    }

    const alignLabel =
      templateEntry.algorithm === 'brisk'
        ? `half-scale BRISK (${templateEntry.count} kps)`
        : `ORB (${templateEntry.count} kps)`;
    onProgress({
      stage: 'align',
      pct: 15,
      message: `Aligning ${captureMode === 'camera' ? 'phone photo' : 'image'} (${alignLabel})...`,
    });
    const tAlign = performance.now();
    const aligned = alignDocumentToTemplate(this.cv, rgba, width, height, templateEntry, {
      mode: captureMode,
      keepPercent: 0.2,
    });
    const alignMs = performance.now() - tAlign;

    // Locally snap PS-4 table grid lines for camera captures (or when explicitly requested)
    const shouldSnapGrid =
      options.snapGrid !== undefined ? Boolean(options.snapGrid) : aligned.diagnostics.mode === 'camera';
    let activeGrid = this.bboxes.grid;
    let gridSnapMs = 0;
    let gridSnapDiagnostics = null;
    if (shouldSnapGrid) {
      onProgress({ stage: 'snap_grid', pct: 22, message: 'Snapping PS-4 table grid lines...' });
      const tSnap = performance.now();
      const snapped = snapSampleGrid(
        this.cv,
        aligned.alignedGray,
        aligned.width,
        aligned.height,
        this.bboxes.grid,
        12
      );
      activeGrid = snapped.grid;
      gridSnapDiagnostics = snapped.diagnostics;
      gridSnapMs = performance.now() - tSnap;
    }

    const descriptors = this._buildRowDescriptors(maxRows, activeGrid);
    const [imgH, imgW] = this.metadata.img_size; // [32, 128]
    const faoVocab = this.metadata.fao_vocab;
    const { logPrior, alpha, visualFloor: vFloor } = buildSpeciesPriors(
      faoVocab,
      usePriors ? this.priorsConfig : null,
      { alpha: priorAlpha, visualFloor }
    );

    // 1. Species OCR (pre-OCR CC empty filter + closed-vocab PARSeq on populated cells)
    onProgress({
      stage: 'species',
      pct: 25,
      message: `Filtering & recognizing species on ${descriptors.length} rows...`,
    });
    const tSpecies = performance.now();
    const speciesRaw = new Array(descriptors.length);
    const speciesResults = new Array(descriptors.length);
    let activeSpeciesCells = 0;

    for (let i = 0; i < descriptors.length; i++) {
      const d = descriptors[i];
      const cell = extractGrayCellAsRgb(aligned.alignedGray, aligned.width, aligned.height, d.speciesBbox);
      const cleaned = preprocessSpeciesCell(this.cv, cell.rgb, cell.width, cell.height);

      if (!cleaned.hasInk) {
        speciesRaw[i] = { preFilteredReason: cleaned.reason };
        speciesResults[i] = {
          code: '',
          confidence: 0.0,
          posterior: 0.0,
          visualGeom: 0.0,
          gate: 0.0,
          hasInk: false,
          preFilteredReason: cleaned.reason,
          topK: [],
        };
      } else {
        activeSpeciesCells++;
        const tensorData = toParseqTensor(this.cv, cleaned.rgb, cleaned.width, cleaned.height, imgH, imgW);
        const inputTensor = new this.ort.Tensor('float32', tensorData, [1, 3, imgH, imgW]);
        const outputs = await this.speciesSession.run({ image: inputTensor });
        const seqScores = new Float32Array(outputs.seq_scores.data);
        const charSums = new Float32Array(outputs.char_sums.data);

        speciesRaw[i] = { seqScores, charSums };
        speciesResults[i] = {
          ...scoreSpeciesLogits(seqScores, charSums, faoVocab, {
            logPrior,
            alpha,
            visualFloor: vFloor,
            topK,
          }),
          hasInk: true,
          preFilteredReason: null,
        };
      }

      if ((i + 1) % 5 === 0 || i === descriptors.length - 1) {
        const pct = 25 + Math.round(((i + 1) / descriptors.length) * 45);
        onProgress({
          stage: 'species',
          pct,
          message: `Species OCR: ${i + 1} / ${descriptors.length} rows (${activeSpeciesCells} populated)...`,
        });
      }
    }
    const speciesMs = performance.now() - tSpecies;
    this.lastSpeciesRaw = speciesRaw;

    // 2. Numeric Length OCR (pre-OCR CC empty filter + batched AR inference)
    onProgress({
      stage: 'length',
      pct: 75,
      message: `Filtering & recognizing lengths on ${descriptors.length} rows...`,
    });
    const tLength = performance.now();
    const lengthResults = new Array(descriptors.length);
    const activeIndices = [];
    const activeTensors = [];

    for (let i = 0; i < descriptors.length; i++) {
      const d = descriptors[i];
      const cell = extractGrayCellAsRgb(aligned.alignedGray, aligned.width, aligned.height, d.lengthBbox);
      const prep = preprocessNumericCell(this.cv, cell.rgb, cell.width, cell.height, 4);
      if (prep.hasInk) {
        activeIndices.push(i);
        activeTensors.push(toParseqTensor(this.cv, prep.rgb, prep.width, prep.height, imgH, imgW));
        lengthResults[i] = {
          value: 0,
          confidence: 0.0,
          hasInk: true,
          preFilteredReason: null,
          rawText: '',
          rejectedReason: null,
        };
      } else {
        lengthResults[i] = {
          value: 0,
          confidence: 0.0,
          hasInk: false,
          preFilteredReason: prep.reason,
          rawText: '',
          rejectedReason: prep.reason,
        };
      }
    }

    const lengthPreFilterMs = performance.now() - tLength;
    const tLengthOnnx = performance.now();

    if (activeTensors.length > 0) {
      // Run in batches of up to 20 to keep WASM peak memory low on full 120-row pages
      const batchSize = 20;
      const tensorLen = 3 * imgH * imgW;
      const itos = this.metadata.itos;
      const eosId = Number(this.metadata.eos_id);

      for (let start = 0; start < activeTensors.length; start += batchSize) {
        const end = Math.min(activeTensors.length, start + batchSize);
        const curB = end - start;
        const batchData = new Float32Array(curB * tensorLen);
        for (let b = 0; b < curB; b++) {
          batchData.set(activeTensors[start + b], b * tensorLen);
        }
        const batchTensor = new this.ort.Tensor('float32', batchData, [curB, 3, imgH, imgW]);
        const outputs = await this.numericSession.run({ images: batchTensor });
        const logits = outputs.logits.data;
        const [, numSteps, vocabSize] = outputs.logits.dims;
        const stride = numSteps * vocabSize;

        for (let b = 0; b < curB; b++) {
          const origIdx = activeIndices[start + b];
          const slice = logits.subarray(b * stride, (b + 1) * stride);
          const decoded = decodeNumericLogits(slice, numSteps, vocabSize, itos, eosId);
          lengthResults[origIdx] = {
            ...lengthResults[origIdx],
            value: decoded.value,
            confidence: decoded.confidence,
            rawText: decoded.rawText,
            rejectedReason: decoded.rejectedReason,
          };
        }
      }
    }

    const lengthOnnxMs = performance.now() - tLengthOnnx;
    const lengthMs = performance.now() - tLength;
    const totalMs = performance.now() - tStart;

    const rows = descriptors.map((d, i) => ({
      rowIndex: d.rowIndex,
      formRowNumber: d.formRowNumber,
      pairIdx: d.pairIdx,
      gridRow: d.gridRow,
      speciesBbox: d.speciesBbox,
      lengthBbox: d.lengthBbox,
      species: speciesResults[i],
      length: lengthResults[i],
    }));

    // Worst-case full-page estimate assumes all 120 rows populated (when fewer than 120 scanned)
    const populatedRowsForEst = Math.max(1, activeSpeciesCells);
    const perPopulatedRowMs = (speciesMs + lengthMs) / populatedRowsForEst;
    const estimatedFullPage120Ms =
      descriptors.length >= 120
        ? Math.round(totalMs)
        : Math.round(alignMs + perPopulatedRowMs * 120);

    onProgress({ stage: 'done', pct: 100, message: `Processed ${descriptors.length} rows in ${Math.round(totalMs)} ms.` });

    return {
      rows,
      alignedWidth: aligned.width,
      alignedHeight: aligned.height,
      alignedGray: aligned.alignedGray, // transferable ArrayBuffer back to main thread
      alignment: {
        ...aligned.diagnostics,
        gridSnap: gridSnapDiagnostics,
      },
      priorsUsed: { usePriors, alpha, visualFloor: vFloor },
      timings: {
        decodeMs: Math.round(decodeMs),
        alignMs: Math.round(alignMs),
        gridSnapMs: Math.round(gridSnapMs),
        speciesMs: Math.round(speciesMs),
        lengthPreFilterMs: Math.round(lengthPreFilterMs),
        lengthOnnxMs: Math.round(lengthOnnxMs),
        lengthMs: Math.round(lengthMs),
        ocrTotalMs: Math.round(speciesMs + lengthMs),
        totalMs: Math.round(totalMs),
        rowsProcessed: descriptors.length,
        activeSpeciesCells,
        activeLengthCells: activeIndices.length,
        estimatedFullPage120Ms,
        numThreads: this.numThreads,
        crossOriginIsolated: this.crossOriginIsolated,
      },
    };
  }

  /**
   * Re-score cached species logits when user tweaks prior settings live.
   */
  rescoreSpecies({ usePriors = true, priorAlpha = null, visualFloor = null, topK = 5 } = {}) {
    if (!this.lastSpeciesRaw || !this.metadata) {
      return null;
    }
    const faoVocab = this.metadata.fao_vocab;
    const { logPrior, alpha, visualFloor: vFloor } = buildSpeciesPriors(
      faoVocab,
      usePriors ? this.priorsConfig : null,
      { alpha: usePriors ? priorAlpha : 0.0, visualFloor }
    );
    const rescored = this.lastSpeciesRaw.map((entry) => {
      if (!entry.seqScores) {
        return {
          code: '',
          confidence: 0.0,
          posterior: 0.0,
          visualGeom: 0.0,
          gate: 0.0,
          hasInk: false,
          preFilteredReason: entry.preFilteredReason || 'blank',
          topK: [],
        };
      }
      return {
        ...scoreSpeciesLogits(entry.seqScores, entry.charSums, faoVocab, {
          logPrior,
          alpha,
          visualFloor: vFloor,
          topK,
        }),
        hasInk: true,
        preFilteredReason: null,
      };
    });
    return {
      species: rescored,
      priorsUsed: { usePriors, alpha, visualFloor: vFloor },
    };
  }

  /**
   * Verification helper: runs ported JS `preprocessNumericCell` + numeric ONNX model
   * across all 20 anonymized crops in `assets/fixtures/empty_lengths/`.
   */
  async runEmptyFixturesVerification() {
    if (!this.initialized) {
      throw new Error('Pipeline not initialized');
    }

    const base = joinUrl(this.config.assetBaseUrl, 'fixtures/empty_lengths');
    const csvResp = await fetch(joinUrl(base, 'metadata.csv'));
    if (!csvResp.ok) {
      throw new Error(`Empty-length fixtures not available (${csvResp.status})`);
    }
    const csvText = await csvResp.text();
    const lines = csvText
      .trim()
      .split(/\r?\n/)
      .slice(1)
      .filter((l) => l.trim().length > 0);

    const [imgH, imgW] = this.metadata.img_size;
    const itos = this.metadata.itos;
    const eosId = Number(this.metadata.eos_id);
    const items = [];
    const activeIndices = [];
    const activeTensors = [];

    for (let i = 0; i < lines.length; i++) {
      // Simple CSV split (no quoted commas in fixtures/empty_lengths/metadata.csv)
      const [fileName, what] = lines[i].split(',');
      const imgResp = await fetch(joinUrl(base, fileName.trim()));
      const blob = await imgResp.blob();
      const { rgba, width, height } = await decodeImageBlobToRgba(blob);
      const rgb = rgbaToRgb(rgba, width, height);
      const prep = preprocessNumericCell(this.cv, rgb, width, height, 4);

      items.push({
        fileName: fileName.trim(),
        what: (what || '').trim(),
        hasInk: prep.hasInk,
        preFilteredReason: prep.reason,
        value: 0,
        confidence: 0.0,
        rawText: '',
        rejectedReason: prep.reason,
      });

      if (prep.hasInk) {
        activeIndices.push(i);
        activeTensors.push(toParseqTensor(this.cv, prep.rgb, prep.width, prep.height, imgH, imgW));
      }
    }

    if (activeTensors.length > 0) {
      const tensorLen = 3 * imgH * imgW;
      const batchData = new Float32Array(activeTensors.length * tensorLen);
      for (let b = 0; b < activeTensors.length; b++) {
        batchData.set(activeTensors[b], b * tensorLen);
      }
      const batchTensor = new this.ort.Tensor('float32', batchData, [
        activeTensors.length,
        3,
        imgH,
        imgW,
      ]);
      const outputs = await this.numericSession.run({ images: batchTensor });
      const logits = outputs.logits.data;
      const [, numSteps, vocabSize] = outputs.logits.dims;
      const stride = numSteps * vocabSize;

      for (let b = 0; b < activeIndices.length; b++) {
        const idx = activeIndices[b];
        const decoded = decodeNumericLogits(
          logits.subarray(b * stride, (b + 1) * stride),
          numSteps,
          vocabSize,
          itos,
          eosId
        );
        items[idx].value = decoded.value;
        items[idx].confidence = decoded.confidence;
        items[idx].rawText = decoded.rawText;
        items[idx].rejectedReason = decoded.rejectedReason;
      }
    }

    const preRejected = items.filter((it) => !it.hasInk).length;
    const highConfFps = items.filter((it) => it.value !== 0 && it.confidence >= 0.7);
    const anyFps = items.filter((it) => it.value !== 0);

    return {
      total: items.length,
      preRejected,
      passedToOnnx: activeIndices.length,
      highConfFalsePositives: highConfFps.length,
      anyFalsePositives: anyFps.length,
      items,
    };
  }
}
