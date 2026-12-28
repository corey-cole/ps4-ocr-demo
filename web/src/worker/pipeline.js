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
  buildAsciiAllowedIndices,
  ocrPs4FreeTextFields,
} from './ppocr.js';
import {
  extractGrayCellAsRgb,
  preprocessChecksumNumericCell,
  preprocessNumericCell,
  preprocessSpeciesCell,
  splitUnruledChecksumPair,
  toParseqTensor,
} from './preprocess.js';
import {
  buildSpeciesPriors,
  decodeChecksumNumericLogits,
  decodeNumericLogits,
  scoreSpeciesLogits,
} from './scoring.js';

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
    this.ppocrDetSession = null;
    this.ppocrRecSession = null;
    this.ppocrChars = null;
    this.ppocrAsciiAllowed = null;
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

    onProgress({ stage: 'numeric_model', pct: 70, message: 'Loading PARSeq-tiny INT8 numeric model (9.1 MB)...' });
    const tNumModel = performance.now();
    const numModelResp = await fetch(joinUrl(config.modelBaseUrl, 'parseq_tiny_ar_int8.onnx'));
    if (!numModelResp.ok) throw new Error(`Failed to fetch numeric ONNX model (${numModelResp.status})`);
    const numModelBuf = await numModelResp.arrayBuffer();
    this.numericSession = await this.ort.InferenceSession.create(numModelBuf, sessionOptions);
    const numericLoadMs = performance.now() - tNumModel;

    // Optional PP-OCRv6_tiny models (6.24 MB total) for free-text header & comment fields
    let ppocrLoadMs = 0;
    onProgress({ stage: 'ppocr_model', pct: 86, message: 'Loading PP-OCRv6_tiny free-text models (6.2 MB)...' });
    const tPpocr = performance.now();
    try {
      const [detResp, recResp, dictResp] = await Promise.all([
        fetch(joinUrl(config.modelBaseUrl, 'ppocrv6_tiny_det.onnx')),
        fetch(joinUrl(config.modelBaseUrl, 'ppocrv6_tiny_rec.onnx')),
        fetch(joinUrl(config.modelBaseUrl, 'ppocrv6_dict.json')),
      ]);
      if (detResp.ok && recResp.ok && dictResp.ok) {
        const [detBuf, recBuf, dictJson] = await Promise.all([
          detResp.arrayBuffer(),
          recResp.arrayBuffer(),
          dictResp.json(),
        ]);
        this.ppocrDetSession = await this.ort.InferenceSession.create(detBuf, sessionOptions);
        this.ppocrRecSession = await this.ort.InferenceSession.create(recBuf, sessionOptions);
        this.ppocrChars = dictJson.chars;
        this.ppocrAsciiAllowed = buildAsciiAllowedIndices(this.ppocrChars);
      }
    } catch {
      this.ppocrDetSession = null;
      this.ppocrRecSession = null;
    }
    ppocrLoadMs = performance.now() - tPpocr;

    this.initTimings = {
      templateFeaturesMs: Math.round(templateFeaturesMs),
      speciesLoadMs: Math.round(speciesLoadMs),
      numericLoadMs: Math.round(numericLoadMs),
      ppocrLoadMs: Math.round(ppocrLoadMs),
      ppocrLoaded: Boolean(this.ppocrDetSession && this.ppocrRecSession),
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

    // 3. Optional Checksum OCR (column totals + page totals, strictly for verification)
    let writtenChecksums = null;
    let checksumsMs = 0;
    if (this.bboxes?.regions) {
      onProgress({
        stage: 'checksums',
        pct: 92,
        message: 'Recognizing column & page checksums for verification...',
      });
      const tChk = performance.now();
      writtenChecksums = await this._extractWrittenChecksums(
        aligned.alignedGray,
        aligned.width,
        aligned.height,
        { logPrior, alpha, vFloor, topK }
      );
      checksumsMs = performance.now() - tChk;
    }

    // 4. Optional Free-Text OCR (PP-OCRv6_tiny on header & sampling protocol comments)
    let freeText = null;
    let freeTextMs = 0;
    if (this.bboxes?.regions && this.ppocrDetSession && this.ppocrRecSession && this.ppocrChars) {
      onProgress({
        stage: 'free_text',
        pct: 96,
        message: 'Recognizing form header & sampling protocol comments (PP-OCRv6_tiny)...',
      });
      const tFt = performance.now();
      freeText = await ocrPs4FreeTextFields(
        this.cv,
        this.ort,
        aligned.alignedGray,
        aligned.width,
        aligned.height,
        this.bboxes.regions,
        {
          detSession: this.ppocrDetSession,
          recSession: this.ppocrRecSession,
          chars: this.ppocrChars,
          allowedIndices: this.ppocrAsciiAllowed,
          numericSession: this.numericSession,
          itos: this.metadata.itos,
          eosId: Number(this.metadata.eos_id),
          parseqImgSize: this.metadata.img_size,
        }
      );
      freeTextMs = performance.now() - tFt;
    }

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
        : Math.round(alignMs + perPopulatedRowMs * 120 + checksumsMs + freeTextMs);

    onProgress({ stage: 'done', pct: 100, message: `Processed ${descriptors.length} rows in ${Math.round(totalMs)} ms.` });

    return {
      rows,
      writtenChecksums,
      freeText,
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
        checksumsMs: Math.round(checksumsMs),
        freeTextMs: Math.round(freeTextMs),
        ocrTotalMs: Math.round(speciesMs + lengthMs + checksumsMs + freeTextMs),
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
   * OCR PS-4 column totals (`col-1..6-{skj,yft,bet}`) and `page-totals` (`4x12`)
   * strictly for live verification in the triage UI (never emitted in CSV).
   */
  async _extractWrittenChecksums(alignedGray, alignedW, alignedH, { logPrior, alpha, vFloor, topK }) {
    const regions = this.bboxes?.regions;
    if (!regions) return null;

    const [imgH, imgW] = this.metadata.img_size;
    const faoVocab = this.metadata.fao_vocab;
    const itos = this.metadata.itos;
    const eosId = Number(this.metadata.eos_id);
    const targetSpecies = ['SKJ', 'YFT', 'BET'];

    const decodeChecksumNumericBatch = async (cells, maxDigits) => {
      const results = cells.map(() => ({ value: null, confidence: 0.0, status: 'blank', rawText: '' }));
      const activeIdx = [];
      const tensors = [];
      for (let i = 0; i < cells.length; i++) {
        const cell = cells[i];
        const prep = preprocessChecksumNumericCell(this.cv, cell.rgb, cell.width, cell.height, 4);
        if (prep.hasInk) {
          activeIdx.push(i);
          tensors.push(toParseqTensor(this.cv, prep.rgb, prep.width, prep.height, imgH, imgW));
        }
      }
      if (tensors.length === 0) return results;

      const batchSize = 24;
      const tensorLen = 3 * imgH * imgW;
      for (let start = 0; start < tensors.length; start += batchSize) {
        const end = Math.min(tensors.length, start + batchSize);
        const curB = end - start;
        const batchData = new Float32Array(curB * tensorLen);
        for (let b = 0; b < curB; b++) {
          batchData.set(tensors[start + b], b * tensorLen);
        }
        const batchTensor = new this.ort.Tensor('float32', batchData, [curB, 3, imgH, imgW]);
        const outputs = await this.numericSession.run({ images: batchTensor });
        const logits = outputs.logits.data;
        const [, numSteps, vocabSize] = outputs.logits.dims;
        const stride = numSteps * vocabSize;
        for (let b = 0; b < curB; b++) {
          const oi = activeIdx[start + b];
          const slice = logits.subarray(b * stride, (b + 1) * stride);
          results[oi] = decodeChecksumNumericLogits(slice, numSteps, vocabSize, itos, eosId, {
            maxDigits,
            minConf: 0.30,
          });
        }
      }
      return results;
    };

    // 1. Column totals (`col-1..6-{skj,yft,bet}`)
    const colMeta = [];
    const colCountCells = [];
    const colSumCells = [];

    for (let colIdx = 1; colIdx <= 6; colIdx++) {
      for (const sp of targetSpecies) {
        const reg = regions[`col-${colIdx}-${sp.toLowerCase()}`];
        if (!reg?.grid?.[0] || reg.grid[0].length < 2) continue;
        const b0 = reg.grid[0][0];
        const b1 = reg.grid[0][1];
        if (colIdx === 6) {
          const ux = b0[0];
          const uy = Math.min(b0[1], b1[1]);
          const uw = b1[0] + b1[2] - b0[0];
          const uh = Math.max(b0[1] + b0[3], b1[1] + b1[3]) - uy;
          const union = extractGrayCellAsRgb(alignedGray, alignedW, alignedH, [ux, uy, uw, uh]);
          const split = splitUnruledChecksumPair(
            this.cv,
            union.rgb,
            union.width,
            union.height,
            b1[0] - b0[0]
          );
          colCountCells.push(split.left);
          colSumCells.push(split.right);
        } else {
          colCountCells.push(extractGrayCellAsRgb(alignedGray, alignedW, alignedH, b0));
          colSumCells.push(extractGrayCellAsRgb(alignedGray, alignedW, alignedH, b1));
        }
        colMeta.push({ colIndex: colIdx, species: sp });
      }
    }

    const colCountPreds = await decodeChecksumNumericBatch(colCountCells, 2);
    const colSumPreds = await decodeChecksumNumericBatch(colSumCells, 4);
    const columns = colMeta.map((m, i) => ({
      colIndex: m.colIndex,
      species: m.species,
      count: colCountPreds[i],
      sum: colSumPreds[i],
    }));

    // 2. Page totals (`page-totals` 4x12)
    const pageTotals = [];
    const ptGrid = regions['page-totals']?.grid;
    if (ptGrid && ptGrid.length >= 4) {
      const nCols = Math.min(12, ptGrid[0].length);
      const otherSpecies = [];
      for (let c = 3; c < nCols; c++) {
        const cell = extractGrayCellAsRgb(alignedGray, alignedW, alignedH, ptGrid[0][c]);
        const inkCheck = preprocessChecksumNumericCell(this.cv, cell.rgb, cell.width, cell.height, 4);
        if (!inkCheck.hasInk) {
          otherSpecies.push({ code: '', confidence: 0.0 });
        } else {
          const trimX = Math.min(2, Math.floor(cell.width / 4));
          const trimY = Math.min(2, Math.floor(cell.height / 4));
          const tw = Math.max(4, cell.width - 2 * trimX);
          const th = Math.max(4, cell.height - 2 * trimY);
          const trimmedRgb = new Uint8Array(tw * th * 3);
          for (let r = 0; r < th; r++) {
            const srcStart = ((trimY + r) * cell.width + trimX) * 3;
            trimmedRgb.set(cell.rgb.subarray(srcStart, srcStart + tw * 3), r * tw * 3);
          }
          const tensorData = toParseqTensor(this.cv, trimmedRgb, tw, th, imgH, imgW);
          const inputTensor = new this.ort.Tensor('float32', tensorData, [1, 3, imgH, imgW]);
          const outputs = await this.speciesSession.run({ image: inputTensor });
          const scored = scoreSpeciesLogits(
            new Float32Array(outputs.seq_scores.data),
            new Float32Array(outputs.char_sums.data),
            faoVocab,
            { logPrior, alpha, visualFloor: vFloor, topK }
          );
          otherSpecies.push({ code: scored.code, confidence: scored.confidence });
        }
      }

      const ptCountCells = [];
      const ptSumCells = [];
      const ptAvgCells = [];
      for (let c = 0; c < nCols; c++) {
        ptCountCells.push(extractGrayCellAsRgb(alignedGray, alignedW, alignedH, ptGrid[1][c]));
        ptSumCells.push(extractGrayCellAsRgb(alignedGray, alignedW, alignedH, ptGrid[2][c]));
        ptAvgCells.push(extractGrayCellAsRgb(alignedGray, alignedW, alignedH, ptGrid[3][c]));
      }
      const ptCountPreds = await decodeChecksumNumericBatch(ptCountCells, 3);
      const ptSumPreds = await decodeChecksumNumericBatch(ptSumCells, 5);
      const ptAvgPreds = await decodeChecksumNumericBatch(ptAvgCells, 3);

      for (let c = 0; c < nCols; c++) {
        const isTarget = c < 3;
        pageTotals.push({
          colIndex: c,
          isTarget,
          species: isTarget ? targetSpecies[c] : otherSpecies[c - 3].code,
          speciesConf: isTarget ? 1.0 : otherSpecies[c - 3].confidence,
          count: ptCountPreds[c],
          sum: ptSumPreds[c],
          avg: ptAvgPreds[c],
        });
      }
    }

    return { columns, pageTotals };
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
