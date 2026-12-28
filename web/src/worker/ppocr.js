/**
 * Client-side PaddlePaddle PP-OCRv6_tiny (Apache 2.0) multiline & free-text OCR
 * using pure OpenCV.js + ONNXRuntime Web (zero extra vendor dependencies).
 *
 * Mirrors `free_text.py`:
 *   - DBNet text-line detection (`ppocrv6_tiny_det.onnx`, 1.78 MB FP32)
 *   - Reading-order line grouping (top-to-bottom lines, left-to-right tokens)
 *   - Height-48 dynamic-width CTC recognition (`ppocrv6_tiny_rec.onnx`, 4.46 MB FP32)
 *   - ASCII-constrained CTC greedy decoding (printable 0x20..0x7E + blank)
 *   - Pre-printed PS-4 header label masking for `observer-name`, `vessel-name`,
 *     `trip-id`, `page`, and `sampling-protocol-comments`.
 */

import {
  extractGrayCellAsRgb,
  percentileUint8,
  preprocessChecksumNumericCell,
  toParseqTensor,
} from './preprocess.js';
import { decodeChecksumNumericLogits } from './scoring.js';

const DET_MEAN = [0.485, 0.456, 0.406];
const DET_STD = [0.229, 0.224, 0.225];

const DIGIT_HOMOGLYPHS = {
  O: '0',
  o: '0',
  I: '1',
  i: '1',
  l: '1',
  '|': '1',
  Z: '2',
  z: '2',
  S: '5',
  s: '5',
};

export const FREE_TEXT_FIELD_SPECS = [
  { name: 'observer-name', label: 'Observer Name', multiline: false },
  { name: 'vessel-name', label: 'Vessel Name', multiline: false },
  { name: 'trip-id', label: 'Trip ID', multiline: false },
  { name: 'page', label: 'Page', multiline: false },
  { name: 'sampling-protocol-comments', label: 'Sampling Protocol Comments', multiline: true },
];

export function buildAsciiAllowedIndices(chars) {
  const allowed = [0];
  for (let i = 1; i < chars.length; i++) {
    const ch = chars[i];
    if (ch && ch.length === 1) {
      const code = ch.charCodeAt(0);
      if (code >= 0x20 && code <= 0x7e) {
        allowed.push(i);
      }
    }
  }
  return new Int32Array(allowed);
}

function normalizePageDigits(raw) {
  let out = '';
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i];
    if (c >= '0' && c <= '9') {
      out += c;
    } else if (Object.prototype.hasOwnProperty.call(DIGIT_HOMOGLYPHS, c)) {
      out += DIGIT_HOMOGLYPHS[c];
    }
  }
  return out;
}

function sliceRgb(rgb, w, x0, y0, x1, y1) {
  const outW = Math.max(1, x1 - x0);
  const outH = Math.max(1, y1 - y0);
  const out = new Uint8Array(outW * outH * 3);
  for (let r = 0; r < outH; r++) {
    const srcStart = ((y0 + r) * w + x0) * 3;
    out.set(rgb.subarray(srcStart, srcStart + outW * 3), r * outW * 3);
  }
  return { rgb: out, width: outW, height: outH };
}

function hasHandwritingInk(rgb, w, h, minDarkPixels = 12) {
  const n = w * h;
  if (n === 0) return false;
  const gray = new Uint8Array(n);
  let minVal = 255;
  for (let i = 0, p = 0; i < n; i++, p += 3) {
    const g = rgb[p]; // alignedGray expanded to RGB -> R=G=B
    gray[i] = g;
    if (g < minVal) minVal = g;
  }
  const bg = percentileUint8(gray, 90);
  const inkThresh = Math.min(200.0, bg - 45.0);
  let darkCount = 0;
  for (let i = 0; i < n; i++) {
    if (gray[i] < inkThresh) darkCount++;
  }
  return darkCount >= minDarkPixels && bg - minVal >= 70.0;
}

function groupBoxesIntoReadingOrder(boxes) {
  if (!boxes.length) return [];
  const ordered = [...boxes].sort((a, b) => {
    const cyA = 0.5 * (a.y0 + a.y1);
    const cyB = 0.5 * (b.y0 + b.y1);
    return cyA !== cyB ? cyA - cyB : a.x0 - b.x0;
  });

  const lines = [];
  const lineMeta = [];
  for (const box of ordered) {
    const cy = 0.5 * (box.y0 + box.y1);
    const bh = Math.max(1.0, box.y1 - box.y0);
    let placed = false;
    for (let li = 0; li < lineMeta.length; li++) {
      const tol = 0.55 * Math.min(bh, lineMeta[li].meanH);
      if (Math.abs(cy - lineMeta[li].meanCy) <= tol) {
        lines[li].push(box);
        let sumCy = 0;
        let sumH = 0;
        for (const b of lines[li]) {
          sumCy += 0.5 * (b.y0 + b.y1);
          sumH += b.y1 - b.y0;
        }
        lineMeta[li] = { meanCy: sumCy / lines[li].length, meanH: sumH / lines[li].length };
        placed = true;
        break;
      }
    }
    if (!placed) {
      lines.push([box]);
      lineMeta.push({ meanCy: cy, meanH: bh });
    }
  }

  const indexed = lines.map((line, i) => ({
    meanCy: lineMeta[i].meanCy,
    boxes: line.sort((a, b) => a.x0 - b.x0),
  }));
  indexed.sort((a, b) => a.meanCy - b.meanCy);
  return indexed.map((item) => item.boxes);
}

async function detectTextBoxes(
  cv,
  ort,
  rgb,
  w,
  h,
  detSession,
  { thresh = 0.2, boxThresh = 0.4, unclipRatio = 1.4, maxSide = 960 } = {}
) {
  if (h < 6 || w < 6) return [];

  const scale =
    h < 64
      ? Math.min(maxSide / Math.max(h, w), 64.0 / h)
      : Math.min(1.0, maxSide / Math.max(h, w));
  const rh = Math.max(32, Math.ceil((h * scale) / 32.0) * 32);
  const rw = Math.max(32, Math.ceil((w * scale) / 32.0) * 32);

  let srcMat = null;
  let resizedMat = null;
  let bitmapMat = null;
  let contours = null;
  let hierarchy = null;

  try {
    srcMat = new cv.Mat(h, w, cv.CV_8UC3);
    srcMat.data.set(rgb);
    resizedMat = new cv.Mat();
    cv.resize(srcMat, resizedMat, new cv.Size(rw, rh), 0, 0, cv.INTER_LINEAR);

    const data = resizedMat.data;
    const plane = rh * rw;
    const tensorData = new Float32Array(3 * plane);
    const inv255 = 1.0 / 255.0;
    for (let i = 0; i < plane; i++) {
      const p = i * 3;
      // Channel order BGR (identical to RGB on grayscale crops)
      tensorData[i] = (data[p + 2] * inv255 - DET_MEAN[0]) / DET_STD[0];
      tensorData[plane + i] = (data[p + 1] * inv255 - DET_MEAN[1]) / DET_STD[1];
      tensorData[2 * plane + i] = (data[p] * inv255 - DET_MEAN[2]) / DET_STD[2];
    }

    const inputTensor = new ort.Tensor('float32', tensorData, [1, 3, rh, rw]);
    const outputs = await detSession.run({ x: inputTensor });
    const outName = Object.keys(outputs)[0];
    const probMap = outputs[outName].data; // [rh * rw]

    bitmapMat = new cv.Mat(rh, rw, cv.CV_8UC1);
    const bmData = bitmapMat.data;
    for (let i = 0; i < plane; i++) {
      bmData[i] = probMap[i] > thresh ? 255 : 0;
    }

    contours = new cv.MatVector();
    hierarchy = new cv.Mat();
    cv.findContours(bitmapMat, contours, hierarchy, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE);

    const rawBoxes = [];
    const sx = w / rw;
    const sy = h / rh;

    for (let i = 0; i < contours.size(); i++) {
      const cnt = contours.get(i);
      let polyMask = null;
      let shiftedCnt = null;
      let shiftedVec = null;
      try {
        if (cnt.rows < 4) continue;
        const rect = cv.boundingRect(cnt);
        const bx = rect.x;
        const by = rect.y;
        const bw = rect.width;
        const bh = rect.height;
        if (bw < 3 || bh < 3) continue;

        // Score probability map inside contour polygon
        polyMask = cv.Mat.zeros(bh, bw, cv.CV_8UC1);
        shiftedCnt = cnt.clone();
        const pts = shiftedCnt.data32S;
        for (let k = 0; k < pts.length; k += 2) {
          pts[k] -= bx;
          pts[k + 1] -= by;
        }
        shiftedVec = new cv.MatVector();
        shiftedVec.push_back(shiftedCnt);
        cv.drawContours(polyMask, shiftedVec, 0, new cv.Scalar(1), -1);

        const maskData = polyMask.data;
        let sumProb = 0;
        let countMask = 0;
        for (let r = 0; r < bh; r++) {
          const probRow = (by + r) * rw + bx;
          const maskRow = r * bw;
          for (let c = 0; c < bw; c++) {
            if (maskData[maskRow + c] > 0) {
              sumProb += probMap[probRow + c];
              countMask++;
            }
          }
        }
        const score = countMask > 0 ? sumProb / countMask : 0;
        if (score < boxThresh) continue;

        const area = Math.max(1.0, cv.contourArea(cnt));
        const peri = Math.max(1.0, cv.arcLength(cnt, true));
        const dist = (area * unclipRatio) / peri;
        const x0 = Math.max(0, Math.round((bx - dist) * sx));
        const y0 = Math.max(0, Math.round((by - dist) * sy));
        const x1 = Math.min(w, Math.round((bx + bw + dist) * sx));
        const y1 = Math.min(h, Math.round((by + bh + dist) * sy));
        if (x1 - x0 >= 6 && y1 - y0 >= 6) {
          rawBoxes.push({ x0, y0, x1, y1, score });
        }
      } finally {
        if (shiftedVec) shiftedVec.delete();
        if (shiftedCnt) shiftedCnt.delete();
        if (polyMask) polyMask.delete();
        cnt.delete();
      }
    }

    return groupBoxesIntoReadingOrder(rawBoxes);
  } finally {
    if (hierarchy) hierarchy.delete();
    if (contours) contours.delete();
    if (bitmapMat) bitmapMat.delete();
    if (resizedMat) resizedMat.delete();
    if (srcMat) srcMat.delete();
  }
}

async function recognizeCropCtc(
  cv,
  ort,
  cropRgb,
  cw,
  ch,
  recSession,
  chars,
  allowedIndices
) {
  if (ch < 2 || cw < 2) return { text: '', confidence: 0.0 };

  let srcMat = null;
  let paddedMat = null;
  let resizedMat = null;

  try {
    srcMat = new cv.Mat(ch, cw, cv.CV_8UC3);
    srcMat.data.set(cropRgb);

    let workMat = srcMat;
    let workW = cw;
    let workH = ch;
    if (cw < 24) {
      const padX = Math.max(4, Math.floor((24 - cw) / 2));
      paddedMat = new cv.Mat();
      cv.copyMakeBorder(srcMat, paddedMat, 2, 2, padX, padX, cv.BORDER_REPLICATE);
      workMat = paddedMat;
      workW = paddedMat.cols;
      workH = paddedMat.rows;
    }

    const recH = 48;
    const recW = Math.max(8, Math.min(3200, Math.ceil((workW * recH) / workH)));
    const padW = Math.max(recW, 160);

    resizedMat = new cv.Mat();
    cv.resize(workMat, resizedMat, new cv.Size(recW, recH), 0, 0, cv.INTER_LINEAR);

    // Build [1, 3, 48, padW] float32 zero-padded in [-1, 1] space
    const data = resizedMat.data;
    const plane = recH * padW;
    const tensorData = new Float32Array(3 * plane); // initialized to 0.0 (zero-pad)
    const invHalf = 1.0 / 127.5;
    for (let r = 0; r < recH; r++) {
      const srcRow = r * recW * 3;
      const dstRow = r * padW;
      for (let c = 0; c < recW; c++) {
        const p = srcRow + c * 3;
        tensorData[dstRow + c] = data[p + 2] * invHalf - 1.0;
        tensorData[plane + dstRow + c] = data[p + 1] * invHalf - 1.0;
        tensorData[2 * plane + dstRow + c] = data[p] * invHalf - 1.0;
      }
    }

    const inputTensor = new ort.Tensor('float32', tensorData, [1, 3, recH, padW]);
    const outputs = await recSession.run({ x: inputTensor });
    const outName = Object.keys(outputs)[0];
    const outTensor = outputs[outName];
    const probsAll = outTensor.data;
    const [, numSteps, vocabSize] = outTensor.dims;

    const outChars = [];
    const charProbs = [];
    let prevId = -1;

    for (let step = 0; step < numSteps; step++) {
      const offset = step * vocabSize;
      let bestId = 0;
      let bestProb = -1;
      if (allowedIndices) {
        for (let a = 0; a < allowedIndices.length; a++) {
          const idx = allowedIndices[a];
          const p = probsAll[offset + idx];
          if (p > bestProb) {
            bestProb = p;
            bestId = idx;
          }
        }
      } else {
        for (let v = 0; v < vocabSize; v++) {
          const p = probsAll[offset + v];
          if (p > bestProb) {
            bestProb = p;
            bestId = v;
          }
        }
      }

      if (bestId !== 0 && bestId !== prevId && bestId < chars.length) {
        outChars.push(chars[bestId]);
        charProbs.push(bestProb);
      }
      prevId = bestId;
    }

    const text = outChars.join('').trim();
    let conf = 0.0;
    if (charProbs.length > 0) {
      let sum = 0;
      for (let i = 0; i < charProbs.length; i++) sum += charProbs[i];
      conf = sum / charProbs.length;
    }
    return { text, confidence: conf };
  } finally {
    if (resizedMat) resizedMat.delete();
    if (paddedMat) paddedMat.delete();
    if (srcMat) srcMat.delete();
  }
}

async function ocrMultilineRgb(
  cv,
  ort,
  rgb,
  w,
  h,
  { detSession, recSession, chars, allowedIndices, digitsOnly = false }
) {
  if (!hasHandwritingInk(rgb, w, h)) {
    return { text: '', confidence: 0.0, lines: [] };
  }

  const grouped = await detectTextBoxes(cv, ort, rgb, w, h, detSession);
  if (grouped.length === 0) {
    if (h <= 64) {
      const fb = await recognizeCropCtc(cv, ort, rgb, w, h, recSession, chars, allowedIndices);
      const txt = digitsOnly ? normalizePageDigits(fb.text) : fb.text;
      if (txt && fb.confidence >= 0.35) {
        return {
          text: txt,
          confidence: fb.confidence,
          lines: [{ text: txt, confidence: fb.confidence, box: [0, 0, w, h] }],
        };
      }
    }
    return { text: '', confidence: 0.0, lines: [] };
  }

  const lineTexts = [];
  const allLines = [];
  const confs = [];

  for (const lineBoxes of grouped) {
    const segTexts = [];
    const segConfs = [];
    for (const b of lineBoxes) {
      const sub = sliceRgb(rgb, w, b.x0, b.y0, b.x1, b.y1);
      const rec = await recognizeCropCtc(
        cv,
        ort,
        sub.rgb,
        sub.width,
        sub.height,
        recSession,
        chars,
        allowedIndices
      );
      const txt = digitsOnly ? normalizePageDigits(rec.text) : rec.text;
      if (txt) {
        segTexts.push(txt);
        segConfs.push(rec.confidence);
        allLines.push({ text: txt, confidence: rec.confidence, box: [b.x0, b.y0, b.x1, b.y1] });
      }
    }
    if (segTexts.length > 0) {
      lineTexts.push(segTexts.join(' '));
      for (const c of segConfs) confs.push(c);
    }
  }

  let meanConf = 0.0;
  if (confs.length > 0) {
    let sum = 0;
    for (let i = 0; i < confs.length; i++) sum += confs[i];
    meanConf = sum / confs.length;
  }
  return { text: lineTexts.join('\n'), confidence: meanConf, lines: allLines };
}

function prepPs4FieldCrop(cellRgb, w, h, fieldName) {
  const arr = new Uint8Array(cellRgb);
  const bg = Math.trunc(percentileUint8(arr, 92));
  if (fieldName === 'sampling-protocol-comments') {
    const maskH = Math.min(h, 16);
    const maskW = Math.min(w, 240);
    for (let r = 0; r < maskH; r++) {
      let idx = r * w * 3;
      for (let c = 0; c < maskW; c++) {
        arr[idx++] = bg;
        arr[idx++] = bg;
        arr[idx++] = bg;
      }
    }
  } else {
    const maskH = Math.min(h, 15);
    for (let r = 0; r < maskH; r++) {
      let idx = r * w * 3;
      for (let c = 0; c < w; c++) {
        arr[idx++] = bg;
        arr[idx++] = bg;
        arr[idx++] = bg;
      }
    }
  }
  return sliceRgb(arr, w, 3, 3, Math.max(6, w - 3), Math.max(6, h - 3));
}

/**
 * Run PP-OCRv6_tiny across the 5 PS-4 free-text fields (`observer-name`, `vessel-name`,
 * `trip-id`, `page`, `sampling-protocol-comments`).
 */
export async function ocrPs4FreeTextFields(
  cv,
  ort,
  alignedGray,
  alignedW,
  alignedH,
  regions,
  { detSession, recSession, chars, allowedIndices, numericSession = null, itos = null, eosId = 0, parseqImgSize = [32, 128] }
) {
  if (!regions || !detSession || !recSession || !chars) return null;

  const out = {};
  for (const spec of FREE_TEXT_FIELD_SPECS) {
    const reg = regions[spec.name];
    if (!reg?.box) continue;
    const bbox = reg.box;
    const raw = extractGrayCellAsRgb(alignedGray, alignedW, alignedH, bbox);
    const cleaned = prepPs4FieldCrop(raw.rgb, raw.width, raw.height, spec.name);

    if (!hasHandwritingInk(cleaned.rgb, cleaned.width, cleaned.height)) {
      out[spec.name] = {
        name: spec.name,
        label: spec.label,
        text: '',
        confidence: 0.0,
        multiline: spec.multiline,
        bbox,
        lines: [],
      };
      continue;
    }

    if (spec.name === 'page') {
      // `PAGE <left> OF <right>` — decode isolated single-digit halves with PARSeq-tiny's
      // CC-filtered numeric decoder first, falling back to PP-OCRv6_tiny if a broken stroke
      // drops below the single-CC height threshold.
      const midX = Math.round(cleaned.width * 0.56);
      const leftCrop = sliceRgb(cleaned.rgb, cleaned.width, 0, 0, midX, cleaned.height);
      const rightCrop = sliceRgb(cleaned.rgb, cleaned.width, midX, 0, cleaned.width, cleaned.height);
      const halves = [leftCrop, rightCrop];
      const preds = [
        { value: null, confidence: 0.0, status: 'blank' },
        { value: null, confidence: 0.0, status: 'blank' },
      ];

      if (numericSession && itos) {
        const [pImgH, pImgW] = parseqImgSize;
        const activeIdx = [];
        const tensors = [];
        for (let hi = 0; hi < 2; hi++) {
          const prep = preprocessChecksumNumericCell(cv, halves[hi].rgb, halves[hi].width, halves[hi].height, 4);
          if (prep.hasInk) {
            activeIdx.push(hi);
            tensors.push(toParseqTensor(cv, prep.rgb, prep.width, prep.height, pImgH, pImgW));
          }
        }
        if (tensors.length > 0) {
          const tensorLen = 3 * pImgH * pImgW;
          const batchData = new Float32Array(tensors.length * tensorLen);
          for (let b = 0; b < tensors.length; b++) batchData.set(tensors[b], b * tensorLen);
          const batchTensor = new ort.Tensor('float32', batchData, [tensors.length, 3, pImgH, pImgW]);
          const outputs = await numericSession.run({ images: batchTensor });
          const logits = outputs.logits.data;
          const [, numSteps, vocabSize] = outputs.logits.dims;
          const stride = numSteps * vocabSize;
          for (let b = 0; b < tensors.length; b++) {
            const hi = activeIdx[b];
            preds[hi] = decodeChecksumNumericLogits(
              logits.subarray(b * stride, (b + 1) * stride),
              numSteps,
              vocabSize,
              itos,
              eosId,
              { maxDigits: 3, minConf: 0.30 }
            );
          }
        }
      }

      const halfRes = [];
      for (let hi = 0; hi < 2; hi++) {
        if (preds[hi].status === 'ok' && preds[hi].value !== null) {
          halfRes.push({ text: String(preds[hi].value), confidence: preds[hi].confidence });
        } else {
          const fb = await ocrMultilineRgb(cv, ort, halves[hi].rgb, halves[hi].width, halves[hi].height, {
            detSession,
            recSession,
            chars,
            allowedIndices,
            digitsOnly: true,
          });
          const fbClean = fb.text.replace(/\s+/g, '').trim();
          halfRes.push(
            fbClean && fb.confidence >= 0.45
              ? { text: fbClean, confidence: fb.confidence }
              : { text: '', confidence: 0.0 }
          );
        }
      }

      const lClean = halfRes[0].text;
      const lConf = halfRes[0].confidence;
      const rClean = halfRes[1].text;
      const rConf = halfRes[1].confidence;
      const pageLines = [];
      if (lClean) pageLines.push({ text: lClean, confidence: lConf, box: [0, 0, midX, cleaned.height] });
      if (rClean) pageLines.push({ text: rClean, confidence: rConf, box: [midX, 0, cleaned.width, cleaned.height] });

      let text = '';
      let confidence = 0.0;
      if (lClean && rClean) {
        text = `${lClean} of ${rClean}`;
        confidence = 0.5 * (lConf + rConf);
      } else if (lClean) {
        text = lClean;
        confidence = lConf;
      } else if (rClean) {
        text = rClean;
        confidence = rConf;
      }
      out[spec.name] = {
        name: spec.name,
        label: spec.label,
        text,
        confidence,
        multiline: false,
        bbox,
        lines: pageLines,
      };
      continue;
    }

    const res = await ocrMultilineRgb(cv, ort, cleaned.rgb, cleaned.width, cleaned.height, {
      detSession,
      recSession,
      chars,
      allowedIndices,
      digitsOnly: false,
    });
    let text = spec.multiline ? res.text : res.text.replace(/\s+/g, ' ').trim();
    let confidence = res.confidence;
    let lines = res.lines;

    if (!text && !spec.multiline) {
      const fb = await recognizeCropCtc(
        cv,
        ort,
        cleaned.rgb,
        cleaned.width,
        cleaned.height,
        recSession,
        chars,
        allowedIndices
      );
      if (fb.text && fb.confidence >= 0.50) {
        text = fb.text;
        confidence = fb.confidence;
        lines = [{ text: fb.text, confidence: fb.confidence, box: [0, 0, cleaned.width, cleaned.height] }];
      }
    }

    out[spec.name] = {
      name: spec.name,
      label: spec.label,
      text,
      confidence,
      multiline: spec.multiline,
      bbox,
      lines,
    };
  }

  return out;
}
