/**
 * Cell extraction, species row-number masking + blank-cell CC filter, numeric
 * connected-component empty filter, and PARSeq CHW tensor formatting.
 *
 * Shares the same OpenCV background-relative ink mask (`gray < min(210, bg - 45)`,
 * NO Otsu) and 5 connected-component noise rules across both species and numeric
 * cells so blank/noisy species cells are rejected pre-OCR (returning `""`, `0.0000`)
 * instead of forcing closed-vocabulary `BET` hallucinations.
 */

/**
 * Python-compatible round-half-to-even (`round(x)`).
 */
export function pyRound(x) {
  const fl = Math.floor(x);
  const diff = x - fl;
  if (diff < 0.5) return fl;
  if (diff > 0.5) return fl + 1;
  return fl % 2 === 0 ? fl : fl + 1;
}

/**
 * Exact NumPy `np.percentile(arr, q)` (method='linear') for Uint8Array.
 * Uses a 256-bin histogram so it runs in O(N + 256) with zero allocations.
 */
export function percentileUint8(uint8Arr, q) {
  const n = uint8Arr.length;
  if (n === 0) return 0;
  if (n === 1) return uint8Arr[0];

  const hist = new Int32Array(256);
  for (let i = 0; i < n; i++) {
    hist[uint8Arr[i]]++;
  }

  const pos = (q / 100) * (n - 1);
  const loIdx = Math.floor(pos);
  const hiIdx = Math.ceil(pos);
  const frac = pos - loIdx;

  let loVal = 0;
  let hiVal = 0;
  let acc = 0;
  let foundLo = false;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (!foundLo && acc > loIdx) {
      loVal = v;
      foundLo = true;
    }
    if (acc > hiIdx) {
      hiVal = v;
      break;
    }
  }
  return loVal + frac * (hiVal - loVal);
}

/**
 * Slice a grayscale cell [y:y+h, x:x+w] from a grayscale aligned page and expand
 * to RGB uint8 (matching `cv2.cvtColor(scan_image, cv2.COLOR_GRAY2RGB)` in `main.py`).
 */
export function extractGrayCellAsRgb(grayPage, pageWidth, pageHeight, bbox) {
  const [rawX, rawY, rawW, rawH] = bbox;
  const x = Math.max(0, Math.min(pageWidth - 1, rawX));
  const y = Math.max(0, Math.min(pageHeight - 1, rawY));
  const w = Math.max(1, Math.min(pageWidth - x, rawW));
  const h = Math.max(1, Math.min(pageHeight - y, rawH));

  const rgb = new Uint8Array(w * h * 3);
  let dst = 0;
  for (let r = 0; r < h; r++) {
    const srcRow = (y + r) * pageWidth + x;
    for (let c = 0; c < w; c++) {
      const g = grayPage[srcRow + c];
      rgb[dst++] = g;
      rgb[dst++] = g;
      rgb[dst++] = g;
    }
  }
  return { rgb, width: w, height: h };
}

/**
 * Slice sub-rectangle [y0:y1, x0:x1] from an RGB Uint8Array image.
 */
function sliceRgb(rgb, w, x0, y0, x1, y1) {
  const outW = x1 - x0;
  const outH = y1 - y0;
  const out = new Uint8Array(outW * outH * 3);
  for (let r = 0; r < outH; r++) {
    const srcStart = ((y0 + r) * w + x0) * 3;
    const dstStart = r * outW * 3;
    out.set(rgb.subarray(srcStart, srcStart + outW * 3), dstStart);
  }
  return { rgb: out, width: outW, height: outH };
}

/**
 * Shared OpenCV connected-component stroke detector (background-relative threshold,
 * NO Otsu). Filters paper texture, dust specks, horizontal dashes, full-height
 * diagonal strike-through lines, faint smudges, and short border-intrusion marks.
 */
function analyzeCellInk(cv, cellRgb, w, h) {
  const ty = Math.max(3, pyRound(h * 0.10));
  const by = Math.max(3, pyRound(h * 0.08));
  const lx = Math.max(4, pyRound(w * 0.05));
  const rx = Math.max(4, pyRound(w * 0.05));

  const innerY1 = Math.min(h, Math.max(ty + 4, h - by));
  const innerX1 = Math.min(w, Math.max(lx + 4, w - rx));
  const inner = sliceRgb(cellRgb, w, lx, ty, innerX1, innerY1);
  const iw = inner.width;
  const ih = inner.height;

  let innerRgbMat = null;
  let grayMat = null;
  let maskMat = null;
  let labelsMat = null;
  let statsMat = null;
  let centroidsMat = null;

  try {
    innerRgbMat = new cv.Mat(ih, iw, cv.CV_8UC3);
    innerRgbMat.data.set(inner.rgb);
    grayMat = new cv.Mat();
    cv.cvtColor(innerRgbMat, grayMat, cv.COLOR_RGB2GRAY);

    const gray = grayMat.data;
    const bg = percentileUint8(gray, 90);
    const inkThresh = Math.min(210.0, bg - 45.0);

    maskMat = new cv.Mat(ih, iw, cv.CV_8UC1);
    const maskData = maskMat.data;
    for (let i = 0; i < gray.length; i++) {
      maskData[i] = gray[i] < inkThresh ? 1 : 0;
    }

    labelsMat = new cv.Mat();
    statsMat = new cv.Mat();
    centroidsMat = new cv.Mat();
    const nLbl = cv.connectedComponentsWithStats(
      maskMat,
      labelsMat,
      statsMat,
      centroidsMat,
      8,
      cv.CV_32S
    );

    const labels = labelsMat.data32S;
    const stats = statsMat.data32S;
    const minArea = Math.max(14, pyRound((ih / 32.0) ** 2 * 16));

    const minGrayByLabel = new Uint8Array(nLbl);
    minGrayByLabel.fill(255);
    for (let i = 0; i < labels.length; i++) {
      const lbl = labels[i];
      if (lbl > 0 && gray[i] < minGrayByLabel[lbl]) {
        minGrayByLabel[lbl] = gray[i];
      }
    }

    const keptBoxes = [];
    let rejectedComponents = 0;

    for (let k = 1; k < nLbl; k++) {
      const base = k * 5;
      const x = stats[base];
      const y = stats[base + 1];
      const cw = stats[base + 2];
      const ch = stats[base + 3];
      const area = stats[base + 4];

      const hRatio = ch / Math.max(1, ih);
      const aspect = cw / Math.max(1, ch);
      const fillRatio = area / Math.max(1, cw * ch);
      const touchesTop = y <= 1;
      const touchesBot = y + ch >= ih - 2;
      const touchesEdge = touchesTop || touchesBot || x <= 1 || x + cw >= iw - 2;

      // 1. Tiny dust specks and paper halftone texture
      if (area < minArea || hRatio < 0.28) {
        rejectedComponents++;
        continue;
      }
      // 2. Wide, flat horizontal dashes through unused cells
      if (aspect > 2.5 && hRatio < 0.35) {
        rejectedComponents++;
        continue;
      }
      // 3. Thin diagonal/vertical strike-through lines spanning top-to-bottom
      if (touchesTop && touchesBot && hRatio >= 0.92 && fillRatio < 0.30) {
        rejectedComponents++;
        continue;
      }
      // 4. Faint low-contrast smudges / bleed-through
      const peakContrast = bg - minGrayByLabel[k];
      if (peakContrast < 90.0) {
        rejectedComponents++;
        continue;
      }
      // 5. Short border-intrusion blobs (e.g. ink bleeding from an adjacent cell)
      if (touchesEdge && hRatio < 0.35) {
        rejectedComponents++;
        continue;
      }

      keptBoxes.push({ x0: x, y0: y, x1: x + cw, y1: y + ch, hRatio });
    }

    if (keptBoxes.length === 0) {
      return {
        inner,
        iw,
        ih,
        keptBoxes,
        hasInk: false,
        reason: nLbl <= 1 ? 'blank' : 'filtered_noise',
        stats: { bg, inkThresh, totalComponents: nLbl - 1, kept: 0, rejected: rejectedComponents },
      };
    }

    let maxHRatio = 0;
    for (let i = 0; i < keptBoxes.length; i++) {
      if (keptBoxes[i].hRatio > maxHRatio) maxHRatio = keptBoxes[i].hRatio;
    }
    if (maxHRatio < 0.38) {
      return {
        inner,
        iw,
        ih,
        keptBoxes,
        hasInk: false,
        reason: 'below_char_height',
        stats: { bg, inkThresh, totalComponents: nLbl - 1, kept: keptBoxes.length, maxHRatio },
      };
    }

    return {
      inner,
      iw,
      ih,
      keptBoxes,
      hasInk: true,
      reason: null,
      stats: { bg, inkThresh, totalComponents: nLbl - 1, kept: keptBoxes.length, maxHRatio },
    };
  } finally {
    if (centroidsMat) centroidsMat.delete();
    if (statsMat) statsMat.delete();
    if (labelsMat) labelsMat.delete();
    if (maskMat) maskMat.delete();
    if (grayMat) grayMat.delete();
    if (innerRgbMat) innerRgbMat.delete();
  }
}

/**
 * Species cell preprocessing + OpenCV blank/noise pre-OCR gate.
 *
 * 1. Masks the pre-printed top-left PS-4 row number (`[0:0.44h, 0:0.23w]`) with
 *    the 92nd-percentile background value.
 * 2. Runs `analyzeCellInk` on the masked cell to detect whether handwritten letter
 *    strokes exist (rejecting blank paper, specks, dashes, diagonal strike-throughs,
 *    faint smudges, and border bleed before closed-vocabulary ONNX runs).
 * 3. Preserves the exact 3 px outer border trim (`[3:h-3, 3:w-3]`) for PARSeq
 *    when `hasInk === true`.
 */
export function preprocessSpeciesCell(cv, cellRgb, w, h) {
  const arr = new Uint8Array(cellRgb);
  const bg = Math.trunc(percentileUint8(arr, 92));
  const maskH = Math.trunc(h * 0.44);
  const maskW = Math.trunc(w * 0.23);

  for (let r = 0; r < maskH; r++) {
    let idx = r * w * 3;
    for (let c = 0; c < maskW; c++) {
      arr[idx++] = bg;
      arr[idx++] = bg;
      arr[idx++] = bg;
    }
  }

  const inkCheck = analyzeCellInk(cv, arr, w, h);
  const y1 = Math.max(4, h - 3);
  const x1 = Math.max(4, w - 3);
  const trimmed = sliceRgb(arr, w, 3, 3, x1, y1);

  return {
    rgb: trimmed.rgb,
    width: trimmed.width,
    height: trimmed.height,
    hasInk: inkCheck.hasInk,
    reason: inkCheck.reason,
    stats: inkCheck.stats,
  };
}

/**
 * Port of `preprocess_numeric_cell(cell_rgb, pad=4)` in `main.py`.
 *
 * Uses `analyzeCellInk` (background-relative mask, NO Otsu) and crops
 * non-destructively around surviving strokes with a minimum crop height of 65%
 * of inner cell height so broken digit loops like '8' are preserved and small
 * marks are never vertically zoomed into fake digits.
 */
export function preprocessNumericCell(cv, cellRgb, w, h, pad = 4) {
  const analysis = analyzeCellInk(cv, cellRgb, w, h);
  const { inner, iw, ih, keptBoxes, hasInk, reason, stats } = analysis;

  if (!hasInk) {
    return {
      rgb: inner.rgb,
      width: iw,
      height: ih,
      hasInk: false,
      reason: reason === 'below_char_height' ? 'below_digit_height' : reason,
      stats,
    };
  }

  let x0 = iw;
  let y0 = ih;
  let x1 = 0;
  let y1 = 0;
  for (let i = 0; i < keptBoxes.length; i++) {
    const b = keptBoxes[i];
    if (b.x0 < x0) x0 = b.x0;
    if (b.y0 < y0) y0 = b.y0;
    if (b.x1 > x1) x1 = b.x1;
    if (b.y1 > y1) y1 = b.y1;
  }

  x0 = Math.max(0, x0 - pad);
  x1 = Math.min(iw, x1 + pad);
  y0 = Math.max(0, y0 - pad);
  y1 = Math.min(ih, y1 + pad);

  const minH = pyRound(ih * 0.65);
  if (y1 - y0 < minH) {
    const cy = Math.floor((y0 + y1) / 2);
    y0 = Math.max(0, cy - Math.floor(minH / 2));
    y1 = Math.min(ih, y0 + minH);
    y0 = Math.max(0, y1 - minH);
  }

  const cropped = sliceRgb(inner.rgb, iw, x0, y0, x1, y1);
  return {
    rgb: cropped.rgb,
    width: cropped.width,
    height: cropped.height,
    hasInk: true,
    reason: null,
    stats,
  };
}

/**
 * Strip continuous horizontal/vertical printed border lines (>60% dark across full
 * row/column) in the outer `edgePx` pixels of a binary CC mask only (never touching
 * RGB pixels fed to PARSeq), so tall digits touching a slightly shifted box border
 * do not merge into the border line.
 */
function stripBorderLinesFromMask(maskData, iw, ih, edgePx = 4) {
  const limY = Math.min(edgePx, Math.floor(ih / 4));
  const limX = Math.min(edgePx, Math.floor(iw / 4));
  for (let r = 0; r < limY; r++) {
    let sum = 0;
    const base = r * iw;
    for (let c = 0; c < iw; c++) sum += maskData[base + c];
    if (sum / Math.max(1, iw) > 0.60) {
      for (let c = 0; c < iw; c++) maskData[base + c] = 0;
    }
  }
  for (let r = ih - limY; r < ih; r++) {
    let sum = 0;
    const base = r * iw;
    for (let c = 0; c < iw; c++) sum += maskData[base + c];
    if (sum / Math.max(1, iw) > 0.60) {
      for (let c = 0; c < iw; c++) maskData[base + c] = 0;
    }
  }
  for (let c = 0; c < limX; c++) {
    let sum = 0;
    for (let r = 0; r < ih; r++) sum += maskData[r * iw + c];
    if (sum / Math.max(1, ih) > 0.60) {
      for (let r = 0; r < ih; r++) maskData[r * iw + c] = 0;
    }
  }
  for (let c = iw - limX; c < iw; c++) {
    let sum = 0;
    for (let r = 0; r < ih; r++) sum += maskData[r * iw + c];
    if (sum / Math.max(1, ih) > 0.60) {
      for (let r = 0; r < ih; r++) maskData[r * iw + c] = 0;
    }
  }
}

/**
 * Port of `preprocess_checksum_numeric_cell` in `checksums.py`.
 * Tuned for shorter 24-38 px PS-4 checksum boxes (strips lingering printed border
 * lines from the CC mask and only rejects wide diagonal strike-throughs `aspect > 1.15`).
 */
export function preprocessChecksumNumericCell(cv, cellRgb, w, h, pad = 4) {
  const ty = Math.max(2, pyRound(h * 0.08));
  const by = Math.max(2, pyRound(h * 0.08));
  const lx = Math.max(3, pyRound(w * 0.04));
  const rx = Math.max(3, pyRound(w * 0.04));
  const innerY1 = Math.min(h, Math.max(ty + 4, h - by));
  const innerX1 = Math.min(w, Math.max(lx + 4, w - rx));
  const inner = sliceRgb(cellRgb, w, lx, ty, innerX1, innerY1);
  const iw = inner.width;
  const ih = inner.height;

  let innerRgbMat = null;
  let grayMat = null;
  let maskMat = null;
  let labelsMat = null;
  let statsMat = null;
  let centroidsMat = null;

  try {
    innerRgbMat = new cv.Mat(ih, iw, cv.CV_8UC3);
    innerRgbMat.data.set(inner.rgb);
    grayMat = new cv.Mat();
    cv.cvtColor(innerRgbMat, grayMat, cv.COLOR_RGB2GRAY);

    const gray = grayMat.data;
    const bg = percentileUint8(gray, 90);
    const inkThresh = Math.min(210.0, bg - 45.0);

    maskMat = new cv.Mat(ih, iw, cv.CV_8UC1);
    const maskData = maskMat.data;
    for (let i = 0; i < gray.length; i++) {
      maskData[i] = gray[i] < inkThresh ? 1 : 0;
    }
    stripBorderLinesFromMask(maskData, iw, ih, 4);

    labelsMat = new cv.Mat();
    statsMat = new cv.Mat();
    centroidsMat = new cv.Mat();
    const nLbl = cv.connectedComponentsWithStats(
      maskMat,
      labelsMat,
      statsMat,
      centroidsMat,
      8,
      cv.CV_32S
    );

    const labels = labelsMat.data32S;
    const stats = statsMat.data32S;
    const minArea = Math.max(10, pyRound((ih / 32.0) ** 2 * 14));

    const minGrayByLabel = new Uint8Array(nLbl);
    minGrayByLabel.fill(255);
    for (let i = 0; i < labels.length; i++) {
      const lbl = labels[i];
      if (lbl > 0 && gray[i] < minGrayByLabel[lbl]) {
        minGrayByLabel[lbl] = gray[i];
      }
    }

    const keptBoxes = [];
    for (let k = 1; k < nLbl; k++) {
      const base = k * 5;
      const x = stats[base];
      const y = stats[base + 1];
      const cw = stats[base + 2];
      const ch = stats[base + 3];
      const area = stats[base + 4];

      const hRatio = ch / Math.max(1, ih);
      const aspect = cw / Math.max(1, ch);
      const fillRatio = area / Math.max(1, cw * ch);
      const touchesTop = y <= 1;
      const touchesBot = y + ch >= ih - 2;
      const touchesEdge = touchesTop || touchesBot || x <= 1 || x + cw >= iw - 2;

      if (area < minArea || hRatio < 0.28) continue;
      if (aspect > 2.5 && hRatio < 0.35) continue;
      if (touchesTop && touchesBot && hRatio >= 0.92 && fillRatio < 0.30 && aspect > 1.15) {
        continue;
      }
      if (bg - minGrayByLabel[k] < 85.0) continue;
      if (touchesEdge && hRatio < 0.35) continue;

      keptBoxes.push({ x0: x, y0: y, x1: x + cw, y1: y + ch, hRatio });
    }

    let maxHRatio = 0;
    for (let i = 0; i < keptBoxes.length; i++) {
      if (keptBoxes[i].hRatio > maxHRatio) maxHRatio = keptBoxes[i].hRatio;
    }
    if (keptBoxes.length === 0 || maxHRatio < 0.38) {
      return { rgb: inner.rgb, width: iw, height: ih, hasInk: false };
    }

    let x0 = iw;
    let y0 = ih;
    let x1 = 0;
    let y1 = 0;
    for (let i = 0; i < keptBoxes.length; i++) {
      const b = keptBoxes[i];
      if (b.x0 < x0) x0 = b.x0;
      if (b.y0 < y0) y0 = b.y0;
      if (b.x1 > x1) x1 = b.x1;
      if (b.y1 > y1) y1 = b.y1;
    }

    x0 = Math.max(0, x0 - pad);
    x1 = Math.min(iw, x1 + pad);
    y0 = Math.max(0, y0 - pad);
    y1 = Math.min(ih, y1 + pad);

    const minH = pyRound(ih * 0.65);
    if (y1 - y0 < minH) {
      const cy = Math.floor((y0 + y1) / 2);
      y0 = Math.max(0, cy - Math.floor(minH / 2));
      y1 = Math.min(ih, y0 + minH);
      y0 = Math.max(0, y1 - minH);
    }

    const cropped = sliceRgb(inner.rgb, iw, x0, y0, x1, y1);
    return { rgb: cropped.rgb, width: cropped.width, height: cropped.height, hasInk: true };
  } finally {
    if (centroidsMat) centroidsMat.delete();
    if (statsMat) statsMat.delete();
    if (labelsMat) labelsMat.delete();
    if (maskMat) maskMat.delete();
    if (grayMat) grayMat.delete();
    if (innerRgbMat) innerRgbMat.delete();
  }
}

/**
 * Port of `split_unruled_checksum_pair` in `checksums.py`.
 * Splits an unruled two-number checksum cell (PS-4 col 6) into `{ left, right }`.
 */
export function splitUnruledChecksumPair(cv, unionRgb, w, h, splitXPrior) {
  const fallbackX = Math.max(8, Math.min(w - 8, Math.round(splitXPrior)));
  const ty = Math.max(2, pyRound(h * 0.08));
  const by = Math.max(2, pyRound(h * 0.08));
  const lx = 3;
  const rx = 3;
  const innerY1 = Math.min(h, Math.max(ty + 4, h - by));
  const innerX1 = Math.min(w, Math.max(lx + 4, w - rx));
  const inner = sliceRgb(unionRgb, w, lx, ty, innerX1, innerY1);
  const iw = inner.width;
  const ih = inner.height;
  const priorRel = Math.max(8, Math.min(iw - 8, fallbackX - lx));

  let innerRgbMat = null;
  let grayMat = null;
  let maskMat = null;
  let labelsMat = null;
  let statsMat = null;
  let centroidsMat = null;

  try {
    innerRgbMat = new cv.Mat(ih, iw, cv.CV_8UC3);
    innerRgbMat.data.set(inner.rgb);
    grayMat = new cv.Mat();
    cv.cvtColor(innerRgbMat, grayMat, cv.COLOR_RGB2GRAY);

    const gray = grayMat.data;
    const bg = percentileUint8(gray, 90);
    const inkThresh = Math.min(210.0, bg - 45.0);

    maskMat = new cv.Mat(ih, iw, cv.CV_8UC1);
    const maskData = maskMat.data;
    for (let i = 0; i < gray.length; i++) {
      maskData[i] = gray[i] < inkThresh ? 1 : 0;
    }
    stripBorderLinesFromMask(maskData, iw, ih, 4);

    labelsMat = new cv.Mat();
    statsMat = new cv.Mat();
    centroidsMat = new cv.Mat();
    const nLbl = cv.connectedComponentsWithStats(
      maskMat,
      labelsMat,
      statsMat,
      centroidsMat,
      8,
      cv.CV_32S
    );

    const labels = labelsMat.data32S;
    const stats = statsMat.data32S;
    const minArea = Math.max(10, pyRound((ih / 32.0) ** 2 * 14));

    const minGrayByLabel = new Uint8Array(nLbl);
    minGrayByLabel.fill(255);
    for (let i = 0; i < labels.length; i++) {
      const lbl = labels[i];
      if (lbl > 0 && gray[i] < minGrayByLabel[lbl]) {
        minGrayByLabel[lbl] = gray[i];
      }
    }

    const comps = [];
    for (let k = 1; k < nLbl; k++) {
      const base = k * 5;
      const x = stats[base];
      const y = stats[base + 1];
      const cw = stats[base + 2];
      const ch = stats[base + 3];
      const area = stats[base + 4];
      if (area < minArea || ch / Math.max(1, ih) < 0.28) continue;
      if (bg - minGrayByLabel[k] < 85.0) continue;
      comps.push({ k, x0: x, y0: y, x1: x + cw, y1: y + ch, cw, ch, area });
    }

    if (comps.length < 2) {
      return {
        left: sliceRgb(unionRgb, w, 0, 0, fallbackX, h),
        right: sliceRgb(unionRgb, w, fallbackX, 0, w, h),
      };
    }

    comps.sort((a, b) => a.x0 - b.x0);

    // Detect explicit handwritten '/' divider near priorRel
    if (comps.length >= 3) {
      for (let i = 1; i < comps.length - 1; i++) {
        const c = comps[i];
        const cx = 0.5 * (c.x0 + c.x1);
        const hRatio = c.ch / Math.max(1, ih);
        const fillRatio = c.area / Math.max(1, c.cw * c.ch);
        if (
          Math.abs(cx - priorRel) <= iw * 0.28 &&
          hRatio >= 0.62 &&
          fillRatio <= 0.42 &&
          c.cw >= 4
        ) {
          let n = 0;
          let sumX = 0;
          let sumY = 0;
          let sumXX = 0;
          let sumYY = 0;
          let sumXY = 0;
          for (let r = c.y0; r < c.y1; r++) {
            const rowOff = r * iw;
            for (let col = c.x0; col < c.x1; col++) {
              if (labels[rowOff + col] === c.k) {
                n++;
                sumX += col;
                sumY += r;
                sumXX += col * col;
                sumYY += r * r;
                sumXY += col * r;
              }
            }
          }
          if (n >= 12) {
            const mx = sumX / n;
            const my = sumY / n;
            const vx = sumXX / n - mx * mx;
            const vy = sumYY / n - my * my;
            if (vx >= 2.25 && vy >= 4.0) {
              const corr = (sumXY / n - mx * my) / Math.sqrt(vx * vy);
              if (corr < -0.55) {
                const leftCut = Math.max(8, Math.min(w - 8, c.x0 + lx));
                const rightCut = Math.max(leftCut, Math.min(w - 8, c.x1 + lx));
                return {
                  left: sliceRgb(unionRgb, w, 0, 0, leftCut, h),
                  right: sliceRgb(unionRgb, w, rightCut, 0, w, h),
                };
              }
            }
          }
        }
      }
    }

    // Group horizontally overlapping components into ink intervals
    const intervals = [];
    for (const c of comps) {
      if (intervals.length === 0 || c.x0 > intervals[intervals.length - 1].x1 + 2) {
        intervals.push({ x0: c.x0, x1: c.x1 });
      } else {
        intervals[intervals.length - 1].x1 = Math.max(intervals[intervals.length - 1].x1, c.x1);
      }
    }

    if (intervals.length < 2) {
      return {
        left: sliceRgb(unionRgb, w, 0, 0, fallbackX, h),
        right: sliceRgb(unionRgb, w, fallbackX, 0, w, h),
      };
    }

    let bestSplit = null;
    let bestScore = -1.0;
    for (let i = 0; i < intervals.length - 1; i++) {
      const gapL = intervals[i].x1;
      const gapR = intervals[i + 1].x0;
      const gapW = gapR - gapL;
      const mid = 0.5 * (gapL + gapR);
      const distFrac = Math.abs(mid - priorRel) / Math.max(1.0, iw);
      if (distFrac > 0.35 || gapW < 3) continue;
      const score = gapW * Math.max(0.1, 1.0 - 1.5 * distFrac);
      if (score > bestScore) {
        bestScore = score;
        bestSplit = Math.round(mid);
      }
    }

    const sx = bestSplit === null ? fallbackX : Math.max(8, Math.min(w - 8, bestSplit + lx));
    return {
      left: sliceRgb(unionRgb, w, 0, 0, sx, h),
      right: sliceRgb(unionRgb, w, sx, 0, w, h),
    };
  } finally {
    if (centroidsMat) centroidsMat.delete();
    if (statsMat) statsMat.delete();
    if (labelsMat) labelsMat.delete();
    if (maskMat) maskMat.delete();
    if (grayMat) grayMat.delete();
    if (innerRgbMat) innerRgbMat.delete();
  }
}

/**
 * Resize RGB uint8 crop to PARSeq [3, 32, 128] Float32Array normalized to [-1, 1].
 * Uses OpenCV bicubic interpolation (`cv.INTER_CUBIC`).
 */
export function toParseqTensor(cv, rgb, w, h, targetH = 32, targetW = 128) {
  let srcMat = null;
  let dstMat = null;
  try {
    srcMat = new cv.Mat(h, w, cv.CV_8UC3);
    srcMat.data.set(rgb);
    dstMat = new cv.Mat();
    cv.resize(srcMat, dstMat, new cv.Size(targetW, targetH), 0, 0, cv.INTER_CUBIC);

    const data = dstMat.data; // H * W * 3 RGB uint8
    const planeSize = targetH * targetW;
    const tensor = new Float32Array(3 * planeSize);
    const invHalf = 1.0 / 127.5; // (px / 255 - 0.5) / 0.5 === px / 127.5 - 1.0

    for (let i = 0; i < planeSize; i++) {
      const p = i * 3;
      tensor[i] = data[p] * invHalf - 1.0;
      tensor[planeSize + i] = data[p + 1] * invHalf - 1.0;
      tensor[2 * planeSize + i] = data[p + 2] * invHalf - 1.0;
    }
    return tensor;
  } finally {
    if (dstMat) dstMat.delete();
    if (srcMat) srcMat.delete();
  }
}
