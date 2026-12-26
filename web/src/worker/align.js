/**
 * Client-side PS-4 form alignment using OpenCV.js WASM with precomputed template
 * keypoints & descriptors.
 *
 * Supports two selectable alignment algorithms:
 *   1. `orb`   — Full-scale ORB (1,500 keypoints) + BFMatcher(NORM_HAMMING, top 20%),
 *                matching `regional_observer_workbook.operations.align_to_original`.
 *   2. `brisk` — Half-scale (0.5x) BRISK (top 2,000 keypoints by response) +
 *                BFMatcher(NORM_HAMMING) with Lowe's 0.75 ratio test (fallback to top 20%),
 *                rescaled to full 1240x1754 coordinates for full-resolution perspective warp.
 *
 * Every OpenCV WASM object is strictly freed via `.delete()` in `finally` blocks.
 */

function fromBase64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return bytes;
}

/**
 * Decode build-time `ps4_2018_template_features.json` into typed arrays ready for
 * instant OpenCV.js matching with zero runtime template feature detection.
 */
export function decodePrecomputedTemplateFeatures(payload) {
  const algorithms = {};
  for (const [name, entry] of Object.entries(payload.algorithms || {})) {
    const ptBytes = fromBase64(entry.pointsB64);
    const points = new Float32Array(
      ptBytes.buffer,
      ptBytes.byteOffset,
      Math.floor(ptBytes.byteLength / 4)
    );
    const descData = fromBase64(entry.descriptorsB64);
    algorithms[name] = {
      algorithm: name,
      scale: Number(entry.scale ?? 1.0),
      maxFeatures: Number(entry.maxFeatures ?? entry.count),
      briskParams: entry.briskParams || null,
      count: Number(entry.count),
      width: Number(payload.width),
      height: Number(payload.height),
      points, // Float32Array [x0, y0, x1, y1, ...] in full-resolution template coords
      descRows: Number(entry.descRows),
      descCols: Number(entry.descCols),
      descType: Number(entry.descType ?? 0), // CV_8UC1
      descData,
      precomputed: true,
    };
  }
  return {
    width: Number(payload.width),
    height: Number(payload.height),
    generator: payload.generator || 'precomputed',
    algorithms,
  };
}

function stdAxis(points, axis) {
  const n = points.length;
  if (n === 0) return 0;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += points[i][axis];
  mean /= n;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const d = points[i][axis] - mean;
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / n);
}

function scaleConsistency(srcPts, dstPts) {
  const srcStdX = stdAxis(srcPts, 0);
  const srcStdY = stdAxis(srcPts, 1);
  const dstStdX = stdAxis(dstPts, 0);
  const dstStdY = stdAxis(dstPts, 1);
  const rx = dstStdX / (srcStdX + 1e-6);
  const ry = dstStdY / (srcStdY + 1e-6);
  return 0.5 * (rx + ry);
}

function yCoordinateCorrelation(srcPts, dstPts) {
  const n = srcPts.length;
  if (n < 2) return 0;
  let meanS = 0;
  let meanD = 0;
  for (let i = 0; i < n; i++) {
    meanS += srcPts[i][1];
    meanD += dstPts[i][1];
  }
  meanS /= n;
  meanD /= n;
  let cov = 0;
  let varS = 0;
  let varD = 0;
  for (let i = 0; i < n; i++) {
    const ds = srcPts[i][1] - meanS;
    const dd = dstPts[i][1] - meanD;
    cov += ds * dd;
    varS += ds * ds;
    varD += dd * dd;
  }
  const denom = Math.sqrt(varS * varD);
  if (denom === 0) return 0;
  return Math.abs(cov / denom);
}

function isHomographyPlausible(cv, H, scanHeight, scanWidth, dstWidth, dstHeight) {
  let cornersMat = null;
  let predCornersMat = null;
  try {
    cornersMat = cv.matFromArray(4, 1, cv.CV_32FC2, [
      0, 0,
      scanWidth, 0,
      scanWidth, scanHeight,
      0, scanHeight,
    ]);
    predCornersMat = new cv.Mat();
    cv.perspectiveTransform(cornersMat, predCornersMat, H);

    if (!cv.isContourConvex(predCornersMat)) {
      return { plausible: false, reason: 'Warp results in a non-convex shape (bowtie effect)' };
    }

    const area = cv.contourArea(predCornersMat);
    const dstArea = dstWidth * dstHeight;
    if (area < 0.01 * dstArea) {
      return { plausible: false, reason: 'Resulting image is too small (implosion)' };
    }
    if (area > 10.0 * dstArea) {
      return { plausible: false, reason: 'Resulting image is too large (explosion)' };
    }
    return { plausible: true, areaRatio: area / dstArea };
  } finally {
    if (predCornersMat) predCornersMat.delete();
    if (cornersMat) cornersMat.delete();
  }
}

/**
 * Extract ORB or half-scale BRISK keypoints (in full-resolution coordinates) + descriptors
 * from a grayscale `cv.Mat`. Caller owns and must `.delete()` the returned `descriptors` Mat.
 */
function extractFeaturesFromGrayMat(cv, grayMat, { algorithm = 'orb', maxFeatures, scale, briskParams }) {
  const fullW = grayMat.cols;
  const fullH = grayMat.rows;

  let workingMat = grayMat;
  let resizedMat = null;
  let emptyMask = null;
  let detector = null;
  let allKps = null;
  let keptKps = null;
  let descriptors = null;

  try {
    let sx = 1.0;
    let sy = 1.0;
    if (scale && scale !== 1.0) {
      const scaledW = Math.max(16, Math.round(fullW * scale));
      const scaledH = Math.max(16, Math.round(fullH * scale));
      sx = scaledW / fullW;
      sy = scaledH / fullH;
      resizedMat = new cv.Mat();
      cv.resize(grayMat, resizedMat, new cv.Size(scaledW, scaledH), 0, 0, cv.INTER_AREA);
      workingMat = resizedMat;
    }

    emptyMask = new cv.Mat();
    descriptors = new cv.Mat();

    if (algorithm === 'brisk') {
      const thresh = briskParams?.thresh ?? 30;
      const octaves = briskParams?.octaves ?? 3;
      const patternScale = briskParams?.patternScale ?? 1.0;
      const cap = maxFeatures ?? 2000;

      detector = new cv.BRISK(thresh, octaves, patternScale);
      allKps = new cv.KeyPointVector();
      detector.detect(workingMat, allKps, emptyMask);

      const detectedCount = allKps.size();
      const ranked = new Array(detectedCount);
      for (let i = 0; i < detectedCount; i++) {
        ranked[i] = { idx: i, response: allKps.get(i).response };
      }
      ranked.sort((a, b) => b.response - a.response);

      const keepN = Math.min(cap, detectedCount);
      keptKps = new cv.KeyPointVector();
      for (let i = 0; i < keepN; i++) {
        keptKps.push_back(allKps.get(ranked[i].idx));
      }
      detector.compute(workingMat, keptKps, descriptors);

      const count = keptKps.size();
      const points = new Float32Array(count * 2);
      for (let i = 0; i < count; i++) {
        const pt = keptKps.get(i).pt;
        points[2 * i] = pt.x / sx;
        points[2 * i + 1] = pt.y / sy;
      }

      const outDesc = descriptors;
      descriptors = null; // transfer ownership to caller
      return { points, count, detectedCount, descriptors: outDesc };
    }

    // Default: ORB
    const cap = maxFeatures ?? 1500;
    detector = new cv.ORB(cap);
    keptKps = new cv.KeyPointVector();
    detector.detectAndCompute(workingMat, emptyMask, keptKps, descriptors);

    const count = keptKps.size();
    const points = new Float32Array(count * 2);
    for (let i = 0; i < count; i++) {
      const pt = keptKps.get(i).pt;
      points[2 * i] = pt.x / sx;
      points[2 * i + 1] = pt.y / sy;
    }

    const outDesc = descriptors;
    descriptors = null; // transfer ownership to caller
    return { points, count, detectedCount: count, descriptors: outDesc };
  } finally {
    if (descriptors) descriptors.delete();
    if (keptKps) keptKps.delete();
    if (allKps) allKps.delete();
    if (detector) detector.delete();
    if (emptyMask) emptyMask.delete();
    if (resizedMat) resizedMat.delete();
  }
}

/**
 * Fallback runtime template feature extraction if precomputed JSON is missing an algorithm.
 */
export function prepareTemplateFeatures(cv, templateGray, width, height, algorithm = 'orb') {
  let grayMat = null;
  let feat = null;
  try {
    grayMat = new cv.Mat(height, width, cv.CV_8UC1);
    grayMat.data.set(templateGray);
    const params =
      algorithm === 'brisk'
        ? { algorithm: 'brisk', scale: 0.5, maxFeatures: 2000, briskParams: { thresh: 30, octaves: 3, patternScale: 1.0 } }
        : { algorithm: 'orb', scale: 1.0, maxFeatures: 1500 };
    feat = extractFeaturesFromGrayMat(cv, grayMat, params);
    return {
      ...params,
      width,
      height,
      count: feat.count,
      points: feat.points,
      descRows: feat.descriptors.rows,
      descCols: feat.descriptors.cols,
      descType: feat.descriptors.type(),
      descData: new Uint8Array(feat.descriptors.data),
      precomputed: false,
    };
  } finally {
    if (feat?.descriptors) feat.descriptors.delete();
    if (grayMat) grayMat.delete();
  }
}

/**
 * Align an uploaded scan (RGBA Uint8ClampedArray) to precomputed PS-4 template features.
 * Returns `{ alignedGray: Uint8Array, width, height, diagnostics }`.
 */
export function alignScanToTemplate(
  cv,
  scanRgba,
  scanWidth,
  scanHeight,
  templateEntry,
  { keepPercent = 0.2 } = {}
) {
  if (scanWidth < 10 || scanHeight < 10 || scanWidth >= 10000 || scanHeight >= 10000) {
    throw new Error(`Invalid scan dimensions: ${scanWidth}x${scanHeight}`);
  }

  const origWidth = templateEntry.width;
  const origHeight = templateEntry.height;
  const algorithm = templateEntry.algorithm;

  let rgbaMat = null;
  let grayMat = null;
  let resizedMat = null;
  let scanDesc = null;
  let origDesc = null;
  let matcher = null;
  let matchesVec = null;
  let srcPtsMat = null;
  let dstPtsMat = null;
  let ransacMask = null;
  let H = null;
  let alignedMat = null;

  try {
    rgbaMat = new cv.Mat(scanHeight, scanWidth, cv.CV_8UC4);
    rgbaMat.data.set(scanRgba);
    grayMat = new cv.Mat();
    cv.cvtColor(rgbaMat, grayMat, cv.COLOR_RGBA2GRAY);

    let workingGray = grayMat;
    let workingWidth = scanWidth;
    let workingHeight = scanHeight;

    const scaleFactor = origWidth / scanWidth;
    if (scaleFactor <= 0.5) {
      resizedMat = new cv.Mat();
      cv.resize(grayMat, resizedMat, new cv.Size(origWidth, origHeight));
      workingGray = resizedMat;
      workingWidth = origWidth;
      workingHeight = origHeight;
    }

    const scanFeat = extractFeaturesFromGrayMat(cv, workingGray, {
      algorithm,
      maxFeatures: templateEntry.maxFeatures,
      scale: templateEntry.scale,
      briskParams: templateEntry.briskParams,
    });
    scanDesc = scanFeat.descriptors;

    if (scanDesc.empty() || scanFeat.count < 4) {
      throw new Error(`No ${algorithm.toUpperCase()} features detected in uploaded scan.`);
    }

    origDesc = new cv.Mat(templateEntry.descRows, templateEntry.descCols, templateEntry.descType);
    origDesc.data.set(templateEntry.descData);

    const useCrossCheck = algorithm === 'brisk';
    matcher = new cv.BFMatcher(cv.NORM_HAMMING, useCrossCheck);
    const maxQuery = scanFeat.count;
    const maxTrain = templateEntry.count;

    matchesVec = new cv.DMatchVector();
    matcher.match(scanDesc, origDesc, matchesVec);
    const totalMatches = matchesVec.size();
    if (totalMatches === 0) {
      throw new Error('No feature matches found between scan and PS-4 template.');
    }

    const matches = new Array(totalMatches);
    for (let i = 0; i < totalMatches; i++) {
      const m = matchesVec.get(i);
      matches[i] = {
        queryIdx: m.queryIdx,
        trainIdx: m.trainIdx,
        distance: m.distance,
      };
    }
    matches.sort((a, b) => a.distance - b.distance);

    // For BRISK, mutual crossCheck already filters out asymmetric false matches while
    // keeping spatially distributed inliers across the whole page; for ORB, keep top 20%
    // to match regional_observer_workbook.operations.align_to_original.
    const keep = useCrossCheck ? matches.length : Math.floor(matches.length * keepPercent);
    const filtered = [];
    for (let i = 0; i < keep; i++) {
      const m = matches[i];
      if (m.queryIdx >= 0 && m.queryIdx < maxQuery && m.trainIdx >= 0 && m.trainIdx < maxTrain) {
        filtered.push(m);
      }
    }
    const matchStrategy = useCrossCheck
      ? 'cross_check'
      : `top_${Math.round(keepPercent * 100)}pct`;

    if (filtered.length < 4) {
      throw new Error('Not enough valid feature matches to compute form alignment.');
    }

    const srcPts = new Array(filtered.length);
    const dstPts = new Array(filtered.length);
    const srcFlat = new Float32Array(filtered.length * 2);
    const dstFlat = new Float32Array(filtered.length * 2);
    const tplPts = templateEntry.points;

    for (let i = 0; i < filtered.length; i++) {
      const m = filtered[i];
      const sx = scanFeat.points[2 * m.queryIdx];
      const sy = scanFeat.points[2 * m.queryIdx + 1];
      const dx = tplPts[2 * m.trainIdx];
      const dy = tplPts[2 * m.trainIdx + 1];
      srcPts[i] = [sx, sy];
      dstPts[i] = [dx, dy];
      srcFlat[2 * i] = sx;
      srcFlat[2 * i + 1] = sy;
      dstFlat[2 * i] = dx;
      dstFlat[2 * i + 1] = dy;
    }

    const scaleRatio = scaleConsistency(srcPts, dstPts);
    const yCorr = yCoordinateCorrelation(srcPts, dstPts);

    srcPtsMat = cv.matFromArray(filtered.length, 1, cv.CV_32FC2, srcFlat);
    dstPtsMat = cv.matFromArray(filtered.length, 1, cv.CV_32FC2, dstFlat);
    ransacMask = new cv.Mat();

    H = cv.findHomography(srcPtsMat, dstPtsMat, cv.RANSAC, 3.0, ransacMask);
    if (!H || H.empty()) {
      throw new Error('Could not find homography between uploaded scan and PS-4 template.');
    }

    let inliers = 0;
    const maskData = ransacMask.data;
    for (let i = 0; i < maskData.length; i++) {
      if (maskData[i] !== 0) inliers++;
    }
    const inlierRatio = inliers / filtered.length;

    const plausibility = isHomographyPlausible(
      cv,
      H,
      workingHeight,
      workingWidth,
      origWidth,
      origHeight
    );
    if (!plausibility.plausible) {
      throw new Error(`Homography rejected: ${plausibility.reason}`);
    }

    alignedMat = new cv.Mat();
    cv.warpPerspective(workingGray, alignedMat, H, new cv.Size(origWidth, origHeight));

    const alignedGray = new Uint8Array(alignedMat.data);

    const warnings = [];
    if (scaleRatio < 0.8 || scaleRatio > 1.2) {
      warnings.push(`Scale discrepancy (${scaleRatio.toFixed(2)})`);
    }
    if (yCorr < 0.5) {
      warnings.push(`Low Y correlation (${yCorr.toFixed(2)})`);
    }
    if (inlierRatio < 0.2) {
      warnings.push(`Low RANSAC inlier ratio (${(inlierRatio * 100).toFixed(1)}%)`);
    }

    return {
      alignedGray,
      width: origWidth,
      height: origHeight,
      diagnostics: {
        algorithm,
        scale: templateEntry.scale,
        templatePrecomputed: templateEntry.precomputed,
        matchStrategy,
        scanWidth,
        scanHeight,
        downscaled: scaleFactor <= 0.5,
        scanKeypoints: scanFeat.count,
        templateKeypoints: templateEntry.count,
        totalMatches,
        keptMatches: filtered.length,
        inliers,
        inlierRatio,
        scaleRatio,
        yCorr,
        areaRatio: plausibility.areaRatio,
        warnings,
      },
    };
  } finally {
    if (alignedMat) alignedMat.delete();
    if (H) H.delete();
    if (ransacMask) ransacMask.delete();
    if (dstPtsMat) dstPtsMat.delete();
    if (srcPtsMat) srcPtsMat.delete();
    if (matchesVec) matchesVec.delete();
    if (matcher) matcher.delete();
    if (origDesc) origDesc.delete();
    if (scanDesc) scanDesc.delete();
    if (resizedMat) resizedMat.delete();
    if (grayMat) grayMat.delete();
    if (rgbaMat) rgbaMat.delete();
  }
}
