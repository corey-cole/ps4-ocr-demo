/**
 * Client-side PS-4 form alignment using OpenCV.js WASM with precomputed template
 * keypoints & descriptors, supporting both flatbed scans and phone-camera photos.
 *
 * Mirrors `alignment.py`:
 *   - `scanner` mode: direct precomputed ORB (1500 kps, 1x) or BRISK (2000 kps, 0.5x)
 *   - `camera`  mode:
 *       1. Multi-cue 4-corner document quad detection (Otsu, luminance, Canny) + coarse warp
 *       2. Quarter-scale morphological shadow flattening + gentle CLAHE for features
 *       3. Pass-1 4x4 spatially-bucketed BRISK/ORB alignment (auto 0/90/180/270 check)
 *       4. Pass-2 fine homography refinement + single composed full-res warpPerspective
 *       5. Optional local PS-4 table grid-line snapping (`snapSampleGrid`) for curled pages
 *   - `auto`    mode: fast scanner path for scanner-like upright images with clean inliers;
 *                     automatic phone-camera pipeline for high-res, landscape, or tough photos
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
      points,
      descRows: Number(entry.descRows),
      descCols: Number(entry.descCols),
      descType: Number(entry.descType ?? 0),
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

// ---------------------------------------------------------------------------
// 3x3 Homography & Geometry Helpers (Pure JS Float64Array)
// ---------------------------------------------------------------------------

function eye3() {
  return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
}

function mul3x3(A, B) {
  const out = new Float64Array(9);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] =
        A[r * 3 + 0] * B[0 * 3 + c] +
        A[r * 3 + 1] * B[1 * 3 + c] +
        A[r * 3 + 2] * B[2 * 3 + c];
    }
  }
  return out;
}

function matToFloat64Array9(H) {
  const out = new Float64Array(9);
  if (H.data64F && H.data64F.length >= 9) {
    out.set(H.data64F.subarray(0, 9));
  } else {
    for (let i = 0; i < 9; i++) out[i] = H.doubleAt(Math.floor(i / 3), i % 3);
  }
  return out;
}

function float64Array9ToMat(cv, arr) {
  return cv.matFromArray(3, 3, cv.CV_64FC1, Array.from(arr));
}

function rotationMatrix90(w, h, kCw) {
  const k = ((kCw % 4) + 4) % 4;
  if (k === 0) return eye3();
  if (k === 1) return new Float64Array([0, -1, h - 1, 1, 0, 0, 0, 0, 1]);
  if (k === 2) return new Float64Array([-1, 0, w - 1, 0, -1, h - 1, 0, 0, 1]);
  return new Float64Array([0, 1, 0, -1, 0, w - 1, 0, 0, 1]);
}

function rotateMatCw(cv, srcMat, kCw) {
  const k = ((kCw % 4) + 4) % 4;
  if (k === 0) return srcMat.clone();
  const dst = new cv.Mat();
  const code =
    k === 1
      ? cv.ROTATE_90_CLOCKWISE
      : k === 2
        ? cv.ROTATE_180
        : cv.ROTATE_90_COUNTERCLOCKWISE;
  cv.rotate(srcMat, dst, code);
  return dst;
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
  const rx = stdAxis(dstPts, 0) / (stdAxis(srcPts, 0) + 1e-6);
  const ry = stdAxis(dstPts, 1) / (stdAxis(srcPts, 1) + 1e-6);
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
  return denom === 0 ? 0 : Math.abs(cov / denom);
}

function isHomographyPlausible(cv, HMat, scanHeight, scanWidth, dstWidth, dstHeight) {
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
    cv.perspectiveTransform(cornersMat, predCornersMat, HMat);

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

function findHomographySafe(cv, srcPtsMat, dstPtsMat, ransacThresh, ransacMask, maxIters, confidence) {
  try {
    return cv.findHomography(
      srcPtsMat,
      dstPtsMat,
      cv.RANSAC,
      ransacThresh,
      ransacMask,
      maxIters,
      confidence
    );
  } catch {
    return cv.findHomography(srcPtsMat, dstPtsMat, cv.RANSAC, ransacThresh, ransacMask);
  }
}

// ---------------------------------------------------------------------------
// Feature Extraction (Supports Spatial Grid Bucketing for Camera Photos)
// ---------------------------------------------------------------------------

function extractFeaturesFromGrayMat(
  cv,
  grayMat,
  { algorithm = 'orb', maxFeatures, scale, briskParams, spatialGrid = null, maxPerCell = null }
) {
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

    const ww = workingMat.cols;
    const wh = workingMat.rows;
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
      keptKps = new cv.KeyPointVector();

      if (spatialGrid) {
        const [gRows, gCols] = spatialGrid;
        const cellCap = maxPerCell ?? Math.max(50, Math.ceil(cap / Math.max(1, gRows * gCols)));
        const buckets = Array.from({ length: gRows * gCols }, () => []);
        for (let i = 0; i < detectedCount; i++) {
          const kp = allKps.get(i);
          const bc = Math.min(gCols - 1, Math.max(0, Math.floor((kp.pt.x / Math.max(1, ww)) * gCols)));
          const br = Math.min(gRows - 1, Math.max(0, Math.floor((kp.pt.y / Math.max(1, wh)) * gRows)));
          buckets[br * gCols + bc].push({ idx: i, response: kp.response });
        }
        for (let b = 0; b < buckets.length; b++) {
          const list = buckets[b];
          if (list.length === 0) continue;
          list.sort((a, c) => c.response - a.response);
          const lim = Math.min(cellCap, list.length);
          for (let j = 0; j < lim; j++) {
            keptKps.push_back(allKps.get(list[j].idx));
          }
        }
      } else {
        const ranked = new Array(detectedCount);
        for (let i = 0; i < detectedCount; i++) {
          ranked[i] = { idx: i, response: allKps.get(i).response };
        }
        ranked.sort((a, b) => b.response - a.response);
        const keepN = Math.min(cap, detectedCount);
        for (let i = 0; i < keepN; i++) {
          keptKps.push_back(allKps.get(ranked[i].idx));
        }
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
      descriptors = null;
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
    descriptors = null;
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

function matchAndFindHomography(
  cv,
  workingGrayMat,
  templateEntry,
  {
    keepPercent = 0.2,
    ransacThresh = 3.0,
    maxIters = 2000,
    confidence = 0.995,
    spatialGrid = null,
    maxPerCell = null,
  } = {}
) {
  const algorithm = templateEntry.algorithm;
  let scanDesc = null;
  let origDesc = null;
  let matcher = null;
  let matchesVec = null;
  let srcPtsMat = null;
  let dstPtsMat = null;
  let ransacMask = null;
  let H = null;

  try {
    const scanFeat = extractFeaturesFromGrayMat(cv, workingGrayMat, {
      algorithm,
      maxFeatures: templateEntry.maxFeatures,
      scale: templateEntry.scale,
      briskParams: templateEntry.briskParams,
      spatialGrid,
      maxPerCell,
    });
    scanDesc = scanFeat.descriptors;

    if (scanDesc.empty() || scanFeat.count < 4) {
      throw new Error(`No ${algorithm.toUpperCase()} features detected in image.`);
    }

    origDesc = new cv.Mat(templateEntry.descRows, templateEntry.descCols, templateEntry.descType);
    origDesc.data.set(templateEntry.descData);

    const useCrossCheck = algorithm === 'brisk';
    matcher = new cv.BFMatcher(cv.NORM_HAMMING, useCrossCheck);
    matchesVec = new cv.DMatchVector();
    matcher.match(scanDesc, origDesc, matchesVec);

    const totalMatches = matchesVec.size();
    if (totalMatches === 0) {
      throw new Error('No feature matches found between scan and PS-4 template.');
    }

    const matches = new Array(totalMatches);
    for (let i = 0; i < totalMatches; i++) {
      const m = matchesVec.get(i);
      matches[i] = { queryIdx: m.queryIdx, trainIdx: m.trainIdx, distance: m.distance };
    }
    matches.sort((a, b) => a.distance - b.distance);

    const maxQuery = scanFeat.count;
    const maxTrain = templateEntry.count;
    const keep = useCrossCheck ? matches.length : Math.floor(matches.length * keepPercent);
    const filtered = [];
    for (let i = 0; i < keep; i++) {
      const m = matches[i];
      if (m.queryIdx >= 0 && m.queryIdx < maxQuery && m.trainIdx >= 0 && m.trainIdx < maxTrain) {
        filtered.push(m);
      }
    }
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

    H = findHomographySafe(cv, srcPtsMat, dstPtsMat, ransacThresh, ransacMask, maxIters, confidence);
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
      workingGrayMat.rows,
      workingGrayMat.cols,
      templateEntry.width,
      templateEntry.height
    );
    if (!plausibility.plausible) {
      throw new Error(`Homography rejected: ${plausibility.reason}`);
    }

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

    const matchStrategy = useCrossCheck ? 'cross_check' : `top_${Math.round(keepPercent * 100)}pct`;

    return {
      H64: matToFloat64Array9(H),
      diagnostics: {
        algorithm,
        scale: templateEntry.scale,
        templatePrecomputed: templateEntry.precomputed,
        matchStrategy,
        scanDetectedKeypoints: scanFeat.detectedCount,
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
    if (H) H.delete();
    if (ransacMask) ransacMask.delete();
    if (dstPtsMat) dstPtsMat.delete();
    if (srcPtsMat) srcPtsMat.delete();
    if (matchesVec) matchesVec.delete();
    if (matcher) matcher.delete();
    if (origDesc) origDesc.delete();
    if (scanDesc) scanDesc.delete();
  }
}

// ---------------------------------------------------------------------------
// Scanner Mode Alignment
// ---------------------------------------------------------------------------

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

  let rgbaMat = null;
  let grayMat = null;
  let resizedMat = null;
  let HMat = null;
  let alignedMat = null;

  try {
    rgbaMat = new cv.Mat(scanHeight, scanWidth, cv.CV_8UC4);
    rgbaMat.data.set(scanRgba);
    grayMat = new cv.Mat();
    cv.cvtColor(rgbaMat, grayMat, cv.COLOR_RGBA2GRAY);

    let workingGray = grayMat;
    const scaleFactor = origWidth / scanWidth;
    if (scaleFactor <= 0.5) {
      resizedMat = new cv.Mat();
      cv.resize(grayMat, resizedMat, new cv.Size(origWidth, origHeight));
      workingGray = resizedMat;
    }

    const { H64, diagnostics } = matchAndFindHomography(cv, workingGray, templateEntry, {
      keepPercent,
      ransacThresh: 3.0,
    });

    HMat = float64Array9ToMat(cv, H64);
    alignedMat = new cv.Mat();
    cv.warpPerspective(workingGray, alignedMat, HMat, new cv.Size(origWidth, origHeight));

    return {
      alignedGray: new Uint8Array(alignedMat.data),
      width: origWidth,
      height: origHeight,
      diagnostics: {
        ...diagnostics,
        mode: 'scanner',
        scanWidth,
        scanHeight,
        downscaled: scaleFactor <= 0.5,
      },
    };
  } finally {
    if (alignedMat) alignedMat.delete();
    if (HMat) HMat.delete();
    if (resizedMat) resizedMat.delete();
    if (grayMat) grayMat.delete();
    if (rgbaMat) rgbaMat.delete();
  }
}

// ---------------------------------------------------------------------------
// Phone-Photo Pipeline (Quad Detection, Shadow Flattening, 2-Pass BRISK, Grid Snap)
// ---------------------------------------------------------------------------

function flattenShadowsMat(cv, grayMat, { skipIfUniform = false } = {}) {
  const w = grayMat.cols;
  const h = grayMat.rows;
  const smallW = Math.max(64, Math.floor(w / 4));
  const smallH = Math.max(64, Math.floor(h / 4));
  const ksize = Math.max(9, Math.floor(Math.min(smallW, smallH) / 25) | 1);

  let small = null;
  let kernel = null;
  let bgSmall = null;
  let bgBlur = null;
  let bgFull = null;

  try {
    small = new cv.Mat();
    cv.resize(grayMat, small, new cv.Size(smallW, smallH), 0, 0, cv.INTER_AREA);

    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(ksize, ksize));
    bgSmall = new cv.Mat();
    cv.morphologyEx(small, bgSmall, cv.MORPH_CLOSE, kernel);

    bgBlur = new cv.Mat();
    const sigma = Math.max(5.0, ksize * 0.6);
    cv.GaussianBlur(bgSmall, bgBlur, new cv.Size(0, 0), sigma);

    if (skipIfUniform) {
      // Flatbed scans already have uniform bright white paper (p10 >= 242); skipping
      // background division avoids eroding thin 1-px binary scanned strokes.
      const bgP10 = percentileUint8Quick(bgBlur.data, 10);
      const bgP90 = percentileUint8Quick(bgBlur.data, 90);
      if (bgP10 >= 242 && bgP90 - bgP10 <= 12) {
        return grayMat.clone();
      }
    }

    bgFull = new cv.Mat();
    cv.resize(bgBlur, bgFull, new cv.Size(w, h), 0, 0, cv.INTER_LINEAR);

    const out = new cv.Mat(h, w, cv.CV_8UC1);
    const srcData = grayMat.data;
    const bgData = bgFull.data;
    const dstData = out.data;
    for (let i = 0; i < srcData.length; i++) {
      const denom = bgData[i] > 12 ? bgData[i] : 12;
      const val = (srcData[i] * 255.0) / denom;
      dstData[i] = val >= 255 ? 255 : val <= 0 ? 0 : Math.round(val);
    }
    return out;
  } finally {
    if (bgFull) bgFull.delete();
    if (bgBlur) bgBlur.delete();
    if (bgSmall) bgSmall.delete();
    if (kernel) kernel.delete();
    if (small) small.delete();
  }
}

function enhanceForFeaturesMat(cv, flatMat) {
  let clahe = null;
  try {
    clahe = new cv.CLAHE(2.0, new cv.Size(8, 8));
    const out = new cv.Mat();
    clahe.apply(flatMat, out);
    return out;
  } finally {
    if (clahe) clahe.delete();
  }
}

function orderQuadCorners(pts) {
  let minS = Infinity, maxS = -Infinity, minD = Infinity, maxD = -Infinity;
  let tl = pts[0], tr = pts[1], br = pts[2], bl = pts[3];
  for (let i = 0; i < 4; i++) {
    const [x, y] = pts[i];
    const s = x + y;
    const d = y - x;
    if (s < minS) { minS = s; tl = [x, y]; }
    if (s > maxS) { maxS = s; br = [x, y]; }
    if (d < minD) { minD = d; tr = [x, y]; }
    if (d > maxD) { maxD = d; bl = [x, y]; }
  }
  return [tl, tr, br, bl];
}

function dist2d(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function quadAnglesDeg(quad) {
  const angles = [];
  for (let i = 0; i < 4; i++) {
    const prev = quad[(i + 3) % 4];
    const curr = quad[i];
    const next = quad[(i + 1) % 4];
    const v1x = prev[0] - curr[0], v1y = prev[1] - curr[1];
    const v2x = next[0] - curr[0], v2y = next[1] - curr[1];
    const denom = Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y);
    if (denom < 1e-6) return [0, 0, 0, 0];
    const cosA = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / denom));
    angles.push((Math.acos(cosA) * 180) / Math.PI);
  }
  return angles;
}

function percentileUint8Quick(arr, q) {
  const hist = new Int32Array(256);
  for (let i = 0; i < arr.length; i++) hist[arr[i]]++;
  const target = (q / 100) * (arr.length - 1);
  let acc = 0;
  for (let v = 0; v < 256; v++) {
    acc += hist[v];
    if (acc > target) return v;
  }
  return 255;
}

function detectDocumentQuad(cv, grayMat, maxDetectDim = 1200) {
  const w = grayMat.cols;
  const h = grayMat.rows;
  const scale = Math.min(1.0, maxDetectDim / Math.max(w, h));
  const sw = scale < 1.0 ? Math.max(32, Math.round(w * scale)) : w;
  const sh = scale < 1.0 ? Math.max(32, Math.round(h * scale)) : h;
  const imgArea = sw * sh;

  let small = null;
  let blurred = null;
  let closeK = null;
  let closed = null;
  let maskOtsu = null;
  let maskOtsu2 = null;
  let maskLum = null;
  let maskLum2 = null;
  let edges = null;
  let dilateK = null;
  let edgesDil = null;

  try {
    if (scale < 1.0) {
      small = new cv.Mat();
      cv.resize(grayMat, small, new cv.Size(sw, sh), 0, 0, cv.INTER_AREA);
    } else {
      small = grayMat.clone();
    }

    blurred = new cv.Mat();
    cv.GaussianBlur(small, blurred, new cv.Size(11, 11), 0);

    closeK = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(19, 19));
    closed = new cv.Mat();
    cv.morphologyEx(blurred, closed, cv.MORPH_CLOSE, closeK);

    // Cue 1: Otsu bright-sheet mask
    maskOtsu = new cv.Mat();
    cv.threshold(closed, maskOtsu, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
    maskOtsu2 = new cv.Mat();
    cv.morphologyEx(maskOtsu, maskOtsu2, cv.MORPH_CLOSE, closeK);

    // Cue 2: Bright-percentile luminance mask
    const closedData = closed.data;
    let sum = 0;
    for (let i = 0; i < closedData.length; i++) sum += closedData[i];
    const meanV = sum / closedData.length;
    let varSum = 0;
    for (let i = 0; i < closedData.length; i++) {
      const d = closedData[i] - meanV;
      varSum += d * d;
    }
    const stdV = Math.sqrt(varSum / closedData.length);
    const p70 = percentileUint8Quick(closedData, 70);
    const threshLum = Math.max(50, Math.min(p70 - 10, meanV + 0.15 * stdV));

    maskLum = new cv.Mat();
    cv.threshold(closed, maskLum, threshLum, 255, cv.THRESH_BINARY);
    maskLum2 = new cv.Mat();
    cv.morphologyEx(maskLum, maskLum2, cv.MORPH_CLOSE, closeK);

    // Cue 3: Canny edges
    edges = new cv.Mat();
    cv.Canny(closed, edges, 35, 110);
    dilateK = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));
    edgesDil = new cv.Mat();
    cv.dilate(edges, edgesDil, dilateK);

    const cues = [
      ['otsu', maskOtsu2],
      ['luminance', maskLum2],
      ['canny', edgesDil],
    ];

    let bestQuad = null;
    let bestScore = -1;
    let bestCue = 'none';
    let bestAreaFrac = 0;

    for (const [cueName, binary] of cues) {
      let contours = null;
      let hierarchy = null;
      try {
        contours = new cv.MatVector();
        hierarchy = new cv.Mat();
        cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

        // Sort top 5 largest contours by area
        const ranked = [];
        for (let i = 0; i < contours.size(); i++) {
          const c = contours.get(i);
          const a = cv.contourArea(c);
          c.delete();
          ranked.push({ idx: i, area: a });
        }
        ranked.sort((a, b) => b.area - a.area);
        const topK = Math.min(5, ranked.length);

        for (let k = 0; k < topK; k++) {
          let cnt = null;
          let hull = null;
          let approx = null;
          let polyMask = null;
          let invMask = null;
          let polyPtsMat = null;
          try {
            cnt = contours.get(ranked[k].idx);
            hull = new cv.Mat();
            cv.convexHull(cnt, hull, false, true);
            const peri = cv.arcLength(hull, true);
            if (peri < 100) continue;

            let quadCand = null;
            for (const epsFrac of [0.015, 0.02, 0.03, 0.04, 0.055]) {
              if (approx) { approx.delete(); approx = null; }
              approx = new cv.Mat();
              cv.approxPolyDP(hull, approx, epsFrac * peri, true);
              if (approx.rows === 4 && cv.isContourConvex(approx)) {
                const pts32 = approx.data32S;
                quadCand = [
                  [pts32[0], pts32[1]],
                  [pts32[2], pts32[3]],
                  [pts32[4], pts32[5]],
                  [pts32[6], pts32[7]],
                ];
                break;
              }
            }
            if (!quadCand) continue;

            const area = cv.contourArea(approx);
            const areaFrac = area / imgArea;
            if (areaFrac < 0.14 || areaFrac > 0.965) continue;

            const ordered = orderQuadCorners(quadCand);
            const angles = quadAnglesDeg(ordered);
            if (Math.min(...angles) < 40 || Math.max(...angles) > 140) continue;

            const avgW = 0.5 * (dist2d(ordered[1], ordered[0]) + dist2d(ordered[2], ordered[3]));
            const avgH = 0.5 * (dist2d(ordered[3], ordered[0]) + dist2d(ordered[2], ordered[1]));
            if (avgW < 50 || avgH < 50) continue;

            const aspect = Math.min(avgW, avgH) / Math.max(avgW, avgH);
            if (aspect < 0.45 || aspect > 0.92) continue;

            polyMask = new cv.Mat.zeros(sh, sw, cv.CV_8UC1);
            polyPtsMat = cv.matFromArray(4, 1, cv.CV_32SC2, [
              Math.round(ordered[0][0]), Math.round(ordered[0][1]),
              Math.round(ordered[1][0]), Math.round(ordered[1][1]),
              Math.round(ordered[2][0]), Math.round(ordered[2][1]),
              Math.round(ordered[3][0]), Math.round(ordered[3][1]),
            ]);
            cv.fillConvexPoly(polyMask, polyPtsMat, new cv.Scalar(255));
            invMask = new cv.Mat();
            cv.bitwise_not(polyMask, invMask);

            const insideMean = cv.mean(small, polyMask)[0];
            const outsideMean = cv.mean(small, invMask)[0];
            if ((cueName === 'otsu' || cueName === 'luminance') && insideMean < outsideMean + 8.0) {
              continue;
            }
            const contrast = Math.max(0, (insideMean - outsideMean) / 255.0);
            const angleErr = angles.reduce((acc, a) => acc + Math.abs(a - 90), 0) / 200.0;
            const angleScore = Math.max(0, 1 - angleErr);
            const aspectScore = Math.max(0, 1 - Math.abs(aspect - 0.707) / 0.35);
            const score = 0.45 * areaFrac + 0.30 * contrast + 0.15 * angleScore + 0.10 * aspectScore;

            if (score > bestScore) {
              bestScore = score;
              bestQuad = ordered;
              bestCue = cueName;
              bestAreaFrac = areaFrac;
            }
          } finally {
            if (polyPtsMat) polyPtsMat.delete();
            if (invMask) invMask.delete();
            if (polyMask) polyMask.delete();
            if (approx) approx.delete();
            if (hull) hull.delete();
            if (cnt) cnt.delete();
          }
        }
      } finally {
        if (hierarchy) hierarchy.delete();
        if (contours) contours.delete();
      }
    }

    if (!bestQuad) {
      return {
        quad: null,
        info: {
          quadDetected: false,
          quadCue: 'none',
          quadAreaFrac: 0,
          quadLandscapeRotated: false,
        },
      };
    }

    const sx = sw / w;
    const sy = sh / h;
    let quadFull = bestQuad.map(([px, py]) => [px / sx, py / sy]);

    const avgW = 0.5 * (dist2d(quadFull[1], quadFull[0]) + dist2d(quadFull[2], quadFull[3]));
    const avgH = 0.5 * (dist2d(quadFull[3], quadFull[0]) + dist2d(quadFull[2], quadFull[1]));
    const rotatedLandscape = avgW > avgH;
    if (rotatedLandscape) {
      quadFull = [quadFull[3], quadFull[0], quadFull[1], quadFull[2]];
    }

    return {
      quad: quadFull,
      info: {
        quadDetected: true,
        quadCue: bestCue,
        quadAreaFrac: Number(bestAreaFrac.toFixed(3)),
        quadScore: Number(bestScore.toFixed(3)),
        quadLandscapeRotated: rotatedLandscape,
      },
    };
  } finally {
    if (edgesDil) edgesDil.delete();
    if (dilateK) dilateK.delete();
    if (edges) edges.delete();
    if (maskLum2) maskLum2.delete();
    if (maskLum) maskLum.delete();
    if (maskOtsu2) maskOtsu2.delete();
    if (maskOtsu) maskOtsu.delete();
    if (closed) closed.delete();
    if (closeK) closeK.delete();
    if (blurred) blurred.delete();
    if (small) small.delete();
  }
}

export function alignCameraToTemplate(
  cv,
  scanRgba,
  scanWidth,
  scanHeight,
  templateEntry,
  { keepPercent = 0.2 } = {}
) {
  if (scanWidth < 10 || scanHeight < 10 || scanWidth >= 10000 || scanHeight >= 10000) {
    throw new Error(`Invalid photo dimensions: ${scanWidth}x${scanHeight}`);
  }

  const origW = templateEntry.width;
  const origH = templateEntry.height;

  let rgbaMat = null;
  let grayMat = null;
  let coarseMat = null;
  let coarseFlat = null;
  let coarseFeat = null;
  let pass1Mat = null;
  let pass1Flat = null;
  let pass1Feat = null;
  let finalRawMat = null;
  let finalCleanMat = null;

  try {
    rgbaMat = new cv.Mat(scanHeight, scanWidth, cv.CV_8UC4);
    rgbaMat.data.set(scanRgba);
    grayMat = new cv.Mat();
    cv.cvtColor(rgbaMat, grayMat, cv.COLOR_RGBA2GRAY);

    // Stage 1: Document quad detection & coarse perspective rectification
    const { quad, info: quadInfo } = detectDocumentQuad(cv, grayMat, 1200);
    let HCoarse;
    let rotationsToTry;

    if (quad) {
      let srcQMat = null;
      let dstQMat = null;
      let HcMat = null;
      try {
        srcQMat = cv.matFromArray(4, 1, cv.CV_32FC2, [
          quad[0][0], quad[0][1],
          quad[1][0], quad[1][1],
          quad[2][0], quad[2][1],
          quad[3][0], quad[3][1],
        ]);
        dstQMat = cv.matFromArray(4, 1, cv.CV_32FC2, [
          0, 0,
          origW - 1, 0,
          origW - 1, origH - 1,
          0, origH - 1,
        ]);
        HcMat = cv.getPerspectiveTransform(srcQMat, dstQMat);
        HCoarse = matToFloat64Array9(HcMat);
        coarseMat = new cv.Mat();
        cv.warpPerspective(grayMat, coarseMat, HcMat, new cv.Size(origW, origH));
      } finally {
        if (HcMat) HcMat.delete();
        if (dstQMat) dstQMat.delete();
        if (srcQMat) srcQMat.delete();
      }
      rotationsToTry = [0, 2];
    } else {
      const maxDim = Math.max(scanWidth, scanHeight);
      if (maxDim > 1900) {
        const s = 1754.0 / maxDim;
        const cw = Math.max(64, Math.round(scanWidth * s));
        const ch = Math.max(64, Math.round(scanHeight * s));
        HCoarse = new Float64Array([cw / scanWidth, 0, 0, 0, ch / scanHeight, 0, 0, 0, 1]);
        coarseMat = new cv.Mat();
        cv.resize(grayMat, coarseMat, new cv.Size(cw, ch), 0, 0, cv.INTER_AREA);
      } else {
        HCoarse = eye3();
        coarseMat = grayMat.clone();
      }
      rotationsToTry = scanHeight >= scanWidth ? [0, 2, 1, 3] : [1, 3, 0, 2];
    }

    // Stage 2: Shadow flattening + gentle CLAHE for feature detection
    coarseFlat = flattenShadowsMat(cv, coarseMat);
    coarseFeat = enhanceForFeaturesMat(cv, coarseFlat);

    // Stage 3A: Pass-1 4x4 spatially-bucketed BRISK/ORB alignment + orientation check
    let bestH = null;
    let bestRot = 0;
    let bestDiag = null;
    let lastErr = null;
    const cw = coarseFeat.cols;
    const ch = coarseFeat.rows;

    for (const k of rotationsToTry) {
      let rotMat = null;
      try {
        rotMat = rotateMatCw(cv, coarseFeat, k);
        const { H64, diagnostics } = matchAndFindHomography(cv, rotMat, templateEntry, {
          keepPercent,
          ransacThresh: 5.0,
          maxIters: 5000,
          confidence: 0.999,
          spatialGrid: [4, 4],
          maxPerCell: 300,
        });
        const R = rotationMatrix90(cw, ch, k);
        const combined = mul3x3(H64, R);
        if (!bestDiag || diagnostics.inliers > bestDiag.inliers) {
          bestH = combined;
          bestRot = k;
          bestDiag = diagnostics;
        }
        if (k === 0 && diagnostics.inliers >= 70) {
          break;
        }
      } catch (err) {
        lastErr = err;
      } finally {
        if (rotMat) rotMat.delete();
      }
    }

    if (!bestH || !bestDiag) {
      throw new Error(`Camera alignment failed: ${lastErr?.message || 'no valid homography'}`);
    }

    let HTotal = mul3x3(bestH, HCoarse);
    const pass1Inliers = bestDiag.inliers;

    let HTotalMat = float64Array9ToMat(cv, HTotal);
    try {
      const check1 = isHomographyPlausible(cv, HTotalMat, scanHeight, scanWidth, origW, origH);
      if (!check1.plausible) {
        throw new Error(`Composed Pass-1 homography rejected: ${check1.reason}`);
      }
      pass1Mat = new cv.Mat();
      cv.warpPerspective(grayMat, pass1Mat, HTotalMat, new cv.Size(origW, origH));
    } finally {
      HTotalMat.delete();
    }

    // Stage 3B: Pass-2 fine homography refinement on Pass-1 frame
    let refined = false;
    pass1Flat = flattenShadowsMat(cv, pass1Mat);
    pass1Feat = enhanceForFeaturesMat(cv, pass1Flat);
    try {
      const { H64: HFine2, diagnostics: refDiag } = matchAndFindHomography(
        cv,
        pass1Feat,
        templateEntry,
        {
          keepPercent,
          ransacThresh: 3.0,
          maxIters: 5000,
          confidence: 0.999,
          spatialGrid: [4, 4],
          maxPerCell: 300,
        }
      );
      // Pass 2 uses a tighter 3.0 px RANSAC threshold than Pass 1 (5.0 px), so accept
      // when Pass 2 retains at least 80% of Pass 1's inliers (and >= 40 total).
      if (refDiag.inliers >= Math.max(Math.floor(pass1Inliers * 0.8), 40)) {
        const HCand = mul3x3(HFine2, HTotal);
        const HCandMat = float64Array9ToMat(cv, HCand);
        try {
          const check2 = isHomographyPlausible(cv, HCandMat, scanHeight, scanWidth, origW, origH);
          if (check2.plausible) {
            HTotal = HCand;
            bestDiag = refDiag;
            refined = true;
          }
        } finally {
          HCandMat.delete();
        }
      }
    } catch {
      // Keep Pass-1 homography if refinement fails
    }

    // Single composed full-resolution warp + clean shadow flattening (skipped if already uniform scan)
    if (refined) {
      const HFinalMat = float64Array9ToMat(cv, HTotal);
      try {
        finalRawMat = new cv.Mat();
        cv.warpPerspective(grayMat, finalRawMat, HFinalMat, new cv.Size(origW, origH));
      } finally {
        HFinalMat.delete();
      }
      finalCleanMat = flattenShadowsMat(cv, finalRawMat, { skipIfUniform: true });
    } else {
      finalCleanMat = flattenShadowsMat(cv, pass1Mat, { skipIfUniform: true });
    }

    return {
      alignedGray: new Uint8Array(finalCleanMat.data),
      width: origW,
      height: origH,
      diagnostics: {
        ...bestDiag,
        ...quadInfo,
        mode: 'camera',
        scanWidth,
        scanHeight,
        fineRotationDeg: (bestRot % 4) * 90,
        pass1Inliers,
        pass2Refined: refined,
      },
    };
  } finally {
    if (finalCleanMat) finalCleanMat.delete();
    if (finalRawMat) finalRawMat.delete();
    if (pass1Feat) pass1Feat.delete();
    if (pass1Flat) pass1Flat.delete();
    if (pass1Mat) pass1Mat.delete();
    if (coarseFeat) coarseFeat.delete();
    if (coarseFlat) coarseFlat.delete();
    if (coarseMat) coarseMat.delete();
    if (grayMat) grayMat.delete();
    if (rgbaMat) rgbaMat.delete();
  }
}

// ---------------------------------------------------------------------------
// Stage 4: Local PS-4 Table Grid-Line Snapping (Handles Non-Planar Curl)
// ---------------------------------------------------------------------------

function snap1DLines(projection, expectedCoords, maxShift = 12, minPeakRatio = 0.25) {
  const n = expectedCoords.length;
  const projLen = projection.length;
  let globalPeak = 0;
  for (let i = 0; i < projLen; i++) {
    if (projection[i] > globalPeak) globalPeak = projection[i];
  }
  if (globalPeak <= 0) {
    return { snapped: expectedCoords.slice(), detected: 0 };
  }

  const rawOffsets = new Array(n).fill(null);
  let detected = 0;
  for (let i = 0; i < n; i++) {
    const c = expectedCoords[i];
    const lo = Math.max(0, c - maxShift);
    const hi = Math.min(projLen, c + maxShift + 1);
    if (hi <= lo) continue;

    let bestIdx = lo;
    let bestVal = -1;
    for (let j = lo; j < hi; j++) {
      if (projection[j] > bestVal) {
        bestVal = projection[j];
        bestIdx = j;
      }
    }
    if (bestVal >= globalPeak * minPeakRatio) {
      rawOffsets[i] = bestIdx - c;
      detected++;
    }
  }

  if (detected < Math.max(3, Math.floor(n / 3))) {
    return { snapped: expectedCoords.slice(), detected };
  }

  // Linear interpolation for any missing/occluded grid lines
  const validIdx = [];
  const validVals = [];
  for (let i = 0; i < n; i++) {
    if (rawOffsets[i] !== null) {
      validIdx.push(i);
      validVals.push(rawOffsets[i]);
    }
  }

  const interp = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (i <= validIdx[0]) {
      interp[i] = validVals[0];
    } else if (i >= validIdx[validIdx.length - 1]) {
      interp[i] = validVals[validVals.length - 1];
    } else {
      let k = 0;
      while (validIdx[k + 1] < i) k++;
      const t = (i - validIdx[k]) / (validIdx[k + 1] - validIdx[k]);
      interp[i] = validVals[k] + t * (validVals[k + 1] - validVals[k]);
    }
  }

  // Gentle 3-point median smooth
  const smoothed = Float64Array.from(interp);
  for (let i = 1; i < n - 1; i++) {
    const a = interp[i - 1], b = interp[i], c = interp[i + 1];
    smoothed[i] = a + b + c - Math.min(a, b, c) - Math.max(a, b, c);
  }

  const snapped = new Array(n);
  for (let i = 0; i < n; i++) {
    snapped[i] = Math.round(expectedCoords[i] + smoothed[i]);
  }
  for (let i = 1; i < n; i++) {
    if (snapped[i] <= snapped[i - 1] + 12) {
      snapped[i] = snapped[i - 1] + Math.max(12, expectedCoords[i] - expectedCoords[i - 1]);
    }
  }
  return { snapped, detected };
}

export function snapSampleGrid(cv, alignedGray, width, height, bboxGrid, maxShift = 12) {
  const nRows = bboxGrid.length;
  const nCols = bboxGrid[0].length;
  const nPairs = Math.floor(nCols / 2);

  let minX = width, minY = height, maxX = 0, maxY = 0;
  for (let r = 0; r < nRows; r++) {
    for (let c = 0; c < nCols; c++) {
      const [x, y, bw, bh] = bboxGrid[r][c];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (x + bw > maxX) maxX = x + bw;
      if (y + bh > maxY) maxY = y + bh;
    }
  }

  const pad = maxShift + 8;
  const roiX0 = Math.max(0, minX - pad);
  const roiY0 = Math.max(0, minY - pad);
  const roiX1 = Math.min(width, maxX + pad);
  const roiY1 = Math.min(height, maxY + pad);
  const roiW = roiX1 - roiX0;
  const roiH = roiY1 - roiY0;

  let roiMat = null;
  let invMat = null;
  let hKernel = null;
  let vKernel = null;
  let hLinesMat = null;
  let vLinesMat = null;

  try {
    roiMat = new cv.Mat(roiH, roiW, cv.CV_8UC1);
    const roiData = roiMat.data;
    for (let r = 0; r < roiH; r++) {
      const srcOff = (roiY0 + r) * width + roiX0;
      roiData.set(alignedGray.subarray(srcOff, srcOff + roiW), r * roiW);
    }

    invMat = new cv.Mat();
    cv.adaptiveThreshold(roiMat, invMat, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 25, 10);

    hKernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(45, 1));
    vKernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(1, 35));
    hLinesMat = new cv.Mat();
    vLinesMat = new cv.Mat();
    cv.morphologyEx(invMat, hLinesMat, cv.MORPH_OPEN, hKernel);
    cv.morphologyEx(invMat, vLinesMat, cv.MORPH_OPEN, vKernel);

    const hData = hLinesMat.data;
    const vData = vLinesMat.data;

    const expY = [];
    for (let r = 0; r < nRows; r++) expY.push(bboxGrid[r][0][1] - roiY0);
    expY.push(bboxGrid[nRows - 1][0][1] + bboxGrid[nRows - 1][0][3] - roiY0);

    const expX = [];
    for (let c = 0; c < nCols; c++) expX.push(bboxGrid[0][c][0] - roiX0);
    expX.push(bboxGrid[0][nCols - 1][0] + bboxGrid[0][nCols - 1][2] - roiX0);

    // Snap horizontal lines per column pair (6 pairs)
    const snappedYByPair = [];
    let hDetectedTotal = 0;
    for (let p = 0; p < nPairs; p++) {
      const px0 = Math.max(0, expX[2 * p] - 4);
      const px1 = Math.min(roiW, expX[2 * p + 2] + 4);
      const projY = new Float64Array(roiH);
      for (let y = 0; y < roiH; y++) {
        let s = 0;
        const rowOff = y * roiW;
        for (let x = px0; x < px1; x++) s += hData[rowOff + x];
        projY[y] = s;
      }
      const { snapped, detected } = snap1DLines(projY, expY, maxShift);
      snappedYByPair.push(snapped.map((y) => y + roiY0));
      hDetectedTotal += detected;
    }

    // Snap vertical lines across 4 horizontal bands (5 rows each)
    const bandSize = 5;
    const nBands = Math.ceil(nRows / bandSize);
    const snappedXByBand = [];
    let vDetectedTotal = 0;
    for (let b = 0; b < nBands; b++) {
      const r0 = b * bandSize;
      const r1 = Math.min(nRows, r0 + bandSize);
      const by0 = Math.max(0, expY[r0] - 4);
      const by1 = Math.min(roiH, expY[r1] + 4);
      const projX = new Float64Array(roiW);
      for (let y = by0; y < by1; y++) {
        const rowOff = y * roiW;
        for (let x = 0; x < roiW; x++) projX[x] += vData[rowOff + x];
      }
      const { snapped, detected } = snap1DLines(projX, expX, maxShift);
      snappedXByBand.push(snapped.map((x) => x + roiX0));
      vDetectedTotal += detected;
    }

    const snappedGrid = new Array(nRows);
    let maxDx = 0;
    let maxDy = 0;
    let sumDx = 0;
    let sumDy = 0;
    let count = 0;

    for (let r = 0; r < nRows; r++) {
      const b = Math.min(nBands - 1, Math.floor(r / bandSize));
      const xs = snappedXByBand[b];
      const rowArr = new Array(nCols);
      for (let c = 0; c < nCols; c++) {
        const p = Math.floor(c / 2);
        const ys = snappedYByPair[p];
        const x0 = Math.max(0, Math.min(width - 2, xs[c]));
        const x1 = Math.max(x0 + 4, Math.min(width, xs[c + 1]));
        const y0 = Math.max(0, Math.min(height - 2, ys[r]));
        const y1 = Math.max(y0 + 4, Math.min(height, ys[r + 1]));
        rowArr[c] = [x0, y0, x1 - x0, y1 - y0];

        const dx = Math.abs(x0 - bboxGrid[r][c][0]);
        const dy = Math.abs(y0 - bboxGrid[r][c][1]);
        if (dx > maxDx) maxDx = dx;
        if (dy > maxDy) maxDy = dy;
        sumDx += dx;
        sumDy += dy;
        count++;
      }
      snappedGrid[r] = rowArr;
    }

    return {
      grid: snappedGrid,
      diagnostics: {
        gridSnapped: true,
        maxDxPx: maxDx,
        maxDyPx: maxDy,
        meanAbsDxPx: Number((sumDx / Math.max(1, count)).toFixed(2)),
        meanAbsDyPx: Number((sumDy / Math.max(1, count)).toFixed(2)),
        hLinesDetected: hDetectedTotal,
        hLinesTotal: nPairs * (nRows + 1),
        vLinesDetected: vDetectedTotal,
        vLinesTotal: nBands * (nCols + 1),
      },
    };
  } finally {
    if (vLinesMat) vLinesMat.delete();
    if (hLinesMat) hLinesMat.delete();
    if (vKernel) vKernel.delete();
    if (hKernel) hKernel.delete();
    if (invMat) invMat.delete();
    if (roiMat) roiMat.delete();
  }
}

// ---------------------------------------------------------------------------
// Unified Document Alignment Entrypoint (scanner | camera | auto)
// ---------------------------------------------------------------------------

export function alignDocumentToTemplate(
  cv,
  scanRgba,
  scanWidth,
  scanHeight,
  templateEntry,
  { mode = 'auto', keepPercent = 0.2 } = {}
) {
  const modeL = String(mode || 'auto').toLowerCase();
  if (modeL === 'scanner') {
    return alignScanToTemplate(cv, scanRgba, scanWidth, scanHeight, templateEntry, { keepPercent });
  }
  if (modeL === 'camera') {
    return alignCameraToTemplate(cv, scanRgba, scanWidth, scanHeight, templateEntry, { keepPercent });
  }

  // Auto mode: high-res phone photos (>2500 px) or landscape images go straight to camera pipeline;
  // scanner-sized portrait images try the fast scanner path first and fall back cleanly to camera.
  const looksLikeCamera = Math.max(scanWidth, scanHeight) > 2500 || scanWidth > scanHeight;
  if (!looksLikeCamera) {
    try {
      const res = alignScanToTemplate(cv, scanRgba, scanWidth, scanHeight, templateEntry, {
        keepPercent,
      });
      if (
        res.diagnostics.inliers >= 35 &&
        res.diagnostics.warnings.length === 0 &&
        res.diagnostics.areaRatio >= 0.8 &&
        res.diagnostics.areaRatio <= 1.3
      ) {
        return res;
      }
    } catch {
      // Fall through to camera pipeline
    }
  }

  return alignCameraToTemplate(cv, scanRgba, scanWidth, scanHeight, templateEntry, { keepPercent });
}
