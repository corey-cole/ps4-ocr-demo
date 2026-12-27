/**
 * Pure-JS species prior scoring and unconstrained numeric AR decoding.
 * Faithfully mirrors `load_species_priors`, `score_species_logits`, and
 * `length_inference` post-processing in `main.py`.
 */

export function softmax(values) {
  let maxVal = -Infinity;
  for (let i = 0; i < values.length; i++) {
    if (values[i] > maxVal) maxVal = values[i];
  }
  const exps = new Float64Array(values.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const e = Math.exp(values[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < values.length; i++) {
    exps[i] /= sum;
  }
  return exps;
}

/**
 * Compute smoothed log-prior probabilities aligned to `faoVocab`.
 * Mirrors `load_species_priors` in `main.py`.
 */
export function buildSpeciesPriors(faoVocab, priorsConfig, overrides = {}) {
  const n = faoVocab.length;
  const uniformVal = -Math.log(Math.max(1, n));
  const uniformLogPrior = new Float64Array(n);
  uniformLogPrior.fill(uniformVal);

  const alphaOverride = overrides.alpha ?? null;
  const visualFloorOverride = overrides.visualFloor ?? null;

  if (!priorsConfig) {
    return {
      logPrior: uniformLogPrior,
      alpha: alphaOverride === null ? 0.0 : Number(alphaOverride),
      visualFloor: visualFloorOverride === null ? 0.15 : Number(visualFloorOverride),
    };
  }

  const defaultWeight = Number(priorsConfig.default_weight ?? 1.0);
  if (!(defaultWeight > 0)) {
    throw new Error(`default_weight must be > 0 for prior smoothing, got ${defaultWeight}`);
  }

  const rawWeights = new Map();
  for (const [k, v] of Object.entries(priorsConfig.weights || {})) {
    rawWeights.set(k.trim().toUpperCase(), Number(v));
  }

  const weights = new Float64Array(n);
  let weightSum = 0;
  for (let i = 0; i < n; i++) {
    const code = faoVocab[i];
    const w = Math.max(defaultWeight, rawWeights.has(code) ? rawWeights.get(code) : defaultWeight);
    weights[i] = w;
    weightSum += w;
  }

  const logPrior = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    logPrior[i] = Math.log(weights[i] / weightSum);
  }

  const alpha =
    alphaOverride === null ? Number(priorsConfig.alpha ?? 0.35) : Number(alphaOverride);
  const visualFloor =
    visualFloorOverride === null
      ? Number(priorsConfig.visual_floor ?? 0.15)
      : Number(visualFloorOverride);

  return { logPrior, alpha, visualFloor };
}

/**
 * Decode best closed-vocabulary FAO code with damped log-prior, visual_floor gate,
 * and top-K candidates for triage UI.
 */
export function scoreSpeciesLogits(
  seqScores,
  charSums,
  faoVocab,
  { logPrior = null, alpha = 0.0, visualFloor = 0.15, topK = 5 } = {}
) {
  const n = seqScores.length;
  const adjusted = new Float64Array(n);
  const usePrior = logPrior !== null && alpha > 0.0;
  for (let i = 0; i < n; i++) {
    adjusted[i] = seqScores[i] + (usePrior ? alpha * logPrior[i] : 0.0);
  }

  const posteriors = softmax(adjusted);

  let bestIdx = 0;
  for (let i = 1; i < n; i++) {
    if (adjusted[i] > adjusted[bestIdx]) bestIdx = i;
  }

  const posterior = posteriors[bestIdx];
  const visualGeom = Math.exp(charSums[bestIdx] / 3.0);
  const gate = visualFloor > 0.0 ? Math.min(1.0, visualGeom / visualFloor) : 1.0;
  const confidence = posterior * gate;

  // Build top-K alternatives sorted by adjusted score descending
  const indices = Array.from({ length: n }, (_, i) => i);
  indices.sort((a, b) => adjusted[b] - adjusted[a]);
  const k = Math.min(topK, n);
  const candidates = new Array(k);
  for (let r = 0; r < k; r++) {
    const idx = indices[r];
    const candVisualGeom = Math.exp(charSums[idx] / 3.0);
    const candGate = visualFloor > 0.0 ? Math.min(1.0, candVisualGeom / visualFloor) : 1.0;
    candidates[r] = {
      code: faoVocab[idx],
      posterior: posteriors[idx],
      confidence: posteriors[idx] * candGate,
      visualGeom: candVisualGeom,
    };
  }

  return {
    code: faoVocab[bestIdx],
    confidence,
    posterior,
    visualGeom,
    gate,
    topK: candidates,
  };
}

/**
 * Decode unconstrained AR numeric logits for one batch element `[numSteps, vocabSize]`.
 * Enforces strict `/^\d{1,3}$/` validation matching `length_inference` in `main.py`.
 */
export function decodeNumericLogits(logitsSlice, numSteps, vocabSize, itos, eosId) {
  const chars = [];
  const charProbs = [];

  for (let step = 0; step < numSteps; step++) {
    const offset = step * vocabSize;
    let maxLogit = -Infinity;
    let bestId = 0;
    for (let v = 0; v < vocabSize; v++) {
      const val = logitsSlice[offset + v];
      if (val > maxLogit) {
        maxLogit = val;
        bestId = v;
      }
    }

    if (bestId === eosId) break;

    let sumExp = 0;
    for (let v = 0; v < vocabSize; v++) {
      sumExp += Math.exp(logitsSlice[offset + v] - maxLogit);
    }
    const prob = 1.0 / sumExp;
    chars.push(itos[bestId]);
    charProbs.push(prob);
  }

  const rawText = chars.join('');
  const cleaned = rawText.trim().replace(/[. ]+$/, '');
  if (/^\d{1,3}$/.test(cleaned)) {
    let logProbSum = 0;
    for (let i = 0; i < charProbs.length; i++) {
      logProbSum += Math.log(Math.max(charProbs[i], 1e-12));
    }
    const confidence = charProbs.length > 0 ? Math.exp(logProbSum) : 0.0;
    return {
      value: parseInt(cleaned, 10),
      confidence,
      rawText,
      rejectedReason: null,
    };
  }

  return {
    value: 0,
    confidence: 0.0,
    rawText,
    rejectedReason: rawText ? `non_numeric:${rawText}` : 'empty_decode',
  };
}

const CHECKSUM_HOMOGLYPHS = {
  O: '0',
  o: '0',
  I: '1',
  l: '1',
  '|': '1',
  i: '1',
  Z: '2',
  z: '2',
  S: '5',
  s: '5',
  G: '6',
  b: '6',
  B: '8',
};

/**
 * Decode numeric logits for a checksum cell (`col-1..6` or `page-totals`).
 * Mirrors `decode_checksum_numbers` in `checksums.py`: distinguishes explicit `0`
 * from blank/unreadable and applies conservative homoglyph fallback (`O->0`, `I->1`,
 * `S->5`, etc.) strictly after unconstrained decoding.
 */
export function decodeChecksumNumericLogits(
  logitsSlice,
  numSteps,
  vocabSize,
  itos,
  eosId,
  { maxDigits = 5, minConf = 0.30 } = {}
) {
  const itosMap = new Map();
  for (let i = 0; i < itos.length; i++) itosMap.set(itos[i], i);

  const chars = [];
  const stepProbs = [];
  const stepOffsets = [];

  for (let step = 0; step < numSteps; step++) {
    const offset = step * vocabSize;
    let maxLogit = -Infinity;
    let bestId = 0;
    for (let v = 0; v < vocabSize; v++) {
      const val = logitsSlice[offset + v];
      if (val > maxLogit) {
        maxLogit = val;
        bestId = v;
      }
    }
    if (bestId === eosId) break;

    let sumExp = 0;
    for (let v = 0; v < vocabSize; v++) {
      sumExp += Math.exp(logitsSlice[offset + v] - maxLogit);
    }
    chars.push(itos[bestId]);
    stepProbs.push(1.0 / sumExp);
    stepOffsets.push({ offset, maxLogit, sumExp });
  }

  const rawText = chars.join('').trim().replace(/[. ]+$/, '');
  const digitRe = new RegExp(`^\\d{1,${maxDigits}}$`);

  if (digitRe.test(rawText)) {
    let logSum = 0;
    for (let i = 0; i < rawText.length; i++) {
      logSum += Math.log(Math.max(stepProbs[i], 1e-12));
    }
    const conf = rawText.length > 0 ? Math.exp(logSum) : 0.0;
    return conf >= minConf
      ? { value: parseInt(rawText, 10), confidence: conf, status: 'ok', rawText }
      : { value: null, confidence: conf, status: 'unreadable', rawText };
  }

  const probOf = (stepInfo, ch) => {
    const idx = itosMap.get(ch);
    if (idx === undefined) return 0.0;
    return Math.exp(logitsSlice[stepInfo.offset + idx] - stepInfo.maxLogit) / stepInfo.sumExp;
  };

  const mapped = [];
  const mappedProbs = [];
  let ok = rawText.length > 0;
  for (let i = 0; i < rawText.length; i++) {
    const ch = rawText[i];
    const info = stepOffsets[i];
    if (ch >= '0' && ch <= '9') {
      mapped.push(ch);
      mappedProbs.push(probOf(info, ch));
    } else if (Object.prototype.hasOwnProperty.call(CHECKSUM_HOMOGLYPHS, ch)) {
      const dch = CHECKSUM_HOMOGLYPHS[ch];
      const pComb = Math.min(0.95, probOf(info, dch) + 0.85 * probOf(info, ch));
      mapped.push(dch);
      mappedProbs.push(pComb);
    } else if (rawText.length === 1 && ch === 'D') {
      const pZeroish = probOf(info, '0') + probOf(info, 'O') + probOf(info, 'o');
      if (pZeroish >= 0.20) {
        mapped.push('0');
        mappedProbs.push(Math.min(0.90, pZeroish));
      } else {
        ok = false;
        break;
      }
    } else {
      ok = false;
      break;
    }
  }

  const cand = mapped.join('');
  if (ok && digitRe.test(cand)) {
    let logSum = 0;
    for (let i = 0; i < mappedProbs.length; i++) {
      logSum += Math.log(Math.max(mappedProbs[i], 1e-12));
    }
    const conf = Math.exp(logSum);
    return conf >= minConf
      ? { value: parseInt(cand, 10), confidence: conf, status: 'ok', rawText: `${rawText}->${cand}` }
      : { value: null, confidence: conf, status: 'unreadable', rawText };
  }

  return { value: null, confidence: 0.0, status: 'unreadable', rawText };
}
