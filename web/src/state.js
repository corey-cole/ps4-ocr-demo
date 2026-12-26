/**
 * Client-side triage state model for PS-4 OCR rows.
 *
 * Separates immutable OCR predictions from user edits/confirmations so the user
 * can triage low-confidence cells, reset individual rows, filter by review status,
 * and export either raw or reviewed CSV.
 */

export function createRowState(ocrRow) {
  return {
    ...ocrRow,
    edit: {
      speciesCode: null, // string | null (null means unmodified OCR prediction)
      lengthValue: null, // number | '' | null (null means unmodified OCR prediction)
      confirmed: false,
    },
  };
}

export function getEffectiveSpecies(row) {
  const edited = row.edit.speciesCode !== null;
  const code = edited ? row.edit.speciesCode : row.species.code;
  const confidence = edited ? 1.0 : row.species.confidence;
  return { code, confidence, edited };
}

export function getEffectiveLength(row) {
  const edited = row.edit.lengthValue !== null;
  if (edited) {
    const val = row.edit.lengthValue === '' ? 0 : Number(row.edit.lengthValue);
    return { value: Number.isFinite(val) ? val : 0, confidence: val > 0 ? 1.0 : 0.0, edited: true };
  }
  return { value: row.length.value, confidence: row.length.confidence, edited: false };
}

/**
 * Determine whether a row looks completely blank (both species visual likelihood
 * below floor / very low confidence AND length rejected as blank/0).
 */
export function isBlankRow(row) {
  const effSp = getEffectiveSpecies(row);
  const effLen = getEffectiveLength(row);
  if (effSp.edited || effLen.edited) {
    return !effSp.code && effLen.value === 0;
  }
  const lengthBlank = !row.length.hasInk && row.length.value === 0;
  const speciesBlank =
    row.species.hasInk === false ||
    (!row.species.code && row.species.confidence === 0) ||
    (row.species.confidence < 0.25 && row.species.visualGeom < 0.15);
  return lengthBlank && speciesBlank;
}

/**
 * Compute triage status for a row given a review confidence threshold:
 *   - 'edited'    : user modified species or length
 *   - 'confirmed' : user explicitly confirmed OCR values
 *   - 'blank'     : both species and length look blank (unused form row)
 *   - 'review'    : populated row with species OR length confidence below threshold,
 *                   or mismatch where only one of species/length appears populated
 *   - 'ok'        : high-confidence populated row
 */
export function getRowStatus(row, threshold = 0.85) {
  if (row.edit.speciesCode !== null || row.edit.lengthValue !== null) {
    return 'edited';
  }
  if (row.edit.confirmed) {
    return 'confirmed';
  }
  if (isBlankRow(row)) {
    return 'blank';
  }

  const spLow = !row.species.code || row.species.confidence < threshold;
  const lenLow = row.length.value === 0 || row.length.confidence < threshold;
  if (spLow || lenLow) {
    return 'review';
  }
  return 'ok';
}

export function computeSummary(rows, threshold = 0.85) {
  const counts = {
    total: rows.length,
    populated: 0,
    ok: 0,
    review: 0,
    edited: 0,
    confirmed: 0,
    blank: 0,
  };
  for (const row of rows) {
    const st = getRowStatus(row, threshold);
    counts[st]++;
    if (st !== 'blank') counts.populated++;
  }
  return counts;
}
