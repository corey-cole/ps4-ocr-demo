/**
 * Pure-JS live PS-4 checksum cross-checking (column totals + page totals).
 * Mirrors `verify_ps4_checksums` in `checksums.py` so every triage edit or prior
 * adjustment immediately recomputes checksum verification without re-running ONNX.
 *
 * Used strictly for verification & triage — never emitted into downloaded CSV files.
 */

import { getEffectiveLength, getEffectiveSpecies } from './state.js';

const TARGET_SPECIES = ['SKJ', 'YFT', 'BET'];

function compareIntField(computed, pred) {
  if (!pred || pred.status === 'blank') return 'blank';
  if (pred.status === 'unreadable' || pred.value === null || pred.value === undefined) {
    return 'unreadable';
  }
  return pred.value === computed ? 'match' : 'mismatch';
}

function compareAvgField(computedCount, computedSum, pred) {
  if (!pred || pred.status === 'blank') return 'blank';
  if (pred.status === 'unreadable' || pred.value === null || pred.value === undefined) {
    return 'unreadable';
  }
  if (computedCount === 0) {
    return pred.value === 0 ? 'match' : 'mismatch';
  }
  const exact = computedSum / computedCount;
  return Math.floor(exact) <= pred.value && pred.value <= Math.ceil(exact) ? 'match' : 'mismatch';
}

function combineStatuses(statuses, computedNonZero) {
  if (statuses.includes('mismatch')) return 'mismatch';
  if (statuses.every((s) => s === 'blank')) return 'blank';
  if (statuses.includes('unreadable')) return 'unreadable';
  if (statuses.includes('match')) return 'match';
  return computedNonZero ? 'unreadable' : 'blank';
}

/**
 * Cross-check current triage `rows` against worker-OCR'd `writtenChecksums`.
 */
export function evaluateChecksums(rows, writtenChecksums, { applyEdits = true } = {}) {
  if (!writtenChecksums) return null;

  const nRows = rows.length;
  const colCounts = new Map();
  const colSums = new Map();
  const pageCounts = new Map();
  const pageSums = new Map();

  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const sp = (applyEdits ? getEffectiveSpecies(row).code : row.species.code || '')
      .trim()
      .toUpperCase();
    const ln = applyEdits ? getEffectiveLength(row).value : row.length.value || 0;
    if (!sp || ln <= 0) continue;

    const colIdx = Math.floor(i / 20) + 1;
    if (colIdx >= 1 && colIdx <= 6) {
      const key = `${colIdx}:${sp}`;
      colCounts.set(key, (colCounts.get(key) || 0) + 1);
      colSums.set(key, (colSums.get(key) || 0) + ln);
    }
    pageCounts.set(sp, (pageCounts.get(sp) || 0) + 1);
    pageSums.set(sp, (pageSums.get(sp) || 0) + ln);
  }

  const columnChecks = [];
  const uncoveredWrittenCols = new Set();

  for (const item of writtenChecksums.columns || []) {
    const { colIndex, species, count: cPred, sum: sPred } = item;
    const rowStart = (colIndex - 1) * 20 + 1;
    const rowEnd = colIndex * 20;
    const key = `${colIndex}:${species}`;
    const compC = colCounts.get(key) || 0;
    const compS = colSums.get(key) || 0;

    if (nRows < rowStart) {
      const hasWritten = (cPred?.value || 0) > 0 || (sPred?.value || 0) > 0;
      if (hasWritten) uncoveredWrittenCols.add(colIndex);
      const status = hasWritten ? 'skipped' : 'blank';
      columnChecks.push({
        colIndex,
        species,
        rowStart,
        rowEnd,
        computedCount: compC,
        computedSum: compS,
        writtenCount: cPred?.value ?? null,
        writtenCountConf: cPred?.confidence ?? 0,
        writtenSum: sPred?.value ?? null,
        writtenSumConf: sPred?.confidence ?? 0,
        countStatus: status,
        sumStatus: status,
        status,
      });
      continue;
    }

    const cStatus = compareIntField(compC, cPred);
    const sStatus = compareIntField(compS, sPred);
    const overall = combineStatuses([cStatus, sStatus], compC > 0);

    columnChecks.push({
      colIndex,
      species,
      rowStart,
      rowEnd,
      computedCount: compC,
      computedSum: compS,
      writtenCount: cPred?.value ?? null,
      writtenCountConf: cPred?.confidence ?? 0,
      writtenSum: sPred?.value ?? null,
      writtenSumConf: sPred?.confidence ?? 0,
      countStatus: cStatus,
      sumStatus: sStatus,
      status: overall,
    });
  }

  const pageChecks = [];
  const skipPageCompare = uncoveredWrittenCols.size > 0;

  for (const item of writtenChecksums.pageTotals || []) {
    const { colIndex, isTarget, species, speciesConf, count: cPred, sum: sPred, avg: aPred } = item;
    const sp = isTarget ? TARGET_SPECIES[colIndex] : (species || '').trim().toUpperCase();
    const allBlank =
      (!cPred || cPred.status === 'blank') &&
      (!sPred || sPred.status === 'blank') &&
      (!aPred || aPred.status === 'blank');
    if (!isTarget && !sp && allBlank) continue;

    const compC = sp ? pageCounts.get(sp) || 0 : 0;
    const compS = sp ? pageSums.get(sp) || 0 : 0;
    const compAvg = compC > 0 ? compS / compC : null;

    let cStatus;
    let sStatus;
    let aStatus;
    let overall;
    if (skipPageCompare) {
      cStatus = sStatus = aStatus = overall = 'skipped';
    } else {
      cStatus = compareIntField(compC, cPred);
      sStatus = compareIntField(compS, sPred);
      aStatus = compareAvgField(compC, compS, aPred);
      overall = combineStatuses([cStatus, sStatus, aStatus], compC > 0);
    }

    pageChecks.push({
      colIndex,
      isTarget,
      species: sp,
      speciesConf: speciesConf ?? (isTarget ? 1.0 : 0.0),
      computedCount: compC,
      computedSum: compS,
      computedAvg: compAvg,
      writtenCount: cPred?.value ?? null,
      writtenCountConf: cPred?.confidence ?? 0,
      writtenSum: sPred?.value ?? null,
      writtenSumConf: sPred?.confidence ?? 0,
      writtenAvg: aPred?.value ?? null,
      writtenAvgConf: aPred?.confidence ?? 0,
      countStatus: cStatus,
      sumStatus: sStatus,
      avgStatus: aStatus,
      status: overall,
    });
  }

  const counts = {
    colMatch: 0,
    colMismatch: 0,
    colUnreadable: 0,
    pageMatch: 0,
    pageMismatch: 0,
    pageUnreadable: 0,
    hasSkipped: skipPageCompare,
  };
  for (const c of columnChecks) {
    if (c.status === 'match') counts.colMatch++;
    else if (c.status === 'mismatch') counts.colMismatch++;
    else if (c.status === 'unreadable') counts.colUnreadable++;
  }
  for (const p of pageChecks) {
    if (p.status === 'match') counts.pageMatch++;
    else if (p.status === 'mismatch') counts.pageMismatch++;
    else if (p.status === 'unreadable') counts.pageUnreadable++;
  }

  return { columnChecks, pageChecks, counts };
}
