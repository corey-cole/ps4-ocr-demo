/**
 * CSV formatting and download helpers.
 *
 * `formatCliCsv` produces a 5-column row-indexed CSV:
 *   cell_number,species_code,species_conf,length,length_conf
 */

import { getEffectiveLength, getEffectiveSpecies, getRowStatus } from './state.js';

function escapeCsvCell(val) {
  const s = String(val ?? '');
  if (/[",\r\n]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Format rows with PS-4 cell/row number (1..120) as the first column so
 * non-contiguous entries map cleanly back to the scanned form.
 * When `applyEdits` is true, user-edited cells emit the edited value (with conf 1.0000 for
 * non-empty edits or 0.0000 when cleared).
 */
export function formatCliCsv(rows, { applyEdits = true } = {}) {
  return rows
    .map((row) => {
      if (applyEdits) {
        const sp = getEffectiveSpecies(row);
        const len = getEffectiveLength(row);
        return [
          row.formRowNumber,
          escapeCsvCell(sp.code),
          sp.confidence.toFixed(4),
          escapeCsvCell(len.value),
          len.confidence.toFixed(4),
        ].join(',');
      }
      return [
        row.formRowNumber,
        escapeCsvCell(row.species.code),
        row.species.confidence.toFixed(4),
        escapeCsvCell(row.length.value),
        row.length.confidence.toFixed(4),
      ].join(',');
    })
    .join('\n');
}

/**
 * Format an audited review CSV with header, PS-4 row number, and triage status.
 */
export function formatReviewedCsv(rows, threshold = 0.85) {
  const header = 'row,species,species_conf,length_cm,length_conf,status,ocr_species,ocr_length';
  const lines = rows.map((row) => {
    const sp = getEffectiveSpecies(row);
    const len = getEffectiveLength(row);
    const status = getRowStatus(row, threshold);
    return [
      row.formRowNumber,
      escapeCsvCell(sp.code),
      sp.confidence.toFixed(4),
      len.value > 0 ? len.value : '',
      len.confidence.toFixed(4),
      status,
      escapeCsvCell(row.species.code),
      row.length.value > 0 ? row.length.value : '',
    ].join(',');
  });
  return [header, ...lines].join('\n');
}

export function triggerTextDownload(filename, content, mimeType = 'text/csv;charset=utf-8') {
  const blob = new Blob([content + '\n'], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
