import { evaluateChecksums } from './checksums.js';
import { APP_CONFIG } from './config.js';
import { formatCliCsv, formatReviewedCsv, triggerTextDownload } from './csv.js';
import {
  computeSummary,
  createRowState,
  getEffectiveLength,
  getEffectiveSpecies,
  getRowStatus,
} from './state.js';
import { OcrWorkerClient } from './worker-client.js';

const $ = (id) => document.getElementById(id);

const state = {
  worker: null,
  runtimeInfo: null,
  faoVocabSet: new Set(),
  currentBlob: null,
  currentFileName: '',
  alignedGray: null,
  alignedWidth: 0,
  alignedHeight: 0,
  alignedBaseCanvas: null,
  rows: [],
  writtenChecksums: null,
  freeText: null,
  freeTextEdits: {},
  selectedFreeTextKey: null,
  timings: null,
  alignment: null,
  priorsUsed: null,
  filter: 'all',
  selectedRowIdx: null,
  reviewThreshold: APP_CONFIG.defaultReviewThreshold,
  busy: false,
};

function setError(msg) {
  const el = $('error-banner');
  if (!msg) {
    el.classList.add('hidden');
    el.textContent = '';
    return;
  }
  el.textContent = msg;
  el.classList.remove('hidden');
}

function setProgress(pct, message) {
  $('progress-bar').style.width = `${Math.max(0, Math.min(100, pct))}%`;
  $('progress-pct').textContent = `${Math.round(pct)}%`;
  $('progress-label').textContent = message;
}

function setBusy(busy) {
  state.busy = busy;
  const ready = Boolean(state.runtimeInfo?.initialized);
  $('btn-camera').disabled = busy || !ready;
  $('btn-sample').disabled = busy || !ready;
  $('btn-reprocess').disabled = busy || !ready || !state.currentBlob;
  $('btn-run-fixtures').disabled = busy || !ready;
  $('select-mode').disabled = busy || !ready;
  $('select-align').disabled = busy || !ready;
  $('select-rows').disabled = busy || !ready;
}

async function registerServiceWorker() {
  const badge = $('badge-offline');
  if (!('serviceWorker' in navigator)) {
    badge.textContent = 'Offline Cache: Unsupported';
    return;
  }
  try {
    const reg = await navigator.serviceWorker.register('./sw.js', { scope: './' });
    const updateBadge = () => {
      if (navigator.serviceWorker.controller || reg.active) {
        badge.textContent = 'Offline Ready (Cached)';
        badge.className = 'pill pill-ok';
      } else {
        badge.textContent = 'Offline Cache: Installing…';
      }
    };
    updateBadge();
    reg.addEventListener('updatefound', () => {
      const installing = reg.installing;
      if (installing) {
        installing.addEventListener('statechange', updateBadge);
      }
    });
    navigator.serviceWorker.ready.then(updateBadge);
  } catch (err) {
    badge.textContent = 'Offline Cache: Disabled';
    badge.title = err?.message || String(err);
  }
}

function buildAlignedBaseCanvas(gray, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const imgData = ctx.createImageData(width, height);
  const rgba = imgData.data;
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    const g = gray[i];
    rgba[p] = g;
    rgba[p + 1] = g;
    rgba[p + 2] = g;
    rgba[p + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return canvas;
}

function drawCropThumbnail(canvas, bbox) {
  if (!state.alignedBaseCanvas) return;
  const [x, y, w, h] = bbox;
  const scale = 2;
  canvas.width = Math.max(1, w * scale);
  canvas.height = Math.max(1, h * scale);
  const ctx = canvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(state.alignedBaseCanvas, x, y, w, h, 0, 0, canvas.width, canvas.height);
}

function drawAlignedPreview() {
  const canvas = $('aligned-canvas');
  if (!state.alignedBaseCanvas) return;

  const w = state.alignedWidth;
  const h = state.alignedHeight;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.drawImage(state.alignedBaseCanvas, 0, 0);

  const colorMap = {
    ok: { stroke: 'rgba(22, 163, 74, 0.85)', fill: 'rgba(22, 163, 74, 0.12)' },
    review: { stroke: 'rgba(217, 119, 6, 0.95)', fill: 'rgba(245, 158, 11, 0.22)' },
    edited: { stroke: 'rgba(15, 94, 168, 0.95)', fill: 'rgba(15, 94, 168, 0.18)' },
    confirmed: { stroke: 'rgba(15, 94, 168, 0.85)', fill: 'rgba(15, 94, 168, 0.14)' },
    blank: { stroke: 'rgba(148, 163, 184, 0.55)', fill: 'rgba(148, 163, 184, 0.06)' },
  };

  for (const row of state.rows) {
    const status = getRowStatus(row, state.reviewThreshold);
    const style = colorMap[status] || colorMap.blank;
    const isSelected = row.rowIndex === state.selectedRowIdx;

    for (const bbox of [row.speciesBbox, row.lengthBbox]) {
      const [x, y, bw, bh] = bbox;
      ctx.fillStyle = style.fill;
      ctx.fillRect(x, y, bw, bh);
      ctx.lineWidth = isSelected ? 4 : 2;
      ctx.strokeStyle = isSelected ? '#0b4c8a' : style.stroke;
      ctx.strokeRect(x, y, bw, bh);
    }
  }

  // Highlight free-text fields (Observer/Vessel/Trip/Page/Comments) subtly, or boldly when selected
  if (state.freeText) {
    for (const [key, item] of Object.entries(state.freeText)) {
      if (!item?.bbox) continue;
      const [x, y, bw, bh] = item.bbox;
      const isSelected = key === state.selectedFreeTextKey;
      const hasVal = Boolean((state.freeTextEdits[key] ?? item.text ?? '').trim());
      if (!isSelected && !hasVal) continue;
      ctx.fillStyle = isSelected ? 'rgba(15, 94, 168, 0.18)' : 'rgba(14, 116, 144, 0.08)';
      ctx.fillRect(x, y, bw, bh);
      ctx.lineWidth = isSelected ? 4 : 2;
      ctx.strokeStyle = isSelected ? '#0b4c8a' : 'rgba(14, 116, 144, 0.7)';
      ctx.strokeRect(x, y, bw, bh);
    }
  }
}

function confClass(conf, isBlank, isEdited) {
  if (isEdited) return 'conf-edited';
  if (isBlank) return 'conf-blank';
  if (conf >= state.reviewThreshold) return 'conf-high';
  if (conf >= 0.5) return 'conf-med';
  return 'conf-low';
}

function renderSummaryAndCsv() {
  const counts = computeSummary(state.rows, state.reviewThreshold);
  $('kpi-populated').textContent = `${counts.populated} / ${counts.total}`;
  $('kpi-ok').textContent = String(counts.ok);
  $('kpi-review').textContent = String(counts.review);
  $('kpi-edited').textContent = String(counts.edited + counts.confirmed);

  if (state.timings) {
    $('kpi-timing').textContent = `${state.timings.alignMs} + ${state.timings.ocrTotalMs} ms`;
    $('kpi-fullpage').textContent = `${(state.timings.estimatedFullPage120Ms / 1000).toFixed(2)} s`;
  }

  $('count-all').textContent = String(counts.total);
  $('count-populated').textContent = String(counts.populated);
  $('count-review').textContent = String(counts.review);
  $('count-edited').textContent = String(counts.edited + counts.confirmed);

  if (state.alignment) {
    const algoTag =
      state.alignment.algorithm === 'brisk'
        ? `BRISK ${state.alignment.scale}×`
        : 'ORB 1×';
    const modeTag =
      state.alignment.mode === 'camera'
        ? state.alignment.gridSnap?.gridSnapped
          ? 'Camera · Grid Snap'
          : 'Camera'
        : 'Scanner';
    $('align-quality').textContent = `${algoTag} (${modeTag}) · inliers ${(state.alignment.inlierRatio * 100).toFixed(0)}% · scale ${state.alignment.scaleRatio.toFixed(2)}`;
  }

  const applyEdits = $('chk-apply-edits').checked;
  $('csv-preview').value = formatCliCsv(state.rows, { applyEdits });

  const checksumReport = renderChecksums(applyEdits);

  $('diag-json').textContent = JSON.stringify(
    {
      file: state.currentFileName,
      timings: state.timings,
      priorsUsed: state.priorsUsed,
      alignment: state.alignment,
      checksumSummary: checksumReport?.counts || null,
      templateFeatures: state.runtimeInfo?.templateFeatures,
      initTimings: state.runtimeInfo?.initTimings,
    },
    null,
    2
  );
}

function jumpToColumn(colIndex) {
  const targetIdx = (colIndex - 1) * 20;
  if (targetIdx >= state.rows.length) return;
  if (state.filter !== 'all') {
    state.filter = 'all';
    document.querySelectorAll('.filter-tabs .tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.filter === 'all');
    });
    renderTable();
  }
  selectRow(targetIdx, true);
}

function renderChecksums(applyEdits) {
  const card = $('checksum-card');
  const report = evaluateChecksums(state.rows, state.writtenChecksums, { applyEdits });
  if (!report) {
    card.classList.add('hidden');
    return null;
  }

  const activeCols = report.columnChecks.filter((c) => c.status !== 'blank');
  const activePages = report.pageChecks.filter((p) => p.status !== 'blank');
  if (activeCols.length === 0 && activePages.length === 0) {
    card.classList.add('hidden');
    return report;
  }

  card.classList.remove('hidden');

  const pill = $('checksum-overall-pill');
  const totalMismatch = report.counts.colMismatch + report.counts.pageMismatch;
  const totalMatch = report.counts.colMatch + report.counts.pageMatch;
  const totalUnreadable = report.counts.colUnreadable + report.counts.pageUnreadable;
  if (totalMismatch > 0) {
    pill.textContent = `✗ ${totalMismatch} Mismatch${totalMismatch === 1 ? '' : 'es'} · ${totalMatch} Match`;
    pill.className = 'pill pill-err';
  } else if (totalUnreadable > 0) {
    pill.textContent = `✓ ${totalMatch} Match · ? ${totalUnreadable} Unreadable`;
    pill.className = 'pill pill-warn';
  } else {
    pill.textContent = `✓ ${totalMatch} / ${totalMatch} Matched`;
    pill.className = 'pill pill-ok';
  }

  // Group column checks by colIndex (1..6)
  const colsContainer = $('checksum-columns');
  colsContainer.innerHTML = '';
  for (let colIdx = 1; colIdx <= 6; colIdx++) {
    const items = report.columnChecks.filter((c) => c.colIndex === colIdx && c.status !== 'blank');
    if (items.length === 0) continue;

    const tile = document.createElement('button');
    tile.type = 'button';
    const hasMismatch = items.some((i) => i.status === 'mismatch');
    const hasUnreadable = items.some((i) => i.status === 'unreadable');
    const hasSkipped = items.every((i) => i.status === 'skipped');
    const tileState = hasMismatch
      ? 'mismatch'
      : hasUnreadable
        ? 'unreadable'
        : hasSkipped
          ? 'skipped'
          : 'match';
    tile.className = `chk-col-tile chk-${tileState}`;
    tile.title = `Click to jump to Column ${colIdx} (rows ${(colIdx - 1) * 20 + 1}–${colIdx * 20})`;
    tile.addEventListener('click', () => jumpToColumn(colIdx));

    const header = document.createElement('div');
    header.className = 'chk-col-head';
    header.innerHTML = `<strong>Col ${colIdx}</strong><span class="muted">rows ${(colIdx - 1) * 20 + 1}–${colIdx * 20}</span>`;
    tile.appendChild(header);

    for (const item of items) {
      const line = document.createElement('div');
      line.className = `chk-line chk-line-${item.status}`;
      const icon =
        item.status === 'match'
          ? '✓'
          : item.status === 'mismatch'
            ? '✗'
            : item.status === 'skipped'
              ? '–'
              : '?';
      const wCnt = item.writtenCount === null ? '?' : item.writtenCount;
      const wSum = item.writtenSum === null ? '?' : item.writtenSum;
      let detail = `${item.computedCount}/${item.computedSum}`;
      if (item.status === 'mismatch') {
        const deltas = [];
        if (item.countStatus === 'mismatch' && item.writtenCount !== null) {
          const d = item.computedCount - item.writtenCount;
          deltas.push(`n${d >= 0 ? '+' : ''}${d}`);
        }
        if (item.sumStatus === 'mismatch' && item.writtenSum !== null) {
          const d = item.computedSum - item.writtenSum;
          deltas.push(`Σ${d >= 0 ? '+' : ''}${d}`);
        }
        detail = `${item.computedCount}/${item.computedSum} vs ${wCnt}/${wSum}${deltas.length ? ` (${deltas.join(', ')})` : ''}`;
      } else if (item.status === 'unreadable') {
        detail = `${item.computedCount}/${item.computedSum} vs ${wCnt}/${wSum}`;
      } else if (item.status === 'skipped') {
        detail = `written ${wCnt}/${wSum} (increase Row Scope)`;
      }
      line.innerHTML = `<span class="chk-icon">${icon}</span><span class="chk-sp">${item.species}</span><span class="mono chk-val">${detail}</span>`;
      tile.appendChild(line);
    }
    colsContainer.appendChild(tile);
  }

  // Page totals strip
  const pageContainer = $('checksum-page-totals');
  pageContainer.innerHTML = '';
  if (activePages.length > 0) {
    const lbl = document.createElement('span');
    lbl.className = 'chk-page-label';
    lbl.textContent = 'Page Totals:';
    pageContainer.appendChild(lbl);

    for (const p of activePages) {
      const chip = document.createElement('span');
      chip.className = `chk-page-chip chk-${p.status}`;
      const icon =
        p.status === 'match'
          ? '✓'
          : p.status === 'mismatch'
            ? '✗'
            : p.status === 'skipped'
              ? '–'
              : '?';
      const sp = p.species || `Other #${p.colIndex - 2}`;
      const wCnt = p.writtenCount === null ? '?' : p.writtenCount;
      const wSum = p.writtenSum === null ? '?' : p.writtenSum;
      const wAvg = p.writtenAvg === null ? '?' : p.writtenAvg;
      const cAvg = p.computedAvg === null ? '-' : p.computedAvg.toFixed(1);
      chip.textContent = `${icon} ${sp} ${p.computedCount}/${p.computedSum} (written ${wCnt}/${wSum}/${wAvg})`;
      chip.title = `Page total ${sp}: computed count=${p.computedCount}, sum=${p.computedSum}, avg=${cAvg} | written=${wCnt}/${wSum}/${wAvg}`;
      pageContainer.appendChild(chip);
    }
  }

  return report;
}

function renderTable() {
  const tbody = $('results-tbody');
  tbody.innerHTML = '';

  const filtered = state.rows.filter((row) => {
    const st = getRowStatus(row, state.reviewThreshold);
    if (state.filter === 'all') return true;
    if (state.filter === 'populated') return st !== 'blank';
    if (state.filter === 'review') return st === 'review';
    if (state.filter === 'edited') return st === 'edited' || st === 'confirmed';
    return true;
  });

  if (filtered.length === 0) {
    const tr = document.createElement('tr');
    const td = document.createElement('td');
    td.colSpan = 8;
    td.className = 'muted';
    td.style.textAlign = 'center';
    td.style.padding = '20px';
    td.textContent = 'No rows match the current filter.';
    tr.appendChild(td);
    tbody.appendChild(tr);
    return;
  }

  for (const row of filtered) {
    const status = getRowStatus(row, state.reviewThreshold);
    const effSp = getEffectiveSpecies(row);
    const effLen = getEffectiveLength(row);

    const tr = document.createElement('tr');
    tr.dataset.rowIndex = String(row.rowIndex);
    tr.className = `status-${status}${row.rowIndex === state.selectedRowIdx ? ' row-selected' : ''}`;
    tr.addEventListener('click', (e) => {
      if (e.target.closest('button') || e.target.closest('input')) return;
      selectRow(row.rowIndex, false);
    });

    // 1. Row number
    const tdRow = document.createElement('td');
    tdRow.className = 'col-row';
    tdRow.textContent = String(row.formRowNumber);
    tr.appendChild(tdRow);

    // 2. Species crop thumbnail
    const tdSpCrop = document.createElement('td');
    const spCanvas = document.createElement('canvas');
    spCanvas.className = 'crop-canvas';
    drawCropThumbnail(spCanvas, row.speciesBbox);
    tdSpCrop.appendChild(spCanvas);
    tr.appendChild(tdSpCrop);

    // 3. Species code input + top-K chips
    const tdSp = document.createElement('td');
    const spInput = document.createElement('input');
    spInput.type = 'text';
    spInput.maxLength = 3;
    spInput.placeholder = '—';
    spInput.setAttribute('list', 'fao-vocab-list');
    spInput.className = `cell-input${effSp.edited ? ' is-edited' : ''}`;
    spInput.value = effSp.code;
    spInput.setAttribute('aria-label', `Row ${row.formRowNumber} species code`);
    spInput.addEventListener('focus', () => selectRow(row.rowIndex, false));
    spInput.addEventListener('change', () => {
      const val = spInput.value.trim().toUpperCase();
      if (val === row.species.code) {
        row.edit.speciesCode = null;
      } else {
        row.edit.speciesCode = val;
      }
      if (val && !state.faoVocabSet.has(val)) {
        spInput.classList.add('is-invalid');
        spInput.title = `"${val}" is not in fao_vocab.txt`;
      } else {
        spInput.classList.remove('is-invalid');
        spInput.title = '';
      }
      refreshRowViews();
    });
    tdSp.appendChild(spInput);

    // Show top-3 candidate chips for non-blank rows needing review or edited
    const spCandidates = row.species.topK || [];
    if (
      spCandidates.length > 0 &&
      (status === 'review' || status === 'edited' || row.species.confidence < 0.95)
    ) {
      const chips = document.createElement('div');
      chips.className = 'candidates-row';
      for (const cand of spCandidates.slice(0, 3)) {
        const chip = document.createElement('button');
        chip.type = 'button';
        chip.className = 'cand-chip';
        chip.textContent = `${cand.code} ${(cand.confidence * 100).toFixed(0)}%`;
        chip.title = `Set species to ${cand.code} (posterior ${(cand.posterior * 100).toFixed(1)}%, visual ${(cand.visualGeom * 100).toFixed(1)}%)`;
        chip.addEventListener('click', (e) => {
          e.stopPropagation();
          row.edit.speciesCode = cand.code === row.species.code ? null : cand.code;
          row.edit.confirmed = true;
          refreshRowViews();
        });
        chips.appendChild(chip);
      }
      tdSp.appendChild(chips);
    }
    tr.appendChild(tdSp);

    // 4. Species confidence
    const tdSpConf = document.createElement('td');
    const spBadge = document.createElement('span');
    const spBlank = !effSp.code && !effSp.edited;
    spBadge.className = `conf-pill ${confClass(effSp.confidence, spBlank, effSp.edited)}`;
    if (effSp.edited) {
      spBadge.textContent = 'EDITED';
    } else if (spBlank) {
      spBadge.textContent = row.species.preFilteredReason ? 'BLANK' : '0.0%';
    } else {
      spBadge.textContent = `${(effSp.confidence * 100).toFixed(1)}%`;
    }
    spBadge.title =
      row.species.hasInk === false
        ? `Pre-OCR filtered (${row.species.preFilteredReason || 'blank'})`
        : `OCR: ${row.species.code} | posterior ${(row.species.posterior * 100).toFixed(2)}% | visual geom ${(row.species.visualGeom * 100).toFixed(2)}% (gate ${(row.species.gate * 100).toFixed(0)}%)`;
    tdSpConf.appendChild(spBadge);
    tr.appendChild(tdSpConf);

    // 5. Length crop thumbnail
    const tdLenCrop = document.createElement('td');
    const lenCanvas = document.createElement('canvas');
    lenCanvas.className = 'crop-canvas';
    drawCropThumbnail(lenCanvas, row.lengthBbox);
    tdLenCrop.appendChild(lenCanvas);
    tr.appendChild(tdLenCrop);

    // 6. Length input
    const tdLen = document.createElement('td');
    const lenInput = document.createElement('input');
    lenInput.type = 'text';
    lenInput.inputMode = 'numeric';
    lenInput.maxLength = 3;
    lenInput.placeholder = '—';
    lenInput.className = `cell-input${effLen.edited ? ' is-edited' : ''}`;
    lenInput.value = effLen.value > 0 ? String(effLen.value) : '';
    lenInput.setAttribute('aria-label', `Row ${row.formRowNumber} length cm`);
    lenInput.addEventListener('focus', () => selectRow(row.rowIndex, false));
    lenInput.addEventListener('change', () => {
      const raw = lenInput.value.trim();
      if (raw === '') {
        row.edit.lengthValue = row.length.value === 0 ? null : '';
      } else if (/^\d{1,3}$/.test(raw)) {
        const parsed = parseInt(raw, 10);
        row.edit.lengthValue = parsed === row.length.value ? null : parsed;
      } else {
        lenInput.classList.add('is-invalid');
        return;
      }
      refreshRowViews();
    });
    tdLen.appendChild(lenInput);
    tr.appendChild(tdLen);

    // 7. Length confidence
    const tdLenConf = document.createElement('td');
    const lenBadge = document.createElement('span');
    const lenBlank = effLen.value === 0 && !effLen.edited;
    lenBadge.className = `conf-pill ${confClass(effLen.confidence, lenBlank, effLen.edited)}`;
    if (effLen.edited) {
      lenBadge.textContent = 'EDITED';
    } else if (lenBlank) {
      lenBadge.textContent = row.length.preFilteredReason ? 'BLANK' : '0.0%';
    } else {
      lenBadge.textContent = `${(effLen.confidence * 100).toFixed(1)}%`;
    }
    lenBadge.title = row.length.hasInk
      ? `OCR raw: "${row.length.rawText}" (${(row.length.confidence * 100).toFixed(2)}%)`
      : `Pre-OCR filtered (${row.length.preFilteredReason || 'blank'})`;
    tdLenConf.appendChild(lenBadge);
    tr.appendChild(tdLenConf);

    // 8. Triage actions
    const tdTriage = document.createElement('td');
    tdTriage.className = 'triage-cell';
    const stBadge = document.createElement('span');
    stBadge.className = `status-badge badge-${status}`;
    stBadge.textContent =
      status === 'review'
        ? 'Review'
        : status === 'ok'
          ? 'OK'
          : status === 'edited'
            ? 'Edited'
            : status === 'confirmed'
              ? 'Verified'
              : 'Blank';
    tdTriage.appendChild(stBadge);

    if (status === 'review') {
      const btnConfirm = document.createElement('button');
      btnConfirm.type = 'button';
      btnConfirm.className = 'icon-btn';
      btnConfirm.textContent = '✓';
      btnConfirm.title = 'Confirm OCR prediction as accurate';
      btnConfirm.addEventListener('click', (e) => {
        e.stopPropagation();
        row.edit.confirmed = true;
        refreshRowViews();
      });
      tdTriage.appendChild(btnConfirm);
    } else if (status === 'edited' || status === 'confirmed') {
      const btnReset = document.createElement('button');
      btnReset.type = 'button';
      btnReset.className = 'icon-btn';
      btnReset.textContent = '↺';
      btnReset.title = 'Revert to original OCR prediction';
      btnReset.addEventListener('click', (e) => {
        e.stopPropagation();
        row.edit.speciesCode = null;
        row.edit.lengthValue = null;
        row.edit.confirmed = false;
        refreshRowViews();
      });
      tdTriage.appendChild(btnReset);
    }
    tr.appendChild(tdTriage);

    tbody.appendChild(tr);
  }
}

function renderFreeText() {
  const card = $('freetext-card');
  const container = $('freetext-fields');
  if (!state.freeText || Object.keys(state.freeText).length === 0) {
    card.classList.add('hidden');
    return;
  }

  card.classList.remove('hidden');
  container.innerHTML = '';

  const order = [
    'observer-name',
    'vessel-name',
    'trip-id',
    'page',
    'sampling-protocol-comments',
  ];

  for (const key of order) {
    const item = state.freeText[key];
    if (!item) continue;

    const editedVal = state.freeTextEdits[key];
    const isEdited = editedVal !== undefined && editedVal !== item.text;
    const displayVal = isEdited ? editedVal : item.text || '';
    const isBlank = !displayVal.trim();

    const wrap = document.createElement('div');
    wrap.className = `ft-field${item.multiline ? ' ft-multiline' : ''}${state.selectedFreeTextKey === key ? ' ft-selected' : ''}`;

    const head = document.createElement('div');
    head.className = 'ft-head';

    const lbl = document.createElement('label');
    lbl.className = 'ft-label';
    lbl.htmlFor = `ft-input-${key}`;
    lbl.textContent = item.label;
    head.appendChild(lbl);

    const pill = document.createElement('span');
    pill.className = `conf-pill ${confClass(item.confidence, isBlank, isEdited)}`;
    if (isEdited) {
      pill.textContent = 'EDITED';
    } else if (isBlank) {
      pill.textContent = 'BLANK';
    } else {
      pill.textContent = `${(item.confidence * 100).toFixed(1)}%`;
    }
    head.appendChild(pill);
    wrap.appendChild(head);

    if (item.bbox && state.alignedBaseCanvas) {
      const cropCanvas = document.createElement('canvas');
      cropCanvas.className = 'ft-crop-canvas';
      const [bx, by, bw, bh] = item.bbox;
      cropCanvas.width = Math.max(1, bw);
      cropCanvas.height = Math.max(1, bh);
      const ctx = cropCanvas.getContext('2d');
      ctx.drawImage(state.alignedBaseCanvas, bx, by, bw, bh, 0, 0, bw, bh);
      cropCanvas.title = `Click to highlight ${item.label} on the aligned scan`;
      cropCanvas.addEventListener('click', () => {
        state.selectedRowIdx = null;
        state.selectedFreeTextKey = state.selectedFreeTextKey === key ? null : key;
        renderFreeText();
        drawAlignedPreview();
      });
      wrap.appendChild(cropCanvas);
    }

    const inputEl = item.multiline
      ? document.createElement('textarea')
      : document.createElement('input');
    inputEl.id = `ft-input-${key}`;
    if (!item.multiline) inputEl.type = 'text';
    inputEl.className = `${item.multiline ? 'ft-textarea' : 'ft-input'}${isEdited ? ' is-edited' : ''}`;
    inputEl.value = displayVal;
    inputEl.placeholder = item.multiline ? 'No sampling protocol comments detected' : '—';
    inputEl.addEventListener('focus', () => {
      if (state.selectedFreeTextKey !== key) {
        state.selectedRowIdx = null;
        state.selectedFreeTextKey = key;
        document.querySelectorAll('.ft-field.ft-selected').forEach((el) => el.classList.remove('ft-selected'));
        wrap.classList.add('ft-selected');
        drawAlignedPreview();
      }
    });
    inputEl.addEventListener('input', () => {
      const v = inputEl.value;
      if (v === item.text) {
        delete state.freeTextEdits[key];
        inputEl.classList.remove('is-edited');
        pill.className = `conf-pill ${confClass(item.confidence, !v.trim(), false)}`;
        pill.textContent = v.trim() ? `${(item.confidence * 100).toFixed(1)}%` : 'BLANK';
      } else {
        state.freeTextEdits[key] = v;
        inputEl.classList.add('is-edited');
        pill.className = 'conf-pill conf-edited';
        pill.textContent = 'EDITED';
      }
    });
    wrap.appendChild(inputEl);
    container.appendChild(wrap);
  }
}

function selectRow(rowIndex, scrollIntoView = true) {
  state.selectedFreeTextKey = null;
  state.selectedRowIdx = rowIndex;
  drawAlignedPreview();
  const prev = document.querySelector('#results-tbody tr.row-selected');
  if (prev) prev.classList.remove('row-selected');
  const next = document.querySelector(`#results-tbody tr[data-row-index="${rowIndex}"]`);
  if (next) {
    next.classList.add('row-selected');
    if (scrollIntoView) {
      next.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  }
}

function refreshRowViews() {
  renderSummaryAndCsv();
  renderTable();
  drawAlignedPreview();
}

function getScanOptions() {
  return {
    captureMode: $('select-mode').value,
    alignAlgorithm: $('select-align').value,
    maxRows: Number($('select-rows').value),
    usePriors: $('chk-priors').checked,
    priorAlpha: Number($('input-alpha').value),
    visualFloor: Number($('input-vfloor').value),
    topK: APP_CONFIG.topKCandidates,
  };
}

async function runScan(blob, fileName) {
  if (state.busy || !state.runtimeInfo?.initialized) return;
  setError('');
  setBusy(true);
  state.currentBlob = blob;
  state.currentFileName = fileName;
  $('selected-file-label').textContent = `${fileName} (${(blob.size / 1024).toFixed(1)} KB)`;

  try {
    const result = await state.worker.processScan(blob, getScanOptions(), (p) => {
      setProgress(p.pct, p.message);
    });

    state.alignedGray = result.alignedGray;
    state.alignedWidth = result.alignedWidth;
    state.alignedHeight = result.alignedHeight;
    state.alignedBaseCanvas = buildAlignedBaseCanvas(
      result.alignedGray,
      result.alignedWidth,
      result.alignedHeight
    );
    state.rows = result.rows.map(createRowState);
    state.writtenChecksums = result.writtenChecksums || null;
    state.freeText = result.freeText || null;
    state.freeTextEdits = {};
    state.selectedFreeTextKey = null;
    state.timings = result.timings;
    state.alignment = result.alignment;
    state.priorsUsed = result.priorsUsed;
    state.selectedRowIdx = null;

    $('summary-strip').classList.remove('hidden');
    $('workspace').classList.remove('hidden');
    renderFreeText();
    refreshRowViews();
  } catch (err) {
    setError(`Processing failed: ${err.message}`);
    setProgress(0, 'Error processing scan.');
  } finally {
    setBusy(false);
  }
}

async function rescorePriorsLive() {
  if (!state.rows.length || state.busy) return;
  try {
    const opts = getScanOptions();
    const res = await state.worker.rescoreSpecies({
      usePriors: opts.usePriors,
      priorAlpha: opts.priorAlpha,
      visualFloor: opts.visualFloor,
      topK: opts.topK,
    });
    if (!res) return;
    for (let i = 0; i < state.rows.length; i++) {
      state.rows[i].species = res.species[i];
    }
    state.priorsUsed = res.priorsUsed;
    refreshRowViews();
  } catch (err) {
    setError(`Re-scoring failed: ${err.message}`);
  }
}

function wirePwaInstall() {
  const btn = $('btn-install-pwa');
  if (!btn) return;
  let deferredPrompt = null;

  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferredPrompt = e;
    btn.classList.remove('hidden');
  });

  btn.addEventListener('click', async () => {
    if (!deferredPrompt) return;
    deferredPrompt.prompt();
    try {
      await deferredPrompt.userChoice;
    } finally {
      deferredPrompt = null;
      btn.classList.add('hidden');
    }
  });

  window.addEventListener('appinstalled', () => {
    deferredPrompt = null;
    btn.classList.add('hidden');
  });
}

function wireEvents() {
  wirePwaInstall();

  const fileInput = $('file-input');
  const cameraInput = $('camera-input');
  const dropzone = $('dropzone');

  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    if (file) runScan(file, file.name);
    fileInput.value = '';
  });

  $('btn-camera').addEventListener('click', () => {
    if (!state.busy && state.runtimeInfo?.initialized) {
      cameraInput.click();
    }
  });

  cameraInput.addEventListener('change', () => {
    const file = cameraInput.files?.[0];
    if (file) runScan(file, file.name || 'camera_photo.jpg');
    cameraInput.value = '';
  });

  dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('drag-over');
  });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('drag-over'));
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    const file = e.dataTransfer?.files?.[0];
    if (file) runScan(file, file.name);
  });

  $('btn-sample').addEventListener('click', async () => {
    try {
      setError('');
      const resp = await fetch(`${APP_CONFIG.assetBaseUrl}/clc_test_scan.png`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      await runScan(blob, 'clc_test_scan.png');
    } catch (err) {
      setError(`Could not load sample scan: ${err.message}`);
    }
  });

  $('btn-reprocess').addEventListener('click', () => {
    if (state.currentBlob) runScan(state.currentBlob, state.currentFileName);
  });

  $('select-mode').addEventListener('change', () => {
    if (state.currentBlob) runScan(state.currentBlob, state.currentFileName);
  });

  $('select-align').addEventListener('change', () => {
    if (state.currentBlob) runScan(state.currentBlob, state.currentFileName);
  });

  $('select-rows').addEventListener('change', () => {
    if (state.currentBlob) runScan(state.currentBlob, state.currentFileName);
  });

  $('chk-priors').addEventListener('change', () => {
    $('input-alpha').disabled = !$('chk-priors').checked;
    rescorePriorsLive();
  });

  $('input-alpha').addEventListener('input', () => {
    $('val-alpha').textContent = Number($('input-alpha').value).toFixed(2);
    rescorePriorsLive();
  });

  $('input-vfloor').addEventListener('input', () => {
    $('val-vfloor').textContent = Number($('input-vfloor').value).toFixed(2);
    rescorePriorsLive();
  });

  $('input-threshold').addEventListener('input', () => {
    state.reviewThreshold = Number($('input-threshold').value);
    $('val-threshold').textContent = state.reviewThreshold.toFixed(2);
    refreshRowViews();
  });

  document.querySelectorAll('.filter-tabs .tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-tabs .tab').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.filter = btn.dataset.filter;
      renderTable();
    });
  });

  $('btn-next-review').addEventListener('click', () => {
    const reviewRows = state.rows.filter(
      (r) => getRowStatus(r, state.reviewThreshold) === 'review'
    );
    if (reviewRows.length === 0) return;
    const curPos = reviewRows.findIndex((r) => r.rowIndex === state.selectedRowIdx);
    const nextRow = reviewRows[(curPos + 1) % reviewRows.length];
    selectRow(nextRow.rowIndex, true);
  });

  $('btn-reset-edits').addEventListener('click', () => {
    for (const row of state.rows) {
      row.edit.speciesCode = null;
      row.edit.lengthValue = null;
      row.edit.confirmed = false;
    }
    state.freeTextEdits = {};
    renderFreeText();
    refreshRowViews();
  });

  $('chk-apply-edits').addEventListener('change', renderSummaryAndCsv);

  $('btn-download-cli').addEventListener('click', () => {
    const csv = formatCliCsv(state.rows, { applyEdits: $('chk-apply-edits').checked });
    triggerTextDownload('output.csv', csv);
  });

  $('btn-download-reviewed').addEventListener('click', () => {
    const csv = formatReviewedCsv(state.rows, state.reviewThreshold);
    const stem = (state.currentFileName || 'ps4_scan').replace(/\.[^.]+$/, '');
    triggerTextDownload(`${stem}_reviewed.csv`, csv);
  });

  $('btn-copy-csv').addEventListener('click', async () => {
    const text = $('csv-preview').value;
    try {
      await navigator.clipboard.writeText(text);
      const btn = $('btn-copy-csv');
      const prev = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => (btn.textContent = prev), 1200);
    } catch {
      $('csv-preview').select();
      document.execCommand('copy');
    }
  });

  // Click any highlighted cell on the aligned form preview to jump to that row
  $('aligned-canvas').addEventListener('click', (e) => {
    const canvas = $('aligned-canvas');
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;

    for (const row of state.rows) {
      for (const [x, y, w, h] of [row.speciesBbox, row.lengthBbox]) {
        if (cx >= x && cx <= x + w && cy >= y && cy <= y + h) {
          selectRow(row.rowIndex, true);
          return;
        }
      }
    }
  });

  $('btn-run-fixtures').addEventListener('click', async () => {
    const out = $('fixtures-output');
    out.textContent = 'Running 20 empty-length fixtures through JS CC filter + ONNX…';
    setBusy(true);
    try {
      const res = await state.worker.runEmptyFixturesTest();
      out.textContent = JSON.stringify(res, null, 2);
    } catch (err) {
      out.textContent = `Fixture test failed: ${err.message}`;
    } finally {
      setBusy(false);
    }
  });
}

async function boot() {
  wireEvents();
  registerServiceWorker();

  state.worker = new OcrWorkerClient('./src/worker/ocr-worker.js');
  try {
    const info = await state.worker.init(APP_CONFIG, (p) => setProgress(p.pct, p.message));
    state.runtimeInfo = info;
    state.faoVocabSet = new Set(info.faoVocab);

    const datalist = $('fao-vocab-list');
    datalist.innerHTML = '';
    for (const code of info.faoVocab) {
      const opt = document.createElement('option');
      opt.value = code;
      datalist.appendChild(opt);
    }

    const wasmBadge = $('badge-wasm');
    if (info.crossOriginIsolated && info.numThreads > 1) {
      wasmBadge.textContent = `WASM SIMD · ${info.numThreads} threads`;
      wasmBadge.className = 'pill pill-ok';
    } else {
      wasmBadge.textContent = `WASM SIMD · 1 thread (fallback)`;
      wasmBadge.className = 'pill pill-warn';
      wasmBadge.title = 'COOP/COEP headers absent; running single-threaded WASM fallback.';
    }

    setBusy(false);
    // Expose debug handle for automated browser checks
    window.__PS4_OCR__ = { state, runScan };
  } catch (err) {
    setError(`Failed to initialize OCR engine: ${err.message}`);
    setProgress(0, 'Initialization failed.');
    $('badge-wasm').textContent = 'WASM: Failed';
  }
}

boot();
