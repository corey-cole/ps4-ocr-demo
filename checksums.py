"""PS-4 column-total and page-total checksum OCR and cross-check verification.

Uses the canonical Rev. 2018 regions packaged in `regional-observer-workbook>=1.0.0`:
  - `col-{1..6}-{skj,yft,bet}`: 1x2 (`count`, `sum`) per-column target-species checksums.
    Because Rev. 2018 omits the printed vertical divider in column 6, `col-6-*` is
    cropped as the union of its two cells and split dynamically via connected components
    biased toward the implied `x = 1109` divider (also discarding a handwritten `/`).
  - `page-totals`: 4x12 summary table at the bottom of the form:
      row 0: species headers (cols 0..2 pre-printed SKJ/YFT/BET; cols 3..11 handwritten Other Species)
      row 1: Number sampled
      row 2: Sum of lengths
      row 3: Average length

Checksum predictions are used strictly for verification/triage and are not emitted
into the simple sample-row CSV output.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from regional_observer_workbook.alignment import snap_grid
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_bounding_boxes
from regional_observer_workbook.operations import get_cell

LOGGER = logging.getLogger(__name__)

TARGET_SPECIES = ("SKJ", "YFT", "BET")

# Digit homoglyphs produced by unconstrained scene-text PARSeq-tiny on isolated checksum
# digits (e.g. standalone '0' -> 'O', '1' -> 'I', '15' -> 'IS', '555' -> 'SSS').
_CHECKSUM_HOMOGLYPHS: dict[str, str] = {
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "|": "1",
    "i": "1",
    "Z": "2",
    "z": "2",
    "S": "5",
    "s": "5",
    "G": "6",
    "b": "6",
    "B": "8",
}


@dataclass(frozen=True)
class ChecksumNumberPrediction:
    """Decoded integer from a checksum cell, distinguishing blank vs unreadable vs 0."""

    value: int | None
    confidence: float
    status: str  # "ok" | "blank" | "unreadable"
    raw_text: str = ""


@dataclass(frozen=True)
class ColumnChecksumResult:
    """Verification outcome for one (column 1..6, target species) checksum pair."""

    col_index: int  # 1..6
    species: str  # SKJ, YFT, BET
    row_start: int  # 1-based cell number (e.g. 1, 21, ..., 101)
    row_end: int  # 1-based cell number (e.g. 20, 40, ..., 120)
    computed_count: int
    computed_sum: int
    written_count: int | None
    written_count_conf: float
    written_sum: int | None
    written_sum_conf: float
    count_status: str  # "match" | "mismatch" | "unreadable" | "blank" | "skipped"
    sum_status: str  # "match" | "mismatch" | "unreadable" | "blank" | "skipped"
    status: str  # "match" | "mismatch" | "unreadable" | "blank" | "skipped"
    written_count_raw: str = ""
    written_sum_raw: str = ""


@dataclass(frozen=True)
class PageTotalResult:
    """Verification outcome for one column (0..11) in the PS-4 `page-totals` table."""

    col_index: int  # 0..11
    species: str  # SKJ/YFT/BET or OCR'd other species (empty if blank)
    species_conf: float
    is_target: bool
    computed_count: int
    computed_sum: int
    computed_avg: float | None
    written_count: int | None
    written_count_conf: float
    written_sum: int | None
    written_sum_conf: float
    written_avg: int | None
    written_avg_conf: float
    count_status: str
    sum_status: str
    avg_status: str
    status: str  # "match" | "mismatch" | "unreadable" | "blank" | "skipped"
    written_count_raw: str = ""
    written_sum_raw: str = ""
    written_avg_raw: str = ""


@dataclass
class ChecksumReport:
    """Complete PS-4 checksum verification report (column totals + page totals)."""

    column_checks: list[ColumnChecksumResult] = field(default_factory=list)
    page_checks: list[PageTotalResult] = field(default_factory=list)
    rows_evaluated: int = 0
    partial_page: bool = False

    @property
    def matched_columns(self) -> int:
        return sum(1 for c in self.column_checks if c.status == "match")

    @property
    def mismatched_columns(self) -> int:
        return sum(1 for c in self.column_checks if c.status == "mismatch")

    @property
    def unreadable_columns(self) -> int:
        return sum(1 for c in self.column_checks if c.status == "unreadable")

    @property
    def matched_page_totals(self) -> int:
        return sum(1 for p in self.page_checks if p.status == "match")

    @property
    def mismatched_page_totals(self) -> int:
        return sum(1 for p in self.page_checks if p.status == "mismatch")

    @property
    def unreadable_page_totals(self) -> int:
        return sum(1 for p in self.page_checks if p.status == "unreadable")

    @property
    def has_mismatches(self) -> bool:
        return (self.mismatched_columns + self.mismatched_page_totals) > 0


# ---------------------------------------------------------------------------
# Preprocessing & Unruled Column-6 Splitter
# ---------------------------------------------------------------------------


def _strip_border_lines_from_mask(mask: np.ndarray, edge_px: int = 4) -> np.ndarray:
    """Remove continuous printed grid-border lines lingering near edges of a CC mask.

    Modifies only the binary detection mask (never the RGB crop sent to PARSeq), so a
    digit touching a slightly curled cell border does not fuse with the printed line.
    """
    ih, iw = mask.shape[:2]
    cleaned = mask.copy()
    lim_y = min(edge_px, ih // 4)
    lim_x = min(edge_px, iw // 4)
    for r in range(lim_y):
        if cleaned[r].mean() > 0.60:
            cleaned[r, :] = 0
    for r in range(ih - lim_y, ih):
        if cleaned[r].mean() > 0.60:
            cleaned[r, :] = 0
    for c in range(lim_x):
        if cleaned[:, c].mean() > 0.60:
            cleaned[:, c] = 0
    for c in range(iw - lim_x, iw):
        if cleaned[:, c].mean() > 0.60:
            cleaned[:, c] = 0
    return cleaned


def preprocess_checksum_numeric_cell(
    cell_rgb: np.ndarray, pad: int = 4
) -> tuple[np.ndarray, bool]:
    """Non-destructive CC stroke filter tuned for 24-38 px tall PS-4 checksum boxes.

    Preserves the core numeric invariants (background-relative mask, non-destructive
    crop, 65% minimum vertical height floor) while:
      - stripping continuous printed border lines from the CC mask so digits touching
        the top/bottom of shorter 28-30 px boxes (e.g. '4' in '654') do not fuse with
        the printed line, and
      - only rejecting wide diagonal strike-through lines (`aspect > 1.15`) rather than
        tall vertical digits spanning a short box.
    """
    h, w = cell_rgb.shape[:2]
    ty = max(2, int(round(h * 0.08)))
    by = max(2, int(round(h * 0.08)))
    lx = max(3, int(round(w * 0.04)))
    rx = max(3, int(round(w * 0.04)))
    inner = cell_rgb[ty : max(ty + 4, h - by), lx : max(lx + 4, w - rx)]
    ih, iw = inner.shape[:2]

    gray = cv2.cvtColor(inner, cv2.COLOR_RGB2GRAY)
    bg = float(np.percentile(gray, 90))
    ink_thresh = min(210.0, bg - 45.0)
    mask = _strip_border_lines_from_mask((gray < ink_thresh).astype(np.uint8))
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    min_area = max(10, int(round((ih / 32.0) ** 2 * 14)))
    kept_boxes: list[tuple[int, int, int, int, float]] = []

    for k in range(1, n_lbl):
        x, y, cw, ch, area = [int(v) for v in stats[k]]
        h_ratio = ch / max(1, ih)
        aspect = cw / max(1, ch)
        fill_ratio = area / max(1, cw * ch)
        touches_top = y <= 1
        touches_bot = y + ch >= ih - 2
        touches_edge = touches_top or touches_bot or x <= 1 or (x + cw >= iw - 2)

        if area < min_area or h_ratio < 0.28:
            continue
        if aspect > 2.5 and h_ratio < 0.35:
            continue
        if touches_top and touches_bot and h_ratio >= 0.92 and fill_ratio < 0.30 and aspect > 1.15:
            continue
        peak_contrast = bg - float(gray[labels == k].min())
        if peak_contrast < 85.0:
            continue
        if touches_edge and h_ratio < 0.35:
            continue

        kept_boxes.append((x, y, x + cw, y + ch, h_ratio))

    if not kept_boxes or max(b[4] for b in kept_boxes) < 0.38:
        return inner, False

    x0 = max(0, min(b[0] for b in kept_boxes) - pad)
    x1 = min(iw, max(b[2] for b in kept_boxes) + pad)
    y0 = max(0, min(b[1] for b in kept_boxes) - pad)
    y1 = min(ih, max(b[3] for b in kept_boxes) + pad)

    min_h = int(round(ih * 0.65))
    if (y1 - y0) < min_h:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_h // 2)
        y1 = min(ih, y0 + min_h)
        y0 = max(0, y1 - min_h)

    return inner[y0:y1, x0:x1], True


def _is_middle_slash_component(
    comp: tuple[int, int, int, int, int, int, int],
    labels: np.ndarray,
    lbl_id: int,
    ih: int,
    iw: int,
    prior_rel: int,
) -> bool:
    """Detect a handwritten `/` divider sitting near the middle of an unruled checksum box."""
    x, y, x1, y1, cw, ch, area = comp
    cx = 0.5 * (x + x1)
    if abs(cx - prior_rel) > iw * 0.28:
        return False
    h_ratio = ch / max(1, ih)
    fill_ratio = area / max(1, cw * ch)
    if h_ratio < 0.62 or fill_ratio > 0.42 or cw < 4:
        return False

    # A forward slash `/` has positive anti-diagonal slope: x decreases as y increases (corr(x, y) < -0.55)
    ys, xs = np.nonzero(labels == lbl_id)
    if len(xs) < 12 or np.std(xs) < 1.5 or np.std(ys) < 2.0:
        return False
    corr = float(np.corrcoef(xs, ys)[0, 1])
    return corr < -0.55


def split_unruled_checksum_pair(
    union_rgb: np.ndarray, split_x_prior: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split an unruled two-number checksum box (PS-4 col 6) into `(count_rgb, sum_rgb)`.

    Uses connected components inside the combined box:
      1. If a handwritten `/` divider sits near `split_x_prior`, splits cleanly on either
         side of the slash and discards the slash itself.
      2. Otherwise picks the widest horizontal gap between ink intervals biased toward
         `split_x_prior` (aligned with `x = 1109` from `sample-data`).
      3. Falls back smoothly to a hard split at `split_x_prior` for empty cells, single-
         cluster cells, or printings that already have a printed vertical divider.
    """
    h, w = union_rgb.shape[:2]
    fallback_x = max(8, min(w - 8, int(split_x_prior)))

    ty = max(2, int(round(h * 0.08)))
    by = max(2, int(round(h * 0.08)))
    lx, rx = 3, 3
    inner = union_rgb[ty : max(ty + 4, h - by), lx : max(lx + 4, w - rx)]
    ih, iw = inner.shape[:2]
    prior_rel = max(8, min(iw - 8, fallback_x - lx))

    gray = cv2.cvtColor(inner, cv2.COLOR_RGB2GRAY)
    bg = float(np.percentile(gray, 90))
    mask = _strip_border_lines_from_mask((gray < min(210.0, bg - 45.0)).astype(np.uint8))
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    min_area = max(10, int(round((ih / 32.0) ** 2 * 14)))
    comps: list[tuple[int, tuple[int, int, int, int, int, int, int]]] = []
    for k in range(1, n_lbl):
        x, y, cw, ch, area = [int(v) for v in stats[k]]
        if area < min_area or (ch / max(1, ih)) < 0.28:
            continue
        if bg - float(gray[labels == k].min()) < 85.0:
            continue
        comps.append((k, (x, y, x + cw, y + ch, cw, ch, area)))

    if len(comps) < 2:
        return union_rgb[:, :fallback_x], union_rgb[:, fallback_x:]

    comps.sort(key=lambda item: item[1][0])

    # Check if an interior component is an explicit handwritten `/` separator
    if len(comps) >= 3:
        for idx in range(1, len(comps) - 1):
            lbl_id, c = comps[idx]
            if _is_middle_slash_component(c, labels, lbl_id, ih, iw, prior_rel):
                left_cut = max(8, min(w - 8, c[0] + lx))
                right_cut = max(left_cut, min(w - 8, c[2] + lx))
                return union_rgb[:, :left_cut], union_rgb[:, right_cut:]

    # Group horizontally overlapping components into ink intervals
    intervals: list[list[int]] = []
    for _, c in comps:
        if not intervals or c[0] > intervals[-1][1] + 2:
            intervals.append([c[0], c[2]])
        else:
            intervals[-1][1] = max(intervals[-1][1], c[2])

    if len(intervals) < 2:
        return union_rgb[:, :fallback_x], union_rgb[:, fallback_x:]

    # Pick widest horizontal gap near `prior_rel` (within +/-35% of cell width)
    best_split: int | None = None
    best_score = -1.0
    for i in range(len(intervals) - 1):
        gap_l = intervals[i][1]
        gap_r = intervals[i + 1][0]
        gap_w = gap_r - gap_l
        mid = 0.5 * (gap_l + gap_r)
        dist_frac = abs(mid - prior_rel) / max(1.0, float(iw))
        if dist_frac > 0.35 or gap_w < 3:
            continue
        score = gap_w * max(0.1, 1.0 - 1.5 * dist_frac)
        if score > best_score:
            best_score = score
            best_split = int(round(mid))

    if best_split is None:
        return union_rgb[:, :fallback_x], union_rgb[:, fallback_x:]

    sx = max(8, min(w - 8, best_split + lx))
    return union_rgb[:, :sx], union_rgb[:, sx:]


# ---------------------------------------------------------------------------
# ONNX Decoding Helpers for Checksum Cells
# ---------------------------------------------------------------------------


def decode_checksum_numbers(
    cells_rgb: Sequence[np.ndarray],
    *,
    max_digits: int = 5,
    min_conf: float = 0.30,
    num_sess: Any = None,
    meta: dict[str, Any] | None = None,
) -> list[ChecksumNumberPrediction]:
    """Decode numeric checksum cells with PARSeq-tiny INT8 ONNX.

    Distinguishes blank cells (`status="blank"`), unreadable inked cells
    (`status="unreadable"`), and valid integers including explicit written `0`
    (`status="ok"`). Applies conservative homoglyph disambiguation (`O->0`, `I->1`,
    `S->5`, etc.) strictly after unconstrained decoding so noise/slashes still reject.
    """
    from main import NUMERIC_MODEL_PATH, _load_metadata, _load_session, _softmax, _to_parseq_tensor

    if meta is None:
        meta = _load_metadata()
    if num_sess is None:
        num_sess = _load_session(NUMERIC_MODEL_PATH)

    itos: list[str] = meta["itos"]
    eos_id = int(meta["eos_id"])
    img_size = tuple(meta["img_size"])
    pat = re.compile(rf"\d{{1,{max_digits}}}")

    out: list[ChecksumNumberPrediction] = [
        ChecksumNumberPrediction(None, 0.0, "blank", "") for _ in cells_rgb
    ]
    active_indices: list[int] = []
    active_tensors: list[np.ndarray] = []

    for i, cell in enumerate(cells_rgb):
        cropped, has_ink = preprocess_checksum_numeric_cell(cell, pad=4)
        if has_ink:
            active_indices.append(i)
            active_tensors.append(_to_parseq_tensor(cropped, img_size))

    if not active_tensors:
        return out

    batch = np.stack(active_tensors, axis=0)
    logits = num_sess.run(None, {"images": batch})[0]
    probs = _softmax(logits, axis=-1)

    idx_map = {ch: idx for idx, ch in enumerate(itos)}
    idx_0 = idx_map.get("0")
    idx_O = idx_map.get("O")
    idx_o = idx_map.get("o")

    for bi, oi in enumerate(active_indices):
        step_ids = np.argmax(probs[bi], axis=-1)
        chars: list[str] = []
        cprobs: list[float] = []
        steps: list[int] = []
        for s, tid_val in enumerate(step_ids):
            tid = int(tid_val)
            if tid == eos_id:
                break
            chars.append(itos[tid])
            cprobs.append(float(probs[bi, s, tid]))
            steps.append(s)

        raw = "".join(chars).strip().rstrip(". ")
        if pat.fullmatch(raw):
            conf = (
                float(math.exp(sum(math.log(max(p, 1e-12)) for p in cprobs[: len(raw)])))
                if raw
                else 0.0
            )
            if conf >= min_conf:
                out[oi] = ChecksumNumberPrediction(int(raw), conf, "ok", raw)
            else:
                out[oi] = ChecksumNumberPrediction(None, conf, "unreadable", raw)
            continue

        # Homoglyph disambiguation for isolated digits ('O'->'0', 'IS'->'15', 'S77'->'577')
        mapped: list[str] = []
        mapped_probs: list[float] = []
        ok = bool(raw)
        for ch, s in zip(raw, steps):
            if ch.isdigit():
                mapped.append(ch)
                mapped_probs.append(float(probs[bi, s, idx_map[ch]]))
            elif ch in _CHECKSUM_HOMOGLYPHS:
                dch = _CHECKSUM_HOMOGLYPHS[ch]
                p_comb = min(
                    0.95,
                    float(probs[bi, s, idx_map[dch]]) + 0.85 * float(probs[bi, s, idx_map[ch]]),
                )
                mapped.append(dch)
                mapped_probs.append(p_comb)
            elif (
                len(raw) == 1
                and ch == "D"
                and idx_0 is not None
                and idx_O is not None
                and idx_o is not None
            ):
                p_zeroish = float(probs[bi, s, idx_0] + probs[bi, s, idx_O] + probs[bi, s, idx_o])
                if p_zeroish >= 0.20:
                    mapped.append("0")
                    mapped_probs.append(min(0.90, p_zeroish))
                else:
                    ok = False
                    break
            else:
                ok = False
                break

        cand = "".join(mapped)
        if ok and pat.fullmatch(cand):
            conf = float(math.exp(sum(math.log(max(p, 1e-12)) for p in mapped_probs)))
            if conf >= min_conf:
                out[oi] = ChecksumNumberPrediction(int(cand), conf, "ok", f"{raw}->{cand}")
            else:
                out[oi] = ChecksumNumberPrediction(None, conf, "unreadable", raw)
        else:
            out[oi] = ChecksumNumberPrediction(None, 0.0, "unreadable", raw)

    return out


def decode_other_species_headers(
    cells_rgb: Sequence[np.ndarray],
    *,
    priors_path: Path | None = None,
    prior_alpha: float | None = None,
    visual_floor: float | None = None,
    sp_sess: Any = None,
    meta: dict[str, Any] | None = None,
) -> list[tuple[str, float]]:
    """Decode `page-totals` row-0 Other Species headers (no top-left row-number mask)."""
    from main import (
        DEFAULT_PRIORS_PATH,
        SPECIES_MODEL_PATH,
        _load_metadata,
        _load_session,
        _to_parseq_tensor,
        load_species_priors,
        score_species_logits,
    )

    if meta is None:
        meta = _load_metadata()
    if sp_sess is None:
        sp_sess = _load_session(SPECIES_MODEL_PATH)

    fao_vocab: list[str] = meta["fao_vocab"]
    img_size = tuple(meta["img_size"])
    eff_priors = DEFAULT_PRIORS_PATH if priors_path is None else priors_path
    log_prior, alpha, v_floor = load_species_priors(
        fao_vocab,
        priors_path=eff_priors,
        alpha_override=prior_alpha,
        visual_floor_override=visual_floor,
    )

    out: list[tuple[str, float]] = [("", 0.0)] * len(cells_rgb)
    for idx, cell in enumerate(cells_rgb):
        _, has_ink = preprocess_checksum_numeric_cell(cell, pad=4)
        if not has_ink:
            continue
        h, w = cell.shape[:2]
        trimmed = cell[max(0, 2) : max(3, h - 2), max(0, 2) : max(3, w - 2)]
        tensor = _to_parseq_tensor(trimmed, img_size)[None, ...]
        seq_scores, char_sums = sp_sess.run(None, {"image": tensor})
        code, conf = score_species_logits(
            np.asarray(seq_scores).ravel(),
            np.asarray(char_sums).ravel(),
            fao_vocab,
            log_prior=log_prior,
            alpha=alpha,
            visual_floor=v_floor,
        )
        out[idx] = (code, conf)
    return out


# ---------------------------------------------------------------------------
# Verification Comparison Logic
# ---------------------------------------------------------------------------


def _compare_int_field(computed: int, pred: ChecksumNumberPrediction) -> str:
    if pred.status == "blank":
        return "blank" if computed == 0 else "blank"
    if pred.status == "unreadable" or pred.value is None:
        return "unreadable"
    return "match" if pred.value == computed else "mismatch"


def _compare_avg_field(
    computed_count: int, computed_sum: int, pred: ChecksumNumberPrediction
) -> str:
    if pred.status == "blank":
        return "blank"
    if pred.status == "unreadable" or pred.value is None:
        return "unreadable"
    if computed_count == 0:
        return "match" if pred.value == 0 else "mismatch"
    exact = computed_sum / float(computed_count)
    # Accept both floor (truncation) and ceil (rounding up) since observers vary
    return "match" if math.floor(exact) <= pred.value <= math.ceil(exact) else "mismatch"


def _combine_statuses(statuses: Sequence[str], *, computed_nonzero: bool) -> str:
    if "mismatch" in statuses:
        return "mismatch"
    if all(s == "blank" for s in statuses):
        return "blank"
    if "unreadable" in statuses:
        # If one sub-field matched and another was unreadable, surface as unreadable so reviewer checks it
        return "unreadable"
    if any(s == "match" for s in statuses):
        return "match"
    return "blank" if not computed_nonzero else "unreadable"


def verify_ps4_checksums(
    aligned_rgb: np.ndarray,
    sample_rows: Sequence[tuple[str | None, int | None]],
    *,
    snap_page_totals: bool = False,
    priors_path: Path | None = None,
    prior_alpha: float | None = None,
    visual_floor: float | None = None,
    num_sess: Any = None,
    sp_sess: Any = None,
    meta: dict[str, Any] | None = None,
) -> ChecksumReport:
    """OCR PS-4 column totals (`col-1..6`) and `page-totals` and cross-check against `sample_rows`.

    `sample_rows` is an ordered sequence of `(species_code, length_cm)` for PS-4 cells
    `1..N` (where `N <= 120`, 20 rows per column).
    """
    n_rows = len(sample_rows)
    partial_page = n_rows < 120

    # Aggregate computed totals per column (1..6) and across the entire page
    col_counts: dict[tuple[int, str], int] = defaultdict(int)
    col_sums: dict[tuple[int, str], int] = defaultdict(int)
    page_counts: dict[str, int] = defaultdict(int)
    page_sums: dict[str, int] = defaultdict(int)

    for idx, (sp_raw, ln_raw) in enumerate(sample_rows):
        sp = (sp_raw or "").strip().upper()
        ln = int(ln_raw) if ln_raw else 0
        if not sp or ln <= 0:
            continue
        col_idx = (idx // 20) + 1
        if 1 <= col_idx <= 6:
            col_counts[(col_idx, sp)] += 1
            col_sums[(col_idx, sp)] += ln
        page_counts[sp] += 1
        page_sums[sp] += ln

    # 1. Extract and decode all 18 column-total pairs (36 cells) in two batched ONNX passes
    count_cells: list[np.ndarray] = []
    sum_cells: list[np.ndarray] = []
    col_keys: list[tuple[int, str]] = []

    for col_idx in range(1, 7):
        for sp in TARGET_SPECIES:
            bb = load_bounding_boxes(Revision.v2018, FormName.PS4, f"col-{col_idx}-{sp.lower()}")
            if col_idx == 6:
                x0, y0, w0, h0 = [int(v) for v in bb[0, 0]]
                x1, y1, w1, h1 = [int(v) for v in bb[0, 1]]
                union = aligned_rgb[min(y0, y1) : max(y0 + h0, y1 + h1), x0 : x1 + w1]
                cnt_cell, sum_cell = split_unruled_checksum_pair(union, x1 - x0)
            else:
                cnt_cell = get_cell(0, 0, aligned_rgb, bb)
                sum_cell = get_cell(0, 1, aligned_rgb, bb)
            count_cells.append(cnt_cell)
            sum_cells.append(sum_cell)
            col_keys.append((col_idx, sp))

    count_preds = decode_checksum_numbers(
        count_cells, max_digits=2, min_conf=0.30, num_sess=num_sess, meta=meta
    )
    sum_preds = decode_checksum_numbers(
        sum_cells, max_digits=4, min_conf=0.30, num_sess=num_sess, meta=meta
    )

    column_checks: list[ColumnChecksumResult] = []
    uncovered_written_cols: set[int] = set()
    for (col_idx, sp), c_pred, s_pred in zip(col_keys, count_preds, sum_preds):
        row_start = (col_idx - 1) * 20 + 1
        row_end = col_idx * 20
        comp_c = col_counts[(col_idx, sp)]
        comp_s = col_sums[(col_idx, sp)]

        # If --max-rows stopped before this column even began, skip if written non-zero
        col_covered = n_rows >= row_start
        if not col_covered:
            has_written = (c_pred.value or 0) > 0 or (s_pred.value or 0) > 0
            if has_written:
                uncovered_written_cols.add(col_idx)
            status = "skipped" if has_written else "blank"
            column_checks.append(
                ColumnChecksumResult(
                    col_index=col_idx,
                    species=sp,
                    row_start=row_start,
                    row_end=row_end,
                    computed_count=comp_c,
                    computed_sum=comp_s,
                    written_count=c_pred.value,
                    written_count_conf=c_pred.confidence,
                    written_sum=s_pred.value,
                    written_sum_conf=s_pred.confidence,
                    count_status=status,
                    sum_status=status,
                    status=status,
                    written_count_raw=c_pred.raw_text,
                    written_sum_raw=s_pred.raw_text,
                )
            )
            continue

        c_status = _compare_int_field(comp_c, c_pred)
        s_status = _compare_int_field(comp_s, s_pred)
        overall = _combine_statuses((c_status, s_status), computed_nonzero=(comp_c > 0))
        column_checks.append(
            ColumnChecksumResult(
                col_index=col_idx,
                species=sp,
                row_start=row_start,
                row_end=row_end,
                computed_count=comp_c,
                computed_sum=comp_s,
                written_count=c_pred.value,
                written_count_conf=c_pred.confidence,
                written_sum=s_pred.value,
                written_sum_conf=s_pred.confidence,
                count_status=c_status,
                sum_status=s_status,
                status=overall,
                written_count_raw=c_pred.raw_text,
                written_sum_raw=s_pred.raw_text,
            )
        )

    # 2. Extract and decode `page-totals` (4x12)
    pt_bb = load_bounding_boxes(Revision.v2018, FormName.PS4, "page-totals")
    if snap_page_totals:
        aligned_gray = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2GRAY)
        pt_bb, _ = snap_grid(aligned_gray, pt_bb, max_shift=10, col_band_size=3, row_band_size=4)

    other_header_cells = [get_cell(0, c, aligned_rgb, pt_bb) for c in range(3, 12)]
    other_species_preds = decode_other_species_headers(
        other_header_cells,
        priors_path=priors_path,
        prior_alpha=prior_alpha,
        visual_floor=visual_floor,
        sp_sess=sp_sess,
        meta=meta,
    )
    pt_count_preds = decode_checksum_numbers(
        [get_cell(1, c, aligned_rgb, pt_bb) for c in range(12)],
        max_digits=3,
        min_conf=0.30,
        num_sess=num_sess,
        meta=meta,
    )
    pt_sum_preds = decode_checksum_numbers(
        [get_cell(2, c, aligned_rgb, pt_bb) for c in range(12)],
        max_digits=5,
        min_conf=0.30,
        num_sess=num_sess,
        meta=meta,
    )
    pt_avg_preds = decode_checksum_numbers(
        [get_cell(3, c, aligned_rgb, pt_bb) for c in range(12)],
        max_digits=3,
        min_conf=0.30,
        num_sess=num_sess,
        meta=meta,
    )

    page_checks: list[PageTotalResult] = []
    # Skip page-total mismatch flagging only if there are written non-zero columns beyond --max-rows
    skip_page_compare = bool(uncovered_written_cols)

    for c in range(12):
        is_target = c < 3
        if is_target:
            sp = TARGET_SPECIES[c]
            sp_conf = 1.0
        else:
            sp, sp_conf = other_species_preds[c - 3]

        c_pred = pt_count_preds[c]
        s_pred = pt_sum_preds[c]
        a_pred = pt_avg_preds[c]

        if not is_target and not sp and all(p.status == "blank" for p in (c_pred, s_pred, a_pred)):
            continue

        comp_c = page_counts[sp] if sp else 0
        comp_s = page_sums[sp] if sp else 0
        comp_avg = (comp_s / float(comp_c)) if comp_c > 0 else None

        if skip_page_compare:
            c_st = s_st = a_st = overall = "skipped"
        else:
            c_st = _compare_int_field(comp_c, c_pred)
            s_st = _compare_int_field(comp_s, s_pred)
            a_st = _compare_avg_field(comp_c, comp_s, a_pred)
            overall = _combine_statuses((c_st, s_st, a_st), computed_nonzero=(comp_c > 0))

        page_checks.append(
            PageTotalResult(
                col_index=c,
                species=sp,
                species_conf=sp_conf,
                is_target=is_target,
                computed_count=comp_c,
                computed_sum=comp_s,
                computed_avg=comp_avg,
                written_count=c_pred.value,
                written_count_conf=c_pred.confidence,
                written_sum=s_pred.value,
                written_sum_conf=s_pred.confidence,
                written_avg=a_pred.value,
                written_avg_conf=a_pred.confidence,
                count_status=c_st,
                sum_status=s_st,
                avg_status=a_st,
                status=overall,
                written_count_raw=c_pred.raw_text,
                written_sum_raw=s_pred.raw_text,
                written_avg_raw=a_pred.raw_text,
            )
        )

    return ChecksumReport(
        column_checks=column_checks,
        page_checks=page_checks,
        rows_evaluated=n_rows,
        partial_page=partial_page,
    )


def format_checksum_report(report: ChecksumReport) -> str:
    """Format a concise human-readable verification summary for CLI output."""
    lines: list[str] = []
    lines.append(
        f"Checksum Verification ({report.rows_evaluated} sample rows): "
        f"cols {report.matched_columns} match / {report.mismatched_columns} mismatch / "
        f"{report.unreadable_columns} unreadable; "
        f"page totals {report.matched_page_totals} match / {report.mismatched_page_totals} mismatch / "
        f"{report.unreadable_page_totals} unreadable"
    )

    for c in report.column_checks:
        if c.status == "blank":
            continue
        tag = c.status.upper()
        w_cnt = "?" if c.written_count is None else str(c.written_count)
        w_sum = "?" if c.written_sum is None else str(c.written_sum)
        delta_parts: list[str] = []
        if c.count_status == "mismatch" and c.written_count is not None:
            delta_parts.append(f"count Δ={c.computed_count - c.written_count:+d}")
        if c.sum_status == "mismatch" and c.written_sum is not None:
            delta_parts.append(f"sum Δ={c.computed_sum - c.written_sum:+d}")
        extra = f" ({', '.join(delta_parts)})" if delta_parts else ""
        lines.append(
            f"  [col {c.col_index} rows {c.row_start:3d}-{c.row_end:3d} {c.species}] {tag:10s} "
            f"computed={c.computed_count}/{c.computed_sum}  written={w_cnt}/{w_sum}{extra}"
        )

    for p in report.page_checks:
        if p.status == "blank":
            continue
        tag = p.status.upper()
        sp = p.species or f"other#{p.col_index - 2}"
        w_cnt = "?" if p.written_count is None else str(p.written_count)
        w_sum = "?" if p.written_sum is None else str(p.written_sum)
        w_avg = "?" if p.written_avg is None else str(p.written_avg)
        c_avg = f"{p.computed_avg:.1f}" if p.computed_avg is not None else "-"
        lines.append(
            f"  [page total {sp:3s}] {tag:10s} "
            f"computed={p.computed_count}/{p.computed_sum}/{c_avg}  "
            f"written={w_cnt}/{w_sum}/{w_avg}"
        )

    return "\n".join(lines)
