from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import time
from itertools import zip_longest
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from regional_observer_workbook.alignment import (
    SUPPORTED_ALGORITHMS,
    SUPPORTED_MODES,
    align_document,
    build_template_features,
    load_template_features,
    load_template_features_from_file,
    snap_grid,
)
from regional_observer_workbook.camera_calibration import load_calibration
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_bounding_boxes
from regional_observer_workbook.operations import (
    get_cell,
    image_as_grayscale,
)

from checksums import format_checksum_report, verify_ps4_checksums
from free_text import format_free_text_report, ocr_ps4_free_text_fields, ppocrv6_models_available

LOGGER = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
MODELS_DIR = REPO_DIR / "models"
SPECIES_MODEL_PATH = MODELS_DIR / "parseq_tiny_fao_vocab_int8.onnx"
NUMERIC_MODEL_PATH = MODELS_DIR / "parseq_tiny_ar_int8.onnx"
METADATA_PATH = MODELS_DIR / "metadata.json"
DEFAULT_PRIORS_PATH = REPO_DIR / "fao_priors.json"

# Last row is explicitly empty
EXPECTED_RESULTS = """
SKJ,43
SKJ,43
SKJ,44
SKJ,38
YFT,45
YFT,40
YFT,53
YFT,47
SKJ,40
SKJ,41
BET,102
BET,98
FAW,32
MAK,85
,
""".strip()


def _load_metadata() -> dict:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing {METADATA_PATH}. Run `export_models.py` first to generate the INT8 ONNX models."
        )
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def _load_session(model_path: Path) -> ort.InferenceSession:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing {model_path}. Run `export_models.py` first to generate the INT8 ONNX models."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def load_species_priors(
    fao_vocab: list[str],
    priors_path: Path | None = DEFAULT_PRIORS_PATH,
    alpha_override: float | None = None,
    visual_floor_override: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Load smoothed log-prior probabilities aligned to `fao_vocab`.

    Returns `(log_prior, alpha, visual_floor)`. Falls back cleanly to a uniform prior
    (`alpha = 0.0`) if `priors_path` is None or does not exist.
    """
    n = len(fao_vocab)
    uniform_log_prior = np.full(n, -math.log(max(1, n)), dtype=np.float64)

    if priors_path is None or not priors_path.exists():
        alpha = 0.0 if alpha_override is None else float(alpha_override)
        visual_floor = 0.15 if visual_floor_override is None else float(visual_floor_override)
        return uniform_log_prior, alpha, visual_floor

    cfg = json.loads(priors_path.read_text(encoding="utf-8"))
    default_weight = float(cfg.get("default_weight", 1.0))
    if default_weight <= 0.0:
        raise ValueError(f"default_weight must be > 0 for prior smoothing, got {default_weight}")

    raw_weights: dict[str, float] = {
        k.strip().upper(): float(v) for k, v in cfg.get("weights", {}).items()
    }
    weights = np.array(
        [max(default_weight, raw_weights.get(code, default_weight)) for code in fao_vocab],
        dtype=np.float64,
    )
    probs = weights / weights.sum()
    log_prior = np.log(probs)

    alpha = float(cfg.get("alpha", 0.35)) if alpha_override is None else float(alpha_override)
    visual_floor = (
        float(cfg.get("visual_floor", 0.15))
        if visual_floor_override is None
        else float(visual_floor_override)
    )
    return log_prior, alpha, visual_floor


def score_species_logits(
    seq_scores: np.ndarray,
    char_sums: np.ndarray,
    fao_vocab: list[str],
    log_prior: np.ndarray | None = None,
    alpha: float = 0.0,
    visual_floor: float = 0.15,
) -> tuple[str, float]:
    """Decode best closed-vocabulary FAO code with damped log-prior and visual safeguard.

    - Applies `adjusted = seq_scores + alpha * log_prior` for MAP selection and posterior.
    - Guards against prior-inflated confidence on blank or unreadable cells using the
      unweighted per-character geometric visual likelihood `exp(char_sums[best] / 3)`:
      when `visual_geom < visual_floor`, confidence is scaled down proportionally.
    """
    adjusted = seq_scores.astype(np.float64)
    if log_prior is not None and alpha > 0.0:
        adjusted = adjusted + alpha * log_prior

    posteriors = _softmax(adjusted, axis=-1)
    best_idx = int(np.argmax(adjusted))
    posterior = float(posteriors[best_idx])

    if visual_floor > 0.0:
        visual_geom = float(math.exp(float(char_sums[best_idx]) / 3.0))
        gate = min(1.0, visual_geom / visual_floor)
        confidence = posterior * gate
    else:
        confidence = posterior

    return fao_vocab[best_idx], confidence


def _to_parseq_tensor(rgb_img: np.ndarray, img_size: tuple[int, int] = (32, 128)) -> np.ndarray:
    """Resize RGB uint8 image to PARSeq (32x128) using PIL bicubic and normalize to [-1, 1]."""
    h, w = img_size
    pil = Image.fromarray(rgb_img).resize((w, h), Image.Resampling.BICUBIC)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.transpose(arr, (2, 0, 1))  # [C, H, W]


def _preprocess_species_cell(cell_rgb: np.ndarray) -> tuple[np.ndarray, bool]:
    """Mask the pre-printed top-left row number, check for ink via CC filter, and trim borders.

    Returns `(trimmed_rgb, has_valid_strokes)` so blank/noisy species cells (including
    phone-camera sensor grain on empty paper) are rejected pre-OCR rather than forcing a
    closed-vocabulary hallucination.
    """
    arr = cell_rgb.copy()
    h, w = arr.shape[:2]
    bg = int(np.percentile(arr, 92))
    arr[: int(h * 0.44), : int(w * 0.23)] = bg
    _, has_ink = preprocess_numeric_cell(arr)
    trimmed = arr[3 : max(4, h - 3), 3 : max(4, w - 3)]
    return trimmed, has_ink


def preprocess_numeric_cell(cell_rgb: np.ndarray, pad: int = 4) -> tuple[np.ndarray, bool]:
    """Connected-component stroke filter + non-destructive tight crop for numeric cells.

    Uses a background-relative ink mask (`gray < min(210, bg - 45)`) to filter out
    paper halftone texture, dust specks, horizontal dashes, full-height diagonal
    strike-through lines, faint smudges, and short border-intrusion marks before OCR.
    Crops non-destructively around surviving strokes (preserving broken pieces of real
    digits like '8') while enforcing a minimum crop height of 65% of inner cell height
    so small marks are never vertically zoomed into fake digits.

    Returns `(cropped_rgb, has_valid_strokes)`.
    """
    h, w = cell_rgb.shape[:2]
    # Scale-adaptive border trim (~10% top, ~8% bottom, ~5% left/right)
    ty = max(3, int(round(h * 0.10)))
    by = max(3, int(round(h * 0.08)))
    lx = max(4, int(round(w * 0.05)))
    rx = max(4, int(round(w * 0.05)))
    inner = cell_rgb[ty : max(ty + 4, h - by), lx : max(lx + 4, w - rx)]
    ih, iw = inner.shape[:2]

    gray = cv2.cvtColor(inner, cv2.COLOR_RGB2GRAY)
    bg = float(np.percentile(gray, 90))
    ink_thresh = min(210.0, bg - 45.0)
    mask = (gray < ink_thresh).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # Scale minimum stroke area with cell height^2 across scan DPIs
    min_area = max(14, int(round((ih / 32.0) ** 2 * 16)))
    kept_boxes: list[tuple[int, int, int, int, float]] = []

    for k in range(1, n_lbl):
        x, y, cw, ch, area = [int(v) for v in stats[k]]
        h_ratio = ch / max(1, ih)
        aspect = cw / max(1, ch)
        fill_ratio = area / max(1, cw * ch)
        touches_top = y <= 1
        touches_bot = y + ch >= ih - 2
        touches_edge = touches_top or touches_bot or x <= 1 or (x + cw >= iw - 2)

        # 1. Tiny dust specks and paper halftone texture
        if area < min_area or h_ratio < 0.28:
            continue
        # 2. Wide, flat horizontal dashes through unused cells
        if aspect > 2.5 and h_ratio < 0.35:
            continue
        # 3. Thin diagonal/vertical strike-through lines spanning top-to-bottom
        if touches_top and touches_bot and h_ratio >= 0.92 and fill_ratio < 0.30:
            continue
        # 4. Faint low-contrast smudges / bleed-through
        peak_contrast = bg - float(gray[labels == k].min())
        if peak_contrast < 90.0:
            continue
        # 5. Short border-intrusion blobs (e.g. ink bleeding from an adjacent cell)
        if touches_edge and h_ratio < 0.35:
            continue

        kept_boxes.append((x, y, x + cw, y + ch, h_ratio))

    if not kept_boxes:
        return inner, False

    # Require at least one digit-height stroke (>= 38% of inner cell height)
    if max(b[4] for b in kept_boxes) < 0.38:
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


def species_inference(
    species_code_images: list[np.ndarray],
    priors_path: Path | None = DEFAULT_PRIORS_PATH,
    prior_alpha: float | None = None,
    visual_floor: float | None = None,
) -> list[tuple[str, float]]:
    """Run closed-vocabulary FAO species code recognition with PARSeq-tiny INT8 ONNX."""
    meta = _load_metadata()
    fao_vocab: list[str] = meta["fao_vocab"]
    img_size = tuple(meta["img_size"])
    log_prior, alpha, v_floor = load_species_priors(
        fao_vocab,
        priors_path=priors_path,
        alpha_override=prior_alpha,
        visual_floor_override=visual_floor,
    )

    LOGGER.info(
        "Loading PARSeq-tiny INT8 FAO species code model (ONNXRuntime CPU; "
        f"prior_alpha={alpha:.2f}, visual_floor={v_floor:.2f})..."
    )
    sess = _load_session(SPECIES_MODEL_PATH)

    LOGGER.info("Performing species code inference")
    results: list[tuple[str, float]] = []
    for cell in species_code_images:
        cleaned, has_ink = _preprocess_species_cell(cell)
        if not has_ink:
            results.append(("", 0.0))
            continue
        x = _to_parseq_tensor(cleaned, img_size)[None, ...]  # [1, 3, 32, 128]
        seq_scores, char_sums = sess.run(None, {"image": x})
        results.append(
            score_species_logits(
                seq_scores,
                char_sums,
                fao_vocab,
                log_prior=log_prior,
                alpha=alpha,
                visual_floor=v_floor,
            )
        )
    return results


def length_inference(length_images: list[np.ndarray]) -> list[tuple[int, float]]:
    """Run numeric length recognition with PARSeq-tiny INT8 ONNX."""
    meta = _load_metadata()
    itos: list[str] = meta["itos"]
    eos_id = int(meta["eos_id"])
    img_size = tuple(meta["img_size"])

    LOGGER.info("Loading PARSeq-tiny INT8 numeric recognition model (ONNXRuntime CPU)...")
    sess = _load_session(NUMERIC_MODEL_PATH)

    LOGGER.info("Performing length inference")
    results: list[tuple[int, float]] = [(0, 0.0)] * len(length_images)
    active_indices: list[int] = []
    active_tensors: list[np.ndarray] = []

    for i, cell in enumerate(length_images):
        cropped, has_ink = preprocess_numeric_cell(cell, pad=4)
        if has_ink:
            active_indices.append(i)
            active_tensors.append(_to_parseq_tensor(cropped, img_size))

    if not active_tensors:
        return results

    batch = np.stack(active_tensors, axis=0)  # [B_active, 3, 32, 128]
    logits = sess.run(None, {"images": batch})[0]  # [B_active, max_len+1, V]
    probs = _softmax(logits, axis=-1)

    for b_idx, orig_idx in enumerate(active_indices):
        step_ids = np.argmax(probs[b_idx], axis=-1)
        chars: list[str] = []
        char_probs: list[float] = []
        for step, tok_id in enumerate(step_ids):
            tid = int(tok_id)
            if tid == eos_id:
                break
            chars.append(itos[tid])
            char_probs.append(float(probs[b_idx, step, tid]))

        raw_text = "".join(chars)
        cleaned = raw_text.strip().rstrip(". ")
        if re.fullmatch(r"\d{1,3}", cleaned):
            # Joint probability across all recognized characters
            confidence = (
                float(math.exp(sum(math.log(max(p, 1e-12)) for p in char_probs)))
                if char_probs
                else 0.0
            )
            results[orig_idx] = (int(cleaned), confidence)
        else:
            LOGGER.info(f"Skipping non-numeric length prediction '{raw_text}'")
            results[orig_idx] = (0, 0.0)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PS-4 form OCR demo (PARSeq-tiny INT8 ONNX).")
    parser.add_argument(
        "--input",
        type=Path,
        default=REPO_DIR / "clc_test_scan.png",
        help="Path to input PS-4 scan image (default: clc_test_scan.png).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_DIR / "output.csv",
        help="Path to output CSV file (default: output.csv).",
    )
    parser.add_argument(
        "--align",
        choices=SUPPORTED_ALGORITHMS,
        default="orb",
        help="Form alignment algorithm: full-scale 'orb' (1500 kps) or half-scale 'brisk' (2000 kps).",
    )
    parser.add_argument(
        "--mode",
        choices=SUPPORTED_MODES,
        default="scanner",
        help="Registration mode: 'scanner' (flatbed), 'camera' (phone photo quad+shadow+BRISK), or 'auto'.",
    )
    parser.add_argument(
        "--camera-cal",
        type=Path,
        default=None,
        help="Optional camera calibration JSON for lens undistortion.",
    )
    parser.add_argument(
        "--snap-grid",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Locally snap PS-4 table grid lines after alignment (defaults ON for camera mode, OFF for scanner).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=15,
        help="Number of PS-4 sample rows to process (1..120, default: 15).",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=None,
        help="Optional directory to save intermediate alignment/grid debug PNGs.",
    )
    parser.add_argument(
        "--template-features",
        type=Path,
        default=None,
        help="Optional external template features JSON (defaults to packaged regional-observer-workbook features).",
    )
    parser.add_argument(
        "--no-precomputed-features",
        action="store_true",
        help="Compute template features on the fly instead of loading packaged precomputed features.",
    )
    parser.add_argument(
        "--priors",
        type=Path,
        default=DEFAULT_PRIORS_PATH,
        help="Path to JSON species frequency weights (default: fao_priors.json).",
    )
    parser.add_argument(
        "--prior-alpha",
        type=float,
        default=None,
        help="Override log-prior damping weight alpha (0.0 disables priors).",
    )
    parser.add_argument(
        "--visual-floor",
        type=float,
        default=None,
        help="Override visual geometric-mean confidence floor for blank/smudge gating.",
    )
    parser.add_argument(
        "--no-priors",
        action="store_true",
        help="Disable smoothed species priors (use uniform closed-vocabulary scoring).",
    )
    parser.add_argument(
        "--verify-checksums",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="OCR column/page checksums to cross-check sample rows (verification only, not written to CSV).",
    )
    parser.add_argument(
        "--free-text",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="OCR PS-4 header & sampling protocol comment fields via PP-OCRv6_tiny ONNX (logged, not written to CSV).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    bbox_grid = load_bounding_boxes(
        revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
    )
    scan_image = image_as_grayscale(cv2.imread(str(args.input)))
    if scan_image is None:
        raise ValueError(f"Unable to load scan image: {args.input}")

    if args.no_precomputed_features:
        bundle = build_template_features(
            algorithms=(args.align,), revision=Revision.v2018, form_name=FormName.PS4
        )
    elif args.template_features is not None:
        bundle = load_template_features_from_file(args.template_features)
    else:
        bundle = load_template_features(revision=Revision.v2018, form_name=FormName.PS4)

    calibration = load_calibration(args.camera_cal) if args.camera_cal else None
    t_align = time.perf_counter()
    align_result = align_document(
        scan_image,
        bundle.algorithms[args.align],
        mode=args.mode,
        calibration=calibration,
        keep_percent=0.2,
        debug_dir=args.debug_dir,
    )
    align_ms = (time.perf_counter() - t_align) * 1000.0

    use_snap = (
        args.snap_grid
        if args.snap_grid is not None
        else (align_result.diagnostics.get("mode") == "camera")
    )
    if use_snap:
        bbox_grid, _ = snap_grid(
            align_result.aligned_gray, bbox_grid, debug_dir=args.debug_dir
        )

    aligned_rgb = cv2.cvtColor(align_result.aligned_gray, cv2.COLOR_GRAY2RGB)

    species_code_images: list[np.ndarray] = []
    length_images: list[np.ndarray] = []
    rows_per_pair = int(bbox_grid.shape[0])
    total_available = rows_per_pair * (int(bbox_grid.shape[1]) // 2)
    max_row = max(1, min(total_available, int(args.max_rows)))
    for idx in range(max_row):
        pair_idx = idx // rows_per_pair
        grid_row = idx % rows_per_pair
        species_code_images.append(get_cell(grid_row, pair_idx * 2, aligned_rgb, bbox_grid))
        length_images.append(get_cell(grid_row, pair_idx * 2 + 1, aligned_rgb, bbox_grid))

    LOGGER.info(
        f"Loaded {len(species_code_images)} rows "
        f"(mode={align_result.diagnostics.get('mode')}, aligned in {align_ms:.0f} ms)"
    )

    priors_path = None if args.no_priors else args.priors
    prior_alpha = 0.0 if args.no_priors else args.prior_alpha

    t_inf = time.perf_counter()
    species_results = species_inference(
        species_code_images,
        priors_path=priors_path,
        prior_alpha=prior_alpha,
        visual_floor=args.visual_floor,
    )
    length_results = length_inference(length_images)
    LOGGER.info(
        f"Completed OCR inference for {max_row} rows in {(time.perf_counter() - t_inf)*1000:.0f} ms "
        f"(align {align_ms:.0f} ms, total {(time.perf_counter() - t_start)*1000:.0f} ms)"
    )

    with open(args.output, "w", newline="") as csvfile:
        resultswriter = csv.writer(csvfile)
        for (species_code, species_conf), (length, length_conf) in zip_longest(
            species_results, length_results, fillvalue=(None, 0.0)
        ):
            resultswriter.writerow(
                [species_code, f"{species_conf:.4f}", length, f"{length_conf:.4f}"]
            )

    if args.verify_checksums:
        sample_pairs = [
            (sp, ln)
            for (sp, _), (ln, _) in zip_longest(
                species_results, length_results, fillvalue=("", 0)
            )
        ]
        report = verify_ps4_checksums(
            aligned_rgb,
            sample_pairs,
            snap_page_totals=use_snap,
            priors_path=priors_path,
            prior_alpha=prior_alpha,
            visual_floor=args.visual_floor,
        )
        summary_text = format_checksum_report(report)
        if report.has_mismatches:
            LOGGER.warning("\n%s", summary_text)
        else:
            LOGGER.info("\n%s", summary_text)

    if args.free_text:
        if ppocrv6_models_available():
            t_ft = time.perf_counter()
            ft_results = ocr_ps4_free_text_fields(aligned_rgb, is_rgb=True)
            ft_ms = (time.perf_counter() - t_ft) * 1000.0
            LOGGER.info("\n%s (%.0f ms)", format_free_text_report(ft_results), ft_ms)
        else:
            LOGGER.info(
                "Skipping free-text OCR (PP-OCRv6_tiny models not found; run `.venv/bin/python free_text.py --download`)."
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
