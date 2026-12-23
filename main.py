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
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load, load_bounding_boxes
from regional_observer_workbook.operations import (
    align_to_original,
    get_cell,
    image_as_grayscale,
)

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


def _preprocess_species_cell(cell_rgb: np.ndarray) -> np.ndarray:
    """Mask the pre-printed top-left row number and trim outer cell borders."""
    arr = cell_rgb.copy()
    h, w = arr.shape[:2]
    bg = int(np.percentile(arr, 92))
    arr[: int(h * 0.44), : int(w * 0.23)] = bg
    return arr[3 : max(4, h - 3), 3 : max(4, w - 3)]


def _preprocess_numeric_cell(cell_rgb: np.ndarray, pad: int = 4) -> tuple[np.ndarray, bool]:
    """Trim box borders and tightly crop around handwritten ink strokes.

    PARSeq was pre-trained on tight text bounding boxes; removing wide empty side margins
    eliminates trailing-zero hallucinations on 2-digit numbers.
    Returns `(cropped_rgb, has_ink)`.
    """
    h, w = cell_rgb.shape[:2]
    trimmed = cell_rgb[4 : max(5, h - 3), 5 : max(6, w - 5)]
    gray = cv2.cvtColor(trimmed, cv2.COLOR_RGB2GRAY)
    bg = int(np.percentile(gray, 92))
    ys, xs = np.where(gray < max(40, bg - 35))
    if len(xs) < 10:
        return trimmed, False
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(trimmed.shape[0], int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(trimmed.shape[1], int(xs.max()) + pad + 1)
    return trimmed[y0:y1, x0:x1], True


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
        cleaned = _preprocess_species_cell(cell)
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
    tensors = []
    has_ink_flags = []
    for cell in length_images:
        cropped, has_ink = _preprocess_numeric_cell(cell, pad=4)
        has_ink_flags.append(has_ink)
        tensors.append(_to_parseq_tensor(cropped, img_size))

    batch = np.stack(tensors, axis=0)  # [B, 3, 32, 128]
    logits = sess.run(None, {"images": batch})[0]  # [B, max_len+1, V]
    probs = _softmax(logits, axis=-1)

    results: list[tuple[int, float]] = []
    for i in range(len(length_images)):
        if not has_ink_flags[i]:
            results.append((0, 0.0))
            continue

        step_ids = np.argmax(probs[i], axis=-1)
        chars: list[str] = []
        char_probs: list[float] = []
        for step, tok_id in enumerate(step_ids):
            tid = int(tok_id)
            if tid == eos_id:
                break
            chars.append(itos[tid])
            char_probs.append(float(probs[i, step, tid]))

        raw_text = "".join(chars)
        cleaned = re.sub(r"\s+", "", raw_text.strip().strip("\"'`.,-!?;: "))
        try:
            length_value = int(float(cleaned))
            # Joint probability across all recognized characters
            confidence = (
                float(math.exp(sum(math.log(max(p, 1e-12)) for p in char_probs)))
                if char_probs
                else 0.0
            )
            results.append((length_value, confidence))
        except ValueError:
            LOGGER.warning(f"Unable to convert recognized length '{raw_text}' to integer")
            results.append((0, 0.0))
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PS-4 form OCR demo (PARSeq-tiny INT8 ONNX).")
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.perf_counter()
    original = load(revision=Revision.v2018, form_name=FormName.PS4)
    bbox_grid = load_bounding_boxes(
        revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
    )
    scan_image = image_as_grayscale(cv2.imread("clc_test_scan.png"))
    if scan_image is None:
        raise ValueError("Unable to load sample image")

    scan_image = align_to_original(
        scan_image,
        original,
        max_features=1500,
        keep_percent=0.2,
    )
    scan_image = cv2.cvtColor(scan_image, cv2.COLOR_GRAY2RGB)

    species_code_images: list[np.ndarray] = []
    length_images: list[np.ndarray] = []
    max_row = 15
    for i in range(max_row):
        species_code_images.append(get_cell(i, 0, scan_image, bbox_grid))
        length_images.append(get_cell(i, 1, scan_image, bbox_grid))

    LOGGER.info(f"Loaded {len(species_code_images)} rows from the first column")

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
        f"(total {(time.perf_counter() - t_start)*1000:.0f} ms)"
    )

    with open("output.csv", "w", newline="") as csvfile:
        resultswriter = csv.writer(csvfile)
        for (species_code, species_conf), (length, length_conf) in zip_longest(
            species_results, length_results, fillvalue=(None, 0.0)
        ):
            resultswriter.writerow(
                [species_code, f"{species_conf:.4f}", length, f"{length_conf:.4f}"]
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
