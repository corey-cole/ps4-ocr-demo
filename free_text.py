"""PS-4 free-text & multiline handwriting OCR using PaddlePaddle PP-OCRv6_tiny ONNX.

Runs pure ONNXRuntime + OpenCV (zero `paddleocr`, `paddlex`, `pyclipper`, or PyTorch
runtime dependency) on the PS-4 Rev. 2018 free-text fields packaged in
`regional-observer-workbook>=1.0.0`:
  - `observer-name`
  - `vessel-name`
  - `trip-id`
  - `page`
  - `sampling-protocol-comments` (multiline)

Models (Apache 2.0, Hugging Face `PaddlePaddle/PP-OCRv6_tiny_{det,rec}_onnx`):
  - `models/ppocrv6_tiny_det.onnx` (~1.78 MB FP32): DBNet text-line detector
  - `models/ppocrv6_tiny_rec.onnx` (~4.46 MB FP32): CTC text-line recognizer
  - `models/ppocrv6_dict.json`     (~55 KB):        6,906-token character dictionary
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import onnxruntime as ort
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_named_fields
from regional_observer_workbook.operations import get_field

LOGGER = logging.getLogger(__name__)

REPO_DIR = Path(__file__).resolve().parent
MODELS_DIR = REPO_DIR / "models"

PPOCR_DET_FILENAME = "ppocrv6_tiny_det.onnx"
PPOCR_REC_FILENAME = "ppocrv6_tiny_rec.onnx"
PPOCR_DICT_FILENAME = "ppocrv6_dict.json"

PPOCR_DET_MODEL_PATH = MODELS_DIR / PPOCR_DET_FILENAME
PPOCR_REC_MODEL_PATH = MODELS_DIR / PPOCR_REC_FILENAME
PPOCR_DICT_PATH = MODELS_DIR / PPOCR_DICT_FILENAME

HF_DET_ONNX_URL = (
    "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_det_onnx/resolve/main/inference.onnx"
)
HF_REC_ONNX_URL = (
    "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.onnx"
)
HF_REC_YML_URL = (
    "https://huggingface.co/PaddlePaddle/PP-OCRv6_tiny_rec_onnx/resolve/main/inference.yml"
)

_PADDLEX_CACHE = Path.home() / ".paddlex" / "official_models"

_DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
_DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

# Ordered PS-4 free-text fields: (region_name, attr_name, display_label, multiline)
FREE_TEXT_FIELD_SPECS: tuple[tuple[str, str, str, bool], ...] = (
    ("observer-name", "observer_name", "Observer Name", False),
    ("vessel-name", "vessel_name", "Vessel Name", False),
    ("trip-id", "trip_id", "Trip ID", False),
    ("page", "page", "Page", False),
    (
        "sampling-protocol-comments",
        "sampling_protocol_comments",
        "Sampling Protocol Comments",
        True,
    ),
)


@dataclass(frozen=True)
class DetectedLine:
    """Single recognized text line/segment inside a free-text field."""

    text: str
    confidence: float
    box: tuple[int, int, int, int]  # (x0, y0, x1, y1) inside field crop


@dataclass(frozen=True)
class FreeTextFieldResult:
    """OCR result for one PS-4 free-text field."""

    name: str
    label: str
    text: str
    confidence: float
    multiline: bool
    bbox: list[int]
    lines: list[DetectedLine] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Model Download / Dictionary Extraction (Apache 2.0, stdlib-only)
# ---------------------------------------------------------------------------


def parse_ppocr_dict_from_yml(yml_text: str) -> list[str]:
    """Parse PaddleOCR `character_dict` from `inference.yml` without requiring PyYAML."""
    chars: list[str] = ["<blank>"]
    in_dict = False
    for line in yml_text.splitlines():
        if line.strip().startswith("character_dict:"):
            in_dict = True
            continue
        if in_dict:
            if line.startswith("  - "):
                val = line[4:]
                if len(val) >= 2 and (
                    (val[0] == "'" and val[-1] == "'") or (val[0] == '"' and val[-1] == '"')
                ):
                    val = val[1:-1].replace("''", "'")
                chars.append(val)
            elif not line.startswith(" "):
                break
    # PP-OCRv6_tiny_rec uses `use_space_char=True` (appends trailing space at index 6905)
    chars.append(" ")
    return chars


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading %s -> %s", url, dest)
    req = urllib.request.Request(url, headers={"User-Agent": "ps4-ocr-demo/ppocrv6"})
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)


def ppocrv6_models_available(models_dir: Path = MODELS_DIR) -> bool:
    return (
        (models_dir / PPOCR_DET_FILENAME).exists()
        and (models_dir / PPOCR_REC_FILENAME).exists()
        and (models_dir / PPOCR_DICT_FILENAME).exists()
    )


def ensure_ppocrv6_models(models_dir: Path = MODELS_DIR, *, force: bool = False) -> tuple[Path, Path, Path]:
    """Ensure PP-OCRv6_tiny ONNX models and character dict exist under `models_dir`.

    Reuses local `~/.paddlex/official_models/PP-OCRv6_tiny_{det,rec}_onnx` cache when
    present; otherwise downloads the Apache 2.0 ONNX files directly from Hugging Face.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    det_dst = models_dir / PPOCR_DET_FILENAME
    rec_dst = models_dir / PPOCR_REC_FILENAME
    dict_dst = models_dir / PPOCR_DICT_FILENAME

    local_det = _PADDLEX_CACHE / "PP-OCRv6_tiny_det_onnx" / "inference.onnx"
    local_rec = _PADDLEX_CACHE / "PP-OCRv6_tiny_rec_onnx" / "inference.onnx"
    local_yml = _PADDLEX_CACHE / "PP-OCRv6_tiny_rec_onnx" / "inference.yml"

    if force or not det_dst.exists():
        if local_det.exists():
            shutil.copy2(local_det, det_dst)
            LOGGER.info("Copied %s from local PaddleX cache -> %s", local_det.name, det_dst)
        else:
            _download_file(HF_DET_ONNX_URL, det_dst)

    if force or not rec_dst.exists():
        if local_rec.exists():
            shutil.copy2(local_rec, rec_dst)
            LOGGER.info("Copied %s from local PaddleX cache -> %s", local_rec.name, rec_dst)
        else:
            _download_file(HF_REC_ONNX_URL, rec_dst)

    if force or not dict_dst.exists():
        if local_yml.exists():
            yml_text = local_yml.read_text(encoding="utf-8")
        else:
            req = urllib.request.Request(HF_REC_YML_URL, headers={"User-Agent": "ps4-ocr-demo/ppocrv6"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                yml_text = resp.read().decode("utf-8")
        chars = parse_ppocr_dict_from_yml(yml_text)
        payload = {
            "model": "PaddlePaddle/PP-OCRv6_tiny_rec_onnx",
            "license": "Apache-2.0",
            "vocab_size": len(chars),
            "chars": chars,
        }
        dict_dst.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        LOGGER.info("Wrote PP-OCRv6 character dictionary (%d tokens) -> %s", len(chars), dict_dst)

    return det_dst, rec_dst, dict_dst


def load_ppocrv6_sessions(
    models_dir: Path = MODELS_DIR,
) -> tuple[ort.InferenceSession, ort.InferenceSession, list[str]]:
    """Load PP-OCRv6_tiny `det` and `rec` ONNXRuntime CPU sessions + character list."""
    det_path = models_dir / PPOCR_DET_FILENAME
    rec_path = models_dir / PPOCR_REC_FILENAME
    dict_path = models_dir / PPOCR_DICT_FILENAME
    if not ppocrv6_models_available(models_dir):
        raise FileNotFoundError(
            f"Missing PP-OCRv6_tiny artifacts in {models_dir}. "
            "Run `.venv/bin/python free_text.py --download` (or `export_models.py`)."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    det_sess = ort.InferenceSession(str(det_path), sess_options=opts, providers=["CPUExecutionProvider"])
    rec_sess = ort.InferenceSession(str(rec_path), sess_options=opts, providers=["CPUExecutionProvider"])
    chars: list[str] = json.loads(dict_path.read_text(encoding="utf-8"))["chars"]
    return det_sess, rec_sess, chars


# ---------------------------------------------------------------------------
# Pure ONNXRuntime + OpenCV DBNet Detection & ASCII-Constrained CTC Decoding
# ---------------------------------------------------------------------------


def _build_ascii_allowed_indices(chars: Sequence[str]) -> np.ndarray:
    """Return token indices for CTC blank (0) + printable ASCII characters (0x20..0x7E)."""
    allowed = [0]
    for i in range(1, len(chars)):
        ch = chars[i]
        if len(ch) == 1 and 0x20 <= ord(ch) <= 0x7E:
            allowed.append(i)
    return np.array(allowed, dtype=np.int64)


_DIGIT_HOMOGLYPHS: dict[str, str] = {
    "O": "0",
    "o": "0",
    "I": "1",
    "i": "1",
    "l": "1",
    "|": "1",
    "Z": "2",
    "z": "2",
    "S": "5",
    "s": "5",
}


def _normalize_page_digits(raw: str) -> str:
    return "".join(_DIGIT_HOMOGLYPHS.get(c, c) for c in raw if c.isdigit() or c in _DIGIT_HOMOGLYPHS)


def _group_boxes_into_reading_order(
    boxes: Sequence[tuple[int, int, int, int, float]],
) -> list[list[tuple[int, int, int, int, float]]]:
    """Group detected `(x0, y0, x1, y1, score)` boxes into visual lines in reading order.

    Boxes whose vertical centers overlap within half the smaller box height belong to the
    same horizontal line and are sorted left-to-right; lines are sorted top-to-bottom.
    """
    if not boxes:
        return []
    # Sort initially by vertical center, then left edge
    ordered = sorted(boxes, key=lambda b: (0.5 * (b[1] + b[3]), b[0]))
    lines: list[list[tuple[int, int, int, int, float]]] = []
    line_y_ranges: list[tuple[float, float]] = []  # (mean_cy, mean_h)

    for box in ordered:
        x0, y0, x1, y1, _ = box
        cy = 0.5 * (y0 + y1)
        bh = max(1.0, float(y1 - y0))

        placed = False
        for li, (l_cy, l_h) in enumerate(line_y_ranges):
            tol = 0.55 * min(bh, l_h)
            if abs(cy - l_cy) <= tol:
                lines[li].append(box)
                cys = [0.5 * (b[1] + b[3]) for b in lines[li]]
                hs = [float(b[3] - b[1]) for b in lines[li]]
                line_y_ranges[li] = (float(np.mean(cys)), float(np.mean(hs)))
                placed = True
                break
        if not placed:
            lines.append([box])
            line_y_ranges.append((cy, bh))

    # Sort lines top-to-bottom and tokens left-to-right within each line
    paired = sorted(zip(line_y_ranges, lines), key=lambda item: item[0][0])
    return [sorted(line, key=lambda b: b[0]) for _, line in paired]


def detect_text_boxes(
    bgr: np.ndarray,
    det_sess: ort.InferenceSession,
    *,
    thresh: float = 0.2,
    box_thresh: float = 0.4,
    unclip_ratio: float = 1.4,
    max_side: int = 960,
) -> list[list[tuple[int, int, int, int, float]]]:
    """Run PP-OCRv6_tiny DBNet detection and return boxes grouped into reading-order lines."""
    h, w = bgr.shape[:2]
    if h < 6 or w < 6:
        return []

    # Ensure short single-line header crops (< 64 px tall) are upscaled rather than
    # squashed down to 32 px, while capping large images at `max_side`.
    if h < 64:
        scale = min(float(max_side) / float(max(h, w)), 64.0 / float(h))
    else:
        scale = min(1.0, float(max_side) / float(max(h, w)))
    rh = max(32, int(math.ceil(h * scale / 32.0)) * 32)
    rw = max(32, int(math.ceil(w * scale / 32.0)) * 32)
    resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)

    x = ((resized.astype(np.float32) / 255.0) - _DET_MEAN) / _DET_STD
    x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None, ...])
    prob_map = det_sess.run(None, {"x": x})[0][0, 0]  # [rh, rw]

    bitmap = (prob_map > thresh).astype(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes: list[tuple[int, int, int, int, float]] = []
    sx = float(w) / float(rw)
    sy = float(h) / float(rh)

    for cnt in contours:
        if len(cnt) < 4:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 3 or bh < 3:
            continue
        poly_mask = np.zeros((bh, bw), dtype=np.uint8)
        shifted = cnt.copy()
        shifted[:, 0, 0] -= bx
        shifted[:, 0, 1] -= by
        cv2.fillPoly(poly_mask, [shifted], 1)
        score = float(cv2.mean(prob_map[by : by + bh, bx : bx + bw], mask=poly_mask)[0])
        if score < box_thresh:
            continue

        area = max(1.0, float(cv2.contourArea(cnt)))
        peri = max(1.0, float(cv2.arcLength(cnt, True)))
        dist = area * unclip_ratio / peri
        x0 = max(0, int(round((bx - dist) * sx)))
        y0 = max(0, int(round((by - dist) * sy)))
        x1 = min(w, int(round((bx + bw + dist) * sx)))
        y1 = min(h, int(round((by + bh + dist) * sy)))
        if (x1 - x0) >= 6 and (y1 - y0) >= 6:
            raw_boxes.append((x0, y0, x1, y1, score))

    return _group_boxes_into_reading_order(raw_boxes)


def recognize_crop_ctc(
    crop_bgr: np.ndarray,
    rec_sess: ort.InferenceSession,
    chars: Sequence[str],
    *,
    ascii_only: bool = True,
    allowed_indices: np.ndarray | None = None,
) -> tuple[str, float]:
    """Recognize a single horizontal text-line crop with PP-OCRv6_tiny_rec (CTC greedy)."""
    ch, cw = crop_bgr.shape[:2]
    if ch < 2 or cw < 2:
        return "", 0.0

    # Give very narrow single-character crops (e.g. '1') breathing room on left/right
    if cw < 24:
        pad_x = max(4, (24 - cw) // 2)
        crop_bgr = cv2.copyMakeBorder(crop_bgr, 2, 2, pad_x, pad_x, cv2.BORDER_REPLICATE)
        ch, cw = crop_bgr.shape[:2]

    rec_h = 48
    rec_w = max(8, min(3200, int(math.ceil(cw * (rec_h / float(ch))))))
    # Match PaddleOCR RecResizeImg: zero-pad narrow crops in [-1, 1] space so single-char
    # detections (e.g. "1") have sufficient horizontal receptive field for CTC decoding.
    pad_w = max(rec_w, 160)
    resized = cv2.resize(crop_bgr, (rec_w, rec_h), interpolation=cv2.INTER_LINEAR)
    norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    if pad_w > rec_w:
        padded = np.zeros((rec_h, pad_w, 3), dtype=np.float32)
        padded[:, :rec_w, :] = norm
        norm = padded
    rx = np.ascontiguousarray(np.transpose(norm, (2, 0, 1))[None, ...])

    probs_all = rec_sess.run(None, {"x": rx})[0][0]  # [T, 6906] (already softmaxed)

    if ascii_only:
        if allowed_indices is None:
            allowed_indices = _build_ascii_allowed_indices(chars)
        sub_probs = probs_all[:, allowed_indices]
        sub_ids = np.argmax(sub_probs, axis=-1)
        step_ids = allowed_indices[sub_ids]
        step_probs = sub_probs[np.arange(sub_probs.shape[0]), sub_ids]
    else:
        step_ids = np.argmax(probs_all, axis=-1)
        step_probs = probs_all[np.arange(probs_all.shape[0]), step_ids]

    out_chars: list[str] = []
    char_probs: list[float] = []
    prev_id = -1
    for tid_val, prob_val in zip(step_ids, step_probs):
        tid = int(tid_val)
        if tid != 0 and tid != prev_id:
            if tid < len(chars):
                out_chars.append(chars[tid])
                char_probs.append(float(prob_val))
        prev_id = tid

    text = "".join(out_chars).strip()
    conf = float(np.mean(char_probs)) if char_probs else 0.0
    return text, conf


def _has_handwriting_ink(bgr: np.ndarray, *, min_dark_pixels: int = 12) -> bool:
    """Fast background-relative ink check so empty free-text boxes skip ONNX cleanly."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    if gray.size == 0:
        return False
    bg = float(np.percentile(gray, 90))
    ink_thresh = min(200.0, bg - 45.0)
    dark_mask = gray < ink_thresh
    if int(dark_mask.sum()) < min_dark_pixels:
        return False
    return (bg - float(gray.min())) >= 70.0


def ocr_multiline_bgr(
    bgr: np.ndarray,
    *,
    det_sess: ort.InferenceSession | None = None,
    rec_sess: ort.InferenceSession | None = None,
    chars: Sequence[str] | None = None,
    ascii_only: bool = True,
    digits_only: bool = False,
    models_dir: Path = MODELS_DIR,
) -> tuple[str, float, list[DetectedLine]]:
    """Detect and recognize multiline handwritten/printed text in a BGR image."""
    if det_sess is None or rec_sess is None or chars is None:
        det_sess, rec_sess, chars = load_ppocrv6_sessions(models_dir)

    if not _has_handwriting_ink(bgr):
        return "", 0.0, []

    allowed = _build_ascii_allowed_indices(chars) if (ascii_only or digits_only) else None
    eff_ascii = ascii_only or digits_only

    grouped = detect_text_boxes(bgr, det_sess)
    if not grouped:
        # Fallback for very narrow single-character/single-line crops that DBNet may miss
        h, w = bgr.shape[:2]
        if h <= 64:
            txt, conf = recognize_crop_ctc(
                bgr, rec_sess, chars, ascii_only=eff_ascii, allowed_indices=allowed
            )
            if digits_only:
                txt = _normalize_page_digits(txt)
            if txt and conf >= 0.35:
                return txt, conf, [DetectedLine(txt, conf, (0, 0, w, h))]
        return "", 0.0, []

    line_texts: list[str] = []
    all_lines: list[DetectedLine] = []
    confs: list[float] = []

    for line_boxes in grouped:
        seg_texts: list[str] = []
        seg_confs: list[float] = []
        for x0, y0, x1, y1, _ in line_boxes:
            txt, conf = recognize_crop_ctc(
                bgr[y0:y1, x0:x1],
                rec_sess,
                chars,
                ascii_only=eff_ascii,
                allowed_indices=allowed,
            )
            if digits_only:
                txt = _normalize_page_digits(txt)
            if txt:
                seg_texts.append(txt)
                seg_confs.append(conf)
                all_lines.append(DetectedLine(txt, conf, (x0, y0, x1, y1)))
        if seg_texts:
            line_texts.append(" ".join(seg_texts))
            confs.extend(seg_confs)

    full_text = "\n".join(line_texts)
    mean_conf = float(np.mean(confs)) if confs else 0.0
    return full_text, mean_conf, all_lines


# ---------------------------------------------------------------------------
# PS-4 Free-Text Field Extraction & Pre-Printed Label Masking
# ---------------------------------------------------------------------------


def _prep_ps4_field_crop(field_bgr: np.ndarray, field_name: str) -> np.ndarray:
    """Strip outer box borders and mask pre-printed PS-4 labels with background color.

    Masking (rather than tightly cropping away) the pre-printed top label preserves
    generous vertical whitespace above the handwriting for DBNet/CTC recognition.
    """
    arr = field_bgr.copy()
    h, w = arr.shape[:2]
    bg = int(np.percentile(arr, 92))
    if field_name == "sampling-protocol-comments":
        # Pre-printed "COMMENTS ON SAMPLING PROTOCOL" sits in top-left [0:16, 0:240]
        arr[: min(h, 16), : min(w, 240)] = bg
        return arr[3 : max(6, h - 3), 3 : max(6, w - 3)]

    # Header boxes (`observer-name`, `vessel-name`, `trip-id`, `page`) have their
    # pre-printed labels strictly inside the top 14 px (`y = 4..12`).
    arr[: min(h, 15), :] = bg
    return arr[3 : max(6, h - 3), 3 : max(6, w - 3)]


def ocr_ps4_free_text_fields(
    aligned_bgr_or_rgb: np.ndarray,
    *,
    is_rgb: bool = True,
    ascii_only: bool = True,
    det_sess: ort.InferenceSession | None = None,
    rec_sess: ort.InferenceSession | None = None,
    chars: Sequence[str] | None = None,
    models_dir: Path = MODELS_DIR,
) -> dict[str, FreeTextFieldResult]:
    """OCR the 5 PS-4 free-text fields (`observer-name`, `vessel-name`, `trip-id`, `page`,
    and multiline `sampling-protocol-comments`) using PP-OCRv6_tiny ONNX."""
    if det_sess is None or rec_sess is None or chars is None:
        det_sess, rec_sess, chars = load_ppocrv6_sessions(models_dir)

    if aligned_bgr_or_rgb.ndim == 2:
        aligned_bgr = cv2.cvtColor(aligned_bgr_or_rgb, cv2.COLOR_GRAY2BGR)
    elif is_rgb:
        aligned_bgr = cv2.cvtColor(aligned_bgr_or_rgb, cv2.COLOR_RGB2BGR)
    else:
        aligned_bgr = aligned_bgr_or_rgb

    fields = load_named_fields(Revision.v2018, FormName.PS4)
    allowed = _build_ascii_allowed_indices(chars) if ascii_only else None
    results: dict[str, FreeTextFieldResult] = {}

    for region_name, attr_name, label, multiline in FREE_TEXT_FIELD_SPECS:
        bbox = list(getattr(fields, attr_name))
        raw_crop = get_field(aligned_bgr, bbox)
        cleaned = _prep_ps4_field_crop(raw_crop, region_name)

        if not _has_handwriting_ink(cleaned):
            results[region_name] = FreeTextFieldResult(
                name=region_name,
                label=label,
                text="",
                confidence=0.0,
                multiline=multiline,
                bbox=bbox,
                lines=[],
            )
            continue

        if region_name == "page":
            # `PAGE <left> OF <right>` — isolated single digits (like a thin handwritten '1')
            # lack horizontal text-line texture for DBNet, so decode the two halves with
            # PARSeq-tiny's CC-filtered numeric decoder first, falling back to PP-OCRv6_tiny
            # if a stroke dropout breaks a digit below the single-CC height threshold.
            from checksums import decode_checksum_numbers

            ch, cw = cleaned.shape[:2]
            mid_x = int(round(cw * 0.56))
            left_bgr = cleaned[:, :mid_x]
            right_bgr = cleaned[:, mid_x:]
            left_rgb = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
            right_rgb = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2RGB)
            preds = decode_checksum_numbers([left_rgb, right_rgb], max_digits=3, min_conf=0.30)

            halves_out: list[tuple[str, float]] = []
            for pred, half_bgr in zip(preds, (left_bgr, right_bgr)):
                if pred.status == "ok" and pred.value is not None:
                    halves_out.append((str(pred.value), pred.confidence))
                else:
                    fb_txt, fb_conf, _ = ocr_multiline_bgr(
                        half_bgr,
                        det_sess=det_sess,
                        rec_sess=rec_sess,
                        chars=chars,
                        digits_only=True,
                    )
                    fb_clean = fb_txt.replace("\n", "").strip()
                    if fb_clean and fb_conf >= 0.45:
                        halves_out.append((fb_clean, fb_conf))
                    else:
                        halves_out.append(("", 0.0))

            (l_clean, l_conf), (r_clean, r_conf) = halves_out
            lines = []
            if l_clean:
                lines.append(DetectedLine(l_clean, l_conf, (0, 0, mid_x, ch)))
            if r_clean:
                lines.append(DetectedLine(r_clean, r_conf, (mid_x, 0, cw, ch)))
            if l_clean and r_clean:
                text = f"{l_clean} of {r_clean}"
                conf = 0.5 * (l_conf + r_conf)
            elif l_clean:
                text, conf = l_clean, l_conf
            elif r_clean:
                text, conf = r_clean, r_conf
            else:
                text, conf = "", 0.0
        else:
            text, conf, lines = ocr_multiline_bgr(
                cleaned, det_sess=det_sess, rec_sess=rec_sess, chars=chars, ascii_only=ascii_only
            )
            if not multiline:
                text = " ".join(text.split())
            # Single-line fallback if DBNet missed small single-word header text
            if not text and not multiline:
                txt_fb, conf_fb = recognize_crop_ctc(
                    cleaned, rec_sess, chars, ascii_only=ascii_only, allowed_indices=allowed
                )
                if txt_fb and conf_fb >= 0.50:
                    text = txt_fb
                    conf = conf_fb
                    lines = [DetectedLine(txt_fb, conf_fb, (0, 0, cleaned.shape[1], cleaned.shape[0]))]

        results[region_name] = FreeTextFieldResult(
            name=region_name,
            label=label,
            text=text,
            confidence=conf,
            multiline=multiline,
            bbox=bbox,
            lines=lines,
        )

    return results


def format_free_text_report(results: dict[str, FreeTextFieldResult]) -> str:
    """Format a concise human-readable summary of PS-4 free-text fields for CLI output."""
    lines = ["Free-Text Fields (PP-OCRv6_tiny ONNX):"]
    for region_name, _, _, _ in FREE_TEXT_FIELD_SPECS:
        item = results.get(region_name)
        if item is None:
            continue
        if not item.text:
            lines.append(f"  {item.label:28s}: <blank>")
        elif item.multiline and "\n" in item.text:
            lines.append(f"  {item.label:28s} ({item.confidence:.3f}):")
            for ln in item.text.splitlines():
                lines.append(f"    | {ln}")
        else:
            lines.append(f"  {item.label:28s}: {item.text} ({item.confidence:.3f})")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PP-OCRv6_tiny ONNX models or run standalone multiline OCR on an image."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Ensure models/ppocrv6_tiny_{det,rec}.onnx and models/ppocrv6_dict.json are present.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional image path to test standalone multiline PP-OCRv6_tiny OCR.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.download or not ppocrv6_models_available():
        det_p, rec_p, dict_p = ensure_ppocrv6_models()
        print(
            f"PP-OCRv6_tiny ready: {det_p.name} ({det_p.stat().st_size / 1e6:.2f} MB), "
            f"{rec_p.name} ({rec_p.stat().st_size / 1e6:.2f} MB), {dict_p.name}"
        )

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        text, conf, det_lines = ocr_multiline_bgr(img)
        print(f"Detected {len(det_lines)} segment(s), mean conf={conf:.4f}:")
        print(text)


if __name__ == "__main__":
    main()
