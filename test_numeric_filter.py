"""Regression tests for numeric empty-cell stroke filtering and non-numeric rejection."""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load, load_bounding_boxes
from regional_observer_workbook.operations import (
    align_to_original,
    get_cell,
    image_as_grayscale,
)

from main import (
    EXPECTED_RESULTS,
    NUMERIC_MODEL_PATH,
    REPO_DIR,
    length_inference,
    preprocess_numeric_cell,
)

FIXTURES_DIR = REPO_DIR / "fixtures" / "empty_lengths"


def _load_empty_fixtures() -> list[tuple[str, str, np.ndarray]]:
    rows = []
    with open(FIXTURES_DIR / "metadata.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rgb = np.asarray(Image.open(FIXTURES_DIR / r["file_name"]).convert("RGB"))
            rows.append((r["file_name"], r["what"], rgb))
    return rows


def _load_ps4_length_cells() -> tuple[list[np.ndarray], list[int]]:
    original = load(revision=Revision.v2018, form_name=FormName.PS4)
    bbox_grid = load_bounding_boxes(
        revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
    )
    scan_gray = image_as_grayscale(cv2.imread(str(REPO_DIR / "clc_test_scan.png")))
    aligned = align_to_original(scan_gray, original, max_features=1500, keep_percent=0.2)
    aligned_rgb = cv2.cvtColor(aligned, cv2.COLOR_GRAY2RGB)
    cells = [get_cell(i, 1, aligned_rgb, bbox_grid) for i in range(15)]
    expected = [int(line.split(",")[1]) if line.split(",")[1] else 0 for line in EXPECTED_RESULTS.splitlines()]
    return cells, expected


class TestNumericEmptyCellFilter(unittest.TestCase):
    def test_synthetic_empty_patterns_rejected_pre_ocr(self) -> None:
        # 1. Pure white cell with box borders
        blank = np.full((50, 140, 3), 255, dtype=np.uint8)
        blank[[0, 1, -2, -1], :] = 30
        blank[:, [0, 1, -2, -1]] = 30
        _, has_ink = preprocess_numeric_cell(blank)
        self.assertFalse(has_ink)

        # 2. Horizontal dash
        dash = blank.copy()
        cv2.line(dash, (45, 26), (90, 26), (20, 20, 20), 3)
        _, has_ink = preprocess_numeric_cell(dash)
        self.assertFalse(has_ink)

        # 3. Diagonal strike-through line spanning top-to-bottom
        diag = blank.copy()
        cv2.line(diag, (50, 0), (95, 49), (60, 60, 60), 2)
        _, has_ink = preprocess_numeric_cell(diag)
        self.assertFalse(has_ink)

        # 4. Dust specks
        specks = blank.copy()
        specks[15:18, 40:43] = 20
        specks[30:32, 90:92] = 20
        _, has_ink = preprocess_numeric_cell(specks)
        self.assertFalse(has_ink)

    def test_real_empty_fixtures_pre_ocr_rejection(self) -> None:
        fixtures = _load_empty_fixtures()
        self.assertEqual(len(fixtures), 20)

        pre_rejected = 0
        for fname, what, rgb in fixtures:
            _, has_ink = preprocess_numeric_cell(rgb)
            if not has_ink:
                pre_rejected += 1
            # Every paper-texture, speck, dash, diagonal-line, and neighbour-ink fixture
            # must be filtered out before OCR even runs
            if what in (
                "paper texture",
                "speck",
                "dash",
                "dash and line",
                "dash and smudges",
                "line",
                "specks and line",
                "neighbour's ink",
            ):
                self.assertFalse(has_ink, f"Expected pre-OCR rejection for {fname} ({what})")

        self.assertGreaterEqual(pre_rejected, 17)

    def test_populated_ps4_cells_all_pass_filter(self) -> None:
        cells, expected = _load_ps4_length_cells()
        for i in range(14):
            _, has_ink = preprocess_numeric_cell(cells[i])
            self.assertTrue(has_ink, f"Populated PS-4 row {i} ({expected[i]}) falsely rejected")
        # Row 15 is intentionally blank
        _, has_ink_blank = preprocess_numeric_cell(cells[14])
        self.assertFalse(has_ink_blank)

    @unittest.skipUnless(NUMERIC_MODEL_PATH.exists(), "Requires exported INT8 ONNX model")
    def test_end_to_end_onnx_no_high_confidence_empty_hallucinations(self) -> None:
        # 1. All 14 populated PS-4 lengths remain 100% accurate + blank row 15 is (0, 0.0)
        ps4_cells, ps4_expected = _load_ps4_length_cells()
        ps4_preds = length_inference(ps4_cells)
        for i, ((val, conf), exp) in enumerate(zip(ps4_preds, ps4_expected)):
            self.assertEqual(val, exp, f"PS-4 row {i}: expected {exp}, got {val}")
            if i < 14:
                self.assertGreater(conf, 0.85, f"PS-4 row {i}: unexpectedly low confidence {conf}")
            else:
                self.assertEqual(conf, 0.0)

        # 2. Adversarial empty fixtures produce zero high-confidence numeric hallucinations
        fixtures = _load_empty_fixtures()
        empty_preds = length_inference([rgb for _, _, rgb in fixtures])
        high_conf_fps = [
            (fixtures[i][0], fixtures[i][1], val, conf)
            for i, (val, conf) in enumerate(empty_preds)
            if val != 0 and conf >= 0.70
        ]
        any_fps = [
            (fixtures[i][0], fixtures[i][1], val, conf)
            for i, (val, conf) in enumerate(empty_preds)
            if val != 0
        ]
        self.assertEqual(high_conf_fps, [], f"High-confidence false positives: {high_conf_fps}")
        self.assertLessEqual(len(any_fps), 1, f"Too many low-confidence false positives: {any_fps}")


if __name__ == "__main__":
    unittest.main()
