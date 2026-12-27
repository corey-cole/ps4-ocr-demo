"""Unit and end-to-end regression tests for PS-4 column & page checksum verification."""

from __future__ import annotations

import unittest

import cv2
import numpy as np
from regional_observer_workbook.alignment import align_document, load_template_features
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_bounding_boxes
from regional_observer_workbook.operations import get_cell, image_as_grayscale

from checksums import (
    ChecksumNumberPrediction,
    _compare_avg_field,
    format_checksum_report,
    split_unruled_checksum_pair,
    verify_ps4_checksums,
)
from main import (
    NUMERIC_MODEL_PATH,
    REPO_DIR,
    SPECIES_MODEL_PATH,
    length_inference,
    species_inference,
)


def _draw_synthetic_col6(text_left: str, text_right: str, *, offset_x: int = 0, slash: bool = False) -> np.ndarray:
    """Create a 30x182 RGB synthetic unruled col-6 checksum box."""
    img = np.full((30, 182, 3), 255, dtype=np.uint8)
    # Draw outer box border like PS-4
    cv2.rectangle(img, (0, 0), (181, 29), (20, 20, 20), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    if text_left:
        cv2.putText(img, text_left, (12 + offset_x, 22), font, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    if slash:
        cv2.line(img, (50 + offset_x, 25), (62 + offset_x, 4), (20, 20, 20), 2, cv2.LINE_AA)
    if text_right:
        cv2.putText(img, text_right, (74 + offset_x, 22), font, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
    return img


class TestChecksumHelpers(unittest.TestCase):
    def test_average_comparison_accepts_floor_and_ceil(self) -> None:
        # 249 / 6 = 41.5 -> both 41 and 42 match; 43 fails
        self.assertEqual(_compare_avg_field(6, 249, ChecksumNumberPrediction(42, 0.99, "ok")), "match")
        self.assertEqual(_compare_avg_field(6, 249, ChecksumNumberPrediction(41, 0.99, "ok")), "match")
        self.assertEqual(_compare_avg_field(6, 249, ChecksumNumberPrediction(43, 0.99, "ok")), "mismatch")
        # 1788 / 40 = 44.7 -> both 44 and 45 match; 42 fails
        self.assertEqual(_compare_avg_field(40, 1788, ChecksumNumberPrediction(44, 0.99, "ok")), "match")
        self.assertEqual(_compare_avg_field(40, 1788, ChecksumNumberPrediction(45, 0.99, "ok")), "match")
        self.assertEqual(_compare_avg_field(40, 1788, ChecksumNumberPrediction(42, 0.99, "ok")), "mismatch")
        # Zero count
        self.assertEqual(_compare_avg_field(0, 0, ChecksumNumberPrediction(0, 0.90, "ok")), "match")
        self.assertEqual(_compare_avg_field(0, 0, ChecksumNumberPrediction(5, 0.90, "ok")), "mismatch")

    def test_split_unruled_col6_handles_normal_drift_slash_and_blank(self) -> None:
        # Normal centered around x=55 (1109 - 1054)
        normal = _draw_synthetic_col6("15", "654", offset_x=0, slash=False)
        left, right = split_unruled_checksum_pair(normal, split_x_prior=55)
        self.assertGreater(left.shape[1], 35)
        self.assertLess(left.shape[1], 75)
        self.assertEqual(left.shape[1] + right.shape[1], normal.shape[1])

        # Shifted right by 18 px (crossing the nominal x=55 line)
        shifted = _draw_synthetic_col6("15", "654", offset_x=18, slash=False)
        left_s, right_s = split_unruled_checksum_pair(shifted, split_x_prior=55)
        # Split should move right of nominal 55 to sit cleanly between "15" and "654"
        self.assertGreater(left_s.shape[1], 56)
        self.assertLess(left_s.shape[1], 92)

        # Handwritten '/' slash divider is detected and excluded from both crops
        slashed = _draw_synthetic_col6("15", "654", offset_x=0, slash=True)
        left_sl, right_sl = split_unruled_checksum_pair(slashed, split_x_prior=55)
        # Slash width was removed, so left + right < total width
        self.assertLess(left_sl.shape[1] + right_sl.shape[1], slashed.shape[1])

        # Blank cell falls back cleanly to prior split
        blank = _draw_synthetic_col6("", "", offset_x=0, slash=False)
        left_b, right_b = split_unruled_checksum_pair(blank, split_x_prior=55)
        self.assertEqual(left_b.shape[1], 55)
        self.assertEqual(right_b.shape[1], 182 - 55)


@unittest.skipUnless(
    SPECIES_MODEL_PATH.exists() and NUMERIC_MODEL_PATH.exists(),
    "Requires exported INT8 ONNX models",
)
class TestEndToEndChecksumVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        bundle = load_template_features(revision=Revision.v2018, form_name=FormName.PS4)
        scan_gray = image_as_grayscale(cv2.imread(str(REPO_DIR / "clc_test_scan.png")))
        assert scan_gray is not None
        res = align_document(scan_gray, bundle.algorithms["orb"], mode="scanner")
        cls.aligned_rgb = cv2.cvtColor(res.aligned_gray, cv2.COLOR_GRAY2RGB)
        bbox_grid = load_bounding_boxes(
            revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
        )
        sp_cells = [get_cell(i, 0, cls.aligned_rgb, bbox_grid) for i in range(15)]
        len_cells = [get_cell(i, 1, cls.aligned_rgb, bbox_grid) for i in range(15)]
        sp_preds = species_inference(sp_cells)
        len_preds = length_inference(len_cells)
        cls.sample_rows = [(sp, ln) for (sp, _), (ln, _) in zip(sp_preds, len_preds)]

    def test_clc_sample_scan_checksums_verify_cleanly(self) -> None:
        report = verify_ps4_checksums(self.aligned_rgb, self.sample_rows)
        self.assertFalse(report.has_mismatches, format_checksum_report(report))

        # Col 1 SKJ (6/249), YFT (4/185), BET (2/200) must all match
        col1 = {c.species: c for c in report.column_checks if c.col_index == 1}
        self.assertEqual(col1["SKJ"].status, "match")
        self.assertEqual((col1["SKJ"].written_count, col1["SKJ"].written_sum), (6, 249))
        self.assertEqual(col1["YFT"].status, "match")
        self.assertEqual((col1["YFT"].written_count, col1["YFT"].written_sum), (4, 185))
        self.assertEqual(col1["BET"].status, "match")
        self.assertEqual((col1["BET"].written_count, col1["BET"].written_sum), (2, 200))

        # Cols 2..6 are blank with zero false positives
        for c in report.column_checks:
            if c.col_index >= 2:
                self.assertEqual(c.status, "blank", f"Unexpected non-blank col {c.col_index} {c.species}")

        # Page totals include target species + FAW and MAK with zero mismatches
        pt_by_sp = {p.species: p for p in report.page_checks}
        self.assertIn("FAW", pt_by_sp)
        self.assertIn("MAK", pt_by_sp)
        self.assertEqual(pt_by_sp["YFT"].status, "match")
        self.assertEqual(pt_by_sp["BET"].status, "match")
        self.assertEqual(pt_by_sp["MAK"].status, "match")
        self.assertEqual(pt_by_sp["SKJ"].sum_status, "match")
        self.assertEqual(pt_by_sp["SKJ"].avg_status, "match")

    def test_perturbed_sample_row_flags_exact_column_and_page_mismatch(self) -> None:
        # Perturb row 1 (SKJ 43 -> 48): col 1 SKJ sum should mismatch by +5, YFT & BET stay match
        bad_rows = list(self.sample_rows)
        bad_rows[0] = ("SKJ", 48)
        report = verify_ps4_checksums(self.aligned_rgb, bad_rows)

        self.assertTrue(report.has_mismatches)
        col1 = {c.species: c for c in report.column_checks if c.col_index == 1}
        self.assertEqual(col1["SKJ"].status, "mismatch")
        self.assertEqual(col1["SKJ"].sum_status, "mismatch")
        self.assertEqual(col1["SKJ"].computed_sum - (col1["SKJ"].written_sum or 0), 5)
        self.assertEqual(col1["YFT"].status, "match")
        self.assertEqual(col1["BET"].status, "match")

        pt_by_sp = {p.species: p for p in report.page_checks}
        self.assertEqual(pt_by_sp["SKJ"].sum_status, "mismatch")
        self.assertEqual(pt_by_sp["YFT"].status, "match")


if __name__ == "__main__":
    unittest.main()
