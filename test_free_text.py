"""Unit and end-to-end regression tests for PP-OCRv6_tiny PS-4 free-text OCR."""

from __future__ import annotations

import unittest

import cv2
import numpy as np
from regional_observer_workbook.alignment import align_document, load_template_features
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.operations import image_as_grayscale

from free_text import (
    _group_boxes_into_reading_order,
    ocr_multiline_bgr,
    ocr_ps4_free_text_fields,
    parse_ppocr_dict_from_yml,
    ppocrv6_models_available,
)
from main import REPO_DIR


class TestFreeTextHelpers(unittest.TestCase):
    def test_parse_ppocr_dict_from_yml(self) -> None:
        sample_yml = """
PostProcess:
  character_dict:
  - '0'
  - A
  - ''''
  - B
OtherKey: 123
"""
        chars = parse_ppocr_dict_from_yml(sample_yml)
        self.assertEqual(chars, ["<blank>", "0", "A", "'", "B", " "])

    def test_reading_order_groups_slanted_same_line_tokens_left_to_right(self) -> None:
        # Line 2 has right-side token slightly higher (y=162) than left-side token (y=173)
        boxes = [
            (669, 162, 970, 210, 0.95),  # right token on line 2
            (64, 173, 408, 218, 0.95),   # left token on line 2
            (58, 42, 1505, 109, 0.95),   # line 1
            (391, 173, 631, 213, 0.95),  # middle token on line 2
        ]
        grouped = _group_boxes_into_reading_order(boxes)
        self.assertEqual(len(grouped), 2)
        self.assertEqual(grouped[0][0][0], 58)
        self.assertEqual([b[0] for b in grouped[1]], [64, 391, 669])


@unittest.skipUnless(ppocrv6_models_available(), "Requires PP-OCRv6_tiny ONNX models in models/")
class TestEndToEndFreeTextOCR(unittest.TestCase):
    def test_clc_sample_scan_header_and_blank_comments(self) -> None:
        bundle = load_template_features(revision=Revision.v2018, form_name=FormName.PS4)
        scan_gray = image_as_grayscale(cv2.imread(str(REPO_DIR / "clc_test_scan.png")))
        assert scan_gray is not None

        for algo in ("orb", "brisk"):
            aligned = align_document(scan_gray, bundle.algorithms[algo], mode="scanner").aligned_gray
            results = ocr_ps4_free_text_fields(aligned, is_rgb=False)
            self.assertEqual(results["observer-name"].text.upper(), "COREY COLE", f"[{algo}]")
            self.assertEqual(results["vessel-name"].text.upper(), "KOBAYASH MARU", f"[{algo}]")
            self.assertEqual(results["trip-id"].text.upper(), "CLC 25-01", f"[{algo}]")
            self.assertEqual(results["page"].text.lower(), "1 of 1", f"[{algo}]")
            # Pre-printed "COMMENTS ON SAMPLING PROTOCOL" label must be masked so blank stays empty
            self.assertEqual(results["sampling-protocol-comments"].text, "", f"[{algo}]")
            self.assertEqual(results["sampling-protocol-comments"].confidence, 0.0, f"[{algo}]")

    def test_synthetic_multiline_comments_preserves_reading_order_and_ascii(self) -> None:
        img = np.full((150, 740, 3), 255, dtype=np.uint8)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, "STANDARD SAMPLING DONE ON ALL BRAILS", (18, 42), font, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "NO PROBLEMS ENCOUNTERED DURING SET", (18, 92), font, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "CALIPERS CALIBRATED BEFORE DECK WORK", (18, 138), font, 0.85, (20, 20, 20), 2, cv2.LINE_AA)

        text, conf, lines = ocr_multiline_bgr(img, ascii_only=True)
        self.assertGreaterEqual(len(lines), 3)
        self.assertGreater(conf, 0.85)
        self.assertTrue(all(ord(ch) < 128 for ch in text), f"Non-ASCII character in {text!r}")
        out_lines = text.upper().splitlines()
        self.assertEqual(len(out_lines), 3)
        self.assertIn("STANDARD SAMPLING", out_lines[0])
        self.assertIn("ENCOUNTERED", out_lines[1])
        self.assertIn("CALIBRATED", out_lines[2])


if __name__ == "__main__":
    unittest.main()
