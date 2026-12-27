"""Unit and end-to-end regression tests for ORB & half-scale BRISK alignment and precomputed features."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from regional_observer_workbook.alignment import (
    BRISK_MAX_FEATURES,
    BRISK_SCALE,
    ORB_MAX_FEATURES,
    align_camera_scan,
    align_document,
    align_scan,
    detect_document_quad,
    load_template_features,
    load_template_features_from_file,
    save_template_features,
    snap_grid,
)
from regional_observer_workbook.camera_calibration import (
    CameraCalibration,
    load_calibration,
    save_calibration,
)
from regional_observer_workbook.consts import FormName, Revision
from regional_observer_workbook.form_original import load_bounding_boxes
from regional_observer_workbook.operations import get_cell, image_as_grayscale
from main import (
    EXPECTED_RESULTS,
    NUMERIC_MODEL_PATH,
    REPO_DIR,
    SPECIES_MODEL_PATH,
    length_inference,
    species_inference,
)


def _expected_rows() -> list[tuple[str, int]]:
    rows = []
    for line in EXPECTED_RESULTS.splitlines():
        sp, ln = line.split(",")
        rows.append((sp, int(ln) if ln else 0))
    return rows


class TestAlignmentAndPrecomputedFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_template_features(revision=Revision.v2018, form_name=FormName.PS4)
        cls.scan_gray = image_as_grayscale(cv2.imread(str(REPO_DIR / "clc_test_scan.png")))
        assert cls.scan_gray is not None
        cls.bbox_grid = load_bounding_boxes(
            revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
        )

    def test_precomputed_features_roundtrip(self) -> None:
        self.assertIn("orb", self.bundle.algorithms)
        self.assertIn("brisk", self.bundle.algorithms)

        orb = self.bundle.algorithms["orb"]
        brisk = self.bundle.algorithms["brisk"]
        self.assertEqual(orb.scale, 1.0)
        self.assertEqual(orb.count, ORB_MAX_FEATURES)
        self.assertEqual(orb.desc_cols, 32)
        self.assertEqual(brisk.scale, BRISK_SCALE)
        self.assertEqual(brisk.count, BRISK_MAX_FEATURES)
        self.assertEqual(brisk.desc_cols, 64)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "template_features.json"
            save_template_features(self.bundle, out_path)
            loaded = load_template_features_from_file(out_path)

            self.assertEqual(loaded.width, self.bundle.width)
            self.assertEqual(loaded.height, self.bundle.height)
            for algo in ("orb", "brisk"):
                orig_e = self.bundle.algorithms[algo]
                load_e = loaded.algorithms[algo]
                self.assertTrue(load_e.precomputed)
                self.assertEqual(load_e.scale, orig_e.scale)
                self.assertEqual(load_e.count, orig_e.count)
                np.testing.assert_array_equal(load_e.points, orig_e.points)
                np.testing.assert_array_equal(load_e.descriptors, orig_e.descriptors)

    def test_blank_image_fails_alignment_cleanly(self) -> None:
        blank = np.full((1754, 1240), 255, dtype=np.uint8)
        for algo in ("orb", "brisk"):
            with self.assertRaises(ValueError):
                align_scan(blank, self.bundle.algorithms[algo])

    def test_orb_and_brisk_align_sample_scan(self) -> None:
        for algo in ("orb", "brisk"):
            res = align_scan(self.scan_gray, self.bundle.algorithms[algo])
            self.assertEqual(res.aligned_gray.shape, (1754, 1240))
            self.assertEqual(res.diagnostics["algorithm"], algo)
            self.assertGreaterEqual(res.diagnostics["inliers"], 60)
            self.assertGreaterEqual(res.diagnostics["inlier_ratio"], 0.20)
            self.assertEqual(res.diagnostics["warnings"], [])

    @unittest.skipUnless(
        SPECIES_MODEL_PATH.exists() and NUMERIC_MODEL_PATH.exists(),
        "Requires exported INT8 ONNX models",
    )
    def test_end_to_end_ocr_parity_for_orb_and_brisk(self) -> None:
        expected = _expected_rows()
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "ps4_2018_template_features.json"
            save_template_features(self.bundle, cache_path)
            loaded = load_template_features_from_file(cache_path)

            for algo in ("orb", "brisk"):
                res = align_scan(self.scan_gray, loaded.algorithms[algo])
                self.assertTrue(res.diagnostics["template_precomputed"])
                aligned_rgb = cv2.cvtColor(res.aligned_gray, cv2.COLOR_GRAY2RGB)
                sp_cells = [get_cell(i, 0, aligned_rgb, self.bbox_grid) for i in range(15)]
                len_cells = [get_cell(i, 1, aligned_rgb, self.bbox_grid) for i in range(15)]

                sp_preds = species_inference(sp_cells)
                len_preds = length_inference(len_cells)

                min_len_conf = 0.85 if algo == "orb" else 0.70
                for i in range(14):
                    exp_sp, exp_len = expected[i]
                    got_sp, sp_conf = sp_preds[i]
                    got_len, len_conf = len_preds[i]
                    self.assertEqual(got_sp, exp_sp, f"[{algo}] row {i+1} species mismatch")
                    self.assertGreater(sp_conf, 0.90, f"[{algo}] row {i+1} low species conf {sp_conf}")
                    self.assertEqual(got_len, exp_len, f"[{algo}] row {i+1} length mismatch")
                    self.assertGreater(
                        len_conf, min_len_conf, f"[{algo}] row {i+1} low length conf {len_conf}"
                    )

                # Row 15 is intentionally blank (rejected pre-OCR by CC filter)
                self.assertEqual(sp_preds[14], ("", 0.0), f"[{algo}] blank row 15 species should be ('', 0.0)")
                self.assertEqual(len_preds[14], (0, 0.0), f"[{algo}] blank row 15 length should be (0, 0.0)")


def _synthesize_phone_photo(
    scan_gray: np.ndarray,
    *,
    canvas_w: int = 1800,
    canvas_h: int = 2400,
    quad_dst: np.ndarray | None = None,
    add_shadow: bool = False,
    rotate_k_cw: int = 0,
    barrel_k1: float = 0.0,
    jpeg_quality: int = 85,
) -> tuple[np.ndarray, CameraCalibration | None]:
    """Create a realistic synthetic 3:4 phone photo of `scan_gray` on a textured desk."""
    rng = np.random.default_rng(42)
    sh, sw = scan_gray.shape[:2]

    # Textured dark wood desk background
    desk = np.full((canvas_h, canvas_w), 72, dtype=np.float32)
    grain = rng.normal(0.0, 9.0, (canvas_h // 4, canvas_w // 4)).astype(np.float32)
    desk += cv2.resize(grain, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR)
    desk = np.clip(desk, 20, 140).astype(np.uint8)

    if quad_dst is None:
        # 3D perspective-tilted sheet occupying ~55% of 3:4 frame
        quad_dst = np.array(
            [
                [canvas_w * 0.17, canvas_h * 0.14],
                [canvas_w * 0.85, canvas_h * 0.17],
                [canvas_w * 0.90, canvas_h * 0.88],
                [canvas_w * 0.12, canvas_h * 0.85],
            ],
            dtype=np.float32,
        )

    src_corners = np.array([[0, 0], [sw - 1, 0], [sw - 1, sh - 1], [0, sh - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src_corners, quad_dst)
    warped_page = cv2.warpPerspective(scan_gray, H, (canvas_w, canvas_h), borderValue=0)
    page_mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
    cv2.fillConvexPoly(page_mask, quad_dst.astype(np.int32), 255)

    photo = desk.copy()
    photo[page_mask > 0] = warped_page[page_mask > 0]

    # Optional diagonal directional shadow across left/bottom half
    if add_shadow:
        yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
        grad = 0.45 + 0.55 * np.clip((xx / canvas_w * 0.75 + yy / canvas_h * 0.25), 0.0, 1.0)
        photo = np.clip(photo.astype(np.float32) * grad, 0, 255).astype(np.uint8)

    # Subtle phone camera sensor noise + slight optical softness
    photo = cv2.GaussianBlur(photo, (3, 3), 0.5)
    noise = rng.normal(0.0, 2.5, photo.shape).astype(np.float32)
    photo = np.clip(photo.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    cal: CameraCalibration | None = None
    if barrel_k1 != 0.0:
        # Simulate radial barrel distortion by remapping pixels with inverse map (undistort -> distort)
        f = 0.85 * max(canvas_w, canvas_h)
        K = np.array(
            [[f, 0.0, canvas_w / 2.0], [0.0, f, canvas_h / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        dist = np.array([barrel_k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        # Forward radial barrel warp: source r_u = r_d * (1 + k1 * r_d^2) -> distorts straight lines inward
        yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
        xn = (xx - K[0, 2]) / K[0, 0]
        yn = (yy - K[1, 2]) / K[1, 1]
        r2 = xn * xn + yn * yn
        factor = 1.0 - barrel_k1 * r2  # maps distorted output pixel back to undistorted source
        map_x = (xn * factor * K[0, 0] + K[0, 2]).astype(np.float32)
        map_y = (yn * factor * K[1, 1] + K[1, 2]).astype(np.float32)
        photo = cv2.remap(photo, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cal = CameraCalibration(
            camera_model="Synthetic Moto G Power",
            image_width=canvas_w,
            image_height=canvas_h,
            camera_matrix=K,
            dist_coeffs=dist,
        )

    if rotate_k_cw % 4 == 1:
        photo = cv2.rotate(photo, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_k_cw % 4 == 2:
        photo = cv2.rotate(photo, cv2.ROTATE_180)
    elif rotate_k_cw % 4 == 3:
        photo = cv2.rotate(photo, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # JPEG compression round-trip
    ok, enc = cv2.imencode(".jpg", photo, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    assert ok
    decoded = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    assert decoded is not None
    return decoded, cal


class TestPhoneCameraPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_template_features(revision=Revision.v2018, form_name=FormName.PS4)
        cls.scan_gray = image_as_grayscale(cv2.imread(str(REPO_DIR / "clc_test_scan.png")))
        assert cls.scan_gray is not None
        cls.bbox_grid = load_bounding_boxes(
            revision=Revision.v2018, form_name=FormName.PS4, bbox_name="sample-data"
        )
        cls.expected = _expected_rows()

    def _assert_ocr_parity(
        self, aligned_gray: np.ndarray, bbox_grid: np.ndarray, label: str
    ) -> None:
        aligned_rgb = cv2.cvtColor(aligned_gray, cv2.COLOR_GRAY2RGB)
        sp_cells = [get_cell(i, 0, aligned_rgb, bbox_grid) for i in range(15)]
        len_cells = [get_cell(i, 1, aligned_rgb, bbox_grid) for i in range(15)]

        sp_preds = species_inference(sp_cells)
        len_preds = length_inference(len_cells)

        for i in range(14):
            exp_sp, exp_len = self.expected[i]
            self.assertEqual(sp_preds[i][0], exp_sp, f"[{label}] row {i+1} species mismatch")
            self.assertEqual(len_preds[i][0], exp_len, f"[{label}] row {i+1} length mismatch")
        self.assertEqual(sp_preds[14], ("", 0.0), f"[{label}] row 15 blank species should be ('', 0.0)")
        self.assertEqual(len_preds[14], (0, 0.0), f"[{label}] row 15 blank length should be 0")

    def test_camera_calibration_json_roundtrip_and_scaling(self) -> None:
        K = np.array([[2800.0, 0.0, 1500.0], [0.0, 2800.0, 2000.0], [0.0, 0.0, 1.0]])
        dist = np.array([-0.08, 0.02, 0.0, 0.0, 0.0])
        cal = CameraCalibration("Moto G Power (XT2617V)", 3000, 4000, K, dist, 0.31, 14)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "moto.cal.json"
            save_calibration(cal, p)
            loaded = load_calibration(p)
            self.assertEqual(loaded.camera_model, cal.camera_model)
            self.assertEqual((loaded.image_width, loaded.image_height), (3000, 4000))
            np.testing.assert_allclose(loaded.camera_matrix, K)
            np.testing.assert_allclose(loaded.dist_coeffs, dist)

            # Half-res portrait scaling
            K_half = loaded.scaled_matrix_for(1500, 2000)
            np.testing.assert_allclose(K_half[0, 0], 1400.0)
            np.testing.assert_allclose(K_half[0, 2], 750.0)
            np.testing.assert_allclose(K_half[1, 2], 1000.0)

            # Landscape orientation swap
            K_land = loaded.scaled_matrix_for(4000, 3000)
            np.testing.assert_allclose(K_land[0, 2], 2000.0)
            np.testing.assert_allclose(K_land[1, 2], 1500.0)

    def test_document_quad_detection_on_tilted_phone_photo(self) -> None:
        photo, _ = _synthesize_phone_photo(self.scan_gray, add_shadow=True)
        quad, info = detect_document_quad(photo)
        self.assertIsNotNone(quad)
        self.assertTrue(info["quad_detected"])
        self.assertGreater(info["quad_area_frac"], 0.35)

    @unittest.skipUnless(
        SPECIES_MODEL_PATH.exists() and NUMERIC_MODEL_PATH.exists(),
        "Requires exported INT8 ONNX models",
    )
    def test_phone_photo_tilted_shadow_rotated_and_distorted_parity(self) -> None:
        brisk_tpl = self.bundle.algorithms["brisk"]
        scenarios = [
            ("tilted_shadow", dict(add_shadow=True, rotate_k_cw=0, barrel_k1=0.0)),
            ("upside_down_180", dict(add_shadow=True, rotate_k_cw=2, barrel_k1=0.0)),
            ("landscape_90", dict(add_shadow=False, rotate_k_cw=1, barrel_k1=0.0)),
            ("barrel_calibrated", dict(add_shadow=True, rotate_k_cw=0, barrel_k1=-0.16)),
        ]

        for name, kwargs in scenarios:
            photo, cal = _synthesize_phone_photo(self.scan_gray, **kwargs)
            res = align_camera_scan(photo, brisk_tpl, calibration=cal)
            self.assertTrue(res.diagnostics["quad_detected"], f"[{name}] quad not detected")
            snapped_grid, g_diag = snap_grid(res.aligned_gray, self.bbox_grid)
            self.assertTrue(g_diag["grid_snapped"])
            self._assert_ocr_parity(res.aligned_gray, snapped_grid, name)

    @unittest.skipUnless(
        SPECIES_MODEL_PATH.exists() and NUMERIC_MODEL_PATH.exists(),
        "Requires exported INT8 ONNX models",
    )
    def test_grid_snapping_recovers_non_planar_page_curl(self) -> None:
        # Start from cleanly aligned scan, then inject a non-planar sinusoidal vertical curl (+/-6 px)
        base = align_scan(self.scan_gray, self.bundle.algorithms["brisk"]).aligned_gray
        h, w = base.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        curl_dy = 6.0 * np.sin(2.0 * np.pi * yy / float(h) + 0.4) + 3.0 * np.cos(np.pi * xx / float(w))
        curled = cv2.remap(base, xx, yy - curl_dy, interpolation=cv2.INTER_LINEAR, borderValue=255)

        snapped_grid, g_diag = snap_grid(curled, self.bbox_grid)
        self.assertGreaterEqual(g_diag["max_dy_px"], 4)
        self._assert_ocr_parity(curled, snapped_grid, "curled_page")

    def test_auto_mode_handles_both_scanner_and_camera(self) -> None:
        brisk_tpl = self.bundle.algorithms["brisk"]
        scan_res = align_document(self.scan_gray, brisk_tpl, mode="auto")
        self.assertEqual(scan_res.diagnostics["mode"], "scanner")

        photo, _ = _synthesize_phone_photo(self.scan_gray, add_shadow=True)
        cam_res = align_document(photo, brisk_tpl, mode="auto")
        self.assertEqual(cam_res.diagnostics["mode"], "camera")
        self.assertTrue(cam_res.diagnostics["quad_detected"])


if __name__ == "__main__":
    unittest.main()
