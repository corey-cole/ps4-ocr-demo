"""Optional camera lens calibration & undistortion for phone-captured PS-4 photos.

Calibrates camera intrinsics (`camera_matrix` K, `dist_coeffs`) from a folder of
chessboard photos (e.g., 10-20 shots from a Moto G Power XT2617V) and saves a
compact JSON profile compatible with both Python (`main.py --camera-cal`) and
future `opencv.js` WASM undistortion.

Usage:
    # 1. Print a standard 9x6 inner-corner chessboard and take 12-20 angled photos
    # 2. Calibrate and save JSON profile:
    .venv/bin/python camera_calibration.py \\
        --images "cal_photos/*.jpg" \\
        --cols 9 --rows 6 \\
        --camera-model "Moto G Power (XT2617V)" \\
        --out models/moto_g_power_xt2617v.cal.json
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import numpy.typing as npt

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraCalibration:
    """Camera intrinsics + radial/tangential lens distortion parameters."""

    camera_model: str
    image_width: int
    image_height: int
    camera_matrix: npt.NDArray[np.float64]  # shape (3, 3)
    dist_coeffs: npt.NDArray[np.float64]  # shape (N,) e.g. [k1, k2, p1, p2, k3]
    reprojection_error: float | None = None
    num_images: int | None = None

    def scaled_matrix_for(self, width: int, height: int) -> npt.NDArray[np.float64]:
        """Return camera matrix K scaled (and transposed if rotated 90 deg) for `(width, height)`."""
        cal_w, cal_h = self.image_width, self.image_height
        K = self.camera_matrix.astype(np.float64, copy=True)

        # Handle portrait <-> landscape orientation mismatch cleanly
        cal_landscape = cal_w >= cal_h
        img_landscape = width >= height
        if cal_landscape != img_landscape:
            # Swap fx/fy and cx/cy when orientation is rotated 90 degrees
            fx, fy = K[0, 0], K[1, 1]
            cx, cy = K[0, 2], K[1, 2]
            K[0, 0], K[1, 1] = fy, fx
            K[0, 2], K[1, 2] = cy, cx
            cal_w, cal_h = cal_h, cal_w

        sx = width / float(cal_w)
        sy = height / float(cal_h)
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return K


def save_calibration(cal: CameraCalibration, path: Path) -> Path:
    """Save `CameraCalibration` to a portable JSON file."""
    payload = {
        "cameraModel": cal.camera_model,
        "imageSize": [int(cal.image_width), int(cal.image_height)],
        "cameraMatrix": cal.camera_matrix.astype(float).tolist(),
        "distCoeffs": cal.dist_coeffs.ravel().astype(float).tolist(),
        "reprojectionErrorPx": cal.reprojection_error,
        "numImages": cal.num_images,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_calibration(path: Path) -> CameraCalibration:
    """Load `CameraCalibration` from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    img_w, img_h = int(payload["imageSize"][0]), int(payload["imageSize"][1])
    K = np.asarray(payload["cameraMatrix"], dtype=np.float64).reshape(3, 3)
    dist = np.asarray(payload["distCoeffs"], dtype=np.float64).ravel()
    return CameraCalibration(
        camera_model=str(payload.get("cameraModel", path.stem)),
        image_width=img_w,
        image_height=img_h,
        camera_matrix=K,
        dist_coeffs=dist,
        reprojection_error=payload.get("reprojectionErrorPx"),
        num_images=payload.get("numImages"),
    )


def undistort_image(
    image: npt.NDArray[np.uint8],
    calibration: CameraCalibration,
    *,
    alpha: float = 0.0,
) -> npt.NDArray[np.uint8]:
    """Remove radial/tangential lens distortion using a `CameraCalibration` profile.

    `alpha=0.0` crops black curved edges tightly (best for document registration);
    `alpha=1.0` preserves all source pixels with black border margins.
    """
    h, w = int(image.shape[0]), int(image.shape[1])
    K = calibration.scaled_matrix_for(w, h)
    dist = calibration.dist_coeffs.astype(np.float64)
    new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
    return cv2.undistort(image, K, dist, None, new_K)


def calibrate_from_chessboard_images(
    image_paths: Sequence[Path],
    cols: int = 9,
    rows: int = 6,
    *,
    square_size_mm: float = 25.0,
    camera_model: str = "Unknown Camera",
    fix_k3: bool = True,
) -> CameraCalibration:
    """Estimate intrinsics + distortion coefficients from chessboard calibration photos.

    `cols` and `rows` are the number of *inner* chessboard corners (e.g. a 10x7
    square board has 9x6 inner corners). Fixes `k3 = 0` by default to prevent
    high-order radial overfitting on smartphone lenses with < 15 shots.
    """
    if len(image_paths) < 3:
        raise ValueError(f"Need at least 3 calibration images, got {len(image_paths)}")

    pattern_size = (int(cols), int(rows))
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_mm)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    obj_points: list[npt.NDArray[np.float32]] = []
    img_points: list[npt.NDArray[np.float32]] = []
    ref_size: tuple[int, int] | None = None

    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            LOGGER.warning("Skipping unreadable image: %s", path)
            continue
        h, w = img.shape[:2]
        if ref_size is None:
            ref_size = (w, h)
        elif (w, h) != ref_size:
            LOGGER.warning(
                "Skipping %s with size %dx%d (expected %dx%d)",
                path,
                w,
                h,
                ref_size[0],
                ref_size[1],
            )
            continue

        found, corners = cv2.findChessboardCornersSB(
            img, pattern_size, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        )
        if not found:
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(img, pattern_size, flags)
            if found:
                corners = cv2.cornerSubPix(img, corners, (11, 11), (-1, -1), criteria)
        if not found:
            LOGGER.info("No %dx%d chessboard found in %s", cols, rows, path.name)
            continue

        obj_points.append(objp)
        img_points.append(corners)
        LOGGER.info("Detected %dx%d corners in %s", cols, rows, path.name)

    if len(obj_points) < 3 or ref_size is None:
        raise ValueError(
            f"Only detected chessboard corners in {len(obj_points)} image(s); need at least 3."
        )

    cal_flags = cv2.CALIB_FIX_K3 if fix_k3 else 0
    rms, K, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, ref_size, None, None, flags=cal_flags
    )
    pinhole_flags = (
        cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST
    )
    pinhole_rms, _, _, _, _ = cv2.calibrateCamera(
        obj_points, img_points, ref_size, None, None, flags=pinhole_flags
    )
    LOGGER.info(
        "Calibration RMS=%.3f px vs zero-distortion pinhole RMS=%.3f px (delta=%.3f px)",
        rms,
        pinhole_rms,
        pinhole_rms - rms,
    )
    return CameraCalibration(
        camera_model=camera_model,
        image_width=ref_size[0],
        image_height=ref_size[1],
        camera_matrix=K,
        dist_coeffs=dist.ravel(),
        reprojection_error=float(rms),
        num_images=len(obj_points),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate phone camera intrinsics from chessboard photos."
    )
    parser.add_argument(
        "--images",
        required=True,
        help="Glob pattern or directory of chessboard calibration photos (e.g. 'cal/*.jpg').",
    )
    parser.add_argument("--cols", type=int, default=9, help="Inner chessboard corner columns (default: 9).")
    parser.add_argument("--rows", type=int, default=6, help="Inner chessboard corner rows (default: 6).")
    parser.add_argument(
        "--square-mm",
        type=float,
        default=25.0,
        help="Physical size of one chessboard square in mm (default: 25.0).",
    )
    parser.add_argument(
        "--camera-model",
        default="Moto G Power (XT2617V)",
        help="Human-readable camera label stored in calibration JSON.",
    )
    parser.add_argument(
        "--allow-k3",
        action="store_true",
        help="Estimate 6th-order radial distortion k3 (only recommended with 15+ rigid-board wide-angle shots).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for calibration JSON (e.g. models/moto_g_power_xt2617v.cal.json).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    src = Path(args.images)
    if src.is_dir():
        paths = sorted(
            p for p in src.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
    else:
        paths = sorted(Path(p) for p in glob.glob(args.images))

    cal = calibrate_from_chessboard_images(
        paths,
        cols=args.cols,
        rows=args.rows,
        square_size_mm=args.square_mm,
        camera_model=args.camera_model,
        fix_k3=not args.allow_k3,
    )
    save_calibration(cal, args.out)
    print(
        f"Saved calibration for {cal.camera_model} ({cal.image_width}x{cal.image_height}, "
        f"{cal.num_images} images, RMS={cal.reprojection_error:.3f} px) -> {args.out}"
    )


if __name__ == "__main__":
    main()
