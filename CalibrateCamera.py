import argparse
from pathlib import Path
import cv2
import numpy as np


def parse_checkerboard_filename(image_path):
    """Parses Checkerboard_<size_mm>_<cols>_<rows>_<idx>.png."""
    image_name = Path(image_path).stem
    parts = image_name.split("_")
    if len(parts) < 5 or parts[0] != "Checkerboard":
        raise ValueError(f"Unexpected calibration image filename: {image_path}")
    size_mm = float(parts[1])
    num_cols = int(parts[2])
    num_rows = int(parts[3])
    return size_mm, num_cols, num_rows


def detect_chessboard_corners(image_bgr, num_cols, num_rows):
    """Detects and refines chessboard inner corners in a BGR image."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, (num_cols, num_rows), None)
    if not ret:
        return False, None, gray.shape[::-1]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners_refined, gray.shape[::-1]


def calibrate_from_paths(images, show_corners=False):
    """Runs camera calibration on a list of image Paths and returns detailed results."""
    objpoints = []
    imgpoints = []
    valid_paths = []
    image_size = None

    for image_path in images:
        image_path = Path(image_path)
        size_mm, num_cols, num_rows = parse_checkerboard_filename(image_path)

        objp = np.zeros((num_rows * num_cols, 3), np.float32)
        objp[:, :2] = np.mgrid[0:num_cols, 0:num_rows].T.reshape(-1, 2)
        objp = objp * size_mm / 1000.0

        img = cv2.imread(str(image_path))
        if img is None:
            continue

        ret, corners_refined, img_shape = detect_chessboard_corners(
            img, num_cols, num_rows
        )
        if ret:
            image_size = img_shape
            objpoints.append(objp)
            imgpoints.append(corners_refined)
            valid_paths.append(image_path)
            if show_corners:
                vis = img.copy()
                cv2.drawChessboardCorners(vis, (num_cols, num_rows), corners_refined, ret)
                cv2.imshow("Corners", vis)
                cv2.waitKey(0)

    if not objpoints:
        raise ValueError("No valid checkerboard corners found in the selected images.")

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None
    )

    per_image_errors = []
    for i, path in enumerate(valid_paths):
        projected, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
        pts_obs = imgpoints[i].reshape(-1, 2).astype(np.float32)
        pts_proj = projected.reshape(-1, 2).astype(np.float32)
        err = cv2.norm(pts_obs, pts_proj, cv2.NORM_L2) / len(pts_proj)
        per_image_errors.append({"filename": path.name, "error": float(err)})

    return {
        "rms_error": float(ret),
        "camera_matrix": mtx,
        "dist_coeffs": dist,
        "rvecs": rvecs,
        "tvecs": tvecs,
        "image_size": image_size,
        "used_images": [p.name for p in valid_paths],
        "per_image_errors": per_image_errors,
    }


def calibrate_chessboard(images, show_corners=True):
    """Calibrate a camera using chessboard images."""
    result = calibrate_from_paths(images, show_corners=show_corners)
    return [
        result["rms_error"],
        result["camera_matrix"],
        result["dist_coeffs"],
        result["rvecs"],
        result["tvecs"],
    ]


def save_coefficients(mtx, dist, path):
    """Save the camera matrix and the distortion coefficients to given path/file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv_file = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    cv_file.write("K", mtx)
    cv_file.write("D", dist)
    cv_file.release()


def load_coefficients(data_dir):
    """Loads camera matrix and distortion coefficients."""
    calibration_dir = Path(data_dir) / "Calibration"
    calibration_file = calibration_dir / "calibration.yaml"
    cv_file = cv2.FileStorage(str(calibration_file), cv2.FILE_STORAGE_READ)

    camera_matrix = cv_file.getNode("K").mat()
    dist_matrix = cv_file.getNode("D").mat()

    cv_file.release()
    return [camera_matrix, dist_matrix]


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Computes camera calibration based on checkerboard pattern."
    )
    parser.add_argument("--data-dir", required=True, type=Path, help="Data directory")
    parser.add_argument(
        "--size-mm",
        required=True,
        type=int,
        help="Width/Height of checkerboard box [mm]",
    )
    parser.add_argument(
        "--num-cols",
        required=True,
        type=int,
        help="Number of inner columns in checkerboard pattern",
    )
    parser.add_argument(
        "--num-rows",
        required=True,
        type=int,
        help="Number of inner rows in checkerboard pattern",
    )
    parser.add_argument("--capture", action="store_true", help="Capture a new image")
    return parser.parse_args()


def main():
    import Camera

    args = parse_arguments()
    calibration_dir = args.data_dir / "Calibration"
    image_dir = calibration_dir / "Images"
    images = []
    if image_dir.exists():
        images = sorted(image_dir.glob("*.png"))

    if args.capture:
        camera = Camera.Camera(manual_exposure=False)
        image = camera.get_frame()
        calibration_dir.mkdir(exist_ok=True)
        image_dir.mkdir(exist_ok=True)
        image_number = 0
        while True:
            image_path = (
                image_dir
                / f"Checkerboard_{args.size_mm}_{args.num_cols}_{args.num_rows}_{image_number}.png"
            )
            if not image_path.exists():
                break
            image_number += 1
        cv2.imwrite(str(image_path), image)
        images.append(image_path)
    else:
        ret, mtx, dist, rvecs, tvecs = calibrate_chessboard(images)
        save_coefficients(mtx, dist, calibration_dir / "calibration.yaml")
        print(f"Saved calibration (RMS={ret:.4f}) to {calibration_dir / 'calibration.yaml'}")


if __name__ == "__main__":
    main()
