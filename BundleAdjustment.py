import argparse
from math import atan2, cos, sin
from pathlib import Path
import pickle
import time
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from CalibrateCamera import load_coefficients
from ExtractSamples import load_data
import Lights


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Estimate the 3D positions of the Camera and Lights using samples from ExtractSamples.py."
    )
    parser.add_argument("--data-dir", required=True, type=Path, help="Data directory")
    parser.add_argument(
        "--num-lights",
        type=int,
        default=Lights.NUM_LIGHTS,
        help="Number of lights in the string",
    )
    parser.add_argument(
        "--led-spacing",
        type=float,
        default=0.10,
        help="Physical spacing between consecutive LEDs [m] for metric scale",
    )
    return parser.parse_args()


def rotation_matrix_from_euler(roll, pitch, yaw):
    cr = cos(roll)
    sr = sin(roll)
    cp = cos(pitch)
    sp = sin(pitch)
    cy = cos(yaw)
    sy = sin(yaw)

    R = np.zeros((3, 3))
    R[0, 0] = cy * cp
    R[0, 1] = (cy * sp * sr) - (sy * cr)
    R[0, 2] = (cy * sp * cr) + (sy * sr)
    R[1, 0] = sy * cp
    R[1, 1] = (sy * sp * sr) + (cy * cr)
    R[1, 2] = (sy * sp * cr) - (cy * sr)
    R[2, 0] = -sp
    R[2, 1] = cp * sr
    R[2, 2] = cp * cr

    return R


def _triangulate_valid(poseA, poseB, uA, uB, max_reproj=0.05):
    """Triangulates 2D normalized points and returns (p3d, ok) after cheirality & reproj checks."""
    p4 = cv2.triangulatePoints(
        np.hstack(poseA), np.hstack(poseB), uA.reshape(2, 1), uB.reshape(2, 1)
    )
    if abs(p4[3, 0]) < 1e-8:
        return None, False
    p3 = p4[:3, 0] / p4[3, 0]
    for (R, t), uv in ((poseA, uA), (poseB, uB)):
        pc = R @ p3 + t.ravel()
        if pc[2] <= 1e-4:
            return None, False
        proj = pc[:2] / pc[2]
        if np.linalg.norm(proj - uv) > max_reproj:
            return None, False
    return p3, True


def _auto_initialize_sfm(cam_obs, num_lights):
    """Estimates initial camera poses and 3D points via parallax-aware incremental SfM."""
    n_cams = len(cam_obs)
    if n_cams < 2:
        raise ValueError("Need at least 2 viewpoints to reconstruct 3D light positions.")

    best_score = -1.0
    best_init = None
    for i in range(n_cams):
        for j in range(i + 1, n_cams):
            shared = sorted(set(cam_obs[i]) & set(cam_obs[j]))
            if len(shared) < 12:
                continue
            p0 = np.array([cam_obs[i][k] for k in shared], dtype=np.float64)
            p1 = np.array([cam_obs[j][k] for k in shared], dtype=np.float64)
            E, mask = cv2.findEssentialMat(
                p0, p1, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=0.01
            )
            if E is None or mask is None:
                continue
            inliers, R1, t1, _ = cv2.recoverPose(
                E, p0, p1, focal=1.0, pp=(0.0, 0.0), mask=mask
            )
            if inliers < 10:
                continue
            P0 = np.hstack([np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)])
            P1 = np.hstack([R1, t1])
            pts4d = cv2.triangulatePoints(P0, P1, p0.T, p1.T)
            valid = np.abs(pts4d[3]) > 1e-8
            if np.sum(valid) < 10:
                continue
            pts3 = (pts4d[:3, valid] / pts4d[3, valid]).T
            c1 = (-R1.T @ t1).ravel()
            v0 = pts3
            v1 = pts3 - c1
            z0 = v0[:, 2]
            z1 = (R1 @ pts3.T + t1)[2]
            front = (z0 > 1e-4) & (z1 > 1e-4)
            if np.sum(front) < 10:
                continue
            cos_ang = np.sum(v0[front] * v1[front], axis=1) / (
                np.linalg.norm(v0[front], axis=1) * np.linalg.norm(v1[front], axis=1) + 1e-9
            )
            med_ang_deg = float(np.rad2deg(np.median(np.arccos(np.clip(cos_ang, -1.0, 1.0)))))
            if med_ang_deg < 8.0 or med_ang_deg > 120.0:
                continue
            score = int(np.sum(front)) * float(np.sin(np.deg2rad(min(med_ang_deg, 45.0))))
            if score > best_score:
                best_score = score
                best_init = (i, j, R1, t1, shared)

    if best_init is None:
        # Fallback: pick pair with most shared points
        i0, i1 = max(
            ((i, j) for i in range(n_cams) for j in range(i + 1, n_cams)),
            key=lambda p: len(set(cam_obs[p[0]]) & set(cam_obs[p[1]])),
        )
        shared = sorted(set(cam_obs[i0]) & set(cam_obs[i1]))
        if len(shared) < 5:
            raise ValueError(
                f"Not enough shared lights ({len(shared)}) between viewpoints to initialize SfM."
            )
        p0 = np.array([cam_obs[i0][k] for k in shared], dtype=np.float64)
        p1 = np.array([cam_obs[i1][k] for k in shared], dtype=np.float64)
        E, mask = cv2.findEssentialMat(
            p0, p1, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999, threshold=0.01
        )
        if E is None:
            raise ValueError("Failed to compute Essential Matrix from initial viewpoint pair.")
        _, R1, t1, _ = cv2.recoverPose(
            E, p0, p1, focal=1.0, pp=(0.0, 0.0), mask=mask
        )
    else:
        i0, i1, R1, t1, shared = best_init

    poses_cv = {
        i0: (np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)),
        i1: (R1, t1),
    }
    pts3d = {}
    for k in shared:
        p3, ok = _triangulate_valid(poses_cv[i0], poses_cv[i1], cam_obs[i0][k], cam_obs[i1][k])
        if ok:
            pts3d[k] = p3

    # Greedily register remaining cameras with the most 2D-3D correspondences
    remaining = set(range(n_cams)) - set(poses_cv.keys())
    while remaining:
        best_c = max(remaining, key=lambda c: len(set(cam_obs[c]) & set(pts3d)))
        common = sorted(set(cam_obs[best_c]) & set(pts3d))
        if len(common) >= 4:
            obj = np.array([pts3d[k] for k in common], dtype=np.float64)
            img = np.array([cam_obs[best_c][k] for k in common], dtype=np.float64)
            ok, rvec, tvec, _ = cv2.solvePnPRansac(
                obj, img, np.eye(3), None, reprojectionError=0.02
            )
            if ok:
                R_c, _ = cv2.Rodrigues(rvec)
                poses_cv[best_c] = (R_c, tvec)
            else:
                poses_cv[best_c] = (np.eye(3, dtype=np.float64), np.zeros((3, 1)))
        else:
            poses_cv[best_c] = (np.eye(3, dtype=np.float64), np.zeros((3, 1)))
        remaining.remove(best_c)

        # Triangulate newly observable lights using widest-baseline pair
        for lid in range(num_lights):
            if lid in pts3d:
                continue
            views = [(c, cam_obs[c][lid]) for c in poses_cv if lid in cam_obs[c]]
            if len(views) >= 2:
                # Pick pair with largest camera center separation
                best_pair = None
                best_dist = -1.0
                for a_idx in range(len(views)):
                    cA, _ = views[a_idx]
                    RA, tA = poses_cv[cA]
                    posA = (-RA.T @ tA).ravel()
                    for b_idx in range(a_idx + 1, len(views)):
                        cB, _ = views[b_idx]
                        RB, tB = poses_cv[cB]
                        posB = (-RB.T @ tB).ravel()
                        d = float(np.linalg.norm(posA - posB))
                        if d > best_dist:
                            best_dist = d
                            best_pair = (views[a_idx], views[b_idx])
                if best_pair is not None:
                    (cA, uA), (cB, uB) = best_pair
                    p3, ok = _triangulate_valid(poses_cv[cA], poses_cv[cB], uA, uB)
                    if ok:
                        pts3d[lid] = p3

    # Convert OpenCV camera frame (+Z forward, +X right, +Y down)
    # to BundleAdjustment frame (+X forward, -Y right, -Z up)
    M = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    camera_pos = np.empty((n_cams, 6), dtype=float)
    for c in range(n_cams):
        R_c, t_c = poses_cv[c]
        R_ba = M @ R_c @ M.T
        t_ba = M @ t_c.ravel()
        camera_pos[c, :3] = cv2.Rodrigues(R_ba)[0].ravel()
        camera_pos[c, 3:] = t_ba

    points_3d = np.zeros((num_lights, 3), dtype=float)
    for lid, p in pts3d.items():
        if 0 <= lid < num_lights:
            points_3d[lid] = M @ p

    return camera_pos, points_3d


def initialize(data_dir, sample_names=None, num_lights=Lights.NUM_LIGHTS):
    data_dir = Path(data_dir)
    samples_dir = data_dir / "Raw_Samples"
    samples_data = load_data(samples_dir, sample_names=sample_names)
    ordered_names = list(samples_data.keys())
    n_cameras = len(ordered_names)

    camera_matrix, distortion_coeff = load_coefficients(data_dir)
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])

    cam_obs = []
    camera_indices_list = []
    point_indices_list = []
    normalized_list = []

    for cam_idx, sample_name in enumerate(ordered_names):
        _camera_position, frame_samples = samples_data[sample_name]
        best_per_light = {}
        for sample in frame_samples:
            x, y = sample.position()
            light_indices = sample.index()
            if len(light_indices) != 1:
                continue
            light_idx = light_indices[0]
            if 0 <= light_idx < num_lights:
                prev = best_per_light.get(light_idx)
                if (
                    prev is None
                    or sample.num_position_samples > prev[0].num_position_samples
                ):
                    best_per_light[light_idx] = (sample, float(x), float(y))

        obs_dict = {}
        if best_per_light:
            lids = list(best_per_light.keys())
            raw_pixels = np.array(
                [[[best_per_light[lid][1], best_per_light[lid][2]]] for lid in lids],
                dtype=np.float64,
            )
            norm_pts = cv2.undistortPoints(
                raw_pixels, camera_matrix, distortion_coeff
            ).reshape(-1, 2)
            for idx, lid in enumerate(lids):
                obs_dict[lid] = norm_pts[idx]
                camera_indices_list.append(cam_idx)
                point_indices_list.append(lid)
                normalized_list.append(norm_pts[idx])
        cam_obs.append(obs_dict)

    camera_indices = np.array(camera_indices_list, dtype=int)
    point_indices = np.array(point_indices_list, dtype=int)
    normalized_raw = (
        np.array(normalized_list, dtype=float)
        if normalized_list
        else np.empty((0, 2), dtype=float)
    )

    camera_pos, points_3d = _auto_initialize_sfm(cam_obs, num_lights)

    return (
        camera_pos,
        points_3d,
        camera_indices,
        point_indices,
        normalized_raw,
        ordered_names,
        (fx + fy) / 2.0,
    )


def rotate(points, rot_vecs):
    """Rotate points by given rotation vectors using Rodrigues' rotation formula."""
    theta = np.linalg.norm(rot_vecs, axis=1)[:, np.newaxis]
    with np.errstate(invalid="ignore"):
        v = rot_vecs / theta
        v = np.nan_to_num(v)
    dot = np.sum(points * v, axis=1)[:, np.newaxis]
    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    return (
        cos_theta * points
        + sin_theta * np.cross(v, points)
        + dot * (1 - cos_theta) * v
    )


def project(points, camera_pos):
    """Convert 3-D points to 2-D by projecting onto images."""
    normalized_proj = rotate(points, camera_pos[:, :3])
    normalized_proj += camera_pos[:, 3:6]
    denom = normalized_proj[:, 0, np.newaxis]
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    normalized_proj = -normalized_proj[:, 1:] / denom
    return normalized_proj


def fun(
    params,
    n_cameras,
    n_points,
    camera_indices,
    point_indices,
    normalized_warped,
    expected_max_distance=0.15,
    observed_pair_mask=None,
):
    """Compute residuals for camera parameters and 3-D coordinates."""
    camera_pos = params[: n_cameras * 6].reshape((n_cameras, 6))
    points_3d = params[n_cameras * 6 :].reshape((n_points, 3))
    normalized_proj = project(points_3d[point_indices], camera_pos[camera_indices])
    projection_residual = (normalized_proj - normalized_warped).ravel()

    point_distances = np.linalg.norm(points_3d[:-1, :] - points_3d[1:, :], axis=1)
    distance_residual = np.maximum(0.0, point_distances - expected_max_distance)
    if observed_pair_mask is not None:
        distance_residual = np.where(observed_pair_mask, distance_residual, 0.0)

    return np.concatenate([projection_residual, distance_residual])


def bundle_adjustment_sparsity(n_cameras, n_points, camera_indices, point_indices):
    m = camera_indices.size * 2 + (n_points - 1)
    n = n_cameras * 6 + n_points * 3
    A = lil_matrix((m, n), dtype=int)

    i = np.arange(camera_indices.size)
    for s in range(6):
        A[2 * i, camera_indices * 6 + s] = 1
        A[2 * i + 1, camera_indices * 6 + s] = 1

    for s in range(3):
        A[2 * i, n_cameras * 6 + point_indices * 3 + s] = 1
        A[2 * i + 1, n_cameras * 6 + point_indices * 3 + s] = 1

    j = np.arange(n_points - 1)
    for s in range(3 * 2):
        A[camera_indices.size * 2 + j, n_cameras * 6 + j * 3 + s] = 1

    return A


def visualize(params, n_cameras, n_points):
    import matplotlib.pyplot as plt

    fig = plt.figure(1)
    ax = fig.add_subplot(111, projection="3d")
    lights_offset = n_cameras * 6

    lights_3d = params[lights_offset:].reshape((n_points, 3))

    camera_pos = params[: n_cameras * 6].reshape((n_cameras, 6))
    camera_arrows = np.empty((n_cameras, 6), dtype=float)
    for i in range(0, n_cameras):
        R = np.empty((3, 3), dtype=float)
        cv2.Rodrigues(camera_pos[i, :3], R)
        camera_arrows[i, :3] = np.transpose(-R) @ camera_pos[i, 3:]
        camera_arrows[i, 3:] = np.transpose(R) @ np.array([0.1, 0.0, 0.0])

    ax.quiver(
        camera_arrows[:, 0],
        camera_arrows[:, 1],
        camera_arrows[:, 2],
        camera_arrows[:, 3],
        camera_arrows[:, 4],
        camera_arrows[:, 5],
        color="r",
    )
    ax.scatter(lights_3d[:, 0], lights_3d[:, 1], lights_3d[:, 2])
    plt.show()


def _alignment_rotation_from_cameras(opt_camera_pos):
    """Builds a right-handed rotation matrix aligning average camera-up to +Z."""
    up_vectors = []
    cam0_forward = None
    for i in range(opt_camera_pos.shape[0]):
        R_cam, _ = cv2.Rodrigues(opt_camera_pos[i, :3])
        up_vectors.append(R_cam.T @ np.array([0.0, 0.0, 1.0]))
        if i == 0:
            cam0_forward = R_cam.T @ np.array([1.0, 0.0, 0.0])

    w = np.mean(up_vectors, axis=0)
    w_norm = np.linalg.norm(w)
    if w_norm < 1e-9:
        return np.eye(3)
    w /= w_norm

    u = cam0_forward - np.dot(cam0_forward, w) * w
    u_norm = np.linalg.norm(u)
    if u_norm < 1e-6:
        fallback = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = fallback - np.dot(fallback, w) * w
        u_norm = np.linalg.norm(u)
    u /= u_norm
    v = np.cross(w, u)
    return np.vstack([u, v, w])


def _scale_by_led_spacing(points_3d, led_spacing, valid_mask=None):
    """Computes scale factor so median consecutive LED spacing matches led_spacing [m]."""
    if led_spacing is None or led_spacing <= 0 or len(points_3d) < 2:
        return 1.0
    if valid_mask is None:
        valid_mask = np.any(points_3d != 0.0, axis=1)
    pair_mask = valid_mask[:-1] & valid_mask[1:]
    if not np.any(pair_mask):
        return 1.0
    dists = np.linalg.norm(points_3d[1:] - points_3d[:-1], axis=1)[pair_mask]
    dists = dists[dists > 1e-6]
    if len(dists) == 0:
        return 1.0
    median_dist = float(np.median(dists))
    return led_spacing / median_dist


def run_bundle_adjustment(
    data_dir,
    sample_names=None,
    num_lights=Lights.NUM_LIGHTS,
    led_spacing=0.10,
):
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    (
        camera_pos,
        points_3d,
        camera_indices,
        point_indices,
        normalized_warped,
        ordered_names,
        focal_px,
    ) = initialize(data_dir, sample_names=sample_names, num_lights=num_lights)

    if len(normalized_warped) == 0:
        raise ValueError("No valid light observations found in selected samples.")

    n_cameras = camera_pos.shape[0]
    n_points = points_3d.shape[0]

    # Any light with < 2 observations is under-constrained (cannot be triangulated).
    # Exclude < 2-observation lights from BA and interpolate them along the wire afterward.
    from collections import Counter

    obs_counts = Counter(point_indices.tolist())
    solvable_mask = np.array([obs_counts[i] >= 2 for i in range(n_points)], dtype=bool)
    keep_obs = np.array([solvable_mask[pid] for pid in point_indices], dtype=bool)
    if np.sum(keep_obs) < 10:
        raise ValueError("Not enough lights observed in >= 2 viewpoints to solve SLAM.")

    camera_indices = camera_indices[keep_obs]
    point_indices = point_indices[keep_obs]
    normalized_warped = normalized_warped[keep_obs]

    # Fill any un-triangulated solvable lights from neighbors so none start at [0,0,0]
    tri_mask = np.any(points_3d != 0.0, axis=1) & solvable_mask
    if np.any(tri_mask):
        tri_indices = np.where(tri_mask)[0]
        for idx in np.where(solvable_mask & ~tri_mask)[0]:
            pos = np.searchsorted(tri_indices, idx)
            if pos == 0:
                points_3d[idx] = points_3d[tri_indices[0]]
            elif pos == len(tri_indices):
                points_3d[idx] = points_3d[tri_indices[-1]]
            else:
                i0, i1 = tri_indices[pos - 1], tri_indices[pos]
                alpha = (idx - i0) / float(i1 - i0)
                points_3d[idx] = (1.0 - alpha) * points_3d[i0] + alpha * points_3d[i1]

    # Scale initial SfM reconstruction to metric units using known LED wire spacing
    observed_mask = solvable_mask.copy()
    observed_pair_mask = observed_mask[:-1] & observed_mask[1:]

    init_scale = _scale_by_led_spacing(points_3d, led_spacing, valid_mask=observed_mask)
    points_3d *= init_scale
    camera_pos[:, 3:] *= init_scale
    expected_max_distance = led_spacing * 1.5 if led_spacing and led_spacing > 0 else 0.15

    x0 = np.hstack((camera_pos.ravel(), points_3d.ravel()))

    init_res = fun(
        x0,
        n_cameras,
        n_points,
        camera_indices,
        point_indices,
        normalized_warped,
        expected_max_distance,
        observed_pair_mask,
    )
    initial_cost = 0.5 * float(np.sum(init_res**2))

    A = bundle_adjustment_sparsity(n_cameras, n_points, camera_indices, point_indices)
    t0 = time.time()
    # Pass 1: coarse f_scale (~70 px) to pull in cameras with rough initial poses
    res1 = least_squares(
        fun,
        x0,
        jac_sparsity=A,
        verbose=0,
        x_scale="jac",
        ftol=1e-3,
        max_nfev=80,
        method="trf",
        loss="soft_l1",
        f_scale=0.05,
        args=(
            n_cameras,
            n_points,
            camera_indices,
            point_indices,
            normalized_warped,
            expected_max_distance,
            observed_pair_mask,
        ),
    )
    # Pass 2: fine f_scale (~7 px) to downweight mis-decoded / reflection outliers
    res2 = least_squares(
        fun,
        res1.x,
        jac_sparsity=A,
        verbose=0,
        x_scale="jac",
        ftol=1e-4,
        max_nfev=80,
        method="trf",
        loss="soft_l1",
        f_scale=0.005,
        args=(
            n_cameras,
            n_points,
            camera_indices,
            point_indices,
            normalized_warped,
            expected_max_distance,
            observed_pair_mask,
        ),
    )

    # Prune gross outlier observations (> max(40 px, 6 * median)) and polish
    tmp_cam = res2.x[: n_cameras * 6].reshape((n_cameras, 6))
    tmp_pts = res2.x[n_cameras * 6 :].reshape((n_points, 3))
    tmp_err_px = (
        np.linalg.norm(
            project(tmp_pts[point_indices], tmp_cam[camera_indices]) - normalized_warped,
            axis=1,
        )
        * focal_px
    )
    inlier_thresh = max(40.0, 6.0 * float(np.median(tmp_err_px)))
    inlier_mask = tmp_err_px <= inlier_thresh

    if np.sum(inlier_mask) >= 10 and not np.all(inlier_mask):
        in_cam_idx = camera_indices[inlier_mask]
        in_pt_idx = point_indices[inlier_mask]
        in_norm = normalized_warped[inlier_mask]
        in_obs_mask = np.zeros(n_points, dtype=bool)
        in_obs_mask[np.unique(in_pt_idx)] = True
        in_pair_mask = in_obs_mask[:-1] & in_obs_mask[1:]
        A_in = bundle_adjustment_sparsity(n_cameras, n_points, in_cam_idx, in_pt_idx)
        res = least_squares(
            fun,
            res2.x,
            jac_sparsity=A_in,
            verbose=0,
            x_scale="jac",
            ftol=1e-4,
            max_nfev=80,
            method="trf",
            loss="soft_l1",
            f_scale=0.005,
            args=(
                n_cameras,
                n_points,
                in_cam_idx,
                in_pt_idx,
                in_norm,
                expected_max_distance,
                in_pair_mask,
            ),
        )
        eval_cam_idx, eval_pt_idx, eval_norm = in_cam_idx, in_pt_idx, in_norm
        observed_mask = in_obs_mask
    else:
        res = res2
        eval_cam_idx, eval_pt_idx, eval_norm = (
            camera_indices,
            point_indices,
            normalized_warped,
        )

    elapsed = time.time() - t0

    opt_camera_pos = res.x[: n_cameras * 6].reshape((n_cameras, 6))
    opt_points_raw = res.x[n_cameras * 6 :].reshape((n_points, 3))

    proj_err_norm = project(
        opt_points_raw[eval_pt_idx], opt_camera_pos[eval_cam_idx]
    ) - eval_norm
    per_obs_norm = np.linalg.norm(proj_err_norm, axis=1)
    per_obs_px = per_obs_norm * focal_px

    # Align both points and camera poses: X/Y ground plane, +Z up (from camera-up)
    R_align = _alignment_rotation_from_cameras(opt_camera_pos)
    rotated_points = (R_align @ opt_points_raw.T).T

    final_scale = _scale_by_led_spacing(rotated_points, led_spacing, valid_mask=observed_mask)
    rotated_points *= final_scale

    obs_pts = rotated_points[observed_mask]
    offset = np.array([
        float(np.mean(obs_pts[:, 0])),
        float(np.mean(obs_pts[:, 1])),
        float(np.min(obs_pts[:, 2])),
    ])
    rotated_points -= offset

    # Interpolate any unobserved/unsolvable lights along the wire between nearest solved neighbors
    if not np.all(observed_mask) and np.any(observed_mask):
        obs_indices = np.where(observed_mask)[0]
        for idx in np.where(~observed_mask)[0]:
            pos = np.searchsorted(obs_indices, idx)
            if pos == 0:
                rotated_points[idx] = rotated_points[obs_indices[0]]
            elif pos == len(obs_indices):
                rotated_points[idx] = rotated_points[obs_indices[-1]]
            else:
                i0, i1 = obs_indices[pos - 1], obs_indices[pos]
                alpha = (idx - i0) / float(i1 - i0)
                rotated_points[idx] = (1.0 - alpha) * rotated_points[i0] + alpha * rotated_points[i1]

    unsolved_lights = [int(i) for i in np.where(~observed_mask)[0]]

    cameras_out = []
    for i, name in enumerate(ordered_names):
        R_cam, _ = cv2.Rodrigues(opt_camera_pos[i, :3])
        cam_pos_raw = -R_cam.T @ opt_camera_pos[i, 3:]
        cam_dir_raw = R_cam.T @ np.array([1.0, 0.0, 0.0])
        cam_pos_aligned = (R_align @ cam_pos_raw) * final_scale - offset
        cam_dir_aligned = R_align @ cam_dir_raw
        cameras_out.append(
            {
                "name": name,
                "position": cam_pos_aligned.tolist(),
                "direction": cam_dir_aligned.tolist(),
            }
        )

    scores = {
        "initial_cost": initial_cost,
        "final_cost": float(res.cost),
        "nfev": int(res.nfev),
        "status": int(res.status),
        "message": str(res.message),
        "rms_reproj_px": float(np.sqrt(np.mean(per_obs_px**2))),
        "mean_reproj_px": float(np.mean(per_obs_px)),
        "max_reproj_px": float(np.max(per_obs_px)),
        "n_cameras": int(n_cameras),
        "n_observations": int(len(per_obs_px)),
        "observed_lights": int(np.sum(observed_mask)),
        "unsolved_lights": unsolved_lights,
        "total_lights": int(n_points),
        "elapsed_sec": round(elapsed, 2),
    }

    return {
        "res": res,
        "rotated_points": rotated_points,
        "cameras": cameras_out,
        "scores": scores,
        "debug_meta": (n_cameras, n_points, camera_indices, point_indices, normalized_warped),
    }


def main():
    args = parse_arguments()
    output = run_bundle_adjustment(
        args.data_dir, num_lights=args.num_lights, led_spacing=args.led_spacing
    )
    print(f"Optimization took {output['scores']['elapsed_sec']:.1f}s")
    print(f"Scores: {output['scores']}")

    with open(args.data_dir / "solution_bundleAdjustment_dbg.pkl", "wb") as dmp_file:
        pickle.dump(output["res"], dmp_file, pickle.HIGHEST_PROTOCOL)
        pickle.dump(output["debug_meta"], dmp_file, pickle.HIGHEST_PROTOCOL)

    with open(args.data_dir / "solution.pkl", "wb") as dmp_file:
        pickle.dump(output["rotated_points"], dmp_file, pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
