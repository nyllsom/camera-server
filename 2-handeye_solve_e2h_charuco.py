#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import time
import argparse
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import cv2
from scipy.optimize import least_squares


# =========================================================
# SE(3) helpers
# =========================================================
def Rt_to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def T_inv(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def params_to_T(p6: np.ndarray) -> np.ndarray:
    rvec = np.asarray(p6[:3], dtype=np.float64).reshape(3, 1)
    t = np.asarray(p6[3:6], dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    return Rt_to_T(R, t)


def se3_residual_from_T(T: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(T[:3, :3])
    return np.hstack([rvec.flatten(), T[:3, 3]])


def rot_angle_deg(R: np.ndarray) -> float:
    tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def _ensure_T4(T: np.ndarray, name: str) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got {T.shape}")
    return T


def _ensure_K3(K: np.ndarray) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got {K.shape}")
    return K


def _ensure_dist5(dist: np.ndarray) -> np.ndarray:
    dist = np.asarray(dist, dtype=np.float64).reshape(-1, 1)
    if dist.shape[0] < 5:
        dist = np.vstack([dist, np.zeros((5 - dist.shape[0], 1), dtype=np.float64)])
    return dist


# =========================================================
# Intrinsics loader
# =========================================================
def load_rgb_intrinsics_from_new_json(path: str) -> Tuple[Tuple[int, int], np.ndarray, np.ndarray]:
    j = json.load(open(path, "r", encoding="utf-8"))
    w = int(j["image_size"]["width"])
    h = int(j["image_size"]["height"])
    if "rgb" not in j or "K" not in j["rgb"]:
        raise ValueError("intrinsics json missing rgb.K")
    K = _ensure_K3(np.array(j["rgb"]["K"], dtype=np.float64))
    dist5 = j["rgb"].get("dist_opencv_5", [0, 0, 0, 0, 0])
    dist = _ensure_dist5(np.array(dist5, dtype=np.float64))
    return (w, h), K, dist


def try_load_intrinsics_from_dataset_meta(meta: Dict[str, Any]) -> Optional[Tuple[Tuple[int, int], np.ndarray, np.ndarray]]:
    try:
        img_size = meta.get("image_size", None)
        intr = meta.get("intrinsics", None)
        if img_size is None or intr is None:
            return None
        w = int(img_size["width"])
        h = int(img_size["height"])
        rgb = intr.get("rgb", {})
        K = _ensure_K3(np.array(rgb["K"], dtype=np.float64))
        dist5 = rgb.get("dist_opencv_5", [0, 0, 0, 0, 0])
        dist = _ensure_dist5(np.array(dist5, dtype=np.float64))
        return (w, h), K, dist
    except Exception:
        return None


def try_load_intrinsics_from_sample(rec: Dict[str, Any]) -> Optional[Tuple[Tuple[int, int], np.ndarray, np.ndarray]]:
    try:
        sz = rec.get("image_size", None)
        if sz is None:
            return None
        w = int(sz["width"])
        h = int(sz["height"])
        if "K" not in rec:
            return None
        K = _ensure_K3(np.array(rec["K"], dtype=np.float64))
        dist5 = rec.get("dist_opencv_5", [0, 0, 0, 0, 0])
        dist = _ensure_dist5(np.array(dist5, dtype=np.float64))
        return (w, h), K, dist
    except Exception:
        return None


# =========================================================
# Charuco / PnP (robust + quality gating)
# =========================================================
def get_aruco_dictionary(name: str) -> "cv2.aruco_Dictionary":
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco not found. Install opencv-contrib-python.")
    aruco = cv2.aruco
    if not hasattr(aruco, name):
        raise ValueError(f"Unknown dictionary: {name}")
    return aruco.getPredefinedDictionary(getattr(aruco, name))


def make_charuco_board(squares_x: int, squares_y: int, square_len_mm: float, marker_len_mm: float, dict_name: str):
    aruco = cv2.aruco
    dictionary = get_aruco_dictionary(dict_name)
    square_len = float(square_len_mm) / 1000.0
    marker_len = float(marker_len_mm) / 1000.0
    board = aruco.CharucoBoard((squares_x, squares_y), square_len, marker_len, dictionary)
    return board, dictionary


def _charuco_correspondences(board, charuco_corners, charuco_ids):
    obj_all = board.getChessboardCorners()  # (N,3)
    ids = np.asarray(charuco_ids, dtype=np.int32).reshape(-1)
    img = np.asarray(charuco_corners, dtype=np.float64).reshape(-1, 2)
    obj = obj_all[ids].astype(np.float64).reshape(-1, 3)
    return obj, img


def _reproj_rmse(obj_pts: np.ndarray, img_pts: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, K: np.ndarray, dist: np.ndarray) -> float:
    proj, _ = cv2.projectPoints(obj_pts.reshape(-1, 1, 3), rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = proj - img_pts.reshape(-1, 2)
    rmse = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))
    return rmse


def estimate_T_cam_target_from_image_pnp(
    bgr: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    board,
    dictionary,
    *,
    min_charuco_corners: int = 40,
    ransac_thresh_px: float = 2.0,
    ransac_iters: int = 800,
    ransac_conf: float = 0.999,
    min_inliers: int = 12,
    max_reproj_rmse_px: float = 1.5,
    do_refine_lm: bool = True,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Return:
      - T_cam_target (4x4) or None
      - diagnostics dict with corner count / inliers / reproj rmse etc.
    """
    aruco = cv2.aruco
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    detector_params = aruco.DetectorParameters()
    if hasattr(aruco, "CORNER_REFINE_SUBPIX"):
        detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.cornerRefinementWinSize = 7
    detector_params.cornerRefinementMaxIterations = 50
    detector_params.cornerRefinementMinAccuracy = 0.05

    ch_corners = ch_ids = None
    # prefer new CharucoDetector if available
    if hasattr(aruco, "CharucoDetector"):
        try:
            cd = aruco.CharucoDetector(board)
            ch_corners, ch_ids, marker_corners, marker_ids = cd.detectBoard(gray)
        except Exception:
            ch_corners, ch_ids = None, None
    else:
        if hasattr(aruco, "ArucoDetector"):
            det = aruco.ArucoDetector(dictionary, detector_params)
            marker_corners, marker_ids, rejected = det.detectMarkers(gray)
        else:
            marker_corners, marker_ids, rejected = aruco.detectMarkers(gray, dictionary, parameters=detector_params)

        if marker_ids is None or len(marker_ids) == 0:
            return None, {"ok": False, "reason": "no_markers"}

        try:
            aruco.refineDetectedMarkers(gray, board, marker_corners, marker_ids, rejected)
        except Exception:
            pass

        try:
            _, ch_corners, ch_ids = aruco.interpolateCornersCharuco(marker_corners, marker_ids, gray, board)
        except Exception:
            return None, {"ok": False, "reason": "interpolate_failed"}

    if ch_ids is None or ch_corners is None:
        return None, {"ok": False, "reason": "no_charuco"}

    n_corners = int(len(ch_ids))
    if n_corners < int(min_charuco_corners):
        return None, {"ok": False, "reason": "too_few_corners", "n_corners": n_corners}

    obj_pts, img_pts = _charuco_correspondences(board, ch_corners, ch_ids)

    obj_pts_ = obj_pts.reshape(-1, 1, 3)
    img_pts_ = img_pts.reshape(-1, 1, 2)

    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        objectPoints=obj_pts_,
        imagePoints=img_pts_,
        cameraMatrix=K,
        distCoeffs=dist,
        flags=cv2.SOLVEPNP_ITERATIVE,
        iterationsCount=int(ransac_iters),
        reprojectionError=float(ransac_thresh_px),
        confidence=float(ransac_conf),
    )
    if (not ok) or rvec is None or tvec is None or inliers is None:
        return None, {"ok": False, "reason": "pnp_ransac_failed", "n_corners": n_corners}

    inliers = inliers.reshape(-1)
    n_inl = int(len(inliers))
    if n_inl < int(min_inliers):
        return None, {"ok": False, "reason": "too_few_inliers", "n_corners": n_corners, "n_inliers": n_inl}

    # refine on inliers
    obj_in = obj_pts[inliers].reshape(-1, 1, 3)
    img_in = img_pts[inliers].reshape(-1, 1, 2)

    try:
        ok2, rvec, tvec = cv2.solvePnP(
            obj_in, img_in, K, dist, rvec, tvec, True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok2:
            return None, {"ok": False, "reason": "pnp_refine_failed", "n_corners": n_corners, "n_inliers": n_inl}
    except Exception:
        return None, {"ok": False, "reason": "pnp_refine_exc", "n_corners": n_corners, "n_inliers": n_inl}

    if do_refine_lm and hasattr(cv2, "solvePnPRefineLM"):
        try:
            rvec, tvec = cv2.solvePnPRefineLM(obj_in, img_in, K, dist, rvec, tvec)
        except Exception:
            pass

    rmse = _reproj_rmse(obj_in.reshape(-1, 3), img_in.reshape(-1, 2), rvec, tvec, K, dist)
    if rmse > float(max_reproj_rmse_px):
        return None, {"ok": False, "reason": "reproj_rmse_too_high", "rmse_px": rmse, "n_corners": n_corners, "n_inliers": n_inl}

    Rm, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)

    return T, {"ok": True, "n_corners": n_corners, "n_inliers": n_inl, "rmse_px": rmse}


# =========================================================
# Eye-to-hand solve (robust + outlier rejection + sane scaling)
#   T_base_gripper * Y  ==  X * T_cam_target
#   Solve X=T_base_cam and Y=T_gripper_target
# =========================================================
def _handeye_errors(X: np.ndarray, Y: np.ndarray, T_bg_list: List[np.ndarray], T_ct_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    ang_errs = []
    trans_errs = []
    for T_bg, T_ct in zip(T_bg_list, T_ct_list):
        T_bt_robot = T_bg @ Y
        T_bt_cam = X @ T_ct
        D = T_inv(T_bt_cam) @ T_bt_robot
        ang_errs.append(rot_angle_deg(D[:3, :3]))
        trans_errs.append(float(np.linalg.norm(D[:3, 3])))
    return np.asarray(ang_errs, np.float64), np.asarray(trans_errs, np.float64)


def residuals_scaled(
    p12: np.ndarray,
    T_bg_list: List[np.ndarray],
    T_ct_list: List[np.ndarray],
    rot_sigma_rad: float,
    trans_sigma_m: float,
) -> np.ndarray:
    """
    Use sigma scaling to avoid 'w_trans=1000' blow-ups and keep optimizer stable:
      rvec ~ rad,  t ~ m
    """
    X = params_to_T(p12[0:6])   # T_base_cam
    Y = params_to_T(p12[6:12])  # T_gripper_target
    Xinv = T_inv(X)

    res_all = []
    for T_bg, T_ct in zip(T_bg_list, T_ct_list):
        E = Xinv @ T_bg @ Y @ T_inv(T_ct)
        e = se3_residual_from_T(E)  # [rx,ry,rz, tx,ty,tz]
        res_all.append(np.hstack([e[:3] / rot_sigma_rad, e[3:] / trans_sigma_m]))
    return np.concatenate(res_all)


def solve_handeye_robust(
    T_bg_list: List[np.ndarray],
    T_ct_list: List[np.ndarray],
    *,
    rot_sigma_deg: float = 2.0,
    trans_sigma_mm: float = 20.0,
    loss: str = "huber",
    f_scale: float = 1.0,
    max_nfev: int = 12000,
) -> Tuple[np.ndarray, np.ndarray, Any]:
    rot_sigma_rad = float(np.deg2rad(rot_sigma_deg))
    trans_sigma_m = float(trans_sigma_mm) / 1000.0

    # init at zeros is OK but can fall into bad basin; do a mild random multi-start
    best = None
    best_cost = float("inf")

    rng = np.random.default_rng(0)

    # small perturbations: ~ few degrees and few cm
    for k in range(8):
        p0 = np.zeros(12, dtype=np.float64)
        p0[:3] = rng.normal(0.0, np.deg2rad(5.0), size=3)   # X rot
        p0[3:6] = rng.normal(0.0, 0.05, size=3)            # X trans (m)
        p0[6:9] = rng.normal(0.0, np.deg2rad(5.0), size=3) # Y rot
        p0[9:12] = rng.normal(0.0, 0.05, size=3)           # Y trans (m)

        opt = least_squares(
            residuals_scaled, p0,
            args=(T_bg_list, T_ct_list, rot_sigma_rad, trans_sigma_m),
            loss=loss, f_scale=f_scale,
            max_nfev=max_nfev,
        )
        if float(opt.cost) < best_cost and bool(opt.success):
            best = opt
            best_cost = float(opt.cost)

    if best is None:
        # fallback: single run
        p0 = np.zeros(12, dtype=np.float64)
        best = least_squares(
            residuals_scaled, p0,
            args=(T_bg_list, T_ct_list, rot_sigma_rad, trans_sigma_m),
            loss=loss, f_scale=f_scale,
            max_nfev=max_nfev,
        )

    X = params_to_T(best.x[0:6])
    Y = params_to_T(best.x[6:12])
    return X, Y, best


def solve_with_outlier_rejection(
    T_bg_list: List[np.ndarray],
    T_ct_list: List[np.ndarray],
    *,
    trans_reject_p: float = 90.0,
    rot_reject_p: float = 90.0,
    min_keep: int = 20,
) -> Tuple[np.ndarray, np.ndarray, Any, Dict[str, Any]]:
    # stage-1
    X1, Y1, opt1 = solve_handeye_robust(T_bg_list, T_ct_list)

    ang1, tr1 = _handeye_errors(X1, Y1, T_bg_list, T_ct_list)
    thr_t = float(np.percentile(tr1, trans_reject_p))
    thr_r = float(np.percentile(ang1, rot_reject_p))

    keep = [i for i in range(len(T_bg_list)) if (tr1[i] <= thr_t and ang1[i] <= thr_r)]
    if len(keep) < int(min_keep):
        keep = list(np.argsort(tr1)[:max(int(min_keep), len(T_bg_list)//2)])

    T_bg2 = [T_bg_list[i] for i in keep]
    T_ct2 = [T_ct_list[i] for i in keep]

    # stage-2 (tighter sigmas)
    X2, Y2, opt2 = solve_handeye_robust(
        T_bg2, T_ct2,
        rot_sigma_deg=1.0,
        trans_sigma_mm=10.0,
        loss="huber",
        f_scale=1.0,
        max_nfev=15000,
    )

    diag = {
        "stage1": {
            "success": bool(opt1.success),
            "cost": float(opt1.cost),
            "rot_err_deg": {
                "median": float(np.median(ang1)),
                "p95": float(np.percentile(ang1, 95)),
                "max": float(np.max(ang1)),
            },
            "trans_err_m": {
                "median": float(np.median(tr1)),
                "p95": float(np.percentile(tr1, 95)),
                "max": float(np.max(tr1)),
            },
        },
        "outlier_rejection": {
            "rot_reject_p": float(rot_reject_p),
            "trans_reject_p": float(trans_reject_p),
            "rot_thresh_deg": float(thr_r),
            "trans_thresh_m": float(thr_t),
            "kept": int(len(keep)),
            "total": int(len(T_bg_list)),
        },
        "keep_indices": keep[:5000],
        "stage2": {
            "success": bool(opt2.success),
            "cost": float(opt2.cost),
            "used": int(len(keep)),
        },
    }
    return X2, Y2, opt2, diag


# =========================================================
# Dataset parsing
# =========================================================
def read_dataset_jsonl(path: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    meta = None
    samples: List[Dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if isinstance(rec, dict) and rec.get("type", None) == "meta":
            meta = rec
            continue
        if isinstance(rec, dict) and rec.get("type", None) == "sample":
            samples.append(rec)
            continue
        if isinstance(rec, dict) and "image" in rec and "T_base_gripper" in rec:
            samples.append(rec)
    return meta, samples


def _guess_unit_maybe_mm(T_bg_list: List[np.ndarray]) -> str:
    # crude: typical xArm base->tcp position is ~0.2~0.8 m
    # If numbers look like hundreds, it's probably mm.
    ts = np.array([T[:3, 3] for T in T_bg_list], dtype=np.float64)
    med = float(np.median(np.linalg.norm(ts, axis=1)))
    if med > 5.0:  # >5m is impossible for desktop arm => likely mm
        return "mm"
    return "m"


# =========================================================
# Main
# =========================================================
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--dataset", default="./dataset.jsonl")
    ap.add_argument("--out", default="./extrinsics.json")

    ap.add_argument("--intrinsics-json", default=None,
                    help="override intrinsics for ALL samples")

    ap.add_argument("--dictionary", default=None)
    ap.add_argument("--squares-x", type=int, default=None)
    ap.add_argument("--squares-y", type=int, default=None)
    ap.add_argument("--square-len-mm", type=float, default=None)
    ap.add_argument("--marker-len-mm", type=float, default=None)

    # PnP quality
    ap.add_argument("--min-charuco-corners", type=int, default=40)
    ap.add_argument("--ransac-thresh-px", type=float, default=2.0)
    ap.add_argument("--ransac-iters", type=int, default=800)
    ap.add_argument("--max-reproj-rmse", type=float, default=1.5)
    ap.add_argument("--min-inliers", type=int, default=12)

    ap.add_argument("--recompute-tct", action="store_true",
                    help="ignore sample.T_cam_target and recompute from images using Charuco PnP")

    ap.add_argument("--min-usable", type=int, default=20)

    # outlier rejection
    ap.add_argument("--reject-trans-p", type=float, default=90.0,
                    help="reject samples above this percentile of translation error after stage-1")
    ap.add_argument("--reject-rot-p", type=float, default=90.0,
                    help="reject samples above this percentile of rotation error after stage-1")

    args = ap.parse_args()

    ds_path = Path(args.dataset)
    if not ds_path.exists():
        raise SystemExit(f"dataset not found: {ds_path}")

    meta, samples = read_dataset_jsonl(str(ds_path))
    if not samples:
        raise SystemExit("dataset has no samples (type=sample). Did you press 's' in capture?")

    DEFAULTS = dict(dictionary="DICT_5X5_100", squares_x=6, squares_y=9, square_len_mm=25.0, marker_len_mm=18.0)
    board_cfg = DEFAULTS.copy()

    if meta and "charuco" in meta:
        c = meta["charuco"]
        board_cfg.update({
            "dictionary": c.get("dictionary", board_cfg["dictionary"]),
            "squares_x": int(c.get("squares_x", board_cfg["squares_x"])),
            "squares_y": int(c.get("squares_y", board_cfg["squares_y"])),
            "square_len_mm": float(c.get("square_len_mm", board_cfg["square_len_mm"])),
            "marker_len_mm": float(c.get("marker_len_mm", board_cfg["marker_len_mm"])),
        })

    if args.dictionary is not None: board_cfg["dictionary"] = args.dictionary
    if args.squares_x is not None: board_cfg["squares_x"] = args.squares_x
    if args.squares_y is not None: board_cfg["squares_y"] = args.squares_y
    if args.square_len_mm is not None: board_cfg["square_len_mm"] = args.square_len_mm
    if args.marker_len_mm is not None: board_cfg["marker_len_mm"] = args.marker_len_mm

    board, dictionary = make_charuco_board(
        board_cfg["squares_x"], board_cfg["squares_y"],
        board_cfg["square_len_mm"], board_cfg["marker_len_mm"],
        board_cfg["dictionary"]
    )

    global_intr = None
    if args.intrinsics_json:
        global_intr = load_rgb_intrinsics_from_new_json(args.intrinsics_json)

    meta_intr = try_load_intrinsics_from_dataset_meta(meta) if meta is not None else None

    T_bg_list: List[np.ndarray] = []
    T_ct_list: List[np.ndarray] = []
    diag_rows: List[Dict[str, Any]] = []
    skipped = 0

    for i, rec in enumerate(samples):
        img_path = rec.get("image", None)
        if not img_path:
            skipped += 1
            diag_rows.append({"idx": i, "ok": False, "reason": "no_image"})
            continue

        T_bg = _ensure_T4(np.array(rec["T_base_gripper"], dtype=np.float64), "T_base_gripper")

        bgr = cv2.imread(img_path)
        if bgr is None:
            skipped += 1
            diag_rows.append({"idx": i, "image": img_path, "ok": False, "reason": "imread_failed"})
            continue

        # intrinsics
        intr = None
        intr_source = None
        if global_intr is not None:
            intr = global_intr
            intr_source = "cli_intrinsics_json"
        else:
            s_intr = try_load_intrinsics_from_sample(rec)
            if s_intr is not None:
                intr = s_intr
                intr_source = "sample"
            elif meta_intr is not None:
                intr = meta_intr
                intr_source = "dataset_meta"

        if intr is None:
            skipped += 1
            diag_rows.append({"idx": i, "image": img_path, "ok": False, "reason": "no_intrinsics"})
            continue

        (w, h), K, dist = intr
        if bgr.shape[1] != w or bgr.shape[0] != h:
            skipped += 1
            diag_rows.append({
                "idx": i, "image": img_path, "ok": False,
                "reason": f"image_size_mismatch(img={bgr.shape[1]}x{bgr.shape[0]},K={w}x{h})",
                "intr_source": intr_source
            })
            continue

        # T_cam_target
        if args.recompute_tct or ("T_cam_target" not in rec):
            T_ct, pnp_diag = estimate_T_cam_target_from_image_pnp(
                bgr=bgr, K=K, dist=dist, board=board, dictionary=dictionary,
                min_charuco_corners=int(args.min_charuco_corners),
                ransac_thresh_px=float(args.ransac_thresh_px),
                ransac_iters=int(args.ransac_iters),
                min_inliers=int(args.min_inliers),
                max_reproj_rmse_px=float(args.max_reproj_rmse),
                do_refine_lm=True,
            )
            if T_ct is None:
                skipped += 1
                row = {"idx": i, "image": img_path, "ok": False, "reason": "pnp_failed", "intr_source": intr_source}
                row.update(pnp_diag)
                diag_rows.append(row)
                continue
            T_ct = _ensure_T4(T_ct, "T_cam_target(recomputed)")
            row = {"idx": i, "image": img_path, "ok": True, "intr_source": intr_source, "tct_source": "pnp"}
            row.update(pnp_diag)
            diag_rows.append(row)
        else:
            T_ct = _ensure_T4(np.array(rec["T_cam_target"], dtype=np.float64), "T_cam_target")
            diag_rows.append({"idx": i, "image": img_path, "ok": True, "intr_source": intr_source, "tct_source": "dataset"})

        T_bg_list.append(T_bg)
        T_ct_list.append(T_ct)

    used = len(T_bg_list)
    print(f"[handeye] usable samples: {used}, skipped: {skipped}")
    if used < int(args.min_usable):
        raise SystemExit(f"Too few usable samples ({used} < {args.min_usable}). Increase capture or loosen PnP gating slightly.")

    # quick unit sanity hint
    unit_guess = _guess_unit_maybe_mm(T_bg_list)
    if unit_guess == "mm":
        print("[handeye][WARN] T_base_gripper translation looks like millimeters (very large). "
              "This script assumes meters for T_base_gripper. Check your capture pipeline!")

    # --- solve with outlier rejection
    X, Y, opt, solve_diag = solve_with_outlier_rejection(
        T_bg_list, T_ct_list,
        trans_reject_p=float(args.reject_trans_p),
        rot_reject_p=float(args.reject_rot_p),
        min_keep=max(20, used // 3),
    )
    print("[handeye] opt success:", opt.success, "cost:", float(opt.cost))

    # final quality
    ang_errs, trans_errs = _handeye_errors(X, Y, T_bg_list, T_ct_list)

    def pct(x, p):
        return float(np.percentile(x, p))

    # intrinsics report
    if global_intr is not None:
        (w0, h0), K0, d0 = global_intr
        intr_report = {"source": "cli_intrinsics_json", "image_size": {"width": w0, "height": h0}, "K": K0.tolist(), "dist_opencv_5": d0.reshape(-1).tolist()[:5]}
    elif meta_intr is not None:
        (w0, h0), K0, d0 = meta_intr
        intr_report = {"source": "dataset_meta", "image_size": {"width": w0, "height": h0}, "K": K0.tolist(), "dist_opencv_5": d0.reshape(-1).tolist()[:5]}
    else:
        intr_report = {"source": "per_sample", "note": "K/dist loaded from each sample record"}

    out = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Robust Eye-to-hand: solve X=T_base_cam and Y=T_gripper_target from T_base_gripper*Y = X*T_cam_target",
        "dataset": str(ds_path),
        "board": board_cfg,
        "intrinsics_used": intr_report,
        "solve": {
            "method": "two_stage + outlier_rejection + scaled_residuals",
            "success": bool(opt.success),
            "cost": float(opt.cost),
            "status": int(opt.status),
            "message": str(opt.message),
            "stage_diagnostics": solve_diag,
        },
        "samples_total": len(samples),
        "samples_used": used,
        "samples_skipped": skipped,
        "quality_all_samples": {
            "rot_err_deg": {
                "median": float(np.median(ang_errs)),
                "mean": float(np.mean(ang_errs)),
                "p95": pct(ang_errs, 95),
                "max": float(np.max(ang_errs)),
            },
            "trans_err_m": {
                "median": float(np.median(trans_errs)),
                "mean": float(np.mean(trans_errs)),
                "p95": pct(trans_errs, 95),
                "max": float(np.max(trans_errs)),
            },
        },
        "T_base_cam": X.tolist(),
        "T_gripper_target": Y.tolist(),
        "diagnostics": {
            "recompute_tct": bool(args.recompute_tct),
            "pnp": {
                "min_charuco_corners": int(args.min_charuco_corners),
                "ransac_thresh_px": float(args.ransac_thresh_px),
                "ransac_iters": int(args.ransac_iters),
                "min_inliers": int(args.min_inliers),
                "max_reproj_rmse": float(args.max_reproj_rmse),
            },
            "rows": diag_rows[:2000],
        },
    }

    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[handeye] saved -> {args.out}")
    print(f"[handeye] rot median/mean/p95/max (deg) = "
          f"{out['quality_all_samples']['rot_err_deg']['median']:.4f} / {out['quality_all_samples']['rot_err_deg']['mean']:.4f} / "
          f"{out['quality_all_samples']['rot_err_deg']['p95']:.4f} / {out['quality_all_samples']['rot_err_deg']['max']:.4f}")
    print(f"[handeye] trans median/mean/p95/max (m) = "
          f"{out['quality_all_samples']['trans_err_m']['median']:.6f} / {out['quality_all_samples']['trans_err_m']['mean']:.6f} / "
          f"{out['quality_all_samples']['trans_err_m']['p95']:.6f} / {out['quality_all_samples']['trans_err_m']['max']:.6f}")
    print("[handeye] T_base_cam:\n", np.array(out["T_base_cam"], dtype=np.float64))


if __name__ == "__main__":
    main()
