# 1-handeye_capture_orbbec_charuco_e2h.py
# Supports: high resolution profiles + intrinsics that actually match the opened profile.
# Key fixes:
#  - Use ACTUAL_W/ACTUAL_H from the selected color_profile (never assume args.width/height).
#  - Robust RGB decode: raw RGB vs MJPG (imdecode fallback).
#  - Intrinsics meta uses profile intrinsics and is exported to a JSON file next to dataset/images.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import time
import argparse
from typing import Any, Dict, List

import numpy as np
import cv2
from pyorbbecsdk import (
    Pipeline, Config, OBSensorType, OBAlignMode, OBFormat,
    OBError
)


def abspath_norm(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


# -----------------------------
# Defaults (your A4 charuco params)
# -----------------------------
DEFAULT_DICT = "DICT_5X5_100"
DEFAULT_SQUARES_X = 6
DEFAULT_SQUARES_Y = 9
DEFAULT_SQUARE_LEN_MM = 25.0
DEFAULT_MARKER_LEN_MM = 18.0

# Default request; actual may differ depending on device profiles
DEFAULT_WIDTH = 1280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 30

# xArm sync robustness
DEFAULT_SETTLE_MS = 400
DEFAULT_FK_SAMPLES = 5
DEFAULT_FK_INTERVAL_MS = 60

# Pose estimation robustness
DEFAULT_REPROJ_RMS_MAX = 2.0     # pixels, gate bad frames
DEFAULT_PNP_RANSAC_THRESH = 3.0  # pixels, inlier threshold
DEFAULT_PNP_ITERS = 200
DEFAULT_PNP_CONF = 0.999


# -----------------------------
# Orbbec robust decode (RGB raw vs MJPG)
# -----------------------------
def _to_bytes(buf) -> bytes:
    if buf is None:
        return b""
    if isinstance(buf, (bytes, bytearray)):
        return bytes(buf)
    if isinstance(buf, memoryview):
        return buf.tobytes()
    try:
        if isinstance(buf, np.ndarray):
            return np.ascontiguousarray(buf).tobytes()
    except Exception:
        pass
    try:
        return memoryview(buf).tobytes()
    except Exception:
        return bytes(buf)


def decode_orbbec_color_frame_to_rgb(rgb_frame, width: int, height: int) -> np.ndarray:
    """
    Returns RGB uint8 image (H,W,3).

    Orbbec may output:
      - RAW RGB (size == W*H*3)
      - MJPG (variable size); needs cv2.imdecode

    We detect by:
      - frame.get_format() == OBFormat.MJPG
      - OR buffer size != expected
    """
    data = _to_bytes(rgb_frame.get_data())
    expected = int(width) * int(height) * 3
    arr = np.frombuffer(data, dtype=np.uint8)

    fmt = None
    try:
        fmt = rgb_frame.get_format()
    except Exception:
        fmt = None

    if fmt == OBFormat.MJPG or arr.size != expected:
        # MJPG or unexpected size -> decode
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cv2.imdecode failed (format={fmt}, buf={arr.size}, expected={expected})")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # ensure output matches ACTUAL size (some decoders may produce exact size; this is safe)
        if rgb.shape[1] != int(width) or rgb.shape[0] != int(height):
            rgb = cv2.resize(rgb, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
        return rgb

    if arr.size < expected:
        raise RuntimeError(f"RGB buffer too small: got {arr.size}, expected {expected}")

    return arr[:expected].reshape((int(height), int(width), 3))


# -----------------------------
# xArm helpers
# -----------------------------
def _try_import_xarm():
    try:
        from xarm.wrapper import XArmAPI  # type: ignore
        return XArmAPI, None
    except Exception as e:
        return None, e


def _rpy_to_R(roll: float, pitch: float, yaw: float) -> np.ndarray:
    # XYZ fixed (roll-pitch-yaw): R = Rz(yaw) Ry(pitch) Rx(roll)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0],
                   [0, cr, -sr],
                   [0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0, sp],
                   [0, 1, 0],
                   [-sp, 0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0],
                   [sy, cy, 0],
                   [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _pose6_to_T(pose6, units: str = "mm_deg") -> np.ndarray:
    """
    xArm pose6: [x,y,z,roll,pitch,yaw]
    units:
      - "mm_deg": xyz in mm, rpy in deg
      - "m_rad":  xyz in m,  rpy in rad
    Return: 4x4, meters
    """
    x, y, z, r, p, yw = [float(v) for v in pose6]
    if units == "mm_deg":
        t = np.array([x, y, z], dtype=np.float64) / 1000.0
        Rm = _rpy_to_R(np.deg2rad(r), np.deg2rad(p), np.deg2rad(yw))
    elif units == "m_rad":
        t = np.array([x, y, z], dtype=np.float64)
        Rm = _rpy_to_R(r, p, yw)
    else:
        raise ValueError(f"unknown units: {units}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = t
    return T


def get_T_base_gripper_from_xarm(arm, prefer: str = "fk", units: str = "mm_deg") -> np.ndarray:
    """
    Return T_base_gripper (meters).
    prefer:
      - "fk": try forward kinematics first
      - "pose": use get_position directly
    """
    # 1) FK if available
    if prefer == "fk" and hasattr(arm, "get_forward_kinematics"):
        try:
            ang = None
            if hasattr(arm, "get_servo_angle"):
                ret = arm.get_servo_angle(is_radian=False)
                if isinstance(ret, (list, tuple)) and len(ret) >= 2:
                    ang = ret[1]
                elif isinstance(ret, dict) and "angles" in ret:
                    ang = ret["angles"]

            if ang is not None:
                fk = arm.get_forward_kinematics(ang, is_radian=False)
            else:
                fk = arm.get_forward_kinematics()

            pose6 = None
            if isinstance(fk, (list, tuple)) and len(fk) >= 2:
                pose6 = fk[1]
            elif isinstance(fk, dict) and "pose" in fk:
                pose6 = fk["pose"]
            elif isinstance(fk, (list, tuple)) and len(fk) == 6:
                pose6 = fk

            if pose6 is not None:
                return _pose6_to_T(pose6, units=units)
        except Exception:
            pass

    # 2) fallback: get_position
    if hasattr(arm, "get_position"):
        pos = arm.get_position(is_radian=False)
        pose6 = None
        if isinstance(pos, (list, tuple)) and len(pos) >= 2:
            pose6 = pos[1]
        elif isinstance(pos, dict) and "position" in pos:
            pose6 = pos["position"]
        elif isinstance(pos, (list, tuple)) and len(pos) == 6:
            pose6 = pos
        if pose6 is not None:
            return _pose6_to_T(pose6, units=units)

    raise RuntimeError("Failed to get FK/pose from xArm SDK. Check SDK version and connectivity.")


def _median_T(T_list: List[np.ndarray]) -> np.ndarray:
    """
    Median translation + averaged rotation (SVD projection to SO(3)).
    Suppresses small jitter across repeated samples.
    """
    if not T_list:
        raise ValueError("empty T_list")

    Ts = [np.asarray(T, dtype=np.float64) for T in T_list]
    t = np.median(np.stack([T[:3, 3] for T in Ts], axis=0), axis=0)

    Rm = np.mean(np.stack([T[:3, :3] for T in Ts], axis=0), axis=0)
    U, _, Vt = np.linalg.svd(Rm)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0:
        U[:, -1] *= -1
        R_ortho = U @ Vt

    Tout = np.eye(4, dtype=np.float64)
    Tout[:3, :3] = R_ortho
    Tout[:3, 3] = t
    return Tout


def get_T_base_gripper_from_xarm_stable(
    arm,
    prefer: str = "fk",
    units: str = "mm_deg",
    settle_ms: int = DEFAULT_SETTLE_MS,
    samples: int = DEFAULT_FK_SAMPLES,
    interval_ms: int = DEFAULT_FK_INTERVAL_MS,
) -> np.ndarray:
    """
    Practical sync:
      press 's' -> wait settle_ms -> sample FK multiple times -> filter -> save
    """
    if settle_ms > 0:
        time.sleep(settle_ms / 1000.0)
    Ts: List[np.ndarray] = []
    for _ in range(max(1, samples)):
        Ts.append(get_T_base_gripper_from_xarm(arm, prefer=prefer, units=units))
        if interval_ms > 0:
            time.sleep(interval_ms / 1000.0)
    return _median_T(Ts)


# -----------------------------
# Charuco helpers
# -----------------------------
def _charuco_correspondences(board, charuco_corners, charuco_ids):
    """
    Build (obj_pts Nx3, img_pts Nx2) from detected Charuco (corners+ids) using board geometry.
    Works without any aruco pose API.
    """
    obj_all = board.getChessboardCorners()  # (N,3) in meters (same units you created board with)
    ids = np.asarray(charuco_ids, dtype=np.int32).reshape(-1)
    img = np.asarray(charuco_corners, dtype=np.float64).reshape(-1, 2)
    obj = obj_all[ids].astype(np.float64).reshape(-1, 3)
    return obj, img


def _reproj_rms(obj_pts, img_pts, rvec, tvec, K, dist) -> float:
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    err = proj - img_pts
    rms = float(np.sqrt(np.mean(np.sum(err * err, axis=1))))
    return rms


def estimate_T_cam_target_from_charuco_pnp(
    board,
    charuco_corners,
    charuco_ids,
    K: np.ndarray,
    dist: np.ndarray,
    min_charuco_corners: int = 20,
    reproj_rms_max: float = DEFAULT_REPROJ_RMS_MAX,
    ransac_thresh: float = DEFAULT_PNP_RANSAC_THRESH,
    ransac_iters: int = DEFAULT_PNP_ITERS,
    ransac_conf: float = DEFAULT_PNP_CONF,
):
    if charuco_corners is None or charuco_ids is None:
        return {"ok": False, "reason": "no_charuco", "n": 0, "inliers": 0, "reproj_rms": 1e9, "T": None}

    n = int(len(charuco_ids))
    if n < int(min_charuco_corners):
        return {"ok": False, "reason": "too_few", "n": n, "inliers": 0, "reproj_rms": 1e9, "T": None}

    obj_pts, img_pts = _charuco_correspondences(board, charuco_corners, charuco_ids)
    obj_pts = obj_pts.reshape(-1, 1, 3)
    img_pts = img_pts.reshape(-1, 1, 2)

    try:
        ok_r, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=obj_pts,
            imagePoints=img_pts,
            cameraMatrix=K,
            distCoeffs=dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
            iterationsCount=int(ransac_iters),
            reprojectionError=float(ransac_thresh),
            confidence=float(ransac_conf),
        )
    except Exception as e:
        return {"ok": False, "reason": f"pnp_ransac_exc:{e}", "n": n, "inliers": 0, "reproj_rms": 1e9, "T": None}

    if not ok_r or rvec is None or tvec is None or inliers is None or len(inliers) < 6:
        inl = 0 if inliers is None else int(len(inliers))
        return {"ok": False, "reason": "pnp_ransac_fail", "n": n, "inliers": inl, "reproj_rms": 1e9, "T": None}

    inl_idx = inliers.reshape(-1).astype(np.int32)

    obj_in = obj_pts[inl_idx].reshape(-1, 3)
    img_in = img_pts[inl_idx].reshape(-1, 2)

    ok_ref, rvec2, tvec2 = cv2.solvePnP(
        objectPoints=obj_in,
        imagePoints=img_in,
        cameraMatrix=K,
        distCoeffs=dist,
        rvec=rvec,
        tvec=tvec,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok_ref:
        return {"ok": False, "reason": "pnp_refine_fail", "n": n, "inliers": int(len(inl_idx)), "reproj_rms": 1e9, "T": None}

    rms = _reproj_rms(obj_in.reshape(-1, 1, 3), img_in, rvec2, tvec2, K, dist)
    if rms > float(reproj_rms_max):
        return {"ok": False, "reason": "reproj_too_large", "n": n, "inliers": int(len(inl_idx)), "reproj_rms": float(rms), "T": None}

    Rm, _ = cv2.Rodrigues(rvec2)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = np.asarray(tvec2, dtype=np.float64).reshape(3)
    return {"ok": True, "reason": "ok", "n": n, "inliers": int(len(inl_idx)), "reproj_rms": float(rms), "T": T}


def get_aruco_dictionary(name: str) -> "cv2.aruco_Dictionary":
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco not found. Install opencv-contrib-python.")
    aruco = cv2.aruco
    if not hasattr(aruco, name):
        raise ValueError(f"Unknown dictionary: {name}")
    return aruco.getPredefinedDictionary(getattr(aruco, name))


def make_charuco_board(squares_x, squares_y, square_len_mm, marker_len_mm, dict_name):
    aruco = cv2.aruco
    dictionary = get_aruco_dictionary(dict_name)
    square_len = float(square_len_mm) / 1000.0
    marker_len = float(marker_len_mm) / 1000.0
    board = aruco.CharucoBoard((squares_x, squares_y), square_len, marker_len, dictionary)
    return board, dictionary


def detect_charuco(gray: np.ndarray, dictionary, board, detector_params=None):
    aruco = cv2.aruco
    detector_params = aruco.DetectorParameters()

    # subpixel refinement
    if hasattr(aruco, "CORNER_REFINE_SUBPIX"):
        detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector_params.cornerRefinementWinSize = 5
    detector_params.cornerRefinementMaxIterations = 30
    detector_params.cornerRefinementMinAccuracy = 0.1

    # newer OpenCV: CharucoDetector
    if hasattr(aruco, "CharucoDetector"):
        try:
            cd = aruco.CharucoDetector(board)
            charuco_corners, charuco_ids, marker_corners, marker_ids = cd.detectBoard(gray)
            return marker_corners, marker_ids, charuco_corners, charuco_ids
        except Exception:
            pass

    if hasattr(aruco, "ArucoDetector"):
        detector = aruco.ArucoDetector(dictionary, detector_params)
        marker_corners, marker_ids, rejected = detector.detectMarkers(gray)
    else:
        marker_corners, marker_ids, rejected = aruco.detectMarkers(gray, dictionary, parameters=detector_params)

    if marker_ids is None or len(marker_ids) == 0:
        return marker_corners, marker_ids, None, None

    try:
        aruco.refineDetectedMarkers(gray, board, marker_corners, marker_ids, rejected)
    except Exception:
        pass

    try:
        ret, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, board
        )
    except Exception:
        return marker_corners, marker_ids, None, None

    if ret is None or int(ret) <= 0 or charuco_ids is None:
        return marker_corners, marker_ids, None, None

    return marker_corners, marker_ids, charuco_corners, charuco_ids


# -----------------------------
# Orbbec pipeline setup (robust profile selection)
# -----------------------------
def start_orbbec_color_depth(req_w: int, req_h: int, fps: int, align_mode: str):
    """
    Start pipeline with best-effort profile selection.
    Returns: pipe, color_profile, depth_profile, ACT_W, ACT_H
    """
    pipe = Pipeline()
    cfg = Config()

    # ---- color profile ----
    profiles_c = pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    color_profile = None
    try:
        color_profile = profiles_c.get_video_stream_profile(req_w, req_h, OBFormat.RGB, fps)
    except Exception:
        # fallback: any RGB profile
        for i in range(profiles_c.get_count()):
            p = profiles_c.get_stream_profile_by_index(i).as_video_stream_profile()
            if p.get_format() == OBFormat.RGB:
                color_profile = p
                break
        if color_profile is None:
            color_profile = profiles_c.get_default_video_stream_profile()

    ACT_W = int(color_profile.get_width())
    ACT_H = int(color_profile.get_height())
    cfg.enable_stream(color_profile)

    # ---- depth profile ----
    profiles_d = pipe.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = None
    try:
        depth_profile = profiles_d.get_video_stream_profile(ACT_W, ACT_H, OBFormat.Y16, fps)
    except Exception:
        depth_profile = profiles_d.get_default_video_stream_profile()
    cfg.enable_stream(depth_profile)

    # ---- align ----
    if align_mode == "disable":
        cfg.set_align_mode(OBAlignMode.DISABLE)
    elif align_mode == "hw":
        cfg.set_align_mode(OBAlignMode.HW_MODE)
    else:
        raise ValueError("align_mode must be 'disable' or 'hw'")

    # some devices may fail HW align; user can switch to disable
    pipe.start(cfg)
    return pipe, color_profile, depth_profile, ACT_W, ACT_H


# -----------------------------
# Intrinsics meta handling
# -----------------------------
def _default_factory_intrinsics_like_user_data(width: int, height: int) -> Dict[str, Any]:
    # Safe fallback (prefer profile intrinsic)
    return {
        "image_size": {"width": int(width), "height": int(height)},
        "rgb": {
            "K": [
                [365.2043151855469, 0.0, 319.6202697753906],
                [0.0, 365.07476806640625, 240.4032745361328],
                [0.0, 0.0, 1.0],
            ],
            "dist_opencv_5": [
                -0.029269328340888023,
                0.03596600145101547,
                -4.301167427911423e-05,
                0.001353637664578855,
                -0.0131642771884799,
            ],
            "note": "default from user's factory dump (override with --intrinsics-json).",
        },
        "depth": {
            "K": [
                [378.3776550292969, 0.0, 317.6000061035156],
                [0.0, 378.3776550292969, 241.5],
                [0.0, 0.0, 1.0],
            ],
            "dist_opencv_5": [0.0, 0.0, 0.0, 0.0, 0.0],
            "note": "default from user's factory dump (override with --intrinsics-json).",
        },
        "align_mode": "disable",
        "note": "factory-like intrinsics for handeye capture; prefer --intrinsics-json for your exact file.",
    }


def load_intrinsics_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def enrich_intrinsics_with_profiles(intr_meta: Dict[str, Any], color_profile, depth_profile, width: int, height: int):
    """
    Force K to match the actually opened stream profiles.
    Distortion:
      - If intr_meta has rgb dist, keep it.
      - Otherwise set zeros (you can later replace by calibrated values).
    """
    intr_meta.setdefault("rgb", {})
    intr_meta.setdefault("depth", {})
    intr_meta["image_size"] = {"width": int(width), "height": int(height)}

    try:
        ic = color_profile.get_intrinsic()
        intr_meta["rgb"]["K"] = [
            [float(ic.fx), 0.0, float(ic.cx)],
            [0.0, float(ic.fy), float(ic.cy)],
            [0.0, 0.0, 1.0],
        ]
        intr_meta["rgb"]["note_K"] = "K from color_profile.get_intrinsic()"
    except Exception as e:
        intr_meta["rgb"]["note_K"] = f"failed to read color intrinsic: {e}"

    try:
        idp = depth_profile.get_intrinsic()
        intr_meta["depth"]["K"] = [
            [float(idp.fx), 0.0, float(idp.cx)],
            [0.0, float(idp.fy), float(idp.cy)],
            [0.0, 0.0, 1.0],
        ]
        intr_meta["depth"]["note_K"] = "K from depth_profile.get_intrinsic()"
    except Exception as e:
        intr_meta["depth"]["note_K"] = f"failed to read depth intrinsic: {e}"

    # Ensure distortion exists for rgb
    if "dist_opencv_5" not in intr_meta["rgb"]:
        intr_meta["rgb"]["dist_opencv_5"] = [0.0, 0.0, 0.0, 0.0, 0.0]
        intr_meta["rgb"]["note_dist"] = "dist not provided; default zeros (recommend calibrating or providing --intrinsics-json)"
    else:
        intr_meta["rgb"].setdefault("note_dist", "dist from provided intrinsics json / factory dump")


def reset_dataset_file(dataset_path: str):
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    with open(dataset_path, "w", encoding="utf-8") as f:
        pass
    print(f"[dataset] reset -> {dataset_path}")


def write_dataset_meta_if_needed(dataset_path: str, meta: Dict[str, Any]):
    need_header = (not os.path.exists(dataset_path)) or (os.path.getsize(dataset_path) == 0)
    if not need_header:
        return
    with open(dataset_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"[dataset] wrote meta header -> {dataset_path}")


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH, help="requested color width (actual may differ)")
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help="requested color height (actual may differ)")
    ap.add_argument("--fps", type=int, default=DEFAULT_FPS)

    ap.add_argument("--dictionary", default=DEFAULT_DICT)
    ap.add_argument("--squares-x", type=int, default=DEFAULT_SQUARES_X)
    ap.add_argument("--squares-y", type=int, default=DEFAULT_SQUARES_Y)
    ap.add_argument("--square-len-mm", type=float, default=DEFAULT_SQUARE_LEN_MM)
    ap.add_argument("--marker-len-mm", type=float, default=DEFAULT_MARKER_LEN_MM)
    ap.add_argument("--min-charuco-corners", type=int, default=20)

    ap.add_argument("--save-dir", default="./handeye_images")
    ap.add_argument("--dataset", default="./dataset.jsonl")
    ap.add_argument("--intrinsics-json", default=None, help="JSON with rgb/depth K and rgb dist_opencv_5 (optional)")
    ap.add_argument("--align-mode", default="disable", choices=["disable", "hw"])

    # xArm
    ap.add_argument("--xarm-ip", default=None, help="xArm controller IP (enables auto FK capture)")
    ap.add_argument("--xarm-units", default="mm_deg", choices=["mm_deg", "m_rad"])
    ap.add_argument("--xarm-prefer", default="fk", choices=["fk", "pose"])
    ap.add_argument("--settle-ms", type=int, default=DEFAULT_SETTLE_MS)
    ap.add_argument("--fk-samples", type=int, default=DEFAULT_FK_SAMPLES)
    ap.add_argument("--fk-interval-ms", type=int, default=DEFAULT_FK_INTERVAL_MS)

    # pose gating / ransac
    ap.add_argument("--reproj-rms-max", type=float, default=DEFAULT_REPROJ_RMS_MAX)
    ap.add_argument("--pnp-ransac-thresh", type=float, default=DEFAULT_PNP_RANSAC_THRESH)

    args = ap.parse_args()

    # normalize paths
    args.save_dir = abspath_norm(args.save_dir)
    args.dataset = abspath_norm(args.dataset)
    os.makedirs(args.save_dir, exist_ok=True)

    reset_dataset_file(args.dataset)

    board, dictionary = make_charuco_board(
        args.squares_x, args.squares_y, args.square_len_mm, args.marker_len_mm, args.dictionary
    )

    # xArm init (optional)
    arm = None
    if args.xarm_ip:
        XArmAPI, err = _try_import_xarm()
        if XArmAPI is None:
            raise SystemExit(
                f"xArm SDK import failed: {err}\n"
                f"Install: pip install xarm-python-sdk\n"
                f"Then rerun with --xarm-ip <ip>."
            )
        arm = XArmAPI(args.xarm_ip, is_radian=False)
        try:
            arm.connect()
        except Exception:
            pass
        try:
            arm.motion_enable(enable=True)
        except Exception:
            pass
        try:
            arm.set_mode(0)
            arm.set_state(0)
        except Exception:
            pass
        print(f"[xarm] connected (best-effort) -> {args.xarm_ip}")

    # Orbbec pipeline (actual size from profile)
    try:
        pipe, color_profile, depth_profile, ACT_W, ACT_H = start_orbbec_color_depth(
            args.width, args.height, args.fps, args.align_mode
        )
    except Exception as e:
        raise SystemExit(f"Failed to start Orbbec pipeline: {e}")

    # Intrinsics meta
    if args.intrinsics_json:
        intr_meta = load_intrinsics_json(args.intrinsics_json)
    else:
        intr_meta = _default_factory_intrinsics_like_user_data(ACT_W, ACT_H)

    enrich_intrinsics_with_profiles(intr_meta, color_profile, depth_profile, ACT_W, ACT_H)

    # Export intrinsics to a file (always)
    intr_path = os.path.join(args.save_dir, f"intrinsics_{ACT_W}x{ACT_H}.json")
    with open(intr_path, "w", encoding="utf-8") as f:
        json.dump(intr_meta, f, indent=2, ensure_ascii=False)
    print(f"[capture] intrinsics saved -> {intr_path}")

    meta = {
        "type": "meta",
        "timestamp_ms": int(time.time() * 1000),
        "requested_size": {"width": int(args.width), "height": int(args.height), "fps": int(args.fps)},
        "image_size": {"width": int(ACT_W), "height": int(ACT_H)},
        "align_mode": args.align_mode,
        "charuco": {
            "dictionary": args.dictionary,
            "squares_x": args.squares_x,
            "squares_y": args.squares_y,
            "square_len_mm": float(args.square_len_mm),
            "marker_len_mm": float(args.marker_len_mm),
        },
        "intrinsics_file": intr_path,
        "intrinsics": intr_meta,
        "note": "First line is meta. Following lines are samples with image path + T_base_gripper + T_cam_target.",
    }
    write_dataset_meta_if_needed(args.dataset, meta)

    # Build K/dist for pose estimation (RGB)
    K = np.array(intr_meta["rgb"]["K"], dtype=np.float64)
    dist5 = intr_meta["rgb"].get("dist_opencv_5", [0, 0, 0, 0, 0])
    dist = np.array(dist5, dtype=np.float64).reshape(-1, 1)
    if dist.shape[0] < 5:
        dist = np.vstack([dist, np.zeros((5 - dist.shape[0], 1), dtype=np.float64)])

    aruco = cv2.aruco
    detector_params = aruco.DetectorParameters()

    print("[capture] ================================")
    print(f"[capture] cwd           -> {os.getcwd()}")
    print(f"[capture] images        -> {args.save_dir}")
    print(f"[capture] dataset       -> {args.dataset}")
    print(f"[capture] requested      {args.width}x{args.height}@{args.fps}")
    print(f"[capture] actual (color)  {ACT_W}x{ACT_H} | fmt={color_profile.get_format()}")
    print(f"[capture] intrinsics     -> {intr_path}")
    print(f"[capture] press 's' behavior:")
    if arm is None:
        print("[capture]   - will SKIP saving samples (no xarm) [same as your current logic]")
    else:
        print("[capture]   - will save image + record FK (T_base_gripper) + estimate Charuco pose (T_cam_target)")
    print("[capture] ================================")

    saved = 0
    last_status = "ready"

    try:
        while True:
            frames = pipe.wait_for_frames(100)
            if not frames:
                continue

            rgb_frame = frames.get_color_frame()
            if not rgb_frame:
                continue

            try:
                rgb = decode_orbbec_color_frame_to_rgb(rgb_frame, ACT_W, ACT_H)
            except Exception as e:
                last_status = f"rgb decode err: {e}"
                continue

            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

            marker_corners, marker_ids, charuco_corners, charuco_ids = detect_charuco(
                gray, dictionary, board, detector_params
            )

            vis = bgr.copy()
            n_markers = 0 if (marker_ids is None) else len(marker_ids)
            n_charuco = 0 if (charuco_ids is None) else len(charuco_ids)

            if marker_ids is not None and len(marker_ids) > 0:
                aruco.drawDetectedMarkers(vis, marker_corners, marker_ids)
            if charuco_corners is not None and charuco_ids is not None and n_charuco > 0:
                aruco.drawDetectedCornersCharuco(vis, charuco_corners, charuco_ids)

            ok_color = (0, 255, 0) if n_charuco >= args.min_charuco_corners else (0, 0, 255)
            cv2.putText(
                vis,
                f"{ACT_W}x{ACT_H} | markers:{n_markers} charuco:{n_charuco} saved:{saved} status:{last_status}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                ok_color,
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("HandEye capture (eye-to-hand)", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if key == ord("s"):
                print(f"[capture] key 's' pressed | markers={n_markers} | corners={n_charuco} | saved={saved}")

                if charuco_corners is None or charuco_ids is None:
                    last_status = "SKIP: no charuco corners/ids"
                    print(f"[skip] {last_status}")
                    continue

                n_char = int(len(charuco_ids))
                if n_char < args.min_charuco_corners:
                    last_status = f"SKIP: corners {n_char} < {args.min_charuco_corners}"
                    print(f"[skip] {last_status}")
                    continue

                if arm is None:
                    last_status = "SKIP: no xarm -> cannot record FK"
                    print(f"[skip] {last_status}")
                    continue

                ts = int(time.time() * 1000)
                img_name = f"img_{ts}.png"
                img_path = os.path.join(args.save_dir, img_name)

                print(f"[capture] saving image -> {img_path}")
                ok = cv2.imwrite(img_path, bgr)
                if not ok:
                    last_status = "SKIP: cv2.imwrite failed"
                    print(f"[skip] {last_status}")
                    continue

                # FK
                try:
                    print(
                        f"[capture] recording FK (prefer={args.xarm_prefer}, units={args.xarm_units}) "
                        f"settle={args.settle_ms}ms samples={args.fk_samples} interval={args.fk_interval_ms}ms"
                    )
                    T_bg = get_T_base_gripper_from_xarm_stable(
                        arm,
                        prefer=args.xarm_prefer,
                        units=args.xarm_units,
                        settle_ms=args.settle_ms,
                        samples=args.fk_samples,
                        interval_ms=args.fk_interval_ms,
                    )
                except Exception as e:
                    last_status = f"SKIP: FK failed: {e}"
                    print(f"[skip] {last_status}")
                    try:
                        os.remove(img_path)
                        print(f"[cleanup] removed image due to FK failure -> {img_path}")
                    except Exception:
                        pass
                    continue

                # Charuco pose via PnP
                pose = estimate_T_cam_target_from_charuco_pnp(
                    board=board,
                    charuco_corners=charuco_corners,
                    charuco_ids=charuco_ids,
                    K=K,
                    dist=dist,
                    min_charuco_corners=args.min_charuco_corners,
                    reproj_rms_max=args.reproj_rms_max,
                    ransac_thresh=args.pnp_ransac_thresh,
                )

                if not pose["ok"] or pose["T"] is None:
                    last_status = (
                        f"SKIP: charuco pose {pose.get('reason')} "
                        f"(n={pose.get('n')}, inl={pose.get('inliers')}, rms={pose.get('reproj_rms'):.3f})"
                    )
                    print(f"[skip] {last_status}")
                    continue

                T_ct = pose["T"]

                rec = {
                    "type": "sample",
                    "timestamp_ms": ts,
                    "image": img_path,
                    "image_size": {"width": int(ACT_W), "height": int(ACT_H)},
                    "K": K.tolist(),
                    "dist_opencv_5": dist.reshape(-1).tolist(),
                    "T_base_gripper": T_bg.tolist(),
                    "T_cam_target": T_ct.tolist(),
                    "charuco_corners": int(pose["n"]),
                    "charuco_inliers": int(pose["inliers"]),
                    "reproj_rms": float(pose["reproj_rms"]),
                }

                with open(args.dataset, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                saved += 1
                last_status = f"OK: saved #{saved} (inl={pose['inliers']}/{pose['n']}, rms={pose['reproj_rms']:.3f}px)"
                print(f"[ok] {last_status}")
                print(f"[ok] image   -> {img_path}")
                print(f"[ok] dataset -> {args.dataset}")

    finally:
        try:
            pipe.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()
        if arm is not None:
            try:
                arm.disconnect()
            except Exception:
                pass

    print(f"[done] total saved: {saved}")
    print(f"[done] dataset: {args.dataset}")
    print(f"[done] intrinsics: {intr_path}")


if __name__ == "__main__":
    main()
