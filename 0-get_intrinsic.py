# 0-get_intrinsic.py

#!/usr/bin/env python3
import json
import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode, OBFormat


def _to_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float(np.asarray(x).item())


def _intrinsic_to_K(intr) -> List[List[float]]:
    # Orbbec intrinsic usually has fx, fy, cx, cy
    fx = _to_float(getattr(intr, "fx"))
    fy = _to_float(getattr(intr, "fy"))
    cx = _to_float(getattr(intr, "cx"))
    cy = _to_float(getattr(intr, "cy"))
    K = [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]
    return K


def _distortion_to_opencv5(dist_obj) -> Optional[List[float]]:
    """
    Best-effort to convert Orbbec distortion object into OpenCV k1,k2,p1,p2,k3.
    If cannot parse, return None.
    """
    if dist_obj is None:
        return None

    # Case 1: has explicit fields
    # common names: k1,k2,k3,p1,p2 or k1,k2,p1,p2,k3
    cand = {}
    for name in ["k1", "k2", "k3", "k4", "k5", "p1", "p2"]:
        if hasattr(dist_obj, name):
            cand[name] = _to_float(getattr(dist_obj, name))

    if ("k1" in cand) or ("k2" in cand) or ("p1" in cand) or ("p2" in cand):
        k1 = cand.get("k1", 0.0)
        k2 = cand.get("k2", 0.0)
        p1 = cand.get("p1", 0.0)
        p2 = cand.get("p2", 0.0)
        k3 = cand.get("k3", 0.0)
        return [k1, k2, p1, p2, k3]

    # Case 2: list/tuple/np array style
    if isinstance(dist_obj, (list, tuple, np.ndarray)):
        arr = [float(x) for x in list(dist_obj)]
        if len(arr) >= 5:
            return arr[:5]
        return None

    # Case 3: has coeffs / data field
    for key in ["coeffs", "data", "d", "dist", "params"]:
        if hasattr(dist_obj, key):
            v = getattr(dist_obj, key)
            if isinstance(v, (list, tuple, np.ndarray)):
                arr = [float(x) for x in list(v)]
                if len(arr) >= 5:
                    return arr[:5]

    return None


def _try_get_attr(obj, names: List[str]) -> Any:
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="camera_intrinsics_factory.json")
    ap.add_argument("--align", default="disable", choices=["disable", "hw"], help="just for param completeness")
    args = ap.parse_args()

    W, H, FPS = args.width, args.height, args.fps

    pipe = Pipeline()
    cfg = Config()

    # Enable color + depth (your original comment is right: some devices need both enabled)
    profiles_c = pipe.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    color_profile = profiles_c.get_video_stream_profile(W, H, OBFormat.RGB, FPS)
    cfg.enable_stream(color_profile)

    profiles_d = pipe.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = profiles_d.get_video_stream_profile(W, H, OBFormat.Y16, FPS)
    cfg.enable_stream(depth_profile)

    if args.align == "hw":
        cfg.set_align_mode(OBAlignMode.HW_MODE)
    else:
        cfg.set_align_mode(OBAlignMode.DISABLE)

    pipe.start(cfg)

    # ------------------------------------------------------------
    # 1) Preferred path: same as your demo server
    # ------------------------------------------------------------
    rgb_intr = color_profile.get_intrinsic()
    dep_intr = depth_profile.get_intrinsic()

    rgb_K = _intrinsic_to_K(rgb_intr)
    dep_K = _intrinsic_to_K(dep_intr)

    # ------------------------------------------------------------
    # 2) Try to enrich via camera_param (distortion / extrinsics)
    # ------------------------------------------------------------
    rgb_dist_5 = None
    dep_dist_5 = None
    d2c_T = None  # optional

    try:
        cam_param = pipe.get_camera_param()

        # Try multiple possible field names across SDK versions
        rgb_dist_obj = _try_get_attr(cam_param, ["rgb_distortion", "rgb_dist", "rgb_distort", "color_distortion"])
        dep_dist_obj = _try_get_attr(cam_param, ["depth_distortion", "depth_dist", "depth_distort"])

        rgb_dist_5 = _distortion_to_opencv5(rgb_dist_obj)
        dep_dist_5 = _distortion_to_opencv5(dep_dist_obj)

        # Some SDKs expose d2c extrinsic
        d2c = _try_get_attr(cam_param, ["d2c_transform", "d2c_extrinsic", "depth_to_color_extrinsic"])
        if d2c is not None:
            # best effort: read as 4x4 or (R,t)
            if hasattr(d2c, "rot") and hasattr(d2c, "trans"):
                rot = np.array(getattr(d2c, "rot"), dtype=np.float64).reshape(3, 3)
                trans = np.array(getattr(d2c, "trans"), dtype=np.float64).reshape(3)
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = rot
                T[:3, 3] = trans
                d2c_T = T.tolist()
            elif isinstance(d2c, (list, tuple, np.ndarray)):
                arr = np.array(d2c, dtype=np.float64)
                if arr.size == 16:
                    d2c_T = arr.reshape(4, 4).tolist()

    except Exception:
        pass

    # Fallback: if still None, use zero distortion (avoid [])
    if rgb_dist_5 is None:
        rgb_dist_5 = [0.0, 0.0, 0.0, 0.0, 0.0]
    if dep_dist_5 is None:
        dep_dist_5 = [0.0, 0.0, 0.0, 0.0, 0.0]

    out: Dict[str, Any] = {
        "image_size": {"width": W, "height": H},
        "rgb": {
            "K": rgb_K,
            "dist_opencv_5": rgb_dist_5,
            "note": "K from color_profile.get_intrinsic(); dist best-effort from camera_param (fallback zeros).",
        },
        "depth": {
            "K": dep_K,
            "dist_opencv_5": dep_dist_5,
            "note": "K from depth_profile.get_intrinsic(); dist best-effort from camera_param (fallback zeros).",
        },
        "d2c_T_4x4_optional": d2c_T,
        "align_mode": args.align,
        "note": "factory parameters via Orbbec SDK (profile-bound intrinsics, camera_param enrichment).",
    }

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)

    print(f"saved -> {args.out}")
    if rgb_dist_5 == [0.0, 0.0, 0.0, 0.0, 0.0]:
        print("[warn] rgb distortion unavailable -> using zeros. This may reduce Charuco PnP accuracy.")
    if dep_dist_5 == [0.0, 0.0, 0.0, 0.0, 0.0]:
        print("[warn] depth distortion unavailable -> using zeros.")
    if d2c_T is None:
        print("[info] d2c extrinsic not found in camera_param (ok for many pipelines).")

    pipe.stop()


if __name__ == "__main__":
    main()
