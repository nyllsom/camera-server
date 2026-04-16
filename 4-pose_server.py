# 4-pose_server.py
# Place this file NEXT TO the "FoundationPose/" directory.
#
# New structure:
# - init_data/ is NEXT TO this file (same level as FoundationPose/)
# - init_data/textured.obj is the target mesh (default)
# - templates are named by object NAME:
#     <name>_color_{k}.png
#     <name>_mask_{k}.png
#     <name>_depth_{k}.npy (optional)
# - object.txt provides mapping:
#     target rubiks
#     object_1 banana
#     object_2 mug
# so "attr_key" is stable (target/object_1...) and "name" selects templates & display
#
# ============================================================
# IMPORTANT CHANGE (based on your requirement)
# ============================================================
# Your requirement is object-level "last-seen persistence":
#   - Current request should be based on LATEST frame timestamp (not old FIFO frame)
#   - If an object is missing in latest frame (e.g., red_cube), but was seen recently,
#     we "carry" it from history for a short TTL, and mark it as carried/stale.
#
# Therefore:
#   - /poses now returns: latest snapshot + (optional) carry-from-history
#   - We DO NOT popleft() a frame FIFO for control.
#   - We keep a small history + last_seen map for carry.
#
# You can still use /status to see the raw latest objects without carry.

# =========================
# 0) MUST set env before importing torch
# =========================
import os
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "max_split_size_mb:64,garbage_collection_threshold:0.8"
)

import re
import sys
import time
import json
import threading
from typing import Dict, Any, Optional, List, Tuple
from collections import deque

import numpy as np
import cv2
import trimesh
import nvdiffrast.torch as dr
from ultralytics import YOLO
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode, OBFormat

import torch
from scipy.spatial.transform import Rotation as R

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response, StreamingResponse, JSONResponse
import uvicorn


# =========================
# Path setup: make FoundationPose importable
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FP_DIR = os.path.join(BASE_DIR, "FoundationPose")
if not os.path.isdir(FP_DIR):
    raise RuntimeError(f"FoundationPose folder not found at: {FP_DIR}")
sys.path.insert(0, FP_DIR)

from estimater import FoundationPose
from learning.training.predict_score import ScorePredictor
from learning.training.predict_pose_refine import PoseRefinePredictor


# =========================
# 1) Config (env)
# =========================
WIDTH = int(os.environ.get("POSE_WIDTH", "1280"))
HEIGHT = int(os.environ.get("POSE_HEIGHT", "720"))
FPS = int(os.environ.get("POSE_FPS", "30"))

POSE_HOST = os.environ.get("POSE_HOST", "0.0.0.0")
POSE_PORT = int(os.environ.get("POSE_PORT", "8000"))

# object.txt (attr_key -> name)
OBJECT_TXT = os.environ.get("POSE_OBJECT_TXT", os.path.join(BASE_DIR, "object.txt"))

# init_data is now NEXT TO this script
INIT_DIR = os.environ.get("POSE_INIT_DIR", os.path.join(BASE_DIR, "init_data"))
print(f"INIT_DIR:{INIT_DIR}")

# Mesh (target) is now in init_data/
TARGET_MESH_PATH = os.environ.get("POSE_TARGET_MESH", os.path.join(INIT_DIR, "textured.obj"))
MESH_SCALE = float(os.environ.get("POSE_MESH_SCALE", "1.0"))

# Extrinsics JSON
EXTRINSICS_JSON = os.environ.get("POSE_EXTRINSICS_JSON", "")

# FastSAM/Ultralytics
FASTSAM_MODEL = os.environ.get("POSE_FASTSAM_MODEL", "FastSAM-s.pt")
SAM_DEVICE = os.environ.get("POSE_SAM_DEVICE", "0")  # "cpu" / "cuda" / "0"
SAM_CONF = float(os.environ.get("POSE_SAM_CONF", "0.4"))
SAM_IMGSZ = int(os.environ.get("POSE_SAM_IMGSZ", "640"))
SAM_RETINA = os.environ.get("POSE_SAM_RETINA", "0") == "1"
SAM_HALF = os.environ.get("POSE_SAM_HALF", "1") == "1"

# GUI / Debug
ENABLE_OPENCV_GUI = os.environ.get("POSE_SERVER_GUI", "0") == "1"
SHOW_RAW = os.environ.get("POSE_SHOW_RAW", "0") == "1"
JPEG_QUALITY = int(os.environ.get("POSE_SERVER_JPEG_QUALITY", "80"))
DEBUG_DIR = os.environ.get("POSE_DEBUG_DIR", os.path.join(BASE_DIR, "debug_fp_server"))
os.makedirs(DEBUG_DIR, exist_ok=True)

# POSE TEMPLATE NUMBER
TEMPLATE_MAX_K = int(os.environ.get("POSE_TEMPLATE_MAX_K", "72"))

# Matching params (shape)
MATCH_W = int(os.environ.get("POSE_MATCH_W", "256"))
MATCH_H = int(os.environ.get("POSE_MATCH_H", "144"))
MAX_SAM_CANDS = int(os.environ.get("POSE_MAX_SAM_CANDS", "60"))

# Appearance params (color hist)
COLOR_HIST_W = int(os.environ.get("POSE_COLOR_HIST_W", "320"))
COLOR_HIST_H = int(os.environ.get("POSE_COLOR_HIST_H", "180"))
COLOR_H_BINS = int(os.environ.get("POSE_COLOR_H_BINS", "32"))
COLOR_S_BINS = int(os.environ.get("POSE_COLOR_S_BINS", "32"))

# Combined scoring weights
W_IOU = float(os.environ.get("POSE_W_IOU", "0.25"))
W_COLOR = float(os.environ.get("POSE_W_COLOR", "0.75"))
W_LAST = float(os.environ.get("POSE_W_LAST", "0.15"))

# Score thresholds / gates
SCORE_THRESH = float(os.environ.get("POSE_SCORE_THRESH", "0.32"))
IOU_MIN_GATE = float(os.environ.get("POSE_IOU_MIN_GATE", "0.10"))
COLOR_MIN_GATE = float(os.environ.get("POSE_COLOR_MIN_GATE", "0.18"))

# Mask area filtering
MIN_MASK_PIXELS = int(os.environ.get("POSE_MIN_MASK_PIXELS", "100"))
MAX_MASK_RATIO = float(os.environ.get("POSE_MAX_MASK_RATIO", "0.65"))

# FoundationPose iters
FP_ITER_REGISTER = int(os.environ.get("POSE_FP_ITER_REGISTER", "5"))
FP_ITER_TRACK = int(os.environ.get("POSE_FP_ITER_TRACK", "2"))

# Align mode: hw | sw | disable
POSE_ALIGN_MODE = os.environ.get("POSE_ALIGN_MODE", "hw").strip().lower()
POSE_ALIGN_FALLBACK = os.environ.get("POSE_ALIGN_FALLBACK", "sw,disable").strip().lower()

# Cache config (history)
POSE_CACHE_SIZE = int(os.environ.get("POSE_CACHE_SIZE", "12"))
POSE_CACHE_STRICT = os.environ.get("POSE_CACHE_STRICT", "0") == "1"
POSE_CACHE_REQUIRE_DETECTIONS = os.environ.get("POSE_CACHE_REQUIRE_DETECTIONS", "1") == "1"

# === NEW: object-level carry / hold config ===
POSE_HOLD_ENABLE = os.environ.get("POSE_HOLD_ENABLE", "1") == "1"
POSE_HOLD_TTL_SEC = float(os.environ.get("POSE_HOLD_TTL_SEC", "6"))  # carry within this age
POSE_HOLD_TARGET = os.environ.get("POSE_HOLD_TARGET", "0") == "1"      # default: do NOT carry target
POSE_HOLD_ONLY_OBJECTS = os.environ.get("POSE_HOLD_ONLY_OBJECTS", "1") == "1"  # default: carry only object_*


# =========================
# 2) Small utils
# =========================
def cprint(msg, color="red"):
    colors = {
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "cyan": "\033[36m",
        "reset": "\033[0m",
    }
    pre = colors.get(color, "")
    suf = colors["reset"]
    print(f"{pre}{msg}{suf}")

def is_oom(e: Exception) -> bool:
    s = str(e).lower()
    return ("out of memory" in s) or ("cuda oom" in s) or ("cublas" in s and "alloc" in s)

def maybe_empty_cache(min_free_mb: int = 1400):
    if not torch.cuda.is_available():
        return
    try:
        free_b, _ = torch.cuda.mem_get_info()
        free_mb = free_b / (1024 ** 2)
        if free_mb < min_free_mb:
            torch.cuda.empty_cache()
    except Exception:
        pass

def calculate_iou(mask1_bool: np.ndarray, mask2_bool: np.ndarray) -> float:
    inter = np.logical_and(mask1_bool, mask2_bool).sum()
    union = np.logical_or(mask1_bool, mask2_bool).sum()
    return float(inter) / float(union) if union != 0 else 0.0

def load_mask_gray(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"mask not readable: {path}")
    return m

def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"image not readable: {path}")
    return img

def to_bool_mask(m: np.ndarray) -> np.ndarray:
    return (m.astype(np.uint8) > 0)

def resize_bool(mask_bool: np.ndarray, w: int, h: int) -> np.ndarray:
    m = mask_bool.astype(np.uint8) * 255
    m2 = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return (m2 > 0)

def pick_topk_masks_by_area(masks_bool: List[np.ndarray], k: int = 24) -> List[np.ndarray]:
    if len(masks_bool) <= k:
        return masks_bool
    areas = np.array([int(m.sum()) for m in masks_bool], dtype=np.int64)
    idx = np.argsort(-areas)[:k]
    return [masks_bool[i] for i in idx]

def make_pose_dict_from_T(T: np.ndarray) -> Dict[str, Any]:
    T = np.asarray(T, dtype=np.float32)
    quat = R.from_matrix(T[:3, :3]).as_quat().tolist()  # xyzw
    return {
        "xyz": [float(T[0, 3]), float(T[1, 3]), float(T[2, 3])],
        "quat_xyzw": quat,
        "T_4x4": T.tolist(),
    }

def _as_np(a, dtype=np.float32):
    return np.array(a, dtype=dtype)

def load_extrinsics_optional(path: str) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    if not path:
        return None, {"ok": False, "reason": "POSE_EXTRINSICS_JSON not set"}
    if not os.path.isfile(path):
        return None, {"ok": False, "reason": f"file not found: {path}"}
    j = json.load(open(path, "r"))
    if "T_base_cam" not in j:
        return None, {"ok": False, "reason": f"missing key 'T_base_cam' in {path}"}
    T = _as_np(j["T_base_cam"], np.float32)
    if T.shape != (4, 4):
        return None, {"ok": False, "reason": f"T_base_cam shape {T.shape} != (4,4)"}
    meta = {"ok": True, "path": path}
    for k in ["timestamp", "note", "dataset", "quality", "intrinsics_used", "board", "samples_total", "samples_used"]:
        if k in j:
            meta[k] = j[k]
    return T.astype(np.float32), meta


# =========================
# 3) object.txt mapping (attr_key -> name)
# =========================
def load_object_name_map(path: str) -> Dict[str, str]:
    mp: Dict[str, str] = {}
    if not path or (not os.path.isfile(path)):
        cprint(f"[object_map] not found: {path}", "yellow")
        return mp
    try:
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                if "#" in s:
                    s = s.split("#", 1)[0].strip()
                    if not s:
                        continue
                parts = s.split()
                if len(parts) < 2:
                    continue
                key = parts[0].strip()   # target / object_3
                name = parts[1].strip()  # rubiks
                if key and name:
                    mp[key] = name
        cprint(f"[object_map] loaded {len(mp)} entries from {path}", "green")
        return mp
    except Exception as e:
        cprint(f"[object_map] failed to read {path}: {e}", "yellow")
        return {}

def resolve_name(attr_key: str, name_map: Dict[str, str]) -> str:
    return name_map.get(attr_key, attr_key)

def attr_sort_key(k: str):
    if k == "target":
        return (0, 0)
    m = re.match(r"^object_(\d+)$", k)
    if m:
        return (1, int(m.group(1)))
    return (2, k)


# =========================
# 4) Hungarian (max weight assignment)
# =========================
def _hungarian_min_cost(cost: List[List[float]]) -> List[int]:
    n = len(cost)
    m = len(cost[0]) if n > 0 else 0
    if n == 0:
        return []
    if m < n:
        raise ValueError("Hungarian requires m >= n")

    INF = 1e18
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    return assignment

def hungarian_max_weight(score: List[List[float]]) -> List[int]:
    n = len(score)
    if n == 0:
        return []
    m = len(score[0])
    cost = [[1.0 - float(score[i][j]) for j in range(m)] for i in range(n)]
    return _hungarian_min_cost(cost)


# =========================
# 5) Orbbec helpers
# =========================
def _try_get_profile(profiles, w: int, h: int, fmt, fps: int):
    try:
        return profiles.get_video_stream_profile(int(w), int(h), fmt, int(fps))
    except Exception:
        return None

def _pick_color_profile(pipeline: Pipeline, w: int, h: int, fps: int):
    profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
    for fmt in [OBFormat.RGB, getattr(OBFormat, "MJPG", None), getattr(OBFormat, "BGR", None)]:
        if fmt is None:
            continue
        p = _try_get_profile(profiles, w, h, fmt, fps)
        if p is not None:
            return p
    return profiles.get_profile(0)

def _pick_depth_profile(pipeline: Pipeline, w: int, h: int, fps: int):
    profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    p = _try_get_profile(profiles, w, h, OBFormat.Y16, fps)
    return p if p is not None else profiles.get_profile(0)

def _set_align_mode(config: Config, mode_str: str):
    m = (mode_str or "").lower().strip()
    if m in ("disable", "off", "none", "0"):
        config.set_align_mode(OBAlignMode.DISABLE)
    elif m in ("sw", "software", "soft"):
        if hasattr(OBAlignMode, "SW_MODE"):
            config.set_align_mode(OBAlignMode.SW_MODE)
        else:
            config.set_align_mode(OBAlignMode.HW_MODE)
    else:
        config.set_align_mode(OBAlignMode.HW_MODE)

def _start_pipeline_with_align_fallback(pipeline: Pipeline, config: Config, first_mode: str, fallback_csv: str):
    modes = [first_mode] + [m.strip() for m in (fallback_csv or "").split(",") if m.strip()]
    last_err = None
    for m in modes:
        try:
            _set_align_mode(config, m)
            pipeline.start(config)
            return m, None
        except Exception as e:
            last_err = e
            try:
                pipeline.stop()
            except Exception:
                pass
            continue
    return None, last_err


# =========================
# 6) Frame decode helpers
# =========================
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

def decode_orbbec_rgb_frame(rgb_frame, width: int, height: int) -> np.ndarray:
    data = _to_bytes(rgb_frame.get_data())
    expected = int(width) * int(height) * 3
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size >= expected:
        return arr[:expected].reshape((int(height), int(width), 3))
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"RGB decode failed: buf={arr.size} bytes, expected_raw={expected}")
    img = cv2.resize(img, (int(width), int(height)), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def decode_orbbec_depth_frame(depth_frame, width: int, height: int) -> np.ndarray:
    data = _to_bytes(depth_frame.get_data())
    expected = int(width) * int(height)
    arr = np.frombuffer(data, dtype=np.uint16)
    if arr.size < expected:
        raise RuntimeError(f"Depth buffer too small: got {arr.size}, expected {expected}")
    d = arr[:expected].reshape((int(height), int(width))).astype(np.float32) / 1000.0
    return d


# =========================
# 7) Color histogram (appearance model)
# =========================
def hs_hist_from_hsv(hsv: np.ndarray, mask_u8: np.ndarray, h_bins: int, s_bins: int) -> Optional[np.ndarray]:
    if mask_u8 is None:
        return None
    cnt = int((mask_u8 > 0).sum())
    if cnt < 80:
        return None
    hist = cv2.calcHist([hsv], [0, 1], mask_u8, [h_bins, s_bins], [0, 180, 0, 256])
    if hist is None:
        return None
    hist = hist.astype(np.float32)
    s = float(hist.sum())
    if s <= 1e-8:
        return None
    hist /= s
    return hist.reshape(-1)

def hist_similarity_bhattacharyya(h1: Optional[np.ndarray], h2: Optional[np.ndarray]) -> float:
    if h1 is None or h2 is None:
        return 0.0
    try:
        d = cv2.compareHist(h1.astype(np.float32), h2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)
        sim = 1.0 - float(d)
        return float(np.clip(sim, 0.0, 1.0))
    except Exception:
        return 0.0


# =========================
# 8) Template loading by NAME
# =========================
def load_template_bank_by_name(init_dir: str, names: List[str]) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Returns:
      bank[name][k] = {"mask": gray_uint8 or None, "color": bgr_uint8 or None}

    Expected files in init_dir:
      <name>_mask_{k}.png
      <name>_color_{k}.png

    names: only load those names (dedup).
    """
    bank: Dict[str, Dict[int, Dict[str, Any]]] = {}
    if not os.path.isdir(init_dir):
        cprint(f"⚠️ init_dir not a directory: {init_dir}", "yellow")
        return bank

    uniq = []
    seen = set()
    for n in names:
        if not n:
            continue
        if n in seen:
            continue
        seen.add(n)
        uniq.append(n)

    def _load_pair(prefix: str, k: int):
        mp = os.path.join(init_dir, f"{prefix}_mask_{k}.png")
        cp = os.path.join(init_dir, f"{prefix}_color_{k}.png")
        mask = None
        color = None
        if os.path.exists(mp):
            try:
                mask = load_mask_gray(mp)
            except Exception:
                mask = None
        if os.path.exists(cp):
            try:
                color = load_bgr(cp)
            except Exception:
                color = None
        if mask is None and color is None:
            return None
        return {"mask": mask, "color": color}

    for name in uniq:
        kdict: Dict[int, Dict[str, Any]] = {}
        for k in range(1, TEMPLATE_MAX_K + 1):
            item = _load_pair(name, k)
            if item is not None:
                kdict[k] = item
        if kdict:
            bank[name] = kdict
            cprint(f"Loaded templates for name='{name}': {len(kdict)}", "green")
        else:
            cprint(f"⚠️ No templates for name='{name}' under {init_dir} (need {name}_mask_*.png)", "yellow")

    return bank


# =========================
# 9) Core processor (attr_key <-> name)
# =========================
class MultiObjectProcessor:
    """
    Matching is done PER attr_key, but using template bank keyed by "name".

    score = W_IOU * best_iou + W_COLOR * best_color_sim + W_LAST * last_iou
    Hungarian assignment is done on score matrix among object_* attr keys.
    """
    def __init__(
        self,
        K: np.ndarray,
        mesh_path: str,
        template_bank_by_name: Dict[str, Dict[int, Dict[str, Any]]],
        attr_to_name: Dict[str, str],
        debug_dir: str,
        match_size=(256, 144),
        max_sam_candidates: int = 24,
        color_hist_size=(320, 180),
        color_bins=(32, 32),
    ):
        self.K = K.astype(np.float32)
        self.fx, self.fy, self.cx, self.cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        self.match_w, self.match_h = int(match_size[0]), int(match_size[1])
        self.max_sam_candidates = int(max_sam_candidates)

        self.color_w, self.color_h = int(color_hist_size[0]), int(color_hist_size[1])
        self.h_bins, self.s_bins = int(color_bins[0]), int(color_bins[1])

        self.debug_dir = os.path.abspath(debug_dir)
        os.makedirs(self.debug_dir, exist_ok=True)
        os.environ.setdefault("FOUNDATIONPOSE_DEBUG_DIR", self.debug_dir)
        cprint(f"[processor] debug_dir: {self.debug_dir}", "cyan")

        self.attr_to_name = dict(attr_to_name)  # target/object_1 -> rubiks/banana...
        self.template_bank_by_name = template_bank_by_name

        # ===== target mesh / FoundationPose init =====
        mesh_path = os.path.abspath(mesh_path)
        if not os.path.isfile(mesh_path):
            raise FileNotFoundError(f"mesh not found: {mesh_path}")
        mesh = trimesh.load(mesh_path, process=False)
        if isinstance(mesh, trimesh.Scene):
            mesh = mesh.dump(concatenate=True)

        if MESH_SCALE != 1.0:
            mesh.apply_scale(MESH_SCALE)
        else:
            if np.max(mesh.extents) > 1.0:
                mesh.apply_scale(0.001)

        self.to_origin, _ = trimesh.bounds.oriented_bounds(mesh)
        self.inv_to_origin = np.linalg.inv(self.to_origin)

        fp_kwargs = dict(
            model_pts=np.asarray(mesh.vertices, dtype=np.float32),
            model_normals=np.asarray(mesh.vertex_normals, dtype=np.float32) if getattr(mesh, "vertex_normals", None) is not None else None,
            mesh=mesh,
            scorer=ScorePredictor(),
            refiner=PoseRefinePredictor(),
            glctx=dr.RasterizeCudaContext(),
        )

        try:
            self.est = FoundationPose(**fp_kwargs, debug_dir=self.debug_dir)
        except TypeError:
            try:
                self.est = FoundationPose(**fp_kwargs, save_dir=self.debug_dir)
            except TypeError:
                try:
                    self.est = FoundationPose(**fp_kwargs, debug=self.debug_dir)
                except TypeError:
                    self.est = FoundationPose(**fp_kwargs)
                    setattr(self.est, "debug_dir", self.debug_dir)

        # ===== build per-attr template structures (resolved to name) =====
        self.templ_shape: Dict[str, List[Tuple[int, np.ndarray]]] = {}
        self.templ_hist: Dict[str, List[Tuple[int, Optional[np.ndarray]]]] = {}

        attr_keys = sorted(list(self.attr_to_name.keys()), key=attr_sort_key)
        for attr in attr_keys:
            name = self.attr_to_name[attr]
            kdict = self.template_bank_by_name.get(name, {})
            shape_list: List[Tuple[int, np.ndarray]] = []
            hist_list: List[Tuple[int, Optional[np.ndarray]]] = []

            for k, item in sorted(kdict.items(), key=lambda x: x[0]):
                m = item.get("mask", None)
                c = item.get("color", None)

                if m is not None:
                    mb = to_bool_mask(m)
                    msmall = resize_bool(mb, self.match_w, self.match_h)
                    shape_list.append((k, msmall))

                h = None
                if c is not None and m is not None:
                    c_rs = cv2.resize(c, (self.color_w, self.color_h), interpolation=cv2.INTER_LINEAR)
                    m_rs = cv2.resize(m, (self.color_w, self.color_h), interpolation=cv2.INTER_NEAREST)
                    hsv = cv2.cvtColor(c_rs, cv2.COLOR_BGR2HSV)
                    h = hs_hist_from_hsv(hsv, (m_rs > 0).astype(np.uint8) * 255, self.h_bins, self.s_bins)
                hist_list.append((k, h))

            if shape_list:
                self.templ_shape[attr] = shape_list
            if hist_list:
                self.templ_hist[attr] = hist_list

            cprint(f"[templates] attr={attr} name={name} shape={len(shape_list)} color={len(hist_list)}", "cyan")

        self.last_mask_small: Dict[str, Optional[np.ndarray]] = {a: None for a in attr_keys}

        # target FP state
        self.is_first = True
        self.last_pose: Optional[np.ndarray] = None
        self.oom_cooldown = 0

    def _get_centroid(self, depth: np.ndarray, mask_bool: np.ndarray) -> Optional[np.ndarray]:
        valid_mask = mask_bool & (depth > 0.1)
        idx = np.where(valid_mask)
        if len(idx[0]) < 80:
            return None

        z_vals = depth[idx]
        if len(z_vals) > 20:
            z_min, z_max = np.percentile(z_vals, [10, 90])
            keep = (z_vals >= z_min) & (z_vals <= z_max)
            if not np.any(keep):
                return None
            z_vals2 = z_vals[keep]
            u = idx[1][keep]
            v = idx[0][keep]
        else:
            z_vals2 = z_vals
            u, v = idx[1], idx[0]

        z = float(np.mean(z_vals2))
        x = float(np.mean((u - self.cx) * z_vals2 / self.fx))
        y = float(np.mean((v - self.cy) * z_vals2 / self.fy))
        return np.array([x, y, z], dtype=np.float32)

    def _fp_target(self, rgb, depth, target_mask_u8, register_iter=5, track_iter=2) -> Optional[np.ndarray]:
        if self.oom_cooldown > 0:
            self.oom_cooldown -= 1
            return None
        maybe_empty_cache(min_free_mb=1200)
        try:
            with torch.inference_mode():
                if torch.cuda.is_available():
                    with torch.cuda.amp.autocast(True):
                        if self.is_first:
                            res = self.est.register(K=self.K, rgb=rgb, depth=depth, ob_mask=target_mask_u8, iteration=register_iter)
                        else:
                            res = self.est.track_one(rgb=rgb, depth=depth, K=self.K, iteration=track_iter)
                else:
                    if self.is_first:
                        res = self.est.register(K=self.K, rgb=rgb, depth=depth, ob_mask=target_mask_u8, iteration=register_iter)
                    else:
                        res = self.est.track_one(rgb=rgb, depth=depth, K=self.K, iteration=track_iter)
            return res
        except Exception as e:
            if is_oom(e):
                cprint(f"[FP] OOM: {e}", "yellow")
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                self.oom_cooldown = 8
                return None
            cprint(f"[FP] Error: {e}", "yellow")
            return None

    def _best_shape_iou(self, attr: str, sam_small_mask: np.ndarray) -> Tuple[float, Optional[int]]:
        best = 0.0
        best_k: Optional[int] = None
        for k, t in self.templ_shape.get(attr, []):
            v = calculate_iou(t, sam_small_mask)
            if v > best:
                best = v
                best_k = k
            if best >= 0.999:
                break
        return float(best), best_k

    def _best_color_sim(self, attr: str, sam_hist: Optional[np.ndarray]) -> Tuple[float, Optional[int]]:
        if sam_hist is None:
            return 0.0, None
        best = 0.0
        best_k: Optional[int] = None
        for k, h in self.templ_hist.get(attr, []):
            v = hist_similarity_bhattacharyya(h, sam_hist)
            if v > best:
                best = v
                best_k = k
            if best >= 0.999:
                break
        return float(best), best_k

    def score_attr_mask(
        self,
        attr: str,
        sam_small_mask: np.ndarray,
        sam_hist: Optional[np.ndarray],
    ) -> Tuple[float, Dict[str, Any]]:
        iou_best, iou_k = self._best_shape_iou(attr, sam_small_mask)
        col_best, col_k = self._best_color_sim(attr, sam_hist)
        last = self.last_mask_small.get(attr, None)
        last_iou = calculate_iou(last, sam_small_mask) if last is not None else 0.0

        total = (W_IOU * iou_best) + (W_COLOR * col_best) + (W_LAST * last_iou)

        debug = {
            "score": float(total),
            "iou": float(iou_best),
            "color": float(col_best),
            "last_iou": float(last_iou),
            "tmpl_iou_k": iou_k,
            "tmpl_color_k": col_k,
        }
        return float(total), debug

    def process_frame(
        self,
        rgb: np.ndarray,
        bgr: np.ndarray,
        depth: np.ndarray,
        sam_masks_full: List[np.ndarray],  # list[bool] at camera resolution
        *,
        register_iter=5,
        track_iter=2,
        fallback_centroid_on_fail=True,
    ) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        if not sam_masks_full:
            return results

        H, W = sam_masks_full[0].shape[:2]
        img_area = float(H * W)
        filtered: List[np.ndarray] = []
        for m in sam_masks_full:
            a = int(m.sum())
            if a < MIN_MASK_PIXELS:
                continue
            if (a / img_area) > MAX_MASK_RATIO:
                continue
            filtered.append(m)
        if not filtered:
            return results

        filtered = pick_topk_masks_by_area(filtered, k=self.max_sam_candidates)
        sam_small_masks = [resize_bool(m, self.match_w, self.match_h) for m in filtered]

        bgr_small = cv2.resize(bgr, (self.color_w, self.color_h), interpolation=cv2.INTER_LINEAR)
        hsv_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)

        sam_hists: List[Optional[np.ndarray]] = []
        for m in filtered:
            mu8 = (m.astype(np.uint8) * 255)
            mu8s = cv2.resize(mu8, (self.color_w, self.color_h), interpolation=cv2.INTER_NEAREST)
            h = hs_hist_from_hsv(hsv_small, mu8s, self.h_bins, self.s_bins)
            sam_hists.append(h)

        used = set()

        # ---- 1) Target (attr="target") ----
        if "target" in self.attr_to_name:
            best_j = -1
            best_s = 0.0
            best_dbg = None
            for j in range(len(filtered)):
                s, dbg = self.score_attr_mask("target", sam_small_masks[j], sam_hists[j])
                if s > best_s:
                    best_s = s
                    best_j = j
                    best_dbg = dbg

            if best_j != -1:
                ok_gate = (best_s >= SCORE_THRESH) and (
                    (best_dbg["iou"] >= IOU_MIN_GATE) or (best_dbg["color"] >= COLOR_MIN_GATE)
                )
                if ok_gate:
                    used.add(best_j)
                    mask_full_bool = filtered[best_j]
                    mask_u8 = (mask_full_bool.astype(np.uint8) * 255)

                    self.last_mask_small["target"] = sam_small_masks[best_j]

                    res = self._fp_target(
                        rgb=rgb, depth=depth, target_mask_u8=mask_u8,
                        register_iter=register_iter, track_iter=track_iter
                    )
                    if res is not None:
                        self.last_pose = res
                        self.is_first = False
                        T_cam_obj = (res @ self.inv_to_origin).astype(np.float32)
                        results["target"] = {
                            "type": "foundationpose",
                            "score": float(best_s),
                            "iou": float(best_dbg["iou"]),
                            "color": float(best_dbg["color"]),
                            "mask": mask_u8,
                            "T_cam_obj": T_cam_obj,
                            "match": {
                                "sam_index": int(best_j),
                                "tmpl_iou_k": best_dbg["tmpl_iou_k"],
                                "tmpl_color_k": best_dbg["tmpl_color_k"],
                                "last_iou": best_dbg["last_iou"],
                            }
                        }
                    else:
                        self.is_first = (self.last_pose is None)
                        if fallback_centroid_on_fail:
                            xyz = self._get_centroid(depth, mask_full_bool)
                            if xyz is not None:
                                T = np.eye(4, dtype=np.float32)
                                T[:3, 3] = xyz
                                results["target"] = {
                                    "type": "centroid_fallback",
                                    "score": float(best_s),
                                    "iou": float(best_dbg["iou"]),
                                    "color": float(best_dbg["color"]),
                                    "mask": mask_u8,
                                    "T_cam_obj": T,
                                    "match": {
                                        "sam_index": int(best_j),
                                        "tmpl_iou_k": best_dbg["tmpl_iou_k"],
                                        "tmpl_color_k": best_dbg["tmpl_color_k"],
                                        "last_iou": best_dbg["last_iou"],
                                    }
                                }

        # ---- 2) Objects: Hungarian among object_* attrs ----
        obj_attrs = [a for a in self.attr_to_name.keys() if a != "target"]
        obj_attrs = sorted(obj_attrs, key=attr_sort_key)
        if not obj_attrs:
            return results

        remaining = [j for j in range(len(filtered)) if j not in used]
        if not remaining:
            return results

        n_obj = len(obj_attrs)
        n_mask = len(remaining)

        scores = [[0.0 for _ in range(n_mask)] for _ in range(n_obj)]
        debugs: List[List[Dict[str, Any]]] = [[{} for _ in range(n_mask)] for _ in range(n_obj)]

        for i, attr in enumerate(obj_attrs):
            for jj, midx in enumerate(remaining):
                s, dbg = self.score_attr_mask(attr, sam_small_masks[midx], sam_hists[midx])
                scores[i][jj] = float(s)
                debugs[i][jj] = dbg

        padded_scores = scores
        pad = 0
        if n_mask < n_obj:
            pad = n_obj - n_mask
            for i in range(n_obj):
                padded_scores[i] = padded_scores[i] + [0.0] * pad
                debugs[i] = debugs[i] + [{}] * pad

        assignment = hungarian_max_weight(padded_scores)

        for i, col in enumerate(assignment):
            attr = obj_attrs[i]
            if col < 0 or col >= n_mask:
                continue

            s = float(padded_scores[i][col])
            dbg = debugs[i][col]
            if not dbg:
                continue

            ok_gate = (s >= SCORE_THRESH) and ((dbg["iou"] >= IOU_MIN_GATE) or (dbg["color"] >= COLOR_MIN_GATE))
            if not ok_gate:
                continue

            sam_j = remaining[col]
            mask_full_bool = filtered[sam_j]
            mask_u8 = (mask_full_bool.astype(np.uint8) * 255)

            self.last_mask_small[attr] = sam_small_masks[sam_j]

            xyz = self._get_centroid(depth, mask_full_bool)
            if xyz is None:
                continue

            T = np.eye(4, dtype=np.float32)
            T[:3, 3] = xyz

            results[attr] = {
                "type": "centroid",
                "score": float(s),
                "iou": float(dbg["iou"]),
                "color": float(dbg["color"]),
                "mask": mask_u8,
                "T_cam_obj": T,
                "match": {
                    "sam_index": int(sam_j),
                    "tmpl_iou_k": dbg["tmpl_iou_k"],
                    "tmpl_color_k": dbg["tmpl_color_k"],
                    "last_iou": dbg["last_iou"],
                }
            }

        return results


# =========================
# 10) Overlay (show attr + name)
# =========================
def _draw_overlay(
    bgr: np.ndarray,
    objs: Dict[str, Dict[str, Any]],
    T_base_cam: Optional[np.ndarray],
    attr_to_name: Dict[str, str],
) -> np.ndarray:
    vis = bgr.copy()

    for attr, d in objs.items():
        name = resolve_name(attr, attr_to_name)
        col = (0, 255, 0) if attr == "target" else (0, 165, 255)

        mask = d.get("mask", None)
        T_cam_obj = d.get("T_cam_obj", None)
        typ = d.get("type", "unknown")
        score = d.get("score", None)
        iou = d.get("iou", None)
        colorv = d.get("color", None)
        match = d.get("match", {}) or {}

        x0, y0 = 10, 40
        if mask is not None:
            m = (mask > 0).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.drawContours(vis, cnts, -1, col, 2)
                x0, y0 = cnts[0][0][0]

        lines = []
        if T_cam_obj is not None:
            xyz_cam = T_cam_obj[:3, 3]
            if score is not None:
                lines.append(f"{name} ")
            else:
                lines.append(f"{name}")
            # if iou is not None and colorv is not None:
            #     lines.append(f"iou={iou:.2f} col={colorv:.2f} last={match.get('last_iou',0):.2f}")
            # lines.append(f"tmpl_iou={match.get('tmpl_iou_k',None)} tmpl_col={match.get('tmpl_color_k',None)}")
            lines.append(f"cam: {xyz_cam[0]:.3f},{xyz_cam[1]:.3f},{xyz_cam[2]:.3f}")
            # if T_base_cam is not None:
            #     xyz_base = (T_base_cam @ T_cam_obj)[:3, 3]
            #     lines.append(f"base:{xyz_base[0]:.3f},{xyz_base[1]:.3f},{xyz_base[2]:.3f}")

        for k, s in enumerate(lines[:6]):
            cv2.putText(
                vis,
                s,
                (int(x0), int(max(15, y0 - 10 + 18 * k))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                col,
                2 if vis.shape[1] >= 1000 else 1,
                cv2.LINE_AA,
            )
    return vis


# =========================
# 11) Runtime
# =========================
class PoseServiceRuntime:
    def __init__(self):
        torch.backends.cudnn.benchmark = True
        torch.set_grad_enabled(False)

        self.attr_to_name = load_object_name_map(OBJECT_TXT)
        if "target" not in self.attr_to_name:
            cprint("[object_map] missing 'target' entry in object.txt (target matching disabled)", "yellow")

        self.T_base_cam, self.extr_meta = load_extrinsics_optional(EXTRINSICS_JSON)
        if self.T_base_cam is not None:
            cprint(f"[extrinsics] loaded: {EXTRINSICS_JSON}", "green")
        else:
            cprint(f"[extrinsics] not loaded: {self.extr_meta}", "yellow")

        # Determine which names to load templates for
        names = list(self.attr_to_name.values())
        template_bank = load_template_bank_by_name(INIT_DIR, names)
        if not template_bank:
            raise RuntimeError(f"No templates loaded under {INIT_DIR}. Need <name>_mask_*.png and preferably <name>_color_*.png")

        # camera pipeline
        self.pipeline = Pipeline()
        self.config = Config()

        self.color_profile = _pick_color_profile(self.pipeline, WIDTH, HEIGHT, FPS)
        self.depth_profile = _pick_depth_profile(self.pipeline, WIDTH, HEIGHT, FPS)

        self.color_w = int(self.color_profile.get_width())
        self.color_h = int(self.color_profile.get_height())
        self.depth_w = int(self.depth_profile.get_width())
        self.depth_h = int(self.depth_profile.get_height())

        self.config.enable_stream(self.color_profile)
        self.config.enable_stream(self.depth_profile)

        chosen_align, err = _start_pipeline_with_align_fallback(
            self.pipeline, self.config, POSE_ALIGN_MODE, POSE_ALIGN_FALLBACK
        )
        if chosen_align is None:
            raise RuntimeError(f"Failed to start pipeline with align modes. Last error: {err}")

        self.align_mode = chosen_align
        cprint(f"[camera] color={self.color_w}x{self.color_h} fmt={self.color_profile.get_format()} fps={FPS}", "cyan")
        cprint(f"[camera] depth={self.depth_w}x{self.depth_h} fmt={self.depth_profile.get_format()} fps={FPS}", "cyan")
        cprint(f"[camera] align_mode={self.align_mode}", "cyan")

        intr = self.color_profile.get_intrinsic()
        self.K = np.array([[intr.fx, 0, intr.cx], [0, intr.fy, intr.cy], [0, 0, 1]], dtype=np.float32)

        # Processor (attr->name)
        self.processor = MultiObjectProcessor(
            K=self.K,
            mesh_path=TARGET_MESH_PATH,
            template_bank_by_name=template_bank,
            attr_to_name=self.attr_to_name,
            debug_dir=DEBUG_DIR,
            match_size=(MATCH_W, MATCH_H),
            max_sam_candidates=MAX_SAM_CANDS,
            color_hist_size=(COLOR_HIST_W, COLOR_HIST_H),
            color_bins=(COLOR_H_BINS, COLOR_S_BINS),
        )

        self.sam_model = YOLO(FASTSAM_MODEL)

        self.lock = threading.Lock()
        self.latest: Dict[str, Any] = {
            "timestamp": None,
            "align_mode": self.align_mode,
            "K": self.K.copy(),
            "T_base_cam": None if self.T_base_cam is None else self.T_base_cam.copy(),
            "extrinsics_meta": dict(self.extr_meta),
            "objects": {},
            "vis_jpeg": None,
            "image_size": {"width": self.color_w, "height": self.color_h},
            "attr_to_name": dict(self.attr_to_name),
        }

        # history + last_seen (object-level)
        self.cache_maxlen = max(1, int(POSE_CACHE_SIZE))
        self.pose_cache = deque(maxlen=self.cache_maxlen)
        self.cache_last_push_ts = None

        # last_seen[attr] = {"timestamp": ts, "object": light_obj_dict}
        self.last_seen: Dict[str, Dict[str, Any]] = {}

        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        try:
            self.pipeline.stop()
        except Exception:
            pass
        try:
            if ENABLE_OPENCV_GUI:
                cv2.destroyAllWindows()
        except Exception:
            pass

    def _make_cache_objects_light(self, out_objs: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        light: Dict[str, Dict[str, Any]] = {}
        for attr, d in out_objs.items():
            item = dict(d)
            item.pop("mask", None)
            for k in ("T_cam_obj", "T_base_obj"):
                v = item.get(k, None)
                if isinstance(v, np.ndarray):
                    item[k] = v.astype(np.float32).copy()
            light[attr] = item
        return light

    def _push_cache_if_needed(self, ts: float, out_objs: Dict[str, Dict[str, Any]]):
        if POSE_CACHE_REQUIRE_DETECTIONS and (not out_objs):
            return
        light_objs = self._make_cache_objects_light(out_objs)
        with self.lock:
            self.pose_cache.append({
                "timestamp": float(ts),
                "objects": light_objs,
            })
            self.cache_last_push_ts = float(ts)

            # update last_seen per object
            for attr, obj in light_objs.items():
                self.last_seen[attr] = {
                    "timestamp": float(ts),
                    "object": dict(obj),
                }

    def get_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            snap = {
                "timestamp": self.latest["timestamp"],
                "align_mode": self.latest["align_mode"],
                "image_size": dict(self.latest["image_size"]),
                "K": self.latest["K"].tolist(),
                "T_base_cam": None if self.latest["T_base_cam"] is None else np.array(self.latest["T_base_cam"], dtype=np.float32),
                "extrinsics_meta": dict(self.latest["extrinsics_meta"]),
                "objects": dict(self.latest["objects"]),
                "vis_jpeg": self.latest.get("vis_jpeg", None),
                "attr_to_name": dict(self.latest.get("attr_to_name", {})),
                "cache": {
                    "maxlen": self.cache_maxlen,
                    "size": len(self.pose_cache),
                    "last_push_ts": self.cache_last_push_ts,
                    "hold": {
                        "enabled": bool(POSE_HOLD_ENABLE),
                        "ttl_sec": float(POSE_HOLD_TTL_SEC),
                        "target": bool(POSE_HOLD_TARGET),
                        "only_objects": bool(POSE_HOLD_ONLY_OBJECTS),
                    }
                }
            }
        return snap

    def get_latest_with_hold_snapshot(
        self,
        *,
        hold: bool,
        ttl_sec: float,
        hold_target: bool,
        only_objects: bool,
    ) -> Dict[str, Any]:
        """
        Returns a snapshot with timestamp = latest.timestamp.
        objects = latest.objects + carried objects (within ttl, marked carried/age/source_ts).
        This is what /poses should use for control.
        """
        with self.lock:
            ts = self.latest["timestamp"]
            objs_latest = self._make_cache_objects_light(self.latest["objects"])  # make it light + copy arrays
            attr_to_name = dict(self.latest.get("attr_to_name", {}))
            T_base_cam = None if self.latest["T_base_cam"] is None else np.array(self.latest["T_base_cam"], dtype=np.float32)
            K_list = self.latest["K"].tolist()
            img_size = dict(self.latest["image_size"])
            extr_meta = dict(self.latest["extrinsics_meta"])
            cache_size = len(self.pose_cache)
            cache_last_ts = self.cache_last_push_ts

            if ts is None:
                return {
                    "timestamp": None,
                    "align_mode": self.latest["align_mode"],
                    "image_size": img_size,
                    "K": K_list,
                    "T_base_cam": T_base_cam,
                    "extrinsics_meta": extr_meta,
                    "objects": {},
                    "attr_to_name": attr_to_name,
                    "carry": {
                        "enabled": bool(hold),
                        "ttl_sec": float(ttl_sec),
                        "carried": [],
                        "carried_count": 0,
                    },
                    "cache": {
                        "maxlen": self.cache_maxlen,
                        "size": cache_size,
                        "last_push_ts": cache_last_ts,
                    },
                }

            carried_keys: List[str] = []
            if hold and ttl_sec > 0:
                # choose which keys are eligible to carry
                def eligible(attr: str) -> bool:
                    if only_objects:
                        if attr == "target":
                            return bool(hold_target)  # only carry target if explicitly allowed
                        return True
                    else:
                        if attr == "target":
                            return bool(hold_target)
                        return True

                # Carry missing attrs using last_seen (fast path).
                for attr, rec in self.last_seen.items():
                    if attr in objs_latest:
                        continue
                    if not eligible(attr):
                        continue
                    src_ts = float(rec.get("timestamp", -1.0))
                    age = float(ts - src_ts)
                    if age < 0:
                        continue
                    if age > ttl_sec:
                        continue

                    obj = dict(rec.get("object", {}))
                    obj["carried"] = True
                    obj["age_sec"] = float(age)
                    obj["source_timestamp"] = float(src_ts)
                    objs_latest[attr] = obj
                    carried_keys.append(attr)

                # (Optional) if you prefer scan history instead of last_seen, uncomment this block.
                # It can help when last_seen got cleared / overwritten by logic (rare here).
                # for item in reversed(self.pose_cache):
                #     src_ts = float(item.get("timestamp", -1.0))
                #     age = float(ts - src_ts)
                #     if age < 0:
                #         continue
                #     if age > ttl_sec:
                #         break
                #     for attr, obj in (item.get("objects", {}) or {}).items():
                #         if attr in objs_latest:
                #             continue
                #         if not eligible(attr):
                #             continue
                #         x = dict(obj)
                #         x["carried"] = True
                #         x["age_sec"] = float(age)
                #         x["source_timestamp"] = float(src_ts)
                #         objs_latest[attr] = x
                #         carried_keys.append(attr)

            # For objects that are present in latest, we can explicitly mark carried=False (optional).
            for attr, obj in list(objs_latest.items()):
                if "carried" not in obj:
                    obj["carried"] = False
                    obj["age_sec"] = 0.0
                    obj["source_timestamp"] = float(ts)

            snap = {
                "timestamp": float(ts),
                "align_mode": self.latest["align_mode"],
                "image_size": img_size,
                "K": K_list,
                "T_base_cam": T_base_cam,
                "extrinsics_meta": extr_meta,
                "objects": objs_latest,
                "attr_to_name": attr_to_name,
                "carry": {
                    "enabled": bool(hold),
                    "ttl_sec": float(ttl_sec),
                    "carried": sorted(carried_keys, key=attr_sort_key),
                    "carried_count": int(len(carried_keys)),
                },
                "cache": {
                    "maxlen": self.cache_maxlen,
                    "size": cache_size,
                    "last_push_ts": cache_last_ts,
                },
            }
            return snap

    def _loop(self):
        while not self._stop.is_set():
            frames = self.pipeline.wait_for_frames(100)
            if not frames:
                continue

            rgb_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not rgb_frame or not depth_frame:
                continue

            try:
                rgb = decode_orbbec_rgb_frame(rgb_frame, self.color_w, self.color_h)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                depth = decode_orbbec_depth_frame(depth_frame, self.depth_w, self.depth_h)
                if (self.depth_w != self.color_w) or (self.depth_h != self.color_h):
                    depth = cv2.resize(depth, (self.color_w, self.color_h), interpolation=cv2.INTER_NEAREST)
            except Exception as e:
                cprint(f"[decode] {e}", "yellow")
                continue

            if ENABLE_OPENCV_GUI and SHOW_RAW:
                cv2.imshow("RAW", bgr)
                cv2.waitKey(1)

            # segment
            try:
                with torch.inference_mode():
                    if torch.cuda.is_available():
                        with torch.cuda.amp.autocast(True):
                            res = self.sam_model.predict(
                                bgr,
                                conf=SAM_CONF,
                                retina_masks=SAM_RETINA,
                                verbose=False,
                                task="segment",
                                imgsz=SAM_IMGSZ,
                                device=SAM_DEVICE,
                                half=SAM_HALF,
                            )
                    else:
                        res = self.sam_model.predict(
                            bgr,
                            conf=SAM_CONF,
                            retina_masks=SAM_RETINA,
                            verbose=False,
                            task="segment",
                            imgsz=SAM_IMGSZ,
                            device="cpu",
                        )
            except Exception as e:
                if is_oom(e):
                    cprint(f"[SAM] OOM: {e}", "yellow")
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    continue
                cprint(f"[SAM] Error: {e}", "yellow")
                continue

            now_ts = time.time()

            if res is None or len(res) == 0 or res[0].masks is None:
                vis = bgr.copy()
                cv2.putText(vis, "SEG: no masks", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                with self.lock:
                    self.latest["timestamp"] = now_ts
                    self.latest["objects"] = {}
                    self.latest["vis_jpeg"] = buf.tobytes() if ok else None
                # we still keep last_seen/history from previous detections for carry.
                continue

            try:
                masks_np = res[0].masks.data.detach().to("cpu").numpy()
            except Exception:
                masks_np = None
            del res
            maybe_empty_cache(min_free_mb=1600)

            sam_masks_full: List[np.ndarray] = []
            if masks_np is not None:
                for m in masks_np:
                    mm = cv2.resize(m, (self.color_w, self.color_h), interpolation=cv2.INTER_NEAREST)
                    sam_masks_full.append(mm > 0.5)
                del masks_np

            cam_results = self.processor.process_frame(
                rgb=rgb, bgr=bgr, depth=depth, sam_masks_full=sam_masks_full,
                register_iter=FP_ITER_REGISTER, track_iter=FP_ITER_TRACK,
                fallback_centroid_on_fail=True,
            )

            out_objs: Dict[str, Dict[str, Any]] = {}
            for attr, d in cam_results.items():
                T_cam_obj = d["T_cam_obj"]
                item = dict(d)
                if self.T_base_cam is not None:
                    item["T_base_obj"] = (self.T_base_cam @ T_cam_obj).astype(np.float32)
                out_objs[attr] = item

            vis = _draw_overlay(bgr, out_objs, self.T_base_cam, attr_to_name=self.attr_to_name)
            ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
            vis_jpeg = buf.tobytes() if ok else None

            if ENABLE_OPENCV_GUI:
                cv2.imshow("PoseServer", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    self._stop.set()

            with self.lock:
                self.latest["timestamp"] = now_ts
                self.latest["objects"] = out_objs
                self.latest["vis_jpeg"] = vis_jpeg
                self.latest["attr_to_name"] = dict(self.attr_to_name)

            self._push_cache_if_needed(now_ts, out_objs)


# =========================
# 12) FastAPI
# =========================
app = FastAPI(title="Pose Server (Name-Templates + object.txt mapping)", version="3.1-hold-latest")
runtime: Optional[PoseServiceRuntime] = None

@app.on_event("startup")
def _startup():
    global runtime
    runtime = PoseServiceRuntime()
    runtime.start()

@app.on_event("shutdown")
def _shutdown():
    global runtime
    if runtime is not None:
        runtime.stop()
        runtime = None

@app.get("/health")
def health():
    if runtime is None:
        return {"ok": False}
    snap = runtime.get_snapshot()
    return {
        "ok": True,
        "timestamp": snap["timestamp"],
        "image_size": snap["image_size"],
        "align_mode": snap["align_mode"],
        "has_extrinsics": snap["T_base_cam"] is not None,
        "cache": snap.get("cache", None),
        "object_map_loaded": bool(snap.get("attr_to_name", {})),
        "hold": {
            "enabled": bool(POSE_HOLD_ENABLE),
            "ttl_sec": float(POSE_HOLD_TTL_SEC),
            "target": bool(POSE_HOLD_TARGET),
            "only_objects": bool(POSE_HOLD_ONLY_OBJECTS),
        },
        "score_weights": {"w_iou": W_IOU, "w_color": W_COLOR, "w_last": W_LAST},
        "score_thresh": SCORE_THRESH,
        "init_dir": INIT_DIR,
        "target_mesh": TARGET_MESH_PATH,
    }

@app.get("/status")
def status():
    """
    Raw latest snapshot (NO carry).
    """
    if runtime is None:
        raise HTTPException(status_code=503, detail="runtime not ready")
    snap = runtime.get_snapshot()
    snap.pop("vis_jpeg", None)

    objs = {}
    attr_to_name = snap.get("attr_to_name", {}) or {}
    for attr, d in snap["objects"].items():
        item = dict(d)
        Tc = item.get("T_cam_obj", None)
        if isinstance(Tc, np.ndarray):
            item["T_cam_obj"] = Tc.tolist()
        Tb = item.get("T_base_obj", None)
        if isinstance(Tb, np.ndarray):
            item["T_base_obj"] = Tb.tolist()
        item["key"] = attr
        item["name"] = resolve_name(attr, attr_to_name)
        objs[attr] = item
    snap["objects"] = objs

    T_base_cam = snap.get("T_base_cam", None)
    if isinstance(T_base_cam, np.ndarray):
        snap["T_base_cam"] = T_base_cam.tolist()
    return JSONResponse(snap)

@app.get("/debug/frame")
def debug_frame():
    if runtime is None:
        raise HTTPException(status_code=503, detail="runtime not ready")
    snap = runtime.get_snapshot()
    if snap["timestamp"] is None or snap.get("vis_jpeg", None) is None:
        raise HTTPException(status_code=503, detail="no visual frame yet")
    return Response(content=snap["vis_jpeg"], media_type="image/jpeg")

@app.get("/debug/stream")
def debug_stream():
    if runtime is None:
        raise HTTPException(status_code=503, detail="runtime not ready")

    def gen():
        boundary = b"--frame"
        while True:
            snap = runtime.get_snapshot()
            jpg = snap.get("vis_jpeg", None)
            if jpg is not None:
                yield boundary + b"\r\n"
                yield b"Content-Type: image/jpeg\r\n"
                yield f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                yield jpg + b"\r\n"
            time.sleep(0.05)

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/poses")
def poses(
    include_camera_pose: bool = Query(False, description="是否返回相机在 base 下 6D"),
    include_target_pose: bool = Query(True, description="是否返回 target 在 base 下 6D"),
    include_objects: bool = Query(True, description="是否返回 object_* 列表"),
    hold: bool = Query(True, description="是否启用 carry/hold（缺失对象用近期结果补齐）"),
    hold_ttl_sec: float = Query(POSE_HOLD_TTL_SEC, description="carry/hold 的最大年龄（秒）"),
):
    """
    Control-friendly endpoint:
      - Always uses latest timestamp as base
      - Optionally carries missing objects from recent history / last_seen within TTL
      - Carried items are marked with carried=True, age_sec, source_timestamp
    """
    if runtime is None:
        raise HTTPException(status_code=503, detail="runtime not ready")

    # env gate
    hold_enabled = bool(POSE_HOLD_ENABLE) and bool(hold)
    ttl = float(max(0.0, hold_ttl_sec))

    snap = runtime.get_latest_with_hold_snapshot(
        hold=hold_enabled,
        ttl_sec=ttl,
        hold_target=bool(POSE_HOLD_TARGET),
        only_objects=bool(POSE_HOLD_ONLY_OBJECTS),
    )

    if snap["timestamp"] is None:
        raise HTTPException(status_code=503, detail="no frames yet")

    objs = snap["objects"]
    attr_to_name = snap.get("attr_to_name", {}) or {}
    T_base_cam = snap.get("T_base_cam", None)

    # strict mode: require at least one object (after carry)
    if POSE_CACHE_STRICT and (not objs):
        raise HTTPException(status_code=503, detail="no objects available (strict mode enabled)")

    out: Dict[str, Any] = {
        "timestamp": snap["timestamp"],
        "image_size": snap["image_size"],
        "align_mode": snap["align_mode"],
        "extrinsics": snap.get("extrinsics_meta", None),
        "camera_base": None,
        "target": None,
        "objects": [],
        "warning": None,
        "cache": snap.get("cache", None),
        "carry": snap.get("carry", None),
        "mapping": dict(attr_to_name),
        "score": {
            "weights": {"w_iou": W_IOU, "w_color": W_COLOR, "w_last": W_LAST},
            "thresh": SCORE_THRESH,
            "gates": {"iou_min": IOU_MIN_GATE, "color_min": COLOR_MIN_GATE},
        }
    }

    if include_camera_pose and isinstance(T_base_cam, np.ndarray):
        out["camera_base"] = make_pose_dict_from_T(T_base_cam)

    # target
    if include_target_pose and "target" in objs:
        d = objs["target"]
        Tc = d.get("T_cam_obj", None)
        Tb = d.get("T_base_obj", None)
        out["target"] = {
            "name": resolve_name("target", attr_to_name),
            "key": "target",
            "type": d.get("type", "unknown"),
            "score": d.get("score", None),
            "iou": d.get("iou", None),
            "color": d.get("color", None),
            "match": d.get("match", None),
            "carried": bool(d.get("carried", False)),
            "age_sec": float(d.get("age_sec", 0.0)),
            "source_timestamp": float(d.get("source_timestamp", snap["timestamp"])),
            "cam": make_pose_dict_from_T(Tc) if isinstance(Tc, np.ndarray) else None,
            "base": make_pose_dict_from_T(Tb) if isinstance(Tb, np.ndarray) else None,
        }

    # objects
    if include_objects:
        for attr in sorted([k for k in objs.keys() if k != "target"], key=attr_sort_key):
            d = objs[attr]
            Tc = d.get("T_cam_obj", None)
            Tb = d.get("T_base_obj", None)
            out["objects"].append({
                "name": resolve_name(attr, attr_to_name),
                "key": attr,
                "type": d.get("type", "unknown"),
                "score": d.get("score", None),
                "iou": d.get("iou", None),
                "color": d.get("color", None),
                "match": d.get("match", None),
                "carried": bool(d.get("carried", False)),
                "age_sec": float(d.get("age_sec", 0.0)),
                "source_timestamp": float(d.get("source_timestamp", snap["timestamp"])),
                "cam": make_pose_dict_from_T(Tc) if isinstance(Tc, np.ndarray) else None,
                "base": make_pose_dict_from_T(Tb) if isinstance(Tb, np.ndarray) else None,
            })

    if include_target_pose and "target" not in objs:
        out["warning"] = "no target in latest(+hold) snapshot"

    return out


if __name__ == "__main__":
    cprint(f"INIT_DIR={INIT_DIR}", "cyan")
    cprint(f"FP_DIR={FP_DIR}", "cyan")
    cprint(f"DEBUG_DIR={DEBUG_DIR}", "cyan")
    cprint(f"OBJECT_TXT={OBJECT_TXT}", "cyan")
    cprint(f"TARGET_MESH_PATH={TARGET_MESH_PATH}", "cyan")
    cprint(f"POSE_CACHE_SIZE={POSE_CACHE_SIZE} POSE_CACHE_STRICT={int(POSE_CACHE_STRICT)} REQUIRE_DET={int(POSE_CACHE_REQUIRE_DETECTIONS)}", "cyan")
    cprint(f"[hold] ENABLE={int(POSE_HOLD_ENABLE)} TTL={POSE_HOLD_TTL_SEC:.3f}s HOLD_TARGET={int(POSE_HOLD_TARGET)} ONLY_OBJECTS={int(POSE_HOLD_ONLY_OBJECTS)}", "cyan")
    cprint(f"[score] W_IOU={W_IOU} W_COLOR={W_COLOR} W_LAST={W_LAST} SCORE_THRESH={SCORE_THRESH}", "cyan")
    cprint(f"[mask_filter] MIN_MASK_PIXELS={MIN_MASK_PIXELS} MAX_MASK_RATIO={MAX_MASK_RATIO}", "cyan")
    cprint(f"Starting server on {POSE_HOST}:{POSE_PORT}", "green")
    uvicorn.run(app, host=POSE_HOST, port=POSE_PORT)
