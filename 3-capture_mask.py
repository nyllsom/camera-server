# 3-capture_mask.py

import cv2
import numpy as np
import os
import re
import json
from ultralytics import YOLO
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBAlignMode, OBFormat


def cprint(msg, color="cyan"):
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


# =========================
# object.txt mapping
# =========================
def load_object_name_map(path: str):
    """
    object.txt format:
      target rubiks
      object_1 banana
      object_2 mug
    Returns: dict[attr_key -> name]
    """
    mp = {}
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
                key = parts[0].strip()
                name = parts[1].strip()
                if key and name:
                    mp[key] = name
        cprint(f"[object_map] loaded {len(mp)} entries from {path}", "green")
        return mp
    except Exception as e:
        cprint(f"[object_map] failed to read {path}: {e}", "yellow")
        return {}


def sanitize_name(name: str) -> str:
    """
    Make name filesystem-safe. Keep [a-zA-Z0-9_-].
    """
    name = name.strip()
    name = name.replace(" ", "_")
    name = re.sub(r"[^0-9a-zA-Z_\-]+", "", name)
    return name or "unnamed"


def _parse_int(s: str):
    try:
        return int(s)
    except Exception:
        return None


def parse_cmd(s: str):
    """
    Supported commands (count optional, default=16):
      target [N]
      object {id} [N]
      name <obj_name> [N]
      <obj_name> [N]           # shorthand
      list
      help
      exit/quit

    Returns:
      (kind, value, n_samples)
      kind in {"attr","name","list","help","exit","quit"} or None
    """
    s = s.strip()
    if not s:
        return (None, None, None)

    if s in ("list", "help", "exit", "quit"):
        return (s, None, None)

    # target [N]
    m = re.match(r"^target(?:\s+(\d+))?$", s)
    if m:
        n = _parse_int(m.group(1)) if m.group(1) else None
        return ("attr", "target", n)

    # object <id> [N]
    m = re.match(r"^object\s+(\d+)(?:\s+(\d+))?$", s)
    if m:
        obj_id = int(m.group(1))
        n = _parse_int(m.group(2)) if m.group(2) else None
        return ("attr", f"object_{obj_id}", n)

    # name <obj_name> [N]   (obj_name may contain spaces)
    m = re.match(r"^name\s+(.+?)(?:\s+(\d+))?$", s)
    if m:
        nm = m.group(1).strip()
        n = _parse_int(m.group(2)) if m.group(2) else None
        return ("name", nm, n)

    # shorthand: <obj_name> [N]
    m = re.match(r"^(.+?)(?:\s+(\d+))?$", s)
    if m:
        nm = m.group(1).strip()
        n = _parse_int(m.group(2)) if m.group(2) else None
        if nm.isdigit():
            return (None, None, None)
        return ("name", nm, n)

    return (None, None, None)


# =========================
# Orbbec profile helpers
# =========================
def pick_color_profile(pipeline, width, height, fps=30):
    profiles = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)

    # 1) try exact RGB
    try:
        return profiles.get_video_stream_profile(width, height, OBFormat.RGB, fps)
    except Exception:
        cprint("⚠️ 无法获取指定分辨率 RGB，尝试找任意 RGB profile", "yellow")

    # 2) try any RGB
    try:
        for i in range(profiles.get_count()):
            p = profiles.get_stream_profile_by_index(i).as_video_stream_profile()
            if p.get_format() == OBFormat.RGB:
                return p
    except Exception:
        pass

    # 3) fallback default (maybe MJPG)
    cprint("⚠️ 未找到 RGB profile，将使用默认彩色流（可能是 MJPG）", "yellow")
    return profiles.get_default_video_stream_profile()


def pick_depth_profile(pipeline, width, height, fps=30):
    profiles = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    try:
        return profiles.get_video_stream_profile(width, height, OBFormat.Y16, fps)
    except Exception:
        cprint("⚠️ 无法获取匹配分辨率的深度流，使用默认深度流", "yellow")
        return profiles.get_default_video_stream_profile()


def decode_color(color_f, width, height):
    """
    Return img_bgr at (height,width,3).
    Handles RGB raw and MJPG-like encoded payload.
    """
    raw = np.asanyarray(color_f.get_data())
    fmt = color_f.get_format()

    if fmt == OBFormat.MJPG or raw.size != (width * height * 3):
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        return bgr  # may be None
    else:
        rgb = raw.reshape((height, width, 3))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return bgr


# =========================
# UI helpers: point pick
# =========================
class SamplePoint:
    def __init__(self, w: int, h: int):
        self.w = int(w)
        self.h = int(h)
        self.x = self.w // 2
        self.y = self.h // 2

    def set_size(self, w: int, h: int):
        self.w = int(w)
        self.h = int(h)
        self.x = int(np.clip(self.x, 0, self.w - 1))
        self.y = int(np.clip(self.y, 0, self.h - 1))

    def set(self, x: int, y: int):
        self.x = int(np.clip(x, 0, self.w - 1))
        self.y = int(np.clip(y, 0, self.h - 1))

    def move(self, dx: int, dy: int):
        self.set(self.x + dx, self.y + dy)

    def reset_center(self):
        self.set(self.w // 2, self.h // 2)

    def pos(self):
        return self.x, self.y


def _mouse_cb_factory(sp: SamplePoint):
    def _cb(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            sp.set(x, y)
        elif event == cv2.EVENT_RBUTTONDOWN:
            sp.reset_center()
    return _cb


def _draw_crosshair(img, x, y, color=(0, 0, 255)):
    cv2.circle(img, (x, y), 5, color, -1)
    cv2.line(img, (x - 12, y), (x + 12, y), color, 2)
    cv2.line(img, (x, y - 12), (x, y + 12), color, 2)


def _pick_mask_containing_point(masks_resized_float, px: int, py: int, prefer="smallest"):
    """
    masks_resized_float: list of float masks in [0,1], already resized to full (W,H)
    choose among masks that contain (py,px) > 0.5
    prefer: "smallest" (default) or "largest"
    """
    candidates = []
    for m in masks_resized_float:
        if py < 0 or px < 0 or py >= m.shape[0] or px >= m.shape[1]:
            continue
        if m[py, px] > 0.5:
            area = int((m > 0.5).sum())
            candidates.append((area, m))
    if not candidates:
        return None
    if prefer == "largest":
        area, best = max(candidates, key=lambda t: t[0])
    else:
        area, best = min(candidates, key=lambda t: t[0])
    return (best > 0.5).astype(np.uint8) * 255


# =========================
# k auto inference
# =========================
def infer_next_k(save_dir: str, name_prefix: str) -> int:
    """
    Scan existing files and infer next k = max(existing k) + 1.
    We consider any of these patterns:
      <name>_mask_{k}.png
      <name>_color_{k}.png
      <name>_depth_{k}.npy
      <name>_point_{k}.json
    """
    if not os.path.isdir(save_dir):
        return 1

    patt = re.compile(
        r"^" + re.escape(name_prefix) + r"_(?:mask|color|depth|point)_(\d+)\.(?:png|npy|json)$"
    )
    max_k = 0
    try:
        for fn in os.listdir(save_dir):
            m = patt.match(fn)
            if m:
                k = _parse_int(m.group(1))
                if k is not None and k > max_k:
                    max_k = k
    except Exception:
        return 1
    return max_k + 1


def capture_n(pipeline, model, save_dir, name_prefix, width, height, n_samples: int = 16, max_k: int = 30):
    """
    Save as:
      {name}_color_{k}.png
      {name}_mask_{k}.png
      {name}_depth_{k}.npy
      {name}_point_{k}.json

    Start k is inferred from existing files.
    Capture exactly n_samples new samples, but k is the absolute index.
    """
    # infer k start
    k0 = infer_next_k(save_dir, name_prefix)
    k_end = k0 + int(n_samples) - 1

    if k0 > max_k:
        cprint(f"❌ [{name_prefix}] 已存在到 k={k0-1}，下一张将是 k={k0}，超过上限 max_k={max_k}", "red")
        cprint("👉 你可以：1) 提高上限；2) 清理/移动旧文件；3) 换一个 name_prefix", "yellow")
        return "cancel"

    if k_end > max_k:
        # clamp n_samples to fit
        allowed = max_k - k0 + 1
        if allowed <= 0:
            cprint(f"❌ [{name_prefix}] 无可用编号：k0={k0}, max_k={max_k}", "red")
            return "cancel"
        cprint(
            f"⚠️ 请求采集 {n_samples} 套会超出上限 max_k={max_k}。将自动截断为 {allowed} 套（k={k0}..{max_k}）",
            "yellow",
        )
        n_samples = allowed
        k_end = k0 + int(n_samples) - 1

    win = "Capture Initialization Frame"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, width, height)

    sp = SamplePoint(width, height)
    cv2.setMouseCallback(win, _mouse_cb_factory(sp))

    prefer_mode = "smallest"
    cprint(f"\n▶ 开始采集 [{name_prefix}]：新增 {n_samples} 套，编号范围 k={k0}..{k_end}（空格保存，q取消，ESC退出）", "green")
    cprint("👉 鼠标左键点击选择采样点（红点）；右键重置；WASD/方向键微调；R重置；M切换mask选择策略", "cyan")
    cprint(f"👉 当前 mask 选择策略：{prefer_mode} (包含采样点的mask里选{'最小' if prefer_mode=='smallest' else '最大'}面积)", "cyan")

    k = k0
    saved = 0
    while saved < n_samples:
        frames = pipeline.wait_for_frames(100)
        if not frames:
            continue

        color_f, depth_f = frames.get_color_frame(), frames.get_depth_frame()
        if color_f is None or depth_f is None:
            continue

        img_bgr = decode_color(color_f, width, height)
        if img_bgr is None:
            continue

        depth_data = np.asanyarray(depth_f.get_data()).view(np.uint16).reshape((height, width))

        # FastSAM predict
        results = model.predict(img_bgr, conf=0.4, retina_masks=True, verbose=False, imgsz=640)

        curr_mask = None
        display_img = img_bgr.copy()

        px, py = sp.pos()

        if results and results[0].masks is not None:
            masks = results[0].masks.data.detach().cpu().numpy()  # [N,h,w]
            masks_full = [cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST) for m in masks]
            curr_mask = _pick_mask_containing_point(masks_full, px=px, py=py, prefer=prefer_mode)

            if curr_mask is not None:
                overlay = display_img.copy()
                overlay[curr_mask > 0] = [0, 255, 0]
                cv2.addWeighted(overlay, 0.4, display_img, 0.6, 0, display_img)

        _draw_crosshair(display_img, px, py, (0, 0, 255))
        cv2.putText(
            display_img,
            f"{name_prefix}  k={k}/{k_end}   (SPACE=save, q=cancel, ESC=exit)  point=({px},{py})  pick={prefer_mode}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        if curr_mask is None:
            cv2.putText(
                display_img,
                "No mask covers the selected point (move point onto the object)",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )

        cv2.imshow(win, display_img)
        key = cv2.waitKeyEx(1)

        if key == 27:
            cprint("⛔ 退出程序", "red")
            return "exit"
        if key == ord("q"):
            cprint(f"⚠️ 取消采集 {name_prefix}，回到终端", "yellow")
            return "cancel"

        if key in (81, 2424832):   # left
            sp.move(-3, 0)
        elif key in (83, 2555904): # right
            sp.move(+3, 0)
        elif key in (82, 2490368): # up
            sp.move(0, -3)
        elif key in (84, 2621440): # down
            sp.move(0, +3)

        if key in (ord("a"), ord("A")):
            sp.move(-3, 0)
        elif key in (ord("d"), ord("D")):
            sp.move(+3, 0)
        elif key in (ord("w"), ord("W")):
            sp.move(0, -3)
        elif key in (ord("s"), ord("S")):
            sp.move(0, +3)

        if key in (ord("r"), ord("R")):
            sp.reset_center()

        if key in (ord("m"), ord("M")):
            prefer_mode = "largest" if prefer_mode == "smallest" else "smallest"
            cprint(f"🔁 mask 选择策略切换为：{prefer_mode}", "cyan")

        if key == ord(" ") and curr_mask is not None:
            cv2.imwrite(os.path.join(save_dir, f"{name_prefix}_color_{k}.png"), img_bgr)
            cv2.imwrite(os.path.join(save_dir, f"{name_prefix}_mask_{k}.png"), curr_mask)
            np.save(os.path.join(save_dir, f"{name_prefix}_depth_{k}.npy"), depth_data)

            with open(os.path.join(save_dir, f"{name_prefix}_point_{k}.json"), "w", encoding="utf-8") as f:
                json.dump({"x": int(px), "y": int(py), "pick_mode": prefer_mode}, f, indent=2)

            saved += 1
            cprint(f"✅ 已保存 {name_prefix}  第 {saved}/{n_samples} 套  (k={k}, point=({px},{py}))", "green")
            k += 1

    cprint(f"🎉 {name_prefix} 新增 {n_samples} 套采集完成（k={k0}..{k_end}）", "green")
    return "done"


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # init_data is now NEXT TO FoundationPose (same level as this script)
    save_dir = os.path.join(script_dir, "init_data")
    os.makedirs(save_dir, exist_ok=True)

    object_txt = os.path.join(script_dir, "object.txt")
    name_map = load_object_name_map(object_txt)

    pipeline = Pipeline()
    config = Config()

    WIDTH, HEIGHT = 1280, 720

    try:
        color_profile = pick_color_profile(pipeline, WIDTH, HEIGHT, fps=30)
        WIDTH, HEIGHT = color_profile.get_width(), color_profile.get_height()
        cprint(f"🔔 彩色流: {WIDTH}x{HEIGHT} | Format: {color_profile.get_format()}", "cyan")
        config.enable_stream(color_profile)

        depth_profile = pick_depth_profile(pipeline, WIDTH, HEIGHT, fps=30)
        config.enable_stream(depth_profile)

        try:
            cprint("正在尝试硬件对齐 (HW_MODE)...", "cyan")
            config.set_align_mode(OBAlignMode.HW_MODE)
            pipeline.start(config)
            cprint("✅ 硬件对齐启动成功", "green")
        except Exception as e:
            cprint(f"⚠️ 硬件对齐不支持 ({e})，切换为软件对齐 (SW_MODE)...", "yellow")
            config.set_align_mode(OBAlignMode.SW_MODE)
            pipeline.start(config)
            cprint("✅ 软件对齐启动成功", "green")

    except Exception as e:
        cprint(f"❌ 相机启动失败: {e}", "red")
        return

    model = YOLO("FastSAM-s.pt")
    cprint(f"\n🚀 准备采集。数据将保存至: {save_dir}", "green")
    cprint("命令（N 可选，默认 16，范围 1~30）：", "cyan")
    cprint("  target [N]                (use name from object.txt if present)", "cyan")
    cprint("  object {id} [N]           (use name from object.txt if present)", "cyan")
    cprint("  name <obj_name> [N]       (directly specify a name)", "cyan")
    cprint("  <obj_name> [N]            (shorthand)", "cyan")
    cprint("  list / help / exit", "cyan")
    cprint("例子： target 8   | object 3 12   | name rubiks 6   | rubiks 10\n", "yellow")

    MAX_N = 30
    MAX_K = 30

    try:
        while True:
            cmd = input("capture> ").strip()
            kind, val, n_samples = parse_cmd(cmd)

            if kind in ("exit", "quit"):
                break

            if kind == "help":
                cprint("Usage examples:", "cyan")
                cprint("  target 8", "cyan")
                cprint("  object 3 12", "cyan")
                cprint("  name rubiks 6", "cyan")
                cprint("  rubiks 10", "cyan")
                cprint("  list", "cyan")
                continue

            if kind == "list":
                if not name_map:
                    cprint("(object.txt not loaded or empty)", "yellow")
                else:
                    cprint("object.txt mapping:", "green")
                    for k, v in name_map.items():
                        cprint(f"  {k} -> {v}", "cyan")
                continue

            if kind is None:
                cprint("❌ 命令格式错误：例如 target 8 / object 3 12 / name rubiks 6 / rubiks 10", "red")
                continue

            # default count
            if n_samples is None:
                n_samples = 16
            if not (1 <= int(n_samples) <= MAX_N):
                cprint(f"❌ 采集数量 N 必须在 1~{MAX_N} 之间", "red")
                continue

            # Resolve to name prefix
            if kind == "attr":
                attr_key = val  # "target" or "object_3"
                nm = name_map.get(attr_key, attr_key)  # fallback to attr_key itself
                name_prefix = sanitize_name(nm)
            else:
                # kind == "name"
                name_prefix = sanitize_name(val)

            status = capture_n(
                pipeline, model, save_dir, name_prefix, WIDTH, HEIGHT,
                n_samples=int(n_samples), max_k=MAX_K
            )
            if status == "exit":
                break

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        cprint("👋 已退出", "cyan")


if __name__ == "__main__":
    main()
