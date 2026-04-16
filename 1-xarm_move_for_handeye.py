# 1-xarm_move_for_handeye.py

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import json
import argparse
import random
from typing import List, Optional


def _try_import_xarm():
    try:
        from xarm.wrapper import XArmAPI  # type: ignore
        return XArmAPI, None
    except Exception as e:
        return None, e


def parse_waypoints_json(path: str) -> List[List[float]]:
    j = json.load(open(path, "r"))
    wps = j.get("waypoints", None)
    if not isinstance(wps, list) or not wps:
        raise ValueError("waypoints json must contain non-empty list field: waypoints")
    out = []
    for i, p in enumerate(wps):
        if not (isinstance(p, (list, tuple)) and len(p) == 6):
            raise ValueError(f"waypoint #{i} must be length-6 list [x,y,z,r,p,y]")
        out.append([float(v) for v in p])
    return out


def key_help():
    print("\n[controls - legacy]")
    print("  n                     : next waypoint (waypoints mode) / random pose (random mode)")
    print("  r                     : move to a new random pose (random mode)")
    print("  p                     : print current TCP pose (FK readback)")
    print("  q                     : quit")

    print("\n[controls - new commands]")
    print("  help / h              : show this help")

    print("\n  # Move only X/Y (keep current Z and R/P/Y)")
    print("  xy <x_mm> <y_mm>      : set absolute x/y  (unit: mm)")
    print("  xy d <dx_mm> <dy_mm>  : delta move x/y    (unit: mm)")

    print("\n  # Move only Z (keep current X/Y and R/P/Y)")
    print("  z <z_mm>              : set absolute z    (unit: mm)")
    print("  z up <dz_mm>          : z += dz           (unit: mm)")
    print("  z down <dz_mm>        : z -= dz           (unit: mm)")

    print("\n  # Rotate only (keep current X/Y/Z)")
    print("  roll <ddeg>           : roll += ddeg      (unit: deg)")
    print("  pitch <ddeg>          : pitch += ddeg     (unit: deg)")
    print("  yaw <ddeg>            : yaw += ddeg       (unit: deg)")
    print("  rpy <r_deg> <p_deg> <y_deg> : set absolute R/P/Y (unit: deg)")

    print("\n  # Set XYZ absolute (keep current R/P/Y)")
    print("  xyz <x_mm> <y_mm> <z_mm>        : set absolute x/y/z (unit: mm)")

    print("\n  # Set full 6D pose absolute")
    print("  pose <x_mm> <y_mm> <z_mm> <r_deg> <p_deg> <y_deg> : set x/y/z/r/p/y (mm/deg)")

    print("  home                  : move to home joint pose (unit: rad)")

    print("\n[notes]")
    print("  - Units: x/y/z in mm; roll/pitch/yaw in deg (because is_radian=False).")
    print("  - NO CLAMP in this version: you are responsible for safety/workspace.\n")


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ip", required=True, help="xArm controller IP")
    ap.add_argument("--mode", default="random", choices=["random", "waypoints"])
    ap.add_argument("--waypoints-json", default=None)

    # speed / accel for set_position (TCP motion): commonly mm/s, mm/s^2
    ap.add_argument("--speed", type=float, default=60.0)
    ap.add_argument("--acc", type=float, default=200.0)
    ap.add_argument("--settle-ms", type=int, default=500)

    # init behavior
    ap.add_argument(
        "--no-init",
        action="store_true",
        help="do NOT call set_mode/set_state on startup (only connect + motion_enable).",
    )
    ap.add_argument("--seed", type=int, default=0)

    # home joint pose (7-DoF), unit: rad
    ap.add_argument("--home", action="store_true",
                    help="move to home joint pose on startup (uses set_servo_angle, unit: rad)")
    ap.add_argument("--home-joints", type=float, nargs=7,
                    default=[-0.779, 0.492, 0.741, 1.248, 2.825, 0.687, -0.051],
                    help="7 joint angles for home pose (unit: rad, order: joint1..joint7)")
    ap.add_argument("--home-speed", type=float, default=0.6,
                    help="home joint speed (unit: rad/s when is_radian=True)")
    ap.add_argument("--home-acc", type=float, default=2.0,
                    help="home joint acceleration (unit: rad/s^2 when is_radian=True)")

    args = ap.parse_args()
    if args.seed != 0:
        random.seed(args.seed)

    XArmAPI, err = _try_import_xarm()
    if XArmAPI is None:
        raise SystemExit(f"xArm SDK import failed: {err}\nInstall: pip install xarm-python-sdk")

    arm = XArmAPI(args.ip, is_radian=False)
    print(f"[xarm] connecting -> {args.ip}")
    arm.connect()

    # enable but do not move
    try:
        arm.motion_enable(enable=True)
    except Exception:
        pass

    if not args.no_init:
        try:
            arm.set_mode(0)   # position control
            arm.set_state(0)  # ready
        except Exception:
            pass

    try:
        arm.set_position_speed(args.speed)
    except Exception:
        pass

    # Load waypoints if needed
    waypoints: List[List[float]] = []
    if args.mode == "waypoints":
        if not args.waypoints_json:
            raise SystemExit("--waypoints-json is required when --mode=waypoints")
        waypoints = parse_waypoints_json(args.waypoints_json)
        print(f"[plan] loaded {len(waypoints)} waypoints from {args.waypoints_json}")

    # -----------------------------
    # FK readback
    # -----------------------------
    def get_pose6() -> Optional[List[float]]:
        """Returns [x,y,z,roll,pitch,yaw] in (mm/deg), or None if failed."""
        try:
            ret = arm.get_position(is_radian=False)
            pose6 = None
            if isinstance(ret, (list, tuple)) and len(ret) >= 2:
                pose6 = ret[1]
            elif isinstance(ret, dict):
                if "position" in ret:
                    pose6 = ret["position"]
                elif "pos" in ret:
                    pose6 = ret["pos"]
            if pose6 is None:
                return None
            if not (isinstance(pose6, (list, tuple)) and len(pose6) == 6):
                return None
            return [float(v) for v in pose6]
        except Exception:
            return None

    def print_pose(prefix="[pose]"):
        pose6 = get_pose6()
        if pose6 is None:
            print(f"{prefix} failed: arm.get_position")
            return
        x, y, z, r, p, yw = pose6
        print(f"{prefix} x={x:.1f} y={y:.1f} z={z:.1f} r={r:.1f} p={p:.1f} y={yw:.1f}  (mm/deg)")

    # -----------------------------
    # Home (joint space) + refresh TCP
    # -----------------------------
    def move_home_joints() -> bool:
        angles = [float(v) for v in args.home_joints]
        print("[home] move joints (rad) ->", angles)
        try:
            ret = arm.set_servo_angle(
                angle=angles,
                speed=float(args.home_speed),
                mvacc=float(args.home_acc),
                wait=True,
                is_radian=True,
            )
        except TypeError:
            ret = arm.set_servo_angle(angles, args.home_speed, args.home_acc, True, True)

        code = ret[0] if isinstance(ret, (list, tuple)) else ret
        if int(code) != 0:
            print(f"[warn] home set_servo_angle returned code={code}")
            return False

        if args.settle_ms > 0:
            time.sleep(args.settle_ms / 1000.0)

        print_pose(prefix="[home] tcp after home ->")
        return True

    if args.home:
        move_home_joints()

    # -----------------------------
    # Core motion primitive (NO CLAMP)
    # -----------------------------
    def set_pose6(pose6: List[float], *, label: str = "move") -> bool:
        x, y, z, r, p, yw = [float(v) for v in pose6]
        print(f"[{label}] -> x={x:.1f} y={y:.1f} z={z:.1f} r={r:.1f} p={p:.1f} y={yw:.1f}  (mm/deg)")

        try:
            ret = arm.set_position(
                x=x, y=y, z=z, roll=r, pitch=p, yaw=yw,
                speed=args.speed, mvacc=args.acc, wait=True
            )
        except TypeError:
            ret = arm.set_position(x, y, z, r, p, yw, args.speed, args.acc, True)

        code = ret[0] if isinstance(ret, (list, tuple)) else ret
        if int(code) != 0:
            print(f"[warn] set_position returned code={code} (out-of-range / singular / protective stop)")
            return False

        if args.settle_ms > 0:
            time.sleep(args.settle_ms / 1000.0)
        return True

    # -----------------------------
    # Wrappers based on CURRENT pose
    # -----------------------------
    def move_xy_to(x_mm: float, y_mm: float) -> bool:
        pose = get_pose6()
        if pose is None:
            print("[xy] failed: cannot read current pose")
            return False
        _, _, z0, r0, p0, yw0 = pose
        return set_pose6([x_mm, y_mm, z0, r0, p0, yw0], label="xy")

    def move_xy_delta(dx_mm: float, dy_mm: float) -> bool:
        pose = get_pose6()
        if pose is None:
            print("[xy] failed: cannot read current pose")
            return False
        x0, y0, z0, r0, p0, yw0 = pose
        return set_pose6([x0 + dx_mm, y0 + dy_mm, z0, r0, p0, yw0], label="xy")

    def move_z_to(z_mm: float) -> bool:
        pose = get_pose6()
        if pose is None:
            print("[z] failed: cannot read current pose")
            return False
        x0, y0, _, r0, p0, yw0 = pose
        return set_pose6([x0, y0, z_mm, r0, p0, yw0], label="z")

    def move_z_delta(dz_mm: float) -> bool:
        pose = get_pose6()
        if pose is None:
            print("[z] failed: cannot read current pose")
            return False
        x0, y0, z0, r0, p0, yw0 = pose
        return set_pose6([x0, y0, z0 + dz_mm, r0, p0, yw0], label="z")

    def rotate_delta(axis: str, ddeg: float) -> bool:
        pose = get_pose6()
        if pose is None:
            print("[rot] failed: cannot read current pose")
            return False
        x0, y0, z0, r0, p0, yw0 = pose
        axis = axis.lower()
        if axis == "roll":
            r0 += ddeg
        elif axis == "pitch":
            p0 += ddeg
        elif axis == "yaw":
            yw0 += ddeg
        else:
            print("[rot] unknown axis:", axis)
            return False
        return set_pose6([x0, y0, z0, r0, p0, yw0], label=f"rot-{axis}")

    def set_rpy(r_deg: float, p_deg: float, y_deg: float) -> bool:
        pose = get_pose6()
        if pose is None:
            print("[rpy] failed: cannot read current pose")
            return False
        x0, y0, z0, _, _, _ = pose
        return set_pose6([x0, y0, z0, r_deg, p_deg, y_deg], label="rpy")

    def set_xyz(x_mm: float, y_mm: float, z_mm: float) -> bool:
        pose = get_pose6()
        if pose is None:
            print("[xyz] failed: cannot read current pose")
            return False
        _, _, _, r0, p0, yw0 = pose
        return set_pose6([x_mm, y_mm, z_mm, r0, p0, yw0], label="xyz")

    def set_pose_abs(x_mm: float, y_mm: float, z_mm: float,
                     r_deg: float, p_deg: float, y_deg: float) -> bool:
        return set_pose6([x_mm, y_mm, z_mm, r_deg, p_deg, y_deg], label="pose")

    # -----------------------------
    # Random/waypoint modes (NO clamp here either)
    # NOTE: you must ensure your ranges are safe for your setup.
    # -----------------------------
    def rand_pose() -> List[float]:
        # Default: small random deltas around current pose (safer than absolute workspace guessing)
        cur = get_pose6()
        if cur is None:
            # fallback: some generic numbers (YOU should adjust if used)
            cur = [350.0, 0.0, 300.0, 180.0, 0.0, 0.0]
        x0, y0, z0, r0, p0, yw0 = cur
        return [
            x0 + random.uniform(-30, 30),
            y0 + random.uniform(-30, 30),
            z0 + random.uniform(-20, 20),
            r0 + random.uniform(-5, 5),
            p0 + random.uniform(-5, 5),
            yw0 + random.uniform(-5, 5),
        ]

    # -----------------------------
    # Interactive loop
    # -----------------------------
    print("[safe] connected. NO clamp version.")
    print_pose(prefix="[start] current tcp ->")
    key_help()

    try:
        idx = 0
        while True:
            line = input("[cmd] > ").strip()
            if not line:
                continue
            cmdline = line.lower().split()

            if cmdline[0] == "q":
                break
            if cmdline[0] == "p":
                print_pose()
                continue
            if cmdline[0] in ("h", "help"):
                key_help()
                continue
            if cmdline[0] == "home":
                move_home_joints()
                continue

            if cmdline[0] == "r":
                set_pose6(rand_pose(), label="random")
                continue
            if cmdline[0] == "n":
                if args.mode == "waypoints":
                    pose = waypoints[idx % len(waypoints)]
                    idx += 1
                    set_pose6(pose, label="wp")
                else:
                    set_pose6(rand_pose(), label="random")
                continue

            op = cmdline[0]

            if op == "xy":
                if len(cmdline) == 3:
                    move_xy_to(float(cmdline[1]), float(cmdline[2]))
                    continue
                if len(cmdline) == 4 and cmdline[1] == "d":
                    move_xy_delta(float(cmdline[2]), float(cmdline[3]))
                    continue
                print("[usage] xy <x_mm> <y_mm>  OR  xy d <dx_mm> <dy_mm>")
                continue

            if op == "z":
                if len(cmdline) == 2:
                    move_z_to(float(cmdline[1]))
                    continue
                if len(cmdline) == 3 and cmdline[1] in ("up", "down"):
                    dz = float(cmdline[2])
                    if cmdline[1] == "down":
                        dz = -dz
                    move_z_delta(dz)
                    continue
                print("[usage] z <z_mm>  OR  z up <dz_mm>  OR  z down <dz_mm>")
                continue

            if op in ("roll", "pitch", "yaw"):
                if len(cmdline) == 2:
                    rotate_delta(op, float(cmdline[1]))
                    continue
                print(f"[usage] {op} <ddeg>")
                continue

            if op == "rpy":
                if len(cmdline) == 4:
                    set_rpy(float(cmdline[1]), float(cmdline[2]), float(cmdline[3]))
                    continue
                print("[usage] rpy <roll_deg> <pitch_deg> <yaw_deg>")
                continue

            if op == "xyz":
                if len(cmdline) == 4:
                    set_xyz(float(cmdline[1]), float(cmdline[2]), float(cmdline[3]))
                    continue
                print("[usage] xyz <x_mm> <y_mm> <z_mm>")
                continue

            if op == "pose":
                if len(cmdline) == 7:
                    set_pose_abs(
                        float(cmdline[1]), float(cmdline[2]), float(cmdline[3]),
                        float(cmdline[4]), float(cmdline[5]), float(cmdline[6]),
                    )
                    continue
                print("[usage] pose <x_mm> <y_mm> <z_mm> <roll_deg> <pitch_deg> <yaw_deg>")
                continue

            print("unknown cmd; type 'help' for available commands")

    finally:
        try:
            arm.disconnect()
        except Exception:
            pass
        print("[xarm] disconnected")


if __name__ == "__main__":
    main()
