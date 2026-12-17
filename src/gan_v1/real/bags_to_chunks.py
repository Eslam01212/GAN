#!/usr/bin/env python3
"""Turn real ROS 2 bags into a target stream for the students (same format as runs/data/target_p<k>).

    python3 real/bags_to_chunks.py bags/day bags/night old_bags/day/moving old_bags/night/moving
    python3 real/bags_to_chunks.py bags --out runs/data/target_real --tilt auto

Each argument is a bag folder (has metadata.yaml) or a folder that contains bag folders (any depth).
Folders named "static" are skipped (sensor noise only, no driving). Run from src/gan_v1.

Every depth frame becomes one sample, built exactly as env_core._obs builds a sim observation:
  depth  1280x720 16UC1 (mm) -> crop to the sim camera's field of view (crop_box, from both camera_info)
         -> invalid = 5 m -> cv2.INTER_AREA to 80x60 -> [-1, 1]         (env_utils.depth_image_norm)
  lidar  the nearest beam to each of -130..+130 deg (1 deg, by angle), inf / NaN = 3.5 m, clipped to
         [range_min, 3.5] -> [-1, 1]                                     (env_utils.pick_deg, lidar_full_norm)
  prop   [d, psi, roll, pitch, v, w] (env_utils.navigation_feats). A bag has no goal, so (d, psi) is the
         HINDSIGHT goal: the robot's odom pose HINDSIGHT_S later (clamped to the segment end), as in the sim
         target stream. c = prop[:, :2].
  roll / pitch: a complementary filter on /imu/data_raw (gyro + gravity direction), the same for all bags
         (old bags have no /imu/data); --tilt imu uses the /imu/data orientation instead.
  path for the hindsight goal: dead reckoning from |odom twist| and the gyro (see dead_reckon), because
         the odom positions of the December bags do not follow the robot's heading. v = |odom twist|,
         w = gyro z.

Frames are dropped when: the robot reverses (odom twist v_x < -0.03 m/s); it is standing still (|v| < 0.05 m/s
and the hindsight goal is closer than --min-move); no lidar scan within 0.15 s; tilt > 30 deg (an episode
would have ended in the sim). A segment with fewer than --min-frames kept frames is dropped. Long segments
are cut into --episode-s pieces so that the held-out split (ep % HELDOUT_MOD == 0) is not one or two
segments only.

Writes chunk_00000.npz ... (depth (N,1,60,80) f16, lidar (N,261) f16, prop (N,6) f32, c (N,2) f32,
ep (N,) i32, t (N,) i32), meta.json, segments.csv (what was kept / dropped and why) and DONE.
"""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C                                                     # noqa: E402
from env_utils import (LIDAR_DEG, FRONT90_DEG, depth_image_norm, lidar_full_norm,  # noqa: E402
                       navigation_feats, pick_deg, rpy_from_quat, wrap_angle)

# Sim constants (env_core.RosNavCore): keep in step with it.
DEPTH_H, DEPTH_W = 60, 80
SIM_LIDAR_MAX = 3.5
DIST_NORM, V_MAX, W_MAX = 10.0, 0.8, 9.3
TILT_END = math.radians(30.0)
DEPTH_TOPIC, SCAN_TOPIC, ODOM_TOPIC = "/oak/stereo/image_raw", "/scan", "/odom"
IMU_TOPIC, IMU_RAW_TOPIC = "/imu/data", "/imu/data_raw"


def find_bags(paths):
    out = []
    for p in map(Path, paths):
        if (p / "metadata.yaml").is_file():
            cands = [p]
        else:
            cands = sorted(m.parent for m in p.rglob("metadata.yaml"))
        for b in cands:
            if "static" in b.parts:
                print(f"[skip] {b} (static)")
                continue
            if (b / "metadata.yaml").stat().st_size == 0:
                print(f"[skip] {b} (empty metadata.yaml: the recording was not finished)")
                continue
            out.append(b)
    return out


# Depth camera intrinsics (camera_info), measured 2026-12-17. The sim camera (/camera/depth/camera_info in
# Gazebo) and the real OAK stereo depth (/oak/stereo/camera_info) are both 1280x720, but the real one sees
# wider: HFOV 64.9 vs 59.0 deg, VFOV 39.4 vs 35.3 deg. env_core resizes the WHOLE sim image to 80x60 (16:9
# squeezed into 4:3), so the real image is cropped to exactly the sim's view and then resized the same way.
SIM_CAM = dict(w=1280, h=720, fx=1131.2017905548394, fy=1131.2017905548394, cx=640.5, cy=360.5)
REAL_CAM = dict(w=1280, h=720, fx=1006.7540893554688, fy=1006.4078369140625, cx=644.779541015625,
                cy=373.3737487792969)


def crop_box(h, w, sim=SIM_CAM, real=REAL_CAM):
    """(rows, cols) of the real image that see what the sim camera sees: the sim image corners projected
    into the real camera (pinhole, no distortion; both report zero distortion)."""
    kx, ky = w / real["w"], h / real["h"]                 # real intrinsics at this message's resolution
    fx, fy, cx, cy = real["fx"] * kx, real["fy"] * ky, real["cx"] * kx, real["cy"] * ky
    x0 = cx - sim["cx"] * fx / sim["fx"]
    x1 = cx + (sim["w"] - sim["cx"]) * fx / sim["fx"]
    y0 = cy - sim["cy"] * fy / sim["fy"]
    y1 = cy + (sim["h"] - sim["cy"]) * fy / sim["fy"]
    r0, r1 = max(0, int(round(y0))), min(h, int(round(y1)))
    c0, c1 = max(0, int(round(x0))), min(w, int(round(x1)))
    return slice(r0, r1), slice(c0, c1)


def depth_from_msg(m, box_cache):
    if m.encoding not in ("16UC1", "32FC1"):
        raise ValueError(f"depth encoding {m.encoding}")
    dt, scale = (np.uint16, 0.001) if m.encoding == "16UC1" else (np.float32, 1.0)
    cols = m.step // np.dtype(dt).itemsize
    d = np.frombuffer(m.data, dtype=dt).reshape(m.height, cols)[:, :m.width]
    key = (m.height, m.width)
    if key not in box_cache:
        box_cache[key] = crop_box(m.height, m.width)
    rs, cs = box_cache[key]
    x = d[rs, cs].astype(np.float32) * scale
    valid = float(np.mean(x > 0))
    return depth_image_norm(x, DEPTH_H, DEPTH_W), valid


def lidar_from_msg(m):
    r = np.asarray(m.ranges, np.float32).copy()
    ang = float(m.angle_min) + np.arange(len(r)) * float(m.angle_increment)
    r[~np.isfinite(r)] = SIM_LIDAR_MAX
    rmin = float(m.range_min)
    sel = pick_deg(r, ang, LIDAR_DEG)
    front = np.clip(pick_deg(r, ang, FRONT90_DEG), rmin, SIM_LIDAR_MAX)
    return lidar_full_norm(sel, len(LIDAR_DEG), rmin, SIM_LIDAR_MAX), float(front.min())


def tilt_from_raw(t, acc, gyr, k=0.98):
    """Complementary filter: integrate gyro, pull toward the gravity direction from the accelerometer."""
    n = len(t)
    roll, pitch = np.zeros(n), np.zeros(n)
    ar = np.arctan2(acc[:, 1], acc[:, 2])
    ap = np.arctan2(-acc[:, 0], np.hypot(acc[:, 1], acc[:, 2]))
    roll[0], pitch[0] = ar[:20].mean(), ap[:20].mean()
    for i in range(1, n):
        dt = min(max(t[i] - t[i - 1], 0.0), 0.2)
        roll[i] = k * (roll[i - 1] + gyr[i, 0] * dt) + (1 - k) * ar[i]
        pitch[i] = k * (pitch[i - 1] + gyr[i, 1] * dt) + (1 - k) * ap[i]
    return roll, pitch


def read_bag(path, a):
    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_HUMBLE)
    D = dict(dt=[], depth=[], dvalid=[], st=[], lidar=[], fmin=[], ot=[], odom=[], it=[], imu=[],
             rt=[], acc=[], gyr=[])
    box_cache = {}
    with AnyReader([path], default_typestore=ts) as r:
        topics = {c.topic for c in r.connections}
        conns = [c for c in r.connections if c.topic in
                 (DEPTH_TOPIC, SCAN_TOPIC, ODOM_TOPIC, IMU_TOPIC, IMU_RAW_TOPIC)]
        for c, t, raw in r.messages(connections=conns):
            t = t * 1e-9
            m = r.deserialize(raw, c.msgtype)
            if c.topic == DEPTH_TOPIC:
                x, v = depth_from_msg(m, box_cache)
                D["dt"].append(t); D["depth"].append(x.astype(np.float16)); D["dvalid"].append(v)
            elif c.topic == SCAN_TOPIC:
                x, f = lidar_from_msg(m)
                D["st"].append(t); D["lidar"].append(x.astype(np.float16)); D["fmin"].append(f)
            elif c.topic == ODOM_TOPIC:
                p, q, tw = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist
                yaw = rpy_from_quat(q.x, q.y, q.z, q.w)[2]
                D["ot"].append(t)
                D["odom"].append((p.x, p.y, yaw, tw.linear.x, tw.linear.y, tw.angular.z))
            elif c.topic == IMU_TOPIC:
                q = m.orientation
                rr, pp, _ = rpy_from_quat(q.x, q.y, q.z, q.w)
                D["it"].append(t); D["imu"].append((rr, pp))
            elif c.topic == IMU_RAW_TOPIC:
                la, av = m.linear_acceleration, m.angular_velocity
                D["rt"].append(t); D["acc"].append((la.x, la.y, la.z)); D["gyr"].append((av.x, av.y, av.z))
    for k in D:
        if k not in ("depth", "lidar"):
            D[k] = np.asarray(D[k], np.float64)
    D["topics"] = topics
    return D


def dead_reckon(to, od, tg, gz):
    """Robot path from the odom SPEED and the GYRO, at the odom times: (x, y, yaw, signed speed).

    The odom positions are not used: in the December bags they do not follow the robot's heading
    (the hindsight goal computed from them is ~100 deg off), while the gyro and the odom orientation agree
    within ~6 deg. On the October bags, where the odom positions are good, this path gives the same
    hindsight goals (median 3 cm / 3 deg apart). yaw = integrated gyro z; speed = |odom twist| with the
    sign of twist v_x (reversing)."""
    th = np.concatenate([[0.0], np.cumsum(0.5 * (gz[1:] + gz[:-1]) * np.diff(tg))])
    yaw = np.interp(to, tg, th)
    sp = np.hypot(od[:, 3], od[:, 4]) * np.where(od[:, 3] < -0.03, -1.0, 1.0)
    dt = np.diff(to, prepend=to[0])
    return np.cumsum(sp * np.cos(yaw) * dt), np.cumsum(sp * np.sin(yaw) * dt), yaw, sp


def interp(t_new, t, y):
    return np.stack([np.interp(t_new, t, y[:, j]) for j in range(y.shape[1])], 1)


def build_samples(D, a):
    """Per depth frame: obs + reasons to drop. Returns dict of arrays."""
    t = D["dt"]
    n = len(t)
    if n == 0 or len(D["ot"]) < 2 or len(D["st"]) == 0:
        return None, "missing depth, odom or scan"
    # Only frames inside the odom time span.
    inside = (t >= D["ot"][0]) & (t <= D["ot"][-1])
    od, to = D["odom"], D["ot"]
    if len(D["rt"]) < 20:
        return None, "no /imu/data_raw (gyro needed for the path)"
    px, py, pyaw, psp = dead_reckon(to, od, D["rt"], D["gyr"][:, 2])
    xy = np.stack([np.interp(t, to, px), np.interp(t, to, py)], 1)
    yaw = np.interp(t, to, pyaw)
    sv = np.interp(t, to, psp)                         # signed speed
    v = np.abs(sv)
    v[v < 1e-4] = 0.0
    w = np.interp(t, D["rt"], D["gyr"][:, 2])          # yaw rate from the gyro (odom w is ~3x off in old bags)

    # Tilt source.
    src = a.tilt
    if src == "auto":
        src = "imu" if len(D["it"]) > 10 else "raw"
    if src == "imu":
        if len(D["it"]) < 2:
            return None, "no /imu/data (use --tilt raw)"
        roll = np.interp(t, D["it"], D["imu"][:, 0]); pitch = np.interp(t, D["it"], D["imu"][:, 1])
    else:
        if len(D["rt"]) < 20:
            return None, "no /imu/data_raw"
        rr, pp = tilt_from_raw(D["rt"], D["acc"], D["gyr"])
        roll = np.interp(t, D["rt"], rr); pitch = np.interp(t, D["rt"], pp)

    # Nearest scan.
    j = np.clip(np.searchsorted(D["st"], t), 1, len(D["st"]) - 1)
    j = np.where(np.abs(D["st"][j - 1] - t) < np.abs(D["st"][j] - t), j - 1, j)
    scan_ok = np.abs(D["st"][j] - t) <= 0.15

    # Hindsight goal: dead-reckoned pose HINDSIGHT_S later, clamped to the segment end (as the sim target stream).
    t_end = min(t[inside][-1] if inside.any() else t[-1], to[-1])
    th = np.minimum(t + C.HINDSIGHT_S, t_end)
    dx, dy = np.interp(th, to, px) - xy[:, 0], np.interp(th, to, py) - xy[:, 1]
    d = np.hypot(dx, dy)
    psi = np.array([wrap_angle(math.atan2(b, c) - y) for b, c, y in zip(dy, dx, yaw)])
    psi[d < 1e-6] = 0.0

    prop = np.stack([navigation_feats(d[i], psi[i], roll[i], pitch[i], v[i], w[i], DIST_NORM, V_MAX, W_MAX)
                     for i in range(n)]).astype(np.float32)
    reason = np.full(n, "", object)
    reason[~inside] = "no_odom"
    reason[(reason == "") & ~scan_ok] = "no_scan"
    reason[(reason == "") & (sv < -0.03)] = "reverse"
    reason[(reason == "") & (v < 0.05) & (d < a.min_move)] = "still"
    reason[(reason == "") & ((np.abs(roll) > TILT_END) | (np.abs(pitch) > TILT_END))] = "tilt"
    return dict(t=t, depth=D["depth"], lidar=[D["lidar"][k] for k in j], prop=prop, reason=reason,
                v=v, roll=roll, pitch=pitch, d=d, dvalid=D["dvalid"], fmin=D["fmin"][j],
                tilt_src=src), ""


def save_chunk(folder, idx, rows):
    path = os.path.join(folder, f"chunk_{idx:05d}.npz")
    tmp = path[:-4] + "_tmp.npz"
    np.savez(tmp,
             depth=np.clip(np.stack([r[0] for r in rows]), -1, 1).astype(np.float16),
             lidar=np.clip(np.stack([r[1] for r in rows]), -1, 1).astype(np.float16),
             prop=np.clip(np.stack([r[2] for r in rows]), -1, 1).astype(np.float32),
             c=np.stack([r[2][:2] for r in rows]).astype(np.float32),
             ep=np.array([r[3] for r in rows], np.int32), t=np.array([r[4] for r in rows], np.int32))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description="Real bags -> student target stream (runs/data/target_real)")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=None, help="default: runs/data/target_real")
    ap.add_argument("--tilt", choices=("auto", "imu", "raw"), default="raw",
                    help="roll/pitch from /imu/data (imu), from /imu/data_raw (raw), or imu when present")
    ap.add_argument("--min-move", type=float, default=0.2, help="m; still + hindsight goal closer = drop")
    ap.add_argument("--min-frames", type=int, default=50, help="drop a segment with fewer kept frames")
    ap.add_argument("--episode-s", type=float, default=30.0, help="cut segments into episodes this long")
    a = ap.parse_args()

    out = a.out or os.path.join(C.RUNS, "data", "target_real")
    if os.path.exists(os.path.join(out, "DONE")):
        print(f"[skip] {out} is done (delete it to redo)")
        return
    os.makedirs(out, exist_ok=True)
    for f in Path(out).glob("chunk_*.npz"):
        f.unlink()

    bags = find_bags(a.paths)
    rows, chunks, ep, frames = [], 0, 0, 0
    report = []
    for b in bags:
        print(f"[read] {b}", flush=True)
        try:
            S, why = build_samples(read_bag(b, a), a)
        except Exception as e:                                    # a broken bag must not stop the rest
            S, why = None, f"error: {e}"
        if S is None:
            report.append(dict(bag=str(b), frames=0, kept=0, reason=why))
            print(f"   dropped: {why}")
            continue
        keep = S["reason"] == ""
        counts = {k: int((S["reason"] == k).sum()) for k in ("no_odom", "no_scan", "reverse", "still", "tilt")}
        n_keep = int(keep.sum())
        dur = float(S["t"][-1] - S["t"][0])
        rec = dict(bag=str(b), seconds=round(dur, 1), frames=len(S["t"]), kept=n_keep, **counts,
                   tilt_src=S["tilt_src"], depth_hz=round(len(S["t"]) / max(dur, 1e-3), 1),
                   depth_valid=round(float(np.mean(S["dvalid"])), 3),
                   roll_p95_deg=round(float(np.degrees(np.percentile(np.abs(S["roll"]), 95))), 1),
                   pitch_p95_deg=round(float(np.degrees(np.percentile(np.abs(S["pitch"]), 95))), 1),
                   hindsight_d_median=round(float(np.median(S["d"][keep])) if n_keep else 0.0, 2))
        if n_keep < a.min_frames:
            rec["reason"] = f"only {n_keep} usable frames (< {a.min_frames})"
            report.append(rec)
            print(f"   dropped: {rec['reason']}")
            continue
        rec["reason"] = "kept"
        rec["first_ep"] = ep
        t0, cur = S["t"][0], None
        idx = np.flatnonzero(keep)
        for k, i in enumerate(idx):
            piece = int((S["t"][i] - t0) // a.episode_s)
            if piece != cur:
                if cur is not None:
                    ep += 1
                cur, step = piece, 0
            rows.append((S["depth"][i], S["lidar"][i], S["prop"][i], ep, step))
            step += 1
            if len(rows) == C.CHUNK:
                save_chunk(out, chunks, rows)
                chunks, frames, rows = chunks + 1, frames + len(rows), []
        ep += 1
        rec["episodes"] = ep - rec["first_ep"]
        report.append(rec)
        print(f"   kept {n_keep}/{len(S['t'])} frames ({rec['episodes']} episodes), dropped {counts}")
    if rows:
        save_chunk(out, chunks, rows)
        chunks, frames = chunks + 1, frames + len(rows)

    keys = []
    for r in report:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out, "segments.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(report)
    meta = dict(stream="target", profile="real", frames=frames, chunks=chunks, episodes=ep,
                hindsight_s=C.HINDSIGHT_S, tilt=a.tilt, depth_crop=[[b.start, b.stop] for b in crop_box(720, 1280)],
                min_move=a.min_move, min_frames=a.min_frames, episode_s=a.episode_s,
                heldout_episodes=sum(1 for e in range(ep) if e % C.HELDOUT_MOD == 0),
                bags=[str(b) for b in bags])
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if frames:
        with open(os.path.join(out, "DONE"), "w") as f:
            json.dump(meta, f)
    kept_s = sum(r.get("kept", 0) for r in report) / 9.0
    print(f"\n[done] {out}: {frames} frames (~{kept_s / 60:.1f} min at 9 Hz), {ep} episodes, {chunks} chunks")
    print(f"       per-bag report: {os.path.join(out, 'segments.csv')}")


if __name__ == "__main__":
    main()
