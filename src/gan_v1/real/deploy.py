#!/usr/bin/env python3
"""Run a trained policy on the real robot: one trial = drive to one goal, logged to a CSV.

    cd src/gan_v1
    # proposed student (seed 0): teacher policy heads + the student's encoder
    python3 real/deploy.py --zip runs/teacher/teacher_s0/best.zip \\
        --student runs/students/cgan_kl_mt_preal_s0/best.pt --name student_s0 --goal 6 0
    # teacher zero-shot / PPO-S: only --zip
    python3 real/deploy.py --zip runs/teacher/teacher_s0/best.zip --name teacher_s0 --goal 6 0
    python3 real/deploy.py --zip runs/baseline/baseline_p0_s0/best.zip --name ppo_s_s0 --goal 6 0

The goal (x, y) is in metres in the robot's START frame: x forward, y left. Place the robot, start the script,
press ENTER to drive; ENTER or Ctrl+C stops it at any time (the robot is always stopped on exit).

The observation is built EXACTLY like real/bags_to_chunks.py (the student's real training data), which
mirrors env_core._obs in the sim:
  depth  crop_box (sim aspect / FOV: pass the same --hfov-sim / --hfov-real as the converter) -> 80x60
  lidar  nearest beam to each of -130..+130 deg, inf = 3.5 m;  collision = front +-45 deg < 0.30 m, 3 steps
  prop   [d, psi, roll, pitch, v, w]: roll / pitch from the same complementary filter on /imu/data_raw,
         w = gyro z, v = |odom twist|; d / psi to the goal from the pose below.
  pose   --pose dr (default): dead reckoning from |odom twist| (sign of v_x) and the integrated gyro, the
         same path the converter uses. The /odom positions are NOT used (they do not follow the heading in
         the December 2026 bags). --pose gps: GPS east/north, rotated into the start frame by the heading
         learned from the first metres of motion (as in the earlier real experiments), yaw from the gyro.
Actions are mapped to /cmd_vel exactly as env_teacher.step: v = 0.8 (a0 + 1) / 2, w = 2 (0.8 - v) / 0.172 a1.
--w-cap limits |w| on the robot (rad/s); without it the sim mapping is kept as is.

Each trial appends one row to real_runs/trials.csv and writes real_runs/<name>_<n>_steps.csv.
"""
import argparse
import csv
import math
import os
import select
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
# config.py (imported below) sets ROS_DOMAIN_ID=2 / GAZEBO_MASTER_URI for the SIM. On the robot the shell's
# own values must stay: remember them and put them back.
_ROS_ENV = {k: os.environ.get(k) for k in ("ROS_DOMAIN_ID", "GAZEBO_MASTER_URI")}
from env_utils import navigation_feats, wrap_angle                          # noqa: E402
from bags_to_chunks import (DIST_NORM, V_MAX, W_MAX, TILT_END, depth_from_msg,  # noqa: E402
                            lidar_from_msg)
import common  # noqa: E402,F401  (imports config too)
for _k, _v in _ROS_ENV.items():
    if _v is None:
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = _v

SAFE, SAFE_STEPS, GOAL_R, DT = 0.30, 3, 0.5, 0.1
K_TILT = 0.98                       # complementary filter, as bags_to_chunks.tilt_from_raw


class ObsBuilder:
    """Message callbacks -> policy observation. No ROS inside, so it can be fed from a bag (test)."""

    def __init__(self, hfov_sim=None, hfov_real=None, pose="dr"):
        self.a = argparse.Namespace(hfov_sim=hfov_sim, hfov_real=hfov_real)
        self.box = {}
        self.pose = pose
        self.depth = self.lidar = None
        self.front_min = 99.0
        self.roll = self.pitch = None
        self._acc0 = []
        self.t_imu = None
        self.gyaw = 0.0             # integrated gyro yaw (rad), 0 at start
        self.gz = 0.0
        self.v = 0.0
        self.sv = 0.0
        self.t_odom = None
        self.x = self.y = 0.0       # dead-reckoned position in the start frame
        # gps
        self.lat0 = self.lon0 = None
        self.gps_last = None
        self.head_c = self.head_s = 0.0
        self.gps_heading0 = None
        self.gx = self.gy = 0.0

    # --- callbacks -------------------------------------------------------------------------
    def on_depth(self, msg):
        self.depth, _ = depth_from_msg(msg, self.box, self.a)

    def on_scan(self, msg):
        self.lidar, self.front_min = lidar_from_msg(msg)

    def on_imu_raw(self, t, msg):
        la, av = msg.linear_acceleration, msg.angular_velocity
        ar = math.atan2(la.y, la.z)
        ap = math.atan2(-la.x, math.hypot(la.y, la.z))
        if self.roll is None:                       # start from the mean of the first 20 samples
            self._acc0.append((ar, ap))
            if len(self._acc0) >= 20:
                self.roll, self.pitch = (float(v) for v in np.mean(self._acc0, 0))
                self.t_imu = t
            return
        dt = min(max(t - self.t_imu, 0.0), 0.2)
        self.roll = K_TILT * (self.roll + av.x * dt) + (1 - K_TILT) * ar
        self.pitch = K_TILT * (self.pitch + av.y * dt) + (1 - K_TILT) * ap
        self.gyaw = wrap_angle(self.gyaw + 0.5 * (self.gz + av.z) * dt)
        self.gz = av.z
        self.t_imu = t

    def on_odom(self, t, msg):
        tw = msg.twist.twist
        sp = math.hypot(tw.linear.x, tw.linear.y)
        self.v = sp if sp >= 1e-4 else 0.0
        self.sv = sp * (-1.0 if tw.linear.x < -0.03 else 1.0)
        if self.t_odom is not None:
            dt = min(max(t - self.t_odom, 0.0), 0.2)
            self.x += self.sv * math.cos(self.gyaw) * dt
            self.y += self.sv * math.sin(self.gyaw) * dt
        self.t_odom = t

    def on_fix(self, msg, frame_step=0.5, max_turn=math.radians(20)):
        if msg.status.status < 0:
            return
        if self.lat0 is None:
            self.lat0, self.lon0 = msg.latitude, msg.longitude
        e = 6378137.0 * math.radians(msg.longitude - self.lon0) * math.cos(math.radians(self.lat0))
        n = 6378137.0 * math.radians(msg.latitude - self.lat0)
        if self.gps_last is None:
            self.gps_last = (e, n, self.gyaw)
            return
        le, ln, lyaw = self.gps_last
        d = math.hypot(e - le, n - ln)
        if d >= frame_step:
            dyaw = wrap_angle(self.gyaw - lyaw)
            if abs(dyaw) <= max_turn and self.sv >= 0:
                s = wrap_angle(math.atan2(n - ln, e - le) - wrap_angle(lyaw + 0.5 * dyaw))
                self.head_c += d * math.cos(s)
                self.head_s += d * math.sin(s)
                self.gps_heading0 = math.atan2(self.head_s, self.head_c)
            self.gps_last = (e, n, self.gyaw)
        if self.gps_heading0 is not None:
            c, s = math.cos(self.gps_heading0), math.sin(self.gps_heading0)
            self.gx, self.gy = c * e + s * n, -s * e + c * n

    # --- observation -----------------------------------------------------------------------
    def ready(self):
        return self.depth is not None and self.lidar is not None and self.roll is not None and \
            self.t_odom is not None

    def position(self):
        return (self.gx, self.gy) if self.pose == "gps" else (self.x, self.y)

    def obs(self, goal):
        x, y = self.position()
        dx, dy = goal[0] - x, goal[1] - y
        dist = math.hypot(dx, dy)
        hdiff = wrap_angle(math.atan2(dy, dx) - self.gyaw)
        prop = navigation_feats(dist, hdiff, self.roll, self.pitch, self.v, self.gz, DIST_NORM, V_MAX, W_MAX)
        o = {"depth": np.clip(self.depth, -1, 1).astype(np.float32),
             "lidar": np.clip(self.lidar, -1, 1).astype(np.float32),
             "prop": np.clip(prop, -1, 1).astype(np.float32)}
        return o, dist, hdiff


def action_to_cmd(action, w_cap=None):
    """Same mapping as env_teacher.step."""
    v = V_MAX * (float(action[0]) + 1.0) * 0.5
    w = 2.0 * (V_MAX - abs(v)) / 0.172 * float(action[1])
    if w_cap is not None:
        w = float(np.clip(w, -w_cap, w_cap))
    return v, w


def load_policy(zip_path, student_path=None):
    import torch
    from stable_baselines3 import PPO
    from common import load_student_into
    import nets_student  # noqa: F401  (needed to unpickle the policy)
    model = PPO.load(zip_path, device="cpu", print_system_info=False)
    if student_path:
        load_student_into(model, torch.load(student_path, map_location="cpu", weights_only=False)["state_dict"])
    model.policy.eval()
    return model


def enter_pressed():
    return bool(select.select([sys.stdin], [], [], 0)[0]) and sys.stdin.readline() is not None


def main():
    ap = argparse.ArgumentParser(description="Real-robot trial with a gan_v1 policy")
    ap.add_argument("--zip", required=True, help="teacher or PPO-S best.zip")
    ap.add_argument("--student", default=None, help="student best.pt (replaces the encoder)")
    ap.add_argument("--name", required=True, help="method label for the log, e.g. student_s0")
    ap.add_argument("--goal", type=float, nargs=2, required=True, metavar=("X", "Y"),
                    help="goal in metres in the start frame (x forward, y left)")
    ap.add_argument("--pose", choices=("dr", "gps"), default="dr")
    ap.add_argument("--hfov-sim", type=float, default=None)
    ap.add_argument("--hfov-real", type=float, default=None)
    ap.add_argument("--w-cap", type=float, default=None, help="limit |w| (rad/s) on the robot")
    ap.add_argument("--max-s", type=float, default=120.0, help="timeout (s)")
    ap.add_argument("--out", default="real_runs")
    a = ap.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, Imu, LaserScan, NavSatFix

    model = load_policy(a.zip, a.student)
    ob = ObsBuilder(a.hfov_sim, a.hfov_real, a.pose)
    rclpy.init()
    node = Node("gan_v1_deploy")
    now = lambda: node.get_clock().now().nanoseconds * 1e-9                   # noqa: E731
    pub = node.create_publisher(Twist, "/cmd_vel", 10)
    q = qos_profile_sensor_data
    node.create_subscription(Image, "/oak/stereo/image_raw", ob.on_depth, q)
    node.create_subscription(LaserScan, "/scan", ob.on_scan, q)
    node.create_subscription(Imu, "/imu/data_raw", lambda m: ob.on_imu_raw(now(), m), q)
    node.create_subscription(Odometry, "/odom", lambda m: ob.on_odom(now(), m), q)
    if a.pose == "gps":
        node.create_subscription(NavSatFix, "/fix", ob.on_fix, q)

    def stop():
        for _ in range(3):
            pub.publish(Twist())

    os.makedirs(a.out, exist_ok=True)
    trials = Path(a.out) / "trials.csv"
    n = sum(1 for _ in open(trials)) - 1 if trials.exists() else 0
    steps_file = Path(a.out) / f"{a.name}_{n:03d}_steps.csv"
    rows, times, tilts, path = [], [], [], 0.0
    reason, t0 = "stopped", None
    try:
        print("waiting for depth, scan, IMU and odom ...", flush=True)
        while rclpy.ok() and not ob.ready():
            rclpy.spin_once(node, timeout_sec=0.05)
        input(f"[{a.name}] goal ({a.goal[0]:.1f}, {a.goal[1]:.1f}) m. Robot placed? ENTER = go, then ENTER = stop ")
        ob.x = ob.y = 0.0
        ob.gyaw = 0.0
        collide = 0
        t0 = time.time()
        last_xy = ob.position()
        while rclpy.ok():
            tick = time.perf_counter()
            o, dist, hdiff = ob.obs(a.goal)
            tilt = math.hypot(ob.roll, ob.pitch)
            tilts.append(tilt)
            collide = collide + 1 if ob.front_min < SAFE else 0
            xy = ob.position()
            path += math.hypot(xy[0] - last_xy[0], xy[1] - last_xy[1])
            last_xy = xy
            el = time.time() - t0
            if dist < GOAL_R:
                reason = "reached"
            elif collide >= SAFE_STEPS:
                reason = "collision"
            elif abs(ob.roll) > TILT_END or abs(ob.pitch) > TILT_END:
                reason = "tilt"
            elif el > a.max_s:
                reason = "timeout"
            elif enter_pressed():
                reason = "stopped"
            else:
                reason = ""
            if reason:
                break
            ti = time.perf_counter()
            act, _ = model.predict(o, deterministic=True)
            times.append(time.perf_counter() - ti)
            v, w = action_to_cmd(act, a.w_cap)
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = v, w
            pub.publish(cmd)
            rows.append(dict(t=round(el, 2), x=round(xy[0], 3), y=round(xy[1], 3), yaw=round(ob.gyaw, 4),
                             dist=round(dist, 3), hdiff=round(hdiff, 4), roll=round(ob.roll, 4),
                             pitch=round(ob.pitch, 4), v_meas=round(ob.v, 3), w_meas=round(ob.gz, 3),
                             front_min=round(ob.front_min, 3), a0=float(act[0]), a1=float(act[1]),
                             v_cmd=round(v, 3), w_cmd=round(w, 3)))
            while rclpy.ok() and time.perf_counter() - tick < DT:
                rclpy.spin_once(node, timeout_sec=0.005)
    except KeyboardInterrupt:
        reason = "stopped"
    finally:
        stop()
        if t0 is not None:
            el = time.time() - t0
            res = dict(when=datetime.now().isoformat(timespec="seconds"), method=a.name, trial=n,
                       goal_x=a.goal[0], goal_y=a.goal[1], pose=a.pose, reason=reason,
                       success=int(reason == "reached"), seconds=round(el, 1), path_m=round(path, 2),
                       final_dist=round(rows[-1]["dist"], 2) if rows else None,
                       mean_tilt_deg=round(math.degrees(float(np.mean(tilts))), 2) if tilts else None,
                       infer_ms=round(1000 * float(np.mean(times)), 2) if times else None,
                       zip=a.zip, student=a.student or "")
            new = not trials.exists()
            with open(trials, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(res))
                if new:
                    wr.writeheader()
                wr.writerow(res)
            if rows:
                with open(steps_file, "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
            print(f"[{a.name}] {reason}: {res['seconds']} s, path {res['path_m']} m -> {trials}")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
