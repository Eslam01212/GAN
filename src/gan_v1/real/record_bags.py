#!/usr/bin/env python3
"""Record real ROS 2 bags for the student, as many short segments (each segment = one episode).

    python3 record_bags.py day            # moving segments in the day   -> bags/day/seg_000, seg_001, ...
    python3 record_bags.py night          # moving segments at night     -> bags/night/...
    python3 record_bags.py static         # one still recording (sensor noise only, 60-90 s)
    python3 record_bags.py day --imu-filter   # also start imu_filter_madgwick (/imu/data_raw -> /imu/data)
    python3 record_bags.py --check        # only check the topics, record nothing

Loop: press ENTER to start a segment, drive, press ENTER to stop (it also stops by itself after
--max-s). Ctrl+C stops the current segment cleanly and exits. Each segment gets its own folder, so a
crash never loses earlier segments. Re-running continues the numbering. bags/<condition>/log.csv lists
every segment with its duration; the total minutes per condition are shown before each segment.

Before recording it checks that every topic publishes, its rate, that depth is 16UC1, and that
/imu/data has a real orientation (roll / pitch are part of the student's input; /imu/data_raw has none).

How to drive (see README): short trips to a target, forward only (0.3-0.7 m/s), pass obstacles at
0.5-1.5 m, cover slopes, no long stops, people out of view. Aim for 30-60 min, half day, half night.

ROS_DOMAIN_ID is NOT changed here: run it in the same shell setup as your robot.
"""
import argparse
import csv
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

TOPICS = ["/oak/stereo/image_raw", "/scan", "/odom", "/imu/data", "/imu/data_raw"]
MIN_HZ = {"/oak/stereo/image_raw": 4.0, "/scan": 5.0, "/odom": 5.0, "/imu/data": 10.0, "/imu/data_raw": 10.0}
MB_PER_S = 20.0                     # ~1280x720 16-bit depth at 9 Hz + the rest, for the disk check


def check_topics(topics, seconds=5.0, warmup=1.5):
    """Subscribe to every topic: count messages, check depth encoding and IMU orientation.

    Subscribes raw (serialized bytes, no Python decoding), so a 1280x720 image costs nothing and the
    rates shown are the topics' rates, not how fast Python can decode. Messages in the first `warmup`
    seconds (while connections start) are not counted. Only the last message is decoded, at the end."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, Imu, LaserScan
    types = {"/oak/stereo/image_raw": Image, "/scan": LaserScan, "/odom": Odometry,
             "/imu/data": Imu, "/imu/data_raw": Imu}
    rclpy.init()
    node = rclpy.create_node("bag_topic_check")
    stats = {t: dict(n=0, last=None) for t in topics}
    t0 = time.time()

    def cb(topic):
        def f(raw):
            stats[topic]["last"] = raw
            if time.time() - t0 >= warmup:
                stats[topic]["n"] += 1
        return f

    for t in topics:
        node.create_subscription(types.get(t, Imu), t, cb(t), qos_profile_sensor_data, raw=True)
    while time.time() - t0 < warmup + seconds:
        rclpy.spin_once(node, timeout_sec=0.01)
    ok = True
    print(f"\nTopic check ({seconds:.0f} s):")
    for t in topics:
        n, raw = stats[t]["n"], stats[t]["last"]
        msg = deserialize_message(raw, types.get(t, Imu)) if raw is not None else None
        hz = n / seconds
        note, good = "", n > 0 and hz >= MIN_HZ.get(t, 1.0)
        if msg is not None and t == "/oak/stereo/image_raw":
            note = f"{msg.width}x{msg.height} {msg.encoding}"
            if msg.encoding != "16UC1":
                note += "  <- expected 16UC1 (depth in mm)"
                good = False
        if msg is not None and t == "/imu/data":
            q = msg.orientation
            if abs(q.x) < 1e-6 and abs(q.y) < 1e-6 and abs(q.z) < 1e-6 and abs(q.w - 1) < 1e-6:
                note, good = "orientation is empty (0,0,0,1): no roll/pitch. Use --imu-filter", False
            else:
                note = "orientation OK"
        print(f"  {'OK ' if good else 'BAD'} {t:<24} {hz:5.1f} Hz  {note}")
        ok &= good
    node.destroy_node()
    rclpy.shutdown()
    return ok


def total_minutes(log):
    if not log.exists():
        return 0.0
    with open(log) as f:
        return sum(float(r["seconds"]) for r in csv.DictReader(f)) / 60.0


def next_index(folder):
    nums = [int(p.name[4:]) for p in folder.glob("seg_*") if p.name[4:].isdigit()]
    return max(nums) + 1 if nums else 0


def wait_enter_or(timeout_s):
    """True if ENTER was pressed before timeout_s, False on timeout."""
    end = time.time() + timeout_s
    while time.time() < end:
        r, _, _ = select.select([sys.stdin], [], [], 0.5)
        if r:
            sys.stdin.readline()
            return True
    return False


def record_segment(out, topics, max_s, storage):
    proc = subprocess.Popen(["ros2", "bag", "record", "--storage", storage, "-o", str(out), *topics],
                            start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    t0 = time.time()
    print(f"  RECORDING {out.name} ... press ENTER to stop (auto-stop after {max_s} s)", flush=True)
    interrupted = False
    try:
        pressed = wait_enter_or(max_s)
        if not pressed:
            print("  auto-stop", flush=True)
    except KeyboardInterrupt:
        interrupted = True
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    dur = time.time() - t0
    if not (out / "metadata.yaml").is_file():
        err = (proc.stderr.read() if proc.stderr else "")[-800:]
        print(f"  !! {out.name} was not finalized (no metadata.yaml). ros2 bag said:\n{err}")
        return None, interrupted
    return dur, interrupted


def recorded_rates(out, dur):
    """Messages per second actually written to the bag, read from metadata.yaml (no extra packages)."""
    rates, topic = {}, None
    for line in (out / "metadata.yaml").read_text().splitlines():
        line = line.strip()
        if line.startswith("name:"):
            topic = line.split(":", 1)[1].strip()
        elif line.startswith("message_count:") and topic is not None and topic.startswith("/"):
            rates[topic] = int(line.split(":", 1)[1]) / max(dur, 1e-3)
            topic = None
    return rates


def main():
    ap = argparse.ArgumentParser(description="Record short real bags for gan_v1 students")
    ap.add_argument("condition", nargs="?", choices=["day", "night", "static"])
    ap.add_argument("--folder", default="bags")
    ap.add_argument("--max-s", type=int, default=180, help="auto-stop a segment after this many seconds")
    ap.add_argument("--target-min", type=float, default=30.0, help="minutes you aim for per condition")
    ap.add_argument("--imu-filter", action="store_true", help="start imu_filter_madgwick (no magnetometer)")
    ap.add_argument("--no-imu-filtered", action="store_true", help="record without /imu/data")
    ap.add_argument("--storage", default="sqlite3", choices=["sqlite3", "mcap"])
    ap.add_argument("--check", action="store_true", help="only check the topics")
    a = ap.parse_args()
    if shutil.which("ros2") is None:
        ap.error("ROS 2 not available: source ROS 2 and your workspace first.")
    topics = [t for t in TOPICS if not (a.no_imu_filtered and t == "/imu/data")]

    filt = None
    if a.imu_filter:
        filt = subprocess.Popen(["ros2", "run", "imu_filter_madgwick", "imu_filter_madgwick_node",
                                 "--ros-args", "-p", "use_mag:=false", "-p", "publish_tf:=false"],
                                start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("started imu_filter_madgwick (/imu/data_raw -> /imu/data)")
        time.sleep(3.0)
    try:
        ok = check_topics(topics)
        if a.check:
            return
        if a.condition is None:
            ap.error("give a condition: day | night | static")
        if not ok and input("\nSome topics are BAD. Record anyway? [y/N] ").strip().lower() != "y":
            return

        folder = Path(a.folder) / a.condition
        folder.mkdir(parents=True, exist_ok=True)
        log = folder / "log.csv"
        if not log.exists():
            log.write_text("segment,condition,start,seconds\n")
        max_s = 90 if a.condition == "static" else a.max_s
        print("\nKeep the robot AND the scene still." if a.condition == "static" else
              "\nShort trips to a target, forward only, near obstacles (not touching), slopes, no long stops.")
        while True:
            free_gb = shutil.disk_usage(folder).free / 1e9
            need_gb = MB_PER_S * max_s / 1e3
            done = total_minutes(log)
            print(f"\n[{a.condition}] {done:.1f} / {a.target_min:.0f} min recorded | free disk {free_gb:.0f} GB")
            if free_gb < 2 * need_gb:
                print(f"!! less than {2 * need_gb:.0f} GB free: free some space first")
                return
            try:
                input("ENTER = start a segment, Ctrl+C = quit ")
            except (KeyboardInterrupt, EOFError):
                print()
                return
            out = folder / f"seg_{next_index(folder):03d}"
            start = datetime.now().isoformat(timespec="seconds")
            dur, interrupted = record_segment(out, topics, max_s, a.storage)
            if dur is not None:
                with open(log, "a", newline="") as f:
                    csv.writer(f).writerow([out.name, a.condition, start, round(dur, 1)])
                print(f"  saved {out}  ({dur:.0f} s)")
                for t, hz in recorded_rates(out, dur).items():
                    low = "  <- LOW" if hz < MIN_HZ.get(t, 1.0) else ""
                    print(f"     recorded {t:<24} {hz:5.1f} Hz{low}")
            if interrupted or a.condition == "static":
                return
    finally:
        if filt is not None:
            os.killpg(filt.pid, signal.SIGINT)


if __name__ == "__main__":
    main()
