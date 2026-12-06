
#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import torch, os
import rosbag2_py
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from stable_baselines3 import PPO

from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
from env_utils import (
    depth_image_norm, lidar_full_norm, goal_feats,
    navigation_feats, yaw_from_quat,
)
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"


ROOT = Path(__file__).resolve().parent.parent
OUT = Path("./_align_tmp")
TEACHER = "../simreal2/models/PPO_teacher.zip"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SAMPLES, CHUNK = 50000, 1000
SYNC_NS = 200_000_000

DEPTH = "/oak/stereo/image_raw"
SCAN = "/scan"
ODOM = "/odom"

KEYS = (
    "d0", "l0", "p0", "d1", "l1", "p1",
    "z0", "z1", "cd", "cl", "cp",
)


def real_pairs(folder, rng):
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(folder), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )

    types = {x.name: x.type for x in reader.get_all_topics_and_types()}
    for topic in (DEPTH, SCAN, ODOM):
        if topic not in types:
            raise RuntimeError(f"{folder}: missing {topic}")

    classes = {k: get_message(types[k]) for k in (DEPTH, SCAN, ODOM)}
    bridge = CvBridge()
    scan = odom = previous = None
    indices = geometry = None
    goal = None
    goal_until = 0

    while reader.has_next():
        topic, raw, t = reader.read_next()
        if topic not in classes:
            continue

        msg = deserialize_message(raw, classes[topic])

        if topic == SCAN:
            scan = (t, msg)
            continue
        if topic == ODOM:
            odom = (t, msg)
            continue

        if msg.encoding not in ("16UC1", "32FC1"):
            raise ValueError(
                f"{folder}: {DEPTH} is {msg.encoding}, "
                "not metric depth (16UC1/32FC1)."
            )

        if scan is None or odom is None:
            continue
        if not all(0 <= t - s[0] <= SYNC_NS for s in (scan, odom)):
            continue

        depth = bridge.imgmsg_to_cv2(msg, "passthrough").astype(np.float32)
        if msg.encoding == "16UC1":
            depth *= 0.001
        depth = depth_image_norm(depth, 60, 80)

        s = scan[1]
        shape = (len(s.ranges), s.angle_min, s.angle_increment)
        if shape != geometry:
            angles = s.angle_min + np.arange(len(s.ranges)) * s.angle_increment
            targets = np.deg2rad(np.r_[0:90, -90:0])
            error = np.abs(
                (angles[:, None] - targets[None, :] + np.pi)
                % (2 * np.pi) - np.pi
            )
            indices = error.argmin(axis=0)
            if error[indices, np.arange(180)].max() > np.deg2rad(2.5):
                raise ValueError(f"{folder}: LiDAR lacks front 180-degree coverage")
            geometry = shape

        ranges = np.asarray(s.ranges, np.float32)[indices]
        ranges[~np.isfinite(ranges)] = 3.5
        lidar = lidar_full_norm(ranges, 180, s.range_min, 3.5)

        m = odom[1]
        pos, q = m.pose.pose.position, m.pose.pose.orientation
        vel = m.twist.twist
        current = {
            "depth": depth,
            "lidar": lidar,
            "x": pos.x, "y": pos.y,
            "yaw": yaw_from_quat(q.x, q.y, q.z, q.w),
            "v": float(np.hypot(vel.linear.x, vel.linear.y)),
            "w": float(vel.angular.z),
        }

        if previous is None:
            previous = (t, current)
            continue

        dt = t - previous[0]
        if dt < 100_000_000:
            continue
        if dt > 1_000_000_000:
            previous = (t, current)
            continue

        old = previous[1]
        if goal is None or t >= goal_until:
            distance = rng.uniform(1.0, 10.0)
            angle = old["yaw"] + rng.uniform(-np.pi, np.pi)
            goal = (
                old["x"] + distance * np.cos(angle),
                old["y"] + distance * np.sin(angle),
            )
            goal_until = t + 5_000_000_000

        def pack(o):
            heading, dist = goal_feats(
                o["x"], o["y"], o["yaw"], *goal
            )
            prop = navigation_feats(
                dist, heading, o["v"], o["w"], 10.0, 0.4, 1.8
            )
            return o["depth"], o["lidar"], prop

        yield (*pack(old), *pack(current))
        previous = (t, current)


def main():
    bags = sorted(
        p.parent for p in ROOT.rglob("metadata.yaml")
        if "moving" in p.parent.name.lower()
    )
    if not bags:
        raise FileNotFoundError(f"No moving ROS bags found under {ROOT}")

    print("[moving bags]", *bags, sep="\n  ")

    rng = np.random.RandomState(42)
    OUT.mkdir(exist_ok=True)

    # Prevent mixing old synthetic data with new real data.
    for key in KEYS:
        for path in OUT.glob(f"{key}_*.npy"):
            path.unlink()

    env = RosNavEnv(use_corruption=False)
    teacher = PPO.load(TEACHER, env=env, device=DEVICE)
    ext = next(
        (getattr(teacher.policy, name) for name in (
            "features_extractor",
            "pi_features_extractor",
            "vf_features_extractor",
        ) if isinstance(getattr(teacher.policy, name, None),
                        MultiModalExtractor)),
        None,
    )
    if ext is None:
        raise RuntimeError("Teacher encoder not found")
    ext.eval()

    def latent(o):
        batch = {
            k: torch.as_tensor(o[k], dtype=torch.float32,
                               device=DEVICE)[None]
            for k in ("depth", "lidar", "prop")
        }
        return ext(batch).squeeze(0).cpu().numpy()

    data = {k: [] for k in KEYS}
    chunk_id = total = 0

    def save_chunk():
        nonlocal data, chunk_id
        if not data["d0"]:
            return
        arrays = {k: np.stack(v).astype(np.float32)
                  for k, v in data.items()}

        # No real/simulation rowwise pairing.
        order = rng.permutation(len(arrays["d0"]))
        for k in ("z0", "z1", "cd", "cl", "cp"):
            arrays[k] = arrays[k][order]

        for k, value in arrays.items():
            np.save(OUT / f"{k}_{chunk_id:05d}.npy", value)

        chunk_id += 1
        data = {k: [] for k in KEYS}

    obs, _ = env.reset(seed=0)

    try:
        with torch.no_grad():
            for bag in bags:
                count = 0
                for real in real_pairs(bag, rng):
                    # Independently sampled clean simulation transition.
                    while True:
                        action, _ = teacher.predict(obs, deterministic=False)
                        nxt, _, done, trunc, _ = env.step(action)
                        if not (done or trunc):
                            break
                        obs, _ = env.reset()

                    for k, value in zip(KEYS[:6], real):
                        data[k].append(value)

                    data["z0"].append(latent(obs))
                    data["z1"].append(latent(nxt))
                    for k, name in zip(("cd", "cl", "cp"),
                                       ("depth", "lidar", "prop")):
                        data[k].append(obs[name])

                    obs = nxt
                    total += 1
                    count += 1

                    if len(data["d0"]) >= CHUNK:
                        save_chunk()
                    if total >= MAX_SAMPLES:
                        break

                print(f"[bag] {bag}: {count} temporal pairs")
                if total >= MAX_SAMPLES:
                    break

            save_chunk()
    finally:
        env.close()

    if total == 0:
        raise RuntimeError("No synchronized real temporal pairs found")
    print(f"[done] {total} unpaired samples -> {OUT}")


if __name__ == "__main__":
    main()
