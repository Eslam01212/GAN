import os
import time
import glob
import xml.etree.ElementTree as ET
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Image, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty
from gazebo_msgs.srv import SpawnEntity, DeleteEntity
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge

from env_utils import (
    augment_depth_norm, augment_lidar_norm, augment_prop_norm, depth_image_norm,
    goal_feats, lidar_full_norm, navigation_feats, rpy_from_quat, sample_aug, yaw_from_quat,
    LIDAR_DEG, FRONT90_DEG, pick_deg, scan_angles,
)


class RosNavCore:
    def __init__(self, use_corruption=True):
        if not rclpy.ok():
            rclpy.init()
        self.node: Node = rclpy.create_node(f"rl_nav_env_{os.getpid()}_{time.time_ns()}")
        self.node.set_parameters([rclpy.parameter.Parameter(
            "use_sim_time", rclpy.Parameter.Type.BOOL, True)])

        self.cmd_pub = self.node.create_publisher(Twist, "/cmd_vel", 10)
        self.node.create_subscription(LaserScan, "/scan", self.cb_scan, 10)
        self.node.create_subscription(Image, "/camera/depth/image_raw", self.cb_depth, 10)
        self.node.create_subscription(Imu, "/imu", self.cb_imu, 10)
        self.node.create_subscription(Odometry, "/odom_fused", self.cb_odom, 10)
        self.bridge = CvBridge()
        self.reset_cli = self.node.create_client(Empty, "/reset_world")
        self.spawn_cli = self.node.create_client(SpawnEntity, "/spawn_entity")
        self.delete_cli = self.node.create_client(DeleteEntity, "/delete_entity")
        self.robot_name = os.environ.get("ROBOT_MODEL_NAME", "ugv1")
        self.pause_cli = self.node.create_client(Empty, "/pause_physics")
        self.unpause_cli = self.node.create_client(Empty, "/unpause_physics")
        
        self.scan = None
        self.depth_m = None
        self.scan_range_min, self.scan_range_max = 0.0, 3.5
        self.x = self.y = self.yaw = 0.0
        self.roll = self.pitch = 0.0
        self.v_meas = self.ang_vel = 0.0
        self.goal_x = self.goal_y = self.hdiff = 0.0
        self.depth_h, self.depth_w = 60, 80
        self.lidar_size, self.prop_size = len(LIDAR_DEG), 6   # prop = [d, psi, roll, pitch, v, w]
        self.dt, self.safe, self.max_steps = 0.1, 0.3, 1000
        self.dist_norm, self.v_max, self.w_max = 10.0, 0.8, 9.3
        self.step_i, self.prev_dist = 0, 999.0
        self.prev_min_scan = self.scan_range_max
        self.goal_spawned = False
        self.rng = np.random.RandomState()
        self.use_corruption = use_corruption
        self.aug = None
        self.next_corrupt_step = 0
        self.last_reliability = np.ones(3, np.float32)  # [depth, lidar, prop], privileged GT
        self._goal_boxes = None
        self._terrain_unsafe = None
    def cb_scan(self, msg):
        x = np.asarray(msg.ranges, np.float32)
        x[~np.isfinite(x)] = msg.range_max
        self.scan = np.clip(x, msg.range_min, msg.range_max)
        self.scan_ang = scan_angles(msg)
        self.scan_range_min, self.scan_range_max = msg.range_min, msg.range_max

    def cb_depth(self, msg):
        raw = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        self.depth_m = raw.astype(np.float32) * (0.001 if msg.encoding == "16UC1" else 1.0)

    def cb_imu(self, msg):
        q = msg.orientation
        self.roll, self.pitch, _ = rpy_from_quat(q.x, q.y, q.z, q.w)

    def cb_odom(self, msg):
        self.x, self.y = msg.pose.pose.position.x, msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        v = msg.twist.twist.linear
        #self.v_meas = float(np.hypot(v.x, v.y))
        self.v_meas = float(np.hypot(v.x, v.y))
        if self.v_meas < 1e-4:
            self.v_meas = 0.0
        self.ang_vel = float(msg.twist.twist.angular.z)

    def new_episode_randomization(self):
        self.aug = sample_aug(self.rng) if self.use_corruption else None
        self.next_corrupt_step = self.step_i
        self.last_reliability[:] = 1.0


    def _pause(self):
        if self.pause_cli.wait_for_service(timeout_sec=2.0):
            fut = self.pause_cli.call_async(Empty.Request())
            rclpy.spin_until_future_complete(self.node, fut, timeout_sec=2.0)

    def _unpause(self):
        if self.unpause_cli.wait_for_service(timeout_sec=2.0):
            fut = self.unpause_cli.call_async(Empty.Request())
            rclpy.spin_until_future_complete(self.node, fut, timeout_sec=2.0)

    def _spin(self, sim_dt):
        target = self.node.get_clock().now().nanoseconds + int(sim_dt * 1e9)

        while rclpy.ok() and self.node.get_clock().now().nanoseconds < target:
            rclpy.spin_once(self.node, timeout_sec=0.0005)

    def _advance(self, sim_dt):
        self._unpause()
        self._spin(sim_dt)
        self._pause()


    def _obs(self):
        depth = depth_image_norm(self.depth_m, self.depth_h, self.depth_w)

        if self.scan is None:
            front_lidar, min_scan = None, self.scan_range_max
        else:
            front_lidar = pick_deg(self.scan, self.scan_ang, LIDAR_DEG)
            front_90 = pick_deg(self.scan, self.scan_ang, FRONT90_DEG)
            min_scan = float(front_90.min())

        lidar = lidar_full_norm(front_lidar, self.lidar_size,
                                self.scan_range_min, self.scan_range_max)
        hdiff, dist = goal_feats(self.x, self.y, self.yaw, self.goal_x, self.goal_y)
        prop = navigation_feats(dist, hdiff, self.roll, self.pitch, self.v_meas, self.ang_vel,
                                self.dist_norm, self.v_max, self.w_max)
        self.hdiff = hdiff
        self.last_reliability[:] = 1.0

        if self.aug is not None and self.step_i >= self.next_corrupt_step:
            depth = augment_depth_norm(depth, self.aug, self.rng)
            lidar = augment_lidar_norm(lidar, self.aug, self.rng)
            prop = augment_prop_norm(prop, self.aug, self.rng)

            a = self.aug
            self.last_reliability[:] = np.clip([
                1.0 - a.get("depth_severity", 0.0),
                1.0 - a.get("lidar_severity", 0.0),
                1.0 - a.get("prop_severity", 0.0),
            ], 0.0, 1.0)

            # Corrupt every observation step.
            self.next_corrupt_step = self.step_i + 1

        obs = {
            "depth": np.clip(np.nan_to_num(depth), -1, 1).astype(np.float32),
            "lidar": np.clip(np.nan_to_num(lidar), -1, 1).astype(np.float32),
            "prop": np.clip(np.nan_to_num(prop), -1, 1).astype(np.float32),
        }
        return obs, dist, hdiff, min_scan

    def _build_spawn_constraints(self):
        if self._goal_boxes is not None:
            return

        models_dir = os.path.join(get_package_share_directory("ugv_gazebo"), "models")
        boxes, unsafe = [], []

        def pose(e):
            p = list(map(float, (e.findtext("pose") or "0 0 0 0 0 0").split()))
            return (p + [0.0] * 6)[:6]

        def add_model(e, X=0.0, Y=0.0, Z=0.0, A=0.0, collect_boxes=False):
            p = pose(e)
            c, s = np.cos(A), np.sin(A)
            X2 = X + c*p[0] - s*p[1]
            Y2 = Y + s*p[0] + c*p[1]
            Z2, A2 = Z + p[2], A + p[5]

            for l in e.findall("link"):
                lp = pose(l)
                c2, s2 = np.cos(A2), np.sin(A2)
                lx = X2 + c2*lp[0] - s2*lp[1]
                ly = Y2 + s2*lp[0] + c2*lp[1]
                lz, la = Z2 + lp[2], A2 + lp[5]

                for q in l.findall("collision"):
                    qp = pose(q)
                    cq, sq = np.cos(la), np.sin(la)
                    qx = lx + cq*qp[0] - sq*qp[1]
                    qy = ly + sq*qp[0] + cq*qp[1]
                    qz, qa = lz + qp[2], la + qp[5]
                    g = q.find("geometry")
                    if g is None:
                        continue

                    # Existing env_* obstacle boxes.
                    box = g.find("box/size")
                    if collect_boxes and box is not None and box.text:
                        sx, sy = map(float, box.text.split()[:2])
                        boxes.append((qx, qy, qa, sx/2.0, sy/2.0))

                    # Static collision meshes: mark non-flat hill/hole vertices unsafe.
                    mesh = g.find("mesh")
                    if mesh is not None:
                        uri = (mesh.findtext("uri") or "").strip()
                        scale = np.array(
                            list(map(float, (mesh.findtext("scale") or "1 1 1").split())),
                            np.float32,
                        )

                        if uri.startswith("model://"):
                            parts = uri[8:].split("/", 1)
                            mf = os.path.join(models_dir, parts[0], parts[1]) if len(parts) == 2 else ""
                        else:
                            mf = uri if os.path.isabs(uri) else ""

                        if not mf or not os.path.isfile(mf) or not mf.lower().endswith(".obj"):
                            continue

                        pts = []
                        with open(mf, "r", errors="ignore") as fh:
                            for line in fh:
                                if line.startswith("v "):
                                    a = line.split()
                                    if len(a) >= 4:
                                        pts.append((float(a[1]), float(a[2]), float(a[3])))

                        if not pts:
                            continue

                        v = np.asarray(pts, np.float32) * scale
                        cm, sm = np.cos(qa), np.sin(qa)
                        x = qx + cm*v[:, 0] - sm*v[:, 1]
                        y = qy + sm*v[:, 0] + cm*v[:, 1]
                        z = qz + v[:, 2]

                        # "Normal terrain" is the dominant/median mesh height.
                        # Hills or holes > 20 cm away from it are not spawn/goal areas.
                        z0 = float(np.median(z))
                        bad = np.abs(z - z0) > 0.20
                        if np.any(bad):
                            unsafe.append(
                                np.column_stack((x[bad], y[bad])).astype(np.float32)
                            )

            for m in e.findall("model"):
                add_model(m, X2, Y2, Z2, A2, collect_boxes)

        # env_* models -> box obstacles.
        # Any static collision mesh -> terrain hills/holes.
        for f in glob.glob(os.path.join(models_dir, "*", "model.sdf")):
            try:
                root = ET.parse(f).find("model")
                if root is None:
                    continue
                model_dir = os.path.basename(os.path.dirname(f))
                model_name = root.get("name") or ""
                is_env = model_dir.startswith("env") or model_name.startswith("env")
                is_static = (root.findtext("static") or "false").strip().lower() == "true"

                if is_env or is_static:
                    add_model(root, collect_boxes=is_env)

            except (ET.ParseError, OSError, ValueError):
                continue

        self._goal_boxes = boxes
        self._terrain_unsafe = (
            np.concatenate(unsafe, axis=0)
            if unsafe else np.empty((0, 2), np.float32)
        )

    def is_safe_position(self, g, d=0.7):
        self._build_spawn_constraints()
        gx, gy = map(float, g[:2])

        # Keep clearance from env_* box obstacles.
        for x, y, a, w, h in self._goal_boxes:
            dx = abs(np.cos(a)*(gx-x) + np.sin(a)*(gy-y))
            dy = abs(-np.sin(a)*(gx-x) + np.cos(a)*(gy-y))
            if np.hypot(max(dx-w, 0.0), max(dy-h, 0.0)) <= d:
                return False

        # Keep clearance from steep/high/low mesh terrain.
        if len(self._terrain_unsafe):
            q = self._terrain_unsafe - np.array([gx, gy], np.float32)
            if np.any(np.sum(q*q, axis=1) <= d*d):
                return False

        return True

    def sample_goal(self, d=0.7):
        while True:
            g = self.rng.uniform(-9, 9, 2)
            if self.is_safe_position(g, d):
                return g

    def randomize_robot_pose(self, d=0.8):
        import subprocess

        x, y = self.sample_goal(d)
        yaw = float(self.rng.uniform(-np.pi, np.pi))

        self._unpause()

        subprocess.run([
            "gz", "model",
            "-m", self.robot_name,
            "-x", str(float(x)),
            "-y", str(float(y)),
            "-z", "0.1",
            "-Y", str(yaw),
        ], check=True)

        self._spin(0.3)
        self._pause()
        

    def _spawn_goal(self):
        if self.goal_spawned and self.delete_cli.wait_for_service(timeout_sec=1.0):
            req = DeleteEntity.Request()
            req.name = "goal_marker"
            self.delete_cli.call_async(req)
            self.goal_spawned = False
        self._advance(1.0)
        path = get_package_share_directory("ugv_gazebo") + "/models/goal/model.sdf"
        if self.spawn_cli.wait_for_service(timeout_sec=1.0):
            req = SpawnEntity.Request()
            req.name = "goal_marker"
            req.xml = open(path).read()
            req.initial_pose.position.x = float(self.goal_x)
            req.initial_pose.position.y = float(self.goal_y)
            req.initial_pose.position.z = 2.0
            self.spawn_cli.call_async(req)
            self.goal_spawned = True

    def _stop_robot(self, n=10):
        t = Twist()
        for _ in range(n):
            self.cmd_pub.publish(t)
            rclpy.spin_once(self.node, timeout_sec=0.01)

    def close(self):
        try:
            self._stop_robot(1)
            self._advance(1.0)
        except Exception:
            pass
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
