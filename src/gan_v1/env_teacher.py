import numpy as np
import gymnasium as gym
import rclpy
from gymnasium import spaces
from geometry_msgs.msg import Twist
from std_srvs.srv import Empty

from env_core import RosNavCore
from env_utils import compute_reward



class RosNavEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, use_corruption=True):
        super().__init__()
        self.core = RosNavCore(use_corruption)
        self.observation_space = spaces.Dict({
            "depth": spaces.Box(-1, 1, (1, self.core.depth_h, self.core.depth_w), np.float32),
            "lidar": spaces.Box(-1, 1, (self.core.lidar_size,), np.float32),
            "prop": spaces.Box(-1, 1, (self.core.prop_size,), np.float32),
        })
        self.action_space = spaces.Box(-1, 1, (2,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        c = self.core
        if seed is not None:
            c.rng.seed(seed)
        c._stop_robot()
        if c.reset_cli.wait_for_service(timeout_sec=1.0):
            fut = c.reset_cli.call_async(Empty.Request())
            rclpy.spin_until_future_complete(c.node, fut, timeout_sec=2.0)
        c._stop_robot()
        c.randomize_robot_pose()
        if options and "goal" in options:
            goal = np.asarray(options["goal"], np.float32)
            if not c.is_safe_position(goal, 0.7):
                goal = c.sample_goal()
        else:
            goal = c.sample_goal()
        c.goal_x, c.goal_y = np.asarray(goal, np.float32)
        c._spawn_goal()
        c._advance(1.0)
        c.step_i, c.prev_dist = 0, 20.0
        c.new_episode_randomization()
        obs, _, _, min_scan = c._obs()
        c.prev_min_scan = float(min_scan)
        return obs, {}

    def step(self, action):
        c = self.core
        c.step_i += 1
        t = Twist()
        t.linear.x = c.v_max * (float(action[0]) + 1.0) * 0.5
        #t.linear.x = c.v_max * float(action[0])
        #t.angular.z = c.w_max * float(action[1])
        w_lim = 2.0 * (c.v_max - abs(t.linear.x)) / 0.172   # wheels stay at or below 0.8 m/s
        t.angular.z = w_lim * float(action[1])

        c.cmd_pub.publish(t)
        c._advance(c.dt)        

        obs, dist, hdiff, min_scan = c._obs()
        reward, done, trunc = compute_reward(
            hdiff, c.prev_dist, dist, c.roll, c.pitch, min_scan, c.prev_min_scan,
            c.step_i, c.max_steps, c.safe, action)
        c.prev_dist, c.prev_min_scan = dist, float(min_scan)
        info = {"dist": float(dist), "min_scan": float(min_scan),
                "roll": float(c.roll), "pitch": float(c.pitch),
                "is_success": bool(done and dist < 0.5),
                "reliability": c.last_reliability.copy()}
        return obs, reward, done, trunc, info

    def close(self):
        self.core.close()
