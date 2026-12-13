"""Helpers that need ROS / Gazebo: environment with a corruption profile, goal sets, episodes."""
import math
import os

import config as C  # sets ROS_DOMAIN_ID=2 / GAZEBO_MASTER_URI port 2 before rclpy is imported
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import numpy as np

import env_core
from corruption_profiles import sample_profile
from env_teacher import RosNavEnv

TILT = math.radians(30.0)  # env tilt limit (env_utils.compute_reward)


def set_profile(env, profile):
    """profile None = clean observations; 0..3 = corruption profile from corruption_profiles.py.
    env_core imported sample_aug by name, so its module binding is the one to replace.
    Takes effect at the next reset (the corruption of an episode is drawn at reset)."""
    core = env.unwrapped.core if hasattr(env, "unwrapped") else env.core
    if profile is None:
        core.use_corruption = False
    else:
        p = int(profile)
        env_core.sample_aug = lambda rng: sample_profile(rng, p)
        core.use_corruption = True


def make_env(profile=None):
    env = RosNavEnv(use_corruption=profile is not None)
    set_profile(env, profile)
    return env


def goals(env, role):
    """Fixed goal set per role (val | diag | test), created once from its own seed and reused by
    every run. The env RNG state is restored, so creating a set changes nothing else."""
    n, seed = {"val": (C.N_VAL, C.VAL_GOAL_SEED), "diag": (C.N_DIAG, C.DIAG_GOAL_SEED),
               "test": (C.N_TEST, C.TEST_GOAL_SEED)}[role]
    tag = f"_{C.MAP}" if role == "test" and C.MAP != "map1" else ""   # new world -> new test goals
    path = os.path.join(C.run_dir("goals"), f"{role}_goals_{n}{tag}.npy")
    if not os.path.exists(path):
        core = env.unwrapped.core
        state = core.rng.get_state()
        core.rng.seed(seed)
        np.save(path, np.array([core.sample_goal() for _ in range(n)], np.float32))
        core.rng.set_state(state)
    return np.load(path)


def reset_seed(role, i):
    return {"val": C.VAL_RESET_SEED, "diag": C.DIAG_RESET_SEED, "test": C.TEST_RESET_SEED}[role] + i


def run_episode(act, env, goal, seed):
    """act(obs) -> action. Same goal and reset seed => same start pose and same corruption
    parameters for every method (both are drawn from the reset seed)."""
    obs, _ = env.reset(seed=seed, options={"goal": goal})
    core = env.unwrapped.core
    x0, y0 = core.x, core.y
    done = trunc = False
    steps, path = 0, 0.0
    info = {}
    while not (done or trunc):
        obs, _, done, trunc, info = env.step(act(obs))
        path += math.hypot(core.x - x0, core.y - y0)
        x0, y0 = core.x, core.y
        steps += 1
    win = bool(info.get("is_success", False))
    hit = done and not win and info.get("min_scan", 9.0) < core.safe
    tilt = done and not win and not hit and max(abs(info.get("roll", 0)), abs(info.get("pitch", 0))) > TILT
    return dict(success=int(win), collision=int(hit), tilt=int(tilt),
                timeout=int(trunc and not done), steps=steps, path_len=round(path, 3),
                final_dist=round(float(info.get("dist", float("nan"))), 3))


def policy_act(model):
    return lambda obs: model.predict(obs, deterministic=True)[0]


def success_rate(model, env, role):
    g = goals(env, role)
    act = policy_act(model)
    wins = [run_episode(act, env, goal, reset_seed(role, i))["success"] for i, goal in enumerate(g)]
    return float(np.mean(wins))
