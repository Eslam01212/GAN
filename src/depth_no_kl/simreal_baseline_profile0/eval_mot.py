#!/usr/bin/env python3
"""Evaluate Baseline vs matching contrastive model on profiles 1, 2, 3."""
import os
from pathlib import Path
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import env_core
from env_teacher import RosNavEnv
from corruption_profiles import sample_profile

ROOT = Path(__file__).resolve().parent
MODELS = {
    "Baseline": ROOT / "./ppo_baseline.zip",
    #"Baseline": ROOT / "../simreal2/models/PPO_teacher.zip",
    "Contrastive 1": ROOT / "../simreal_profile1/PPO_student_zeroshot/student_zeroshot_profile1.zip",
    "Contrastive 2": ROOT / "../simreal_profile2/PPO_student_zeroshot/student_zeroshot_profile2.zip",
    "Contrastive 3": ROOT / "../simreal_profile3/PPO_student_zeroshot/student_zeroshot_profile3.zip",
}
N_EP = 100
SEED = 123
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fixed_goals():
    env = RosNavEnv(use_corruption=False)
    try:
        env.core.rng.seed(SEED)
        return np.array([env.core.sample_goal() for _ in range(N_EP)], dtype=np.float32)
    finally:
        env.close()


def evaluate(model_path, profile, goals):
    # env_core imported sample_aug directly, so override its local binding.
    env_core.sample_aug = lambda rng: sample_profile(rng, profile)
    env = Monitor(RosNavEnv(use_corruption=True))
    try:
        model = PPO.load(str(model_path), env=env, device=DEVICE)
        successes = 0
        for ep, goal in enumerate(goals):
            obs, _ = env.reset(seed=SEED + ep, options={"goal": goal})
            done = truncated = success = False
            while not (done or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, truncated, info = env.step(action)
                success |= bool(info.get("is_success", False))
            successes += int(success)
        return 100 * successes / len(goals)
    finally:
        env.close()


def main():
    for name, path in MODELS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} model: {path}")

    goals = fixed_goals()
    results = np.zeros((3, 2), dtype=float)
    for i, profile in enumerate((1, 2, 3)):
        results[i, 0] = evaluate(MODELS["Baseline"], profile, goals)
        results[i, 1] = evaluate(MODELS[f"Contrastive {profile}"], profile, goals)
        print(f"Profile {profile}: Baseline={results[i, 0]:.1f}%, "
              f"Contrastive {profile}={results[i, 1]:.1f}%", flush=True)

    np.savetxt(ROOT / "fair_results.csv", results, delimiter=",",
               header="Baseline,Contrastive", comments="")

    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - 0.19, results[:, 0], 0.38, label="Baseline")
    b2 = ax.bar(x + 0.19, results[:, 1], 0.38, label="Contrastive")
    ax.bar_label(b1, fmt="%.1f%%", padding=3)
    ax.bar_label(b2, fmt="%.1f%%", padding=3)
    ax.set_xticks(x, ["Profile 1", "Profile 2", "Profile 3"])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 110)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "fair_comparison.png", dpi=300)
    plt.close(fig)
    print("Saved fair_comparison.png and fair_results.csv")


if __name__ == "__main__":
    main()
