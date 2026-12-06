#!/usr/bin/env python3
import os
import numpy as np
import torch
from stable_baselines3 import PPO
from corruption_profiles import sample_profile

from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
from env_utils import sample_aug, augment_depth_norm, augment_lidar_norm, augment_prop_norm

os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"

TEACHER = "../simreal2/models/PPO_teacher.zip"
OUT = "./_align_tmp"
N_SAMPLES = 50000
CHUNK = 5000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROFILE = 1

def get_ext(model):
    for name in ["features_extractor", "pi_features_extractor", "vf_features_extractor"]:
        ext = getattr(model.policy, name, None)
        if isinstance(ext, MultiModalExtractor):
            return ext
    raise RuntimeError("MultiModalExtractor not found in PPO teacher")


def T(obs):
    return {
        "depth": torch.as_tensor(obs["depth"], dtype=torch.float32, device=DEVICE).unsqueeze(0),
        "lidar": torch.as_tensor(obs["lidar"], dtype=torch.float32, device=DEVICE).unsqueeze(0),
        "prop": torch.as_tensor(obs["prop"], dtype=torch.float32, device=DEVICE).unsqueeze(0),
    }


def corrupt(obs, aug, rng):
    depth = augment_depth_norm(obs["depth"], aug, rng).astype(np.float32)
    lidar = augment_lidar_norm(obs["lidar"], aug, rng).astype(np.float32)
    prop = augment_prop_norm(obs["prop"], aug, rng).astype(np.float32)
    return depth, lidar, prop


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.RandomState(42)

    env = RosNavEnv(use_corruption=False)
    model = PPO.load(TEACHER, env=env, device=DEVICE, print_system_info=False)
    ext = get_ext(model).eval()

    obs, _ = env.reset(seed=0)
    aug = sample_profile(rng, PROFILE)

    ds = env.observation_space["depth"].shape
    ls = env.observation_space["lidar"].shape
    ps = env.observation_space["prop"].shape
    zdim = int(ext.features_dim)

    written = 0
    chunk_id = 0

    with torch.no_grad():
        while written < N_SAMPLES:
            n = min(CHUNK, N_SAMPLES - written)

            A = {
                "d0": np.empty((n, *ds), np.float32),
                "l0": np.empty((n, *ls), np.float32),
                "p0": np.empty((n, *ps), np.float32),
                "d1": np.empty((n, *ds), np.float32),
                "l1": np.empty((n, *ls), np.float32),
                "p1": np.empty((n, *ps), np.float32),
                "z0": np.empty((n, zdim), np.float32),
                "z1": np.empty((n, zdim), np.float32),
                "cd": np.empty((n, *ds), np.float32),
                "cl": np.empty((n, *ls), np.float32),
                "cp": np.empty((n, *ps), np.float32),
            }

            i = 0
            while i < n:
                action, _ = model.predict(obs, deterministic=False)
                nxt, _, done, trunc, _ = env.step(action)

                if done or trunc:
                    obs, _ = env.reset()
                    aug = sample_profile(rng, PROFILE)
                    continue

                # Clean simulation observations for policy-preservation KL
                A["cd"][i], A["cl"][i], A["cp"][i] = obs["depth"], obs["lidar"], obs["prop"]
                # Clean teacher latents
                A["z0"][i] = ext(T(obs)).squeeze(0).cpu().numpy()
                A["z1"][i] = ext(T(nxt)).squeeze(0).cpu().numpy()

                # Corrupted student observations
                A["d0"][i], A["l0"][i], A["p0"][i] = corrupt(obs, aug, rng)
                A["d1"][i], A["l1"][i], A["p1"][i] = corrupt(nxt, aug, rng)

                obs = nxt
                i += 1

            # Teacher reference and clean policy data are shuffled independently
            # from the corrupted Student sequence (no cross-domain pairing).
            order = rng.permutation(n)
            for key in ("z0", "z1", "cd", "cl", "cp"):
                A[key] = A[key][order]

            for key, value in A.items():
                np.save(f"{OUT}/{key}_{chunk_id:05d}.npy", value)

            written += n
            chunk_id += 1
            print(f"[dataset] {written}/{N_SAMPLES}")

    env.close()
    print("[done]", OUT)


if __name__ == "__main__":
    main()
