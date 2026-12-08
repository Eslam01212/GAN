#!/usr/bin/env python3
"""Teacher step 1: temporal InfoNCE pre-training of the encoder on CLEAN observations.

    python3 pretrain_contrastive.py --seed 0     -> runs/teacher/teacher_s0/contrastive_encoder.pt

Random-action transitions (o_t, o_t+1) are collected ONCE (CL_ENV_STEPS) and the encoder is trained
for CL_UPDATES Adam steps on that buffer (the old script spent ~51k env steps for 400 updates).
Positive pair = consecutive frames of the same episode; negatives = the other pairs in the batch.
"""
import argparse
import os
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import numpy as np
import torch
import torch.nn.functional as F

import config as C
from common import atomic_torch_save, run_path, seed_all, teacher_name
from nets_student import MultiModalExtractor


def info_nce(z0, z1, tau):
    z0, z1 = F.normalize(z0, dim=1), F.normalize(z1, dim=1)
    y = torch.arange(z0.size(0), device=z0.device)
    logits = z0 @ z1.T / tau
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def collect(env, n, seed):
    keys = ("depth", "lidar", "prop")
    buf = {k: [] for k in keys}
    nxt_buf = {k: [] for k in keys}
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    while len(buf["prop"]) < n:
        nxt, _, done, trunc, _ = env.step(env.action_space.sample())
        if not (done or trunc):            # never pair the last frame with a new episode
            for k in keys:
                buf[k].append(obs[k].astype(np.float16))
                nxt_buf[k].append(nxt[k].astype(np.float16))
            obs = nxt
            if len(buf["prop"]) % 2000 == 0:
                print(f"[contrastive] collected {len(buf['prop'])}/{n}", flush=True)
        else:
            obs, _ = env.reset()
    return ({k: np.stack(v) for k, v in buf.items()}, {k: np.stack(v) for k, v in nxt_buf.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    out_dir = run_path("teacher", teacher_name("teacher", a.seed))
    out = os.path.join(out_dir, "contrastive_encoder.pt")
    if os.path.exists(out):
        print(f"[skip] {out} exists (delete it to redo)")
        return
    os.makedirs(out_dir, exist_ok=True)
    seed_all(a.seed)

    from sim import make_env
    env = make_env(None)
    try:
        A, B = collect(env, C.CL_ENV_STEPS, seed=10_000 + a.seed)
    finally:
        env.close()

    dev = torch.device(C.DEVICE_PPO)
    enc = MultiModalExtractor(env.observation_space, features_dim=C.Z_DIM).to(dev)
    opt = torch.optim.Adam(enc.parameters(), lr=C.CL_LR)
    rng = np.random.RandomState(a.seed)
    n = len(A["prop"])
    t = lambda d, i: {k: torch.as_tensor(v[i], dtype=torch.float32, device=dev) for k, v in d.items()}
    for u in range(1, C.CL_UPDATES + 1):
        i = rng.choice(n, size=min(C.CL_BATCH, n), replace=False)
        loss = info_nce(enc(t(A, i)), enc(t(B, i)), C.CL_TAU)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if u % 100 == 0:
            print(f"[contrastive] update {u}/{C.CL_UPDATES} loss={loss.item():.4f}", flush=True)
    atomic_torch_save({"state_dict": enc.state_dict(), "features_dim": C.Z_DIM,
                       "env_steps": C.CL_ENV_STEPS, "final_loss": float(loss.item())}, out)
    print("[done]", out)


if __name__ == "__main__":
    main()
