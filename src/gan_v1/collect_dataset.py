#!/usr/bin/env python3
"""Collect the two UNPAIRED data streams used to train the students.

    python3 collect_dataset.py --stream clean  --seed 0      -> runs/data/clean_s0/
    python3 collect_dataset.py --stream target --profile 1   -> runs/data/target_p1/

clean_s<seed>  : teacher <seed> drives (stochastic actions) on CLEAN observations; clean frames are
                 stored. This is the privileged simulation side.
target_p<k>    : DIFFERENT episodes (own reset seeds), driven by the teachers in turn (episode i ->
                 teacher SEEDS[i % n]) on clean observations, the way a person drives the robot while
                 a bag is recorded. Only the CORRUPTED frames (profile k, drawn once per episode as in
                 the env) are stored: no clean copy of a target frame exists anywhere, so the two
                 streams cannot be paired. Later the real bags are written in this same format.

Goals: a bag has no goal, so in target_p<k> prop[0:2] (goal distance, heading) is the HINDSIGHT goal: the
robot's own position HINDSIGHT_S later (or at the episode end). clean_s<seed> keeps the true goal in prop
(the teacher's actions depend on it, used by KL) and stores the hindsight (d, psi) as c.

Format: chunk_00000.npz ... with depth (N,1,60,80) float16, lidar (N,180) float16, prop (N,6) float32,
c (N,2) float32 hindsight goal features, ep (N,) int32 episode id, t (N,) int32 step in the episode. Episodes with ep % HELDOUT_MOD == 0 are
the held-out split (checkpoint score only). Resumes chunk by chunk after a crash.
"""
import argparse
import os
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import numpy as np

import config as C
from common import (hindsight_goal_feats, is_done, mark_done, read_json, run_path, seed_all, teacher_zip,
                    write_json)
from corruption_profiles import sample_profile
from env_utils import augment_depth_norm, augment_lidar_norm, augment_prop_norm


def corrupt(obs, aug, rng):
    return {"depth": augment_depth_norm(obs["depth"], aug, rng),
            "lidar": augment_lidar_norm(obs["lidar"], aug, rng),
            "prop": augment_prop_norm(obs["prop"], aug, rng)}


def save_chunk(folder, idx, rows):
    path = os.path.join(folder, f"chunk_{idx:05d}.npz")
    tmp = path[:-4] + "_tmp.npz"
    np.savez(tmp,
             depth=np.clip(np.stack([r[0]["depth"] for r in rows]), -1, 1).astype(np.float16),
             lidar=np.clip(np.stack([r[0]["lidar"] for r in rows]), -1, 1).astype(np.float16),
             prop=np.clip(np.stack([r[0]["prop"] for r in rows]), -1, 1).astype(np.float32),
             c=np.stack([r[3] for r in rows]).astype(np.float32),
             ep=np.array([r[1] for r in rows], np.int32), t=np.array([r[2] for r in rows], np.int32))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", choices=("clean", "target"), required=True)
    ap.add_argument("--seed", type=int, default=None, help="clean stream: teacher seed")
    ap.add_argument("--profile", type=int, default=None, help="target stream: corruption profile")
    ap.add_argument("--teacher", default="teacher", help="teacher variant (teacher | teacher_nocl)")
    a = ap.parse_args()

    sfx = "" if a.teacher == "teacher" else f"_{a.teacher}"
    if a.stream == "clean":
        name, n_total = f"clean_s{a.seed}{sfx}", C.N_CLEAN
        drivers = [a.seed]
        reset_base = C.CLEAN_RESET_BASE + 100_000 * a.seed
        rng_seed = a.seed
    else:
        name, n_total = f"target_p{a.profile}{sfx}", C.N_TARGET
        drivers = list(C.SEEDS)
        reset_base = C.TARGET_RESET_BASE + 100_000 * a.profile
        rng_seed = 1000 + a.profile
    folder = run_path("data", name)
    if is_done(folder):
        print(f"[skip] {name} is done (delete {folder} to redo)")
        return
    os.makedirs(folder, exist_ok=True)

    meta = read_json(os.path.join(folder, "meta.json")) or dict(
        stream=a.stream, profile=a.profile, seed=a.seed, teacher_variant=a.teacher, drivers=drivers,
        hindsight_s=C.HINDSIGHT_S,
        reset_base=reset_base, chunks=0, frames=0, next_ep=0, episodes=0)
    if meta["drivers"] != drivers:
        raise RuntimeError(f"{folder} was started with drivers {meta['drivers']}, now {drivers}: delete it")
    seed_all(rng_seed + 7919 * meta["chunks"])          # deterministic also after a resume

    from stable_baselines3 import PPO
    from sim import make_env
    models = {s: PPO.load(teacher_zip(a.teacher, s), device=C.DEVICE_PPO, print_system_info=False)
              for s in drivers}
    env = make_env(None)                                 # the robot always moves on clean observations
    rows, ep = [], meta["next_ep"]
    try:
        while meta["frames"] < n_total:
            seed = reset_base + ep
            obs, _ = env.reset(seed=seed)
            model = models[drivers[ep % len(drivers)]]
            if a.stream == "target":
                crng = np.random.RandomState(seed)       # this episode's corruption draws
                aug = sample_profile(crng, a.profile)
            done = trunc = False
            t = 0
            ep_rows, pose = [], []
            core = env.unwrapped.core
            while not (done or trunc):
                ep_rows.append([corrupt(obs, aug, crng) if a.stream == "target" else dict(obs), ep, t, None])
                pose.append((core.x, core.y, core.yaw))
                act, _ = model.predict(obs, deterministic=False)
                obs, _, done, trunc, _ = env.step(act)
                t += 1
                if len(rows) + len(ep_rows) == C.CHUNK or meta["frames"] + len(rows) + len(ep_rows) >= n_total:
                    break
            px, py, pyaw = zip(*pose)
            c = hindsight_goal_feats(px, py, pyaw, round(C.HINDSIGHT_S / core.dt), core.dist_norm)
            for r, ci in zip(ep_rows, c):
                r[3] = ci
                if a.stream == "target":                 # a bag has no goal: hindsight goal in the input too
                    r[0] = dict(r[0], prop=np.concatenate([ci, r[0]["prop"][2:]]).astype(np.float32))
            rows += [tuple(r) for r in ep_rows]
            ep += 1
            if len(rows) >= C.CHUNK or meta["frames"] + len(rows) >= n_total:
                save_chunk(folder, meta["chunks"], rows)
                meta["chunks"] += 1
                meta["frames"] += len(rows)
                meta["next_ep"] = ep
                meta["episodes"] = ep
                write_json(os.path.join(folder, "meta.json"), meta)
                print(f"[{name}] {meta['frames']}/{n_total} frames, {ep} episodes", flush=True)
                rows = []
    finally:
        env.close()
    mark_done(folder, meta)
    print("[done]", folder)


if __name__ == "__main__":
    main()
