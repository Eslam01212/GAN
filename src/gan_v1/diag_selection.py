#!/usr/bin/env python3
"""OPTIONAL sim-only check of the label-free checkpoint score (never used to choose a checkpoint).

Needs students trained with --diag (zmain: STUDENT_DIAG = True). For each such student, every
snapshot (every DIAG_EVERY epochs) plus best.pt and last.pt is rolled out on the DIAG goal set
(its own seed, separate from validation and test goals) in the student's profile. Then:
  spearman_rho  rank correlation between the score and diag success over the snapshots
                (negative = lower score goes with higher success = the score can be trusted)
  regret        best snapshot success - success of best.pt (what label-free selection costs)
Writes runs/students/<name>/diag.csv and runs/eval/selection_check.csv, then deletes the snapshots
(use --keep to keep them).

    python3 diag_selection.py
"""
import argparse
import csv
import glob
import os
import shutil
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import numpy as np

import config as C
from common import read_json, run_path, teacher_zip


def ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x)
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    for v in np.unique(x):                      # average ranks for ties
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    if len(a) < 3:
        return float("nan")
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    folders = [f for f in sorted(glob.glob(run_path("students", "*")))
               if read_json(os.path.join(f, "DONE")) and glob.glob(os.path.join(f, "diag", "ep*.pt"))
               and read_json(os.path.join(f, "DONE")).get("profile") != "real"]
    if not folders:
        print("[diag] no student with snapshots (train with --diag / STUDENT_DIAG = True)")
        return
    import torch
    from stable_baselines3 import PPO
    from common import load_student_into
    from sim import goals, make_env, policy_act, reset_seed, run_episode, set_profile

    env = make_env(None)
    summary = []
    try:
        diag_goals = goals(env, "diag")
        for f in folders:
            info = read_json(os.path.join(f, "DONE"))
            set_profile(env, info["profile"])
            model = PPO.load(teacher_zip(info["teacher"], info["seed"]), device=C.DEVICE_PPO,
                             print_system_info=False)
            rows = []
            files = sorted(glob.glob(os.path.join(f, "diag", "ep*.pt"))) + \
                [os.path.join(f, "best.pt"), os.path.join(f, "last.pt")]
            for ck in files:
                d = torch.load(ck, map_location=C.DEVICE_PPO, weights_only=False)
                load_student_into(model, d["state_dict"])
                act = policy_act(model)
                wins = [run_episode(act, env, g, reset_seed("diag", i))["success"] for i, g in enumerate(diag_goals)]
                rows.append(dict(file=os.path.basename(ck), epoch=d["epoch"], score=round(d["score"], 4),
                                 diag_success=round(float(np.mean(wins)), 3)))
                print(f"[diag] {os.path.basename(f)} {rows[-1]}", flush=True)
            with open(os.path.join(f, "diag.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            snaps = [r for r in rows if r["file"].startswith("ep")]
            best = next(r for r in rows if r["file"] == "best.pt")
            last = next(r for r in rows if r["file"] == "last.pt")
            top = max(r["diag_success"] for r in snaps)
            summary.append(dict(student=os.path.basename(f), snapshots=len(snaps),
                                spearman_rho=round(spearman([r["score"] for r in snaps],
                                                            [r["diag_success"] for r in snaps]), 3),
                                best_epoch=best["epoch"], success_best_pt=best["diag_success"],
                                success_last_pt=last["diag_success"],
                                success_epoch0=next((r["diag_success"] for r in snaps if r["epoch"] == 0), ""),
                                success_top_snapshot=top, regret=round(top - best["diag_success"], 3)))
            if not a.keep:
                shutil.rmtree(os.path.join(f, "diag"))
    finally:
        env.close()
    out = os.path.join(C.run_dir("eval"), "selection_check.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)
    print("[diag] wrote", out)


if __name__ == "__main__":
    main()
