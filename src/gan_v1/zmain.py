#!/usr/bin/env python3
"""gan_v1 main: switch stages on/off below, then  `python3 zmain.py`  (Gazebo up via ./gz.sh).

Anything already finished is skipped (each run folder has a DONE file), so after a crash or hang
just start zmain again: PPO runs resume from their rolling last.zip, datasets from the last chunk,
fair_eval from the last finished cell.

TO REDO SOMETHING, DELETE ITS FOLDER FIRST (nothing is ever overwritten silently):
  teacher s        runs/teacher/teacher_s<s>        (+ everything built on it, see below)
  PPO-S baseline   runs/baseline/baseline_p0_s<s>   + runs/eval/cells/ppo_s_p0__s<s>__*
  datasets         runs/data/clean_s<s>  runs/data/target_p<k>
  student          runs/students/<mode>_p<k>_s<s>   + runs/eval/cells/<mode>_p<k>__s<s>__*
  test results     runs/eval/cells/<method>__s<seed>__<profile>.csv
A teacher feeds its clean data, the target data, its students and its eval cells. zmain STOPS if
something is older than what it was built from and lists what to delete.
"""
import os
import subprocess
import sys
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import config as C
from common import baseline_name, oracle_name, run_path, student_name, teacher_name

# ============================== SWITCHES (True = run, already-finished parts are skipped) ======
RUN_TEACHER = True            # contrastive pre-training + PPO on clean observations, seeds C.SEEDS
RUN_TEACHER_NOCL = False      # ablation: the same PPO without contrastive pre-training
RUN_BASELINE = True           # PPO-S on corrupted profile 0, seeds C.SEEDS
RUN_ORACLE = False            # optional upper bound: PPO-S trained on each student profile
RUN_DATASETS = True           # unpaired clean / target streams for the students
RUN_STUDENTS = True           # zero-shot students, one per profile in C.PROFILES_STUDENT and seed
RUN_REAL_STUDENTS = False     # students on the real bags (runs/data/target_real, from real/bags_to_chunks.py)
RUN_DIAG = True               # sim check of the label-free checkpoint score (DIAG_SEEDS only)
RUN_EVAL = True               # fair_eval.py on every finished model

STUDENT_MODES = ["cgan_kl_mt", "gan_kl"]   # proposed + the first gan_v1 loss (GAN + KL) for comparison.
                                           # more ablations: "cgan_kl" (no mean teacher), "kl_mt" (no GAN)
STUDENT_TEACHER = "teacher"   # "teacher_nocl" = whole student pipeline from the no-contrastive teacher
STUDENT_DIAG = True           # keep snapshots for RUN_DIAG (must be on BEFORE the students train)
DIAG_SEEDS = [0]              # seeds whose students get snapshots (each costs ~11 x 40 test episodes)
ORACLE_PROFILES = list(C.PROFILES_STUDENT)
# ==============================================================================================

PY = sys.executable
HERE = C.HERE


def run(label, folder, args, done_file="DONE"):
    if os.path.exists(os.path.join(folder, done_file)):
        print(f"[skip] {label}: done (to redo: rm -r {os.path.relpath(folder, HERE)})", flush=True)
        return
    print(f"\n===== {label} =====", flush=True)
    subprocess.run([PY] + args, cwd=HERE, check=True)


def mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else None


def check_stale():
    """Stop if a product is older than one of its inputs (an input was redone without its products)."""
    problems = []

    def older(product, source, fix):
        p, s = mtime(product), mtime(source)
        if p and s and p < s:
            problems.append(f"{os.path.relpath(product, HERE)} is older than {os.path.relpath(source, HERE)}"
                            f"\n      -> rm -r {fix}")

    v = STUDENT_TEACHER
    sfx = "" if v == "teacher" else f"_{v}"
    for s in C.SEEDS:
        tz = os.path.join(run_path("teacher", teacher_name(v, s)), "best.zip")
        older(os.path.join(run_path("data", f"clean_s{s}{sfx}"), "DONE"), tz, f"runs/data/clean_s{s}{sfx}")
        for k in C.PROFILES_STUDENT:
            older(os.path.join(run_path("data", f"target_p{k}{sfx}"), "DONE"), tz, f"runs/data/target_p{k}{sfx}")
            for m in C.STUDENT_MODES:
                sd = run_path("students", student_name(m, k, s, v))
                for src in (tz, os.path.join(run_path("data", f"clean_s{s}{sfx}"), "DONE"),
                            os.path.join(run_path("data", f"target_p{k}{sfx}"), "DONE")):
                    older(os.path.join(sd, "DONE"), src, os.path.relpath(sd, HERE))
        for m in C.STUDENT_MODES:
            sd = run_path("students", student_name(m, "real", s, v))
            for src in (tz, os.path.join(run_path("data", f"clean_s{s}{sfx}"), "DONE"),
                        os.path.join(run_path("data", "target_real"), "DONE")):
                older(os.path.join(sd, "DONE"), src, os.path.relpath(sd, HERE))
    cells = os.path.join(C.RUNS, "eval", "cells")
    if os.path.isdir(cells):
        for f in os.listdir(cells):
            if not f.endswith(".csv"):
                continue
            method, seed, _ = f[:-4].split("__")
            s = int(seed[1:])
            if method in ("teacher", "teacher_nocl"):
                src = os.path.join(run_path("teacher", f"{method}_s{s}"), "best.zip")
            elif method.startswith("ppo_s_p"):
                src = os.path.join(run_path("baseline", baseline_name(s)), "best.zip")
            elif method.startswith("oracle_p"):
                src = os.path.join(run_path("oracle", f"{method}_s{s}"), "best.zip")
            else:
                last = method.endswith("_last")
                base = method[:-5] if last else method
                head, _, tail = base.partition("_from_")
                folder = f"{head}_s{s}" + (f"_from_{tail}" if tail else "")
                src = os.path.join(run_path("students", folder), "last.pt" if last else "best.pt")
            older(os.path.join(cells, f), src, f"runs/eval/cells/{f}")
    if problems:
        print("\n[STOP] stale results found. Delete these first, then start zmain again:")
        for p in problems:
            print("  *", p)
        sys.exit(1)


def main():
    os.makedirs(C.RUNS, exist_ok=True)
    C.STUDENT_MODES = tuple(STUDENT_MODES)  # used by check_stale
    check_stale()
    for s in C.SEEDS:
        if RUN_TEACHER:
            t = run_path("teacher", teacher_name("teacher", s))
            run(f"teacher s{s}: contrastive pre-training", t, ["pretrain_contrastive.py", "--seed", str(s)],
                done_file="contrastive_encoder.pt")
            run(f"teacher s{s}: PPO on clean observations", t, ["train_ppo.py", "--kind", "teacher", "--seed", str(s)])
        if RUN_TEACHER_NOCL:
            run(f"teacher_nocl s{s}: PPO without contrastive", run_path("teacher", teacher_name("teacher_nocl", s)),
                ["train_ppo.py", "--kind", "teacher_nocl", "--seed", str(s)])
        if RUN_BASELINE:
            run(f"PPO-S baseline s{s} (profile {C.BASELINE_PROFILE})", run_path("baseline", baseline_name(s)),
                ["train_ppo.py", "--kind", "baseline", "--seed", str(s)])
        if RUN_ORACLE:
            for k in ORACLE_PROFILES:
                run(f"oracle PPO-S profile {k} s{s}", run_path("oracle", oracle_name(k, s)),
                    ["train_ppo.py", "--kind", "oracle", "--profile", str(k), "--seed", str(s)])

    v = STUDENT_TEACHER
    sfx = "" if v == "teacher" else f"_{v}"
    if RUN_DATASETS:
        for s in C.SEEDS:
            run(f"clean stream s{s}", run_path("data", f"clean_s{s}{sfx}"),
                ["collect_dataset.py", "--stream", "clean", "--seed", str(s), "--teacher", v])
        for k in C.PROFILES_STUDENT:
            run(f"target stream profile {k}", run_path("data", f"target_p{k}{sfx}"),
                ["collect_dataset.py", "--stream", "target", "--profile", str(k), "--teacher", v])
    if RUN_STUDENTS:
        for s in C.SEEDS:
            for k in C.PROFILES_STUDENT:
                for m in STUDENT_MODES:
                    run(f"student {m} profile {k} s{s}", run_path("students", student_name(m, k, s, v)),
                        ["train_student.py", "--mode", m, "--profile", str(k), "--seed", str(s), "--teacher", v]
                        + (["--diag"] if STUDENT_DIAG and s in DIAG_SEEDS else []))
    if RUN_REAL_STUDENTS:
        if not os.path.exists(os.path.join(run_path("data", "target_real"), "DONE")):
            sys.exit("[STOP] RUN_REAL_STUDENTS: runs/data/target_real is missing. Run real/bags_to_chunks.py "
                     "on the bags first (or unzip target_real.zip into runs/data/).")
        for s in C.SEEDS:
            for m in STUDENT_MODES:
                run(f"real student {m} s{s}", run_path("students", student_name(m, "real", s, v)),
                    ["train_student.py", "--mode", m, "--profile", "real", "--seed", str(s), "--teacher", v])
    if RUN_DIAG:
        print("\n===== sim check of the checkpoint score =====", flush=True)
        subprocess.run([PY, "diag_selection.py"], cwd=HERE, check=True)
    if RUN_EVAL:
        print("\n===== fair evaluation =====", flush=True)
        subprocess.run([PY, "fair_eval.py"], cwd=HERE, check=True)
    print("\nDONE. Results: runs/eval/summary.csv, comparisons.csv, episodes.csv, fair_eval.png")


if __name__ == "__main__":
    main()
