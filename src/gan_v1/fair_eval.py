#!/usr/bin/env python3
"""Fair test of every finished model on every corruption profile.

    python3 fair_eval.py            # run missing cells, then aggregate
    python3 fair_eval.py --aggregate-only
    MAP=map2 python3 fair_eval.py   # Gazebo running world map2: new test goals, results in runs/eval_map2/

On each profile p (config.EVAL_PROFILES):
  teacher        PPO teacher trained on CLEAN observations, deployed as is (no adaptation)
  teacher_nocl   same without contrastive pre-training (if trained)
  ppo_s_p0       PPO-S trained with RL on corrupted profile 0, deployed on p (cross-corruption)
  oracle_p<p>    PPO-S trained with RL on profile p itself (optional upper bound, profile p only)
  <mode>_p<p>    our zero-shot student trained from UNPAIRED profile-p data (profile p only),
                 encoder = best.pt chosen by the label-free score; heads = its teacher's (frozen)

Every model meets the same N_TEST goals (TEST goal set, never used for any choice) with the same
reset seeds, so start pose and the episode's corruption parameters are identical across methods.
Outputs in runs/eval/:
  cells/<method>__s<seed>__<profile>.csv  one row per episode (a finished cell is never re-run)
  episodes.csv     all episodes
  summary.csv      per method x profile: success (Wilson 95% CI), per-seed mean/SD, failure modes
  comparisons.csv  paired comparisons on the same (seed, goal): success difference with a goal-level
                   bootstrap 95% CI, exact McNemar p, Holm-adjusted p over the primary comparisons
  fair_eval.png    success per profile
"""
import argparse
import csv
import glob
import os
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import numpy as np

import config as C
from common import read_json, run_path, teacher_zip
from stats import holm, mcnemar_exact, paired_bootstrap, wilson

EVAL = os.path.join(C.RUNS, "eval" if C.MAP == "map1" else f"eval_{C.MAP}")
CELLS = os.path.join(EVAL, "cells")
METRICS = ("success", "collision", "tilt", "timeout", "steps", "path_len", "final_dist")


def plabel(p):
    return "clean" if p is None else f"p{p}"


def discover():
    """(method, seed, profile, spec) for every finished run of a seed in config.SEEDS."""
    jobs = []
    test_p = list(C.EVAL_PROFILES) + ([None] if C.EVAL_CLEAN else [])
    for s in C.SEEDS:
        for variant in ("teacher", "teacher_nocl"):
            f = run_path("teacher", f"{variant}_s{s}")
            if os.path.exists(os.path.join(f, "DONE")):
                jobs += [(variant, s, p, ("ppo", os.path.join(f, "best.zip"))) for p in test_p]
        f = run_path("baseline", f"baseline_p{C.BASELINE_PROFILE}_s{s}")
        if os.path.exists(os.path.join(f, "DONE")):
            jobs += [(f"ppo_s_p{C.BASELINE_PROFILE}", s, p, ("ppo", os.path.join(f, "best.zip"))) for p in test_p]
        for f in sorted(glob.glob(run_path("oracle", f"oracle_p*_s{s}"))):
            info = read_json(os.path.join(f, "DONE"))
            if info:
                jobs.append((f"oracle_p{info['profile']}", s, info["profile"], ("ppo", os.path.join(f, "best.zip"))))
    for f in sorted(glob.glob(run_path("students", "*"))):
        info = read_json(os.path.join(f, "DONE"))
        if not info or info["seed"] not in C.SEEDS or info["profile"] == "real":   # real students: tested on the robot
            continue
        k, s = info["profile"], info["seed"]
        base = f"{info['mode']}_p{k}" + ("" if info["teacher"] == "teacher" else f"_from_{info['teacher']}")
        profiles = test_p if C.EVAL_STUDENT_CROSS else [k]
        tz = teacher_zip(info["teacher"], s)
        ckpts = [("", "best.pt")] + ([("_last", "last.pt")] if C.EVAL_STUDENT_LAST else [])
        for tag, ck in ckpts:
            jobs += [(base + tag, s, p, ("student", tz, os.path.join(f, ck))) for p in profiles]
    return jobs


def cell_path(method, seed, p):
    return os.path.join(CELLS, f"{method}__s{seed}__{plabel(p)}.csv")


def run_cells(jobs):
    todo = [j for j in jobs if not os.path.exists(cell_path(j[0], j[1], j[2]))]
    print(f"[fair_eval] {len(jobs)} cells, {len(jobs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        return
    import torch
    from stable_baselines3 import PPO
    from common import load_student_into
    from sim import goals, make_env, policy_act, reset_seed, run_episode, set_profile
    env = make_env(None)
    try:
        test_goals = goals(env, "test")
        for method, seed, p, spec in todo:
            model = PPO.load(spec[1], device=C.DEVICE_PPO, print_system_info=False)
            if spec[0] == "student":
                load_student_into(model, torch.load(spec[2], map_location=C.DEVICE_PPO,
                                                    weights_only=False)["state_dict"])
            set_profile(env, p)
            act = policy_act(model)
            rows = []
            for i, g in enumerate(test_goals):
                r = run_episode(act, env, g, reset_seed("test", i))
                rows.append(dict(method=method, seed=seed, profile=plabel(p), goal=i, **r))
            tmp = cell_path(method, seed, p) + ".tmp"
            write_csv(tmp, rows)
            os.replace(tmp, cell_path(method, seed, p))
            print(f"[cell] {method} s{seed} {plabel(p)}: success {np.mean([r['success'] for r in rows]):.2f}",
                  flush=True)
    finally:
        env.close()


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_episodes():
    rows = []
    for f in sorted(glob.glob(os.path.join(CELLS, "*.csv"))):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                r["seed"], r["goal"] = int(r["seed"]), int(r["goal"])
                for m in METRICS:
                    r[m] = float(r[m])
                rows.append(r)
    return rows


def summarize(rows):
    out = []
    keys = sorted({(r["method"], r["profile"]) for r in rows})
    for method, prof in keys:
        rs = [r for r in rows if r["method"] == method and r["profile"] == prof]
        seeds = sorted({r["seed"] for r in rs})
        per_seed = [np.mean([r["success"] for r in rs if r["seed"] == s]) for s in seeds]
        k, n = int(sum(r["success"] for r in rs)), len(rs)
        lo, hi = wilson(k, n)
        ok = [r for r in rs if r["success"]]
        out.append(dict(
            method=method, profile=prof, seeds=len(seeds), episodes=n,
            success=round(k / n, 3), success_ci95_low=round(lo, 3), success_ci95_high=round(hi, 3),
            seed_mean=round(float(np.mean(per_seed)), 3), seed_sd=round(float(np.std(per_seed, ddof=1)), 3)
            if len(per_seed) > 1 else "", per_seed=" ".join(f"s{s}:{v:.2f}" for s, v in zip(seeds, per_seed)),
            collision=round(np.mean([r["collision"] for r in rs]), 3),
            tilt=round(np.mean([r["tilt"] for r in rs]), 3),
            timeout=round(np.mean([r["timeout"] for r in rs]), 3),
            steps_success=round(float(np.mean([r["steps"] for r in ok])), 1) if ok else "",
            path_len_success=round(float(np.mean([r["path_len"] for r in ok])), 2) if ok else ""))
    return out


def compare(rows, a, b, prof):
    A = {(r["seed"], r["goal"]): r["success"] for r in rows if r["method"] == a and r["profile"] == prof}
    B = {(r["seed"], r["goal"]): r["success"] for r in rows if r["method"] == b and r["profile"] == prof}
    keys = sorted(set(A) & set(B))
    if not keys:
        return None
    xa, xb = [A[k] for k in keys], [B[k] for k in keys]
    d, lo, hi = paired_bootstrap(xa, xb, [k[1] for k in keys])
    p, n01, n10 = mcnemar_exact(xa, xb)
    return dict(profile=prof, method_a=a, method_b=b, pairs=len(keys),
                success_a=round(np.mean(xa), 3), success_b=round(np.mean(xb), 3),
                diff=round(d, 3), diff_ci95_low=round(lo, 3), diff_ci95_high=round(hi, 3),
                a_only_wins=n10, b_only_wins=n01, mcnemar_p=round(p, 4))


def comparisons(rows):
    out = []
    base = f"ppo_s_p{C.BASELINE_PROFILE}"
    methods = {(r["method"], r["profile"]) for r in rows}
    for prof in sorted({r["profile"] for r in rows}):
        here = sorted(m for m, p in methods if p == prof)
        pairs = []
        if "teacher" in here and base in here:
            pairs.append(("teacher", base, 0))
        if "teacher" in here and "teacher_nocl" in here:
            pairs.append(("teacher", "teacher_nocl", 0))
        for m in here:
            if not any(m.startswith(f"{mode}_p") for mode in C.STUDENT_MODES):
                continue
            primary = int(m == f"{C.PROPOSED_MODE}_{prof}")
            for ref in (base, "teacher", f"oracle_{prof}"):
                if ref in here:
                    pairs.append((m, ref, primary if ref == base else 0))
            if m.endswith("_last") and m[:-5] in here:
                pairs.append((m[:-5], m, 0))
        for other in C.STUDENT_MODES:                          # proposed vs each ablation
            a, b = f"{C.PROPOSED_MODE}_{prof}", f"{other}_{prof}"
            if other != C.PROPOSED_MODE and a in here and b in here:
                pairs.append((a, b, 0))
        for a, b, primary in pairs:
            c = compare(rows, a, b, prof)
            if c:
                c["primary"] = primary
                out.append(c)
    prim = [i for i, c in enumerate(out) if c["primary"]]
    adj = holm([out[i]["mcnemar_p"] for i in prim]) if prim else []
    for c in out:
        c["holm_p"] = ""
    for i, v in zip(prim, adj):
        out[i]["holm_p"] = round(float(v), 4)
    return out


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    profs = [plabel(p) for p in C.EVAL_PROFILES] + (["clean"] if C.EVAL_CLEAN else [])
    base = f"ppo_s_p{C.BASELINE_PROFILE}"
    order = ["teacher", "teacher_nocl", base, "oracle"] + \
        [m for m in reversed(C.STUDENT_MODES) if m != C.PROPOSED_MODE] + [C.PROPOSED_MODE]
    part = {"gan": "GAN", "cgan": "cond. GAN", "kl": "KL", "mt": "mean teacher"}
    labels = {"teacher": "Teacher (clean, no adaptation)", "teacher_nocl": "Teacher w/o contrastive",
              base: f"PPO-S (trained p{C.BASELINE_PROFILE})", "oracle": "PPO-S (trained on test profile)"}
    for m in C.STUDENT_MODES:
        labels[m] = "Student " + " + ".join(part[x] for x in m.split("_")) + \
            (" (ours)" if m == C.PROPOSED_MODE else "")

    def find(group, prof):
        name = group if group in ("teacher", "teacher_nocl", base) else f"{group}_{prof}"
        return next((s for s in summary if s["method"] == name and s["profile"] == prof), None)

    groups = [g for g in order if any(find(g, p) for p in profs)]
    if not groups:
        return
    w = 0.8 / len(groups)
    fig, ax = plt.subplots(figsize=(1.9 * len(profs) + 3, 4.8))
    for gi, g in enumerate(groups):
        xs, ys, el, eh = [], [], [], []
        for pi, p in enumerate(profs):
            s = find(g, p)
            if s:
                xs.append(pi - 0.4 + w * (gi + 0.5))
                ys.append(100 * s["success"])
                el.append(100 * (s["success"] - s["success_ci95_low"]))
                eh.append(100 * (s["success_ci95_high"] - s["success"]))
        ax.bar(xs, ys, w * 0.92, yerr=[el, eh], capsize=2, label=labels[g])
    ax.set_xticks(range(len(profs)), [p.replace("p", "Profile ") for p in profs])
    ax.set_ylabel("Success rate (%)  [95% Wilson CI]")
    ax.set_ylim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(os.path.join(EVAL, "fair_eval.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(CELLS, exist_ok=True)
    if not a.aggregate_only:
        run_cells(discover())
    rows = load_episodes()
    if not rows:
        print("[fair_eval] no finished cells yet")
        return
    write_csv(os.path.join(EVAL, "episodes.csv"), rows)
    summary = summarize(rows)
    write_csv(os.path.join(EVAL, "summary.csv"), summary)
    comps = comparisons(rows)
    if comps:
        write_csv(os.path.join(EVAL, "comparisons.csv"), comps)
    plot(summary)
    for s in summary:
        print(f"{s['profile']:>5} {s['method']:<22} success {s['success']:.3f} "
              f"[{s['success_ci95_low']:.3f}, {s['success_ci95_high']:.3f}]  seeds {s['per_seed']}")
    print(f"[fair_eval] wrote {EVAL}/summary.csv, comparisons.csv, episodes.csv, fair_eval.png")


if __name__ == "__main__":
    main()
