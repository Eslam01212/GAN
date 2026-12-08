"""Statistics used by fair_eval.py (no ROS, no torch)."""
import math

import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p for paired binary outcomes a, b (same episodes)."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n, k = n01 + n10, min(n01, n10)
    if n == 0:
        return 1.0, n01, n10
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return p, n01, n10


def paired_bootstrap(a, b, goals, n_boot=10_000, seed=0):
    """95% CI of mean(a) - mean(b), resampling GOALS (the shared unit) with replacement.
    a, b: outcomes aligned row by row; goals: goal index of each row (several seeds per goal)."""
    a, b, goals = np.asarray(a, float), np.asarray(b, float), np.asarray(goals)
    ug = np.unique(goals)
    diff_by_goal = np.array([np.mean(a[goals == g] - b[goals == g]) for g in ug])
    rng = np.random.RandomState(seed)
    idx = rng.randint(len(ug), size=(n_boot, len(ug)))
    boots = diff_by_goal[idx].mean(1)
    return float(diff_by_goal.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, same order as the input."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj
