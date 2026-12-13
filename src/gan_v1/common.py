"""Helpers shared by every stage that do NOT need ROS (so the offline student code runs anywhere)."""
import json
import os
import random

import numpy as np
import torch
from stable_baselines3 import PPO

import config as C
from nets_student import MultiModalExtractor


# ----------------------------------------------------------------------------- reproducibility
def seed_all(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True, warn_only=True)


def student_device():
    d = C.DEVICE_STUDENT
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(d)


# ----------------------------------------------------------------------------- names and folders
def teacher_name(variant, seed):          # variant: teacher | teacher_nocl
    return f"{variant}_s{seed}"


def baseline_name(seed):
    return f"baseline_p{C.BASELINE_PROFILE}_s{seed}"


def oracle_name(profile, seed):
    return f"oracle_p{profile}_s{seed}"


def student_name(mode, profile, seed, teacher_variant="teacher"):
    suffix = "" if teacher_variant == "teacher" else f"_from_{teacher_variant}"
    return f"{mode}_p{profile}_s{seed}{suffix}"


def ppo_group(name):
    if name.startswith("teacher"):
        return "teacher"
    return "baseline" if name.startswith("baseline") else "oracle"


def run_path(group, name):
    return os.path.join(C.RUNS, group, name)


def is_done(path):
    return os.path.exists(os.path.join(path, "DONE"))


def mark_done(path, info):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "DONE"), "w") as f:
        json.dump(info, f, indent=2)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- PPO model helpers
def policy_kwargs():
    return dict(features_extractor_class=MultiModalExtractor,
                features_extractor_kwargs=dict(features_dim=C.Z_DIM), net_arch=C.NET_ARCH)


class PPOEncoderLR(PPO):
    """PPO whose optimizer has two groups: encoder (own lr) and heads (scheduled lr)."""
    enc_lr = None

    def _update_learning_rate(self, optimizers):
        lr = float(self.lr_schedule(self._current_progress_remaining))
        self.logger.record("train/learning_rate", lr)
        if not isinstance(optimizers, list):
            optimizers = [optimizers]
        for opt in optimizers:
            for g in opt.param_groups:
                g["lr"] = self.enc_lr if g.get("enc", False) else lr


def extractors(model):
    seen, out = set(), []
    for n in ("features_extractor", "pi_features_extractor", "vf_features_extractor"):
        e = getattr(model.policy, n, None)
        if isinstance(e, MultiModalExtractor) and id(e) not in seen:
            seen.add(id(e))
            out.append(e)
    if not out:
        raise RuntimeError("MultiModalExtractor not found in the PPO policy")
    return out


def setup_optimizer(model, enc_lr, head_lr=C.PPO_HEAD_LR):
    enc = [p for e in extractors(model) for p in e.parameters()]
    ids = {id(p) for p in enc}
    heads = [p for p in model.policy.parameters() if id(p) not in ids]
    model.enc_lr = enc_lr
    model.policy.optimizer = torch.optim.Adam(
        [{"params": heads, "lr": head_lr, "enc": False},
         {"params": enc, "lr": enc_lr, "enc": True}], eps=1e-5)


def save_ppo(model, path):
    """Save so that plain PPO.load() works anywhere (one-group optimizer in the zip)."""
    opt = model.policy.optimizer
    model.policy.optimizer = torch.optim.Adam(model.policy.parameters(), lr=C.PPO_HEAD_LR, eps=1e-5)
    try:
        tmp = path[:-4] + "_tmp.zip"
        model.save(tmp)
        os.replace(tmp, path)
    finally:
        model.policy.optimizer = opt


def load_encoder_into(model, encoder_state):
    """Load a contrastive-pretrained MultiModalExtractor state into every policy extractor."""
    for e in extractors(model):
        e.load_state_dict(encoder_state, strict=True)


def load_student_into(model, student_state):
    """Replace the teacher encoder (StudentFusion) with a student one; freeze everything."""
    for e in extractors(model):
        e.student.load_state_dict(student_state, strict=True)
    model.policy.eval()
    for p in model.policy.parameters():
        p.requires_grad_(False)


def teacher_zip(variant, seed):
    return os.path.join(run_path("teacher", teacher_name(variant, seed)), "best.zip")


# ----------------------------------------------------------------------------- hindsight goals
def hindsight_goal_feats(x, y, yaw, horizon, dist_norm=10.0):
    """Goal features for a recording with no goal (a bag, or a sim stream that must look like one).
    For frame i the goal is the robot's own position `horizon` frames later (or the last frame of the
    episode). Returns (N, 2): [2*min(d/dist_norm, 1) - 1, psi/pi], the same scaling as prop[0:2]."""
    x, y, yaw = (np.asarray(v, np.float64) for v in (x, y, yaw))
    j = np.minimum(np.arange(len(x)) + int(horizon), len(x) - 1)
    dx, dy = x[j] - x, y[j] - y
    d = np.hypot(dx, dy)
    psi = (np.arctan2(dy, dx) - yaw + np.pi) % (2 * np.pi) - np.pi
    psi[d < 1e-6] = 0.0
    return np.stack([2.0 * np.minimum(d / dist_norm, 1.0) - 1.0, psi / np.pi], 1).astype(np.float32)
