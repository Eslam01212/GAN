#!/usr/bin/env python3
"""Train one zero-shot student from unpaired data: adversarial latent alignment + Policy KL + mean teacher.

    python3 train_student.py --mode cgan_kl_mt --profile 1 --seed 0   # proposed
    python3 train_student.py --mode gan_kl     --profile 1 --seed 0   # first gan_v1 version (ablation)
    python3 train_student.py --mode cgan_kl_mt --profile real --seed 0   # real bags: runs/data/target_real
    other ablations: cgan_kl (no mean teacher), kl_mt (no GAN), gan, kl
    add --diag to also keep a snapshot every DIAG_EVERY epochs for the optional sim check

Inputs (never paired):  runs/data/target_p<k>  corrupted frames (bag-like, own episodes)
                        runs/data/clean_s<seed> clean frames of teacher <seed>
Student = teacher encoder copy (StudentFusion); the teacher (encoder + PPO heads) stays frozen.
Mode parts (joined by "_"), on two independently drawn batches per step:
  gan  : D: BCE(D(z_T(clean)), 0.9) + BCE(D(z_S(target)), 0); student: w_adv(epoch) * BCE(D(z_S(target)), 1)
  cgan : the same, D(z, c) also gets c = hindsight goal features (d, psi) of each frame (the robot's
         position HINDSIGHT_S later; bags have no goal), so latents are compared in similar situations
  kl   : W_KL * KL( pi_T(.|clean) || pi_heads(.|z_S(clean)) )                 anti-drift on clean frames
  mt   : W_MT * KL( pi_heads(.|z_EMA(target)) || pi_heads(.|z_S(aug(target))) ) per-frame signal on target
  [USE_NCE] W_NCE * InfoNCE(z_S(target_t), z_S(target_t+1))                  off by default

Checkpoint choice WITHOUT any rollout or label from the target domain (so it carries over to real
bags unchanged). After every epoch, on the HELD-OUT episodes of both streams:
  score = MMD2(z_S(target_val), z_T(clean_val)) / max(MMD2 at epoch 0, noise floor)  +  KL_val / SEL_KL_TOL
Candidates: epochs >= SEL_MIN_EPOCH (epoch 0 = the teacher, tested as its own row). Kept: best.pt, last.pt.
"""
import argparse
import csv
import glob
import os
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import PPO

import config as C
from common import (atomic_torch_save, extractors, is_done, mark_done, run_path, seed_all,
                    student_device, student_name, teacher_zip)
from nets_student import StudentFusion

KEYS = ("depth", "lidar", "prop")


# ----------------------------------------------------------------------------- data
def load_stream(folder):
    files = sorted(glob.glob(os.path.join(folder, "chunk_*.npz")))
    files = [f for f in files if not f.endswith("_tmp.npz")]
    if not files or not is_done(folder):
        raise FileNotFoundError(f"{folder} is missing or unfinished: run collect_dataset.py first")
    parts = [dict(np.load(f)) for f in files]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if "c" not in d:
        print(f"[warn] {folder} has no hindsight goals (collected before they were added): the cgan "
              "condition falls back to prop[:, :2]", flush=True)
        d["c"] = d["prop"][:, :2].copy()
    return d


def split(d):
    held = d["ep"] % C.HELDOUT_MOD == 0
    return np.where(~held)[0], np.where(held)[0]


def pairs(d, idx):
    """Consecutive frames (t, t+1) of the same episode, both inside idx."""
    idx = idx[idx + 1 < len(d["ep"])]
    ok = (d["ep"][idx + 1] == d["ep"][idx]) & (d["t"][idx + 1] == d["t"][idx] + 1)
    return idx[ok]


def hindsight_view(o):
    """The same clean frames with prop[:, :2] = hindsight goal (d, psi) = c, i.e. the goal a bag or a target
    frame carries. Used for every latent that is COMPARED with target latents (discriminator, score MMD),
    so both sides see the same kind of goal and the goal channel cannot tell the streams apart. KL keeps the
    true goal, because the teacher's actions depend on it."""
    if "c" not in o:
        return o
    return dict(o, prop=torch.cat([o["c"], o["prop"][:, 2:]], 1))


def batch(d, i, dev):
    out = {k: torch.from_numpy(d[k][i].astype(np.float32)).to(dev) for k in KEYS}
    if "c" in d:                                               # hindsight goal features (discriminator condition)
        out["c"] = torch.from_numpy(d["c"][i].astype(np.float32)).to(dev)
    return out


# ----------------------------------------------------------------------------- losses / metrics
class Disc(nn.Module):
    """D(z) or, conditional, D(z, c) with c = hindsight goal features (d, psi) of each frame (same kind
    of goal in both streams, and the only kind a bag has)."""
    def __init__(self, z, c=0, h=C.D_HIDDEN):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        self.c = c
        self.net = nn.Sequential(sn(nn.Linear(z + c, h)), nn.LeakyReLU(0.2),
                                 sn(nn.Linear(h, h)), nn.LeakyReLU(0.2), sn(nn.Linear(h, 1)))

    def forward(self, z, obs):
        return self.net(torch.cat([z, obs["c"]], 1) if self.c else z)


def disturb(o, g):
    """Generic extra disturbance for the mean-teacher view: Gaussian noise + beam/pixel dropout to max
    range (1.0, as the env does) on depth and LiDAR, noise on the measured prop part. Never uses the
    corruption profiles. The goal features (prop[:, :2]) are left as they are."""
    out = {}
    for k in ("depth", "lidar"):
        x = o[k] + C.MT_NOISE * torch.randn(o[k].shape, generator=g, device=o[k].device)
        drop = torch.rand(o[k].shape, generator=g, device=o[k].device) < C.MT_DROP
        out[k] = torch.where(drop, torch.ones_like(x), x).clamp(-1, 1)
    p = o["prop"].clone()
    p[:, 2:] = (p[:, 2:] + C.MT_NOISE * torch.randn(p[:, 2:].shape, generator=g, device=p.device)).clamp(-1, 1)
    out["prop"] = p
    return out


def parse_mode(mode):
    parts = mode.split("_")
    return dict(adv="gan" in parts or "cgan" in parts, cond="cgan" in parts, kl="kl" in parts, mt="mt" in parts)


def info_nce(z0, z1, tau=C.NCE_TAU):
    z0, z1 = F.normalize(z0, dim=1), F.normalize(z1, dim=1)
    y = torch.arange(z0.size(0), device=z0.device)
    logits = z0 @ z1.T / tau
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def mmd2(x, y, bws):
    """Unbiased squared MMD with a sum of RBF kernels (fixed bandwidths)."""
    def k(a, b):
        d = torch.cdist(a, b).pow(2)
        return sum(torch.exp(-d / (2 * bw * bw)) for bw in bws)
    n, m = len(x), len(y)
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    return float((kxx.sum() - kxx.diag().sum()) / (n * (n - 1))
                 + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1)) - 2 * kxy.mean())


class Teacher:
    """Frozen teacher: encoder z_T(obs) and action distribution from any latent (teacher heads)."""
    def __init__(self, path, dev):
        self.model = PPO.load(path, device=dev, print_system_info=False)
        self.policy = self.model.policy.eval()
        for p in self.policy.parameters():
            p.requires_grad_(False)
        self.enc = extractors(self.model)[0]

    def z(self, obs):
        return self.enc(obs)

    def dist(self, z):
        latent = self.policy.mlp_extractor.forward_actor(z)
        return self.policy._get_action_dist_from_latent(latent).distribution


def kl_tq(teacher, z_t, z_s):
    """KL(pi_T(z_T) || pi_heads(z_S)) summed over the action dims, mean over the batch."""
    with torch.no_grad():
        dt = teacher.dist(z_t)
    ds = teacher.dist(z_s)
    return torch.distributions.kl_divergence(dt, ds).sum(-1).mean()


@torch.no_grad()
def encode(fn, d, idx, dev, bs=512):
    return torch.cat([fn(batch(d, idx[i:i + bs], dev)) for i in range(0, len(idx), bs)])


# ----------------------------------------------------------------------------- main
def profile_arg(v):
    return "real" if v == "real" else int(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=C.STUDENT_MODES, required=True)
    ap.add_argument("--profile", type=profile_arg, required=True, help="1, 2, 3 ... or real (real bags)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--teacher", default="teacher")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--epochs", type=int, default=C.S_EPOCHS)
    a = ap.parse_args()

    name = student_name(a.mode, a.profile, a.seed, a.teacher)
    folder = run_path("students", name)
    if is_done(folder):
        print(f"[skip] {name} is done (delete {folder} to redo)")
        return
    os.makedirs(folder, exist_ok=True)
    pnum = C.REAL_PROFILE_ID if a.profile == "real" else a.profile     # for the random seeds only
    if a.diag and a.profile == "real":
        raise SystemExit("--diag needs the simulator profile; a real-bag student has none")
    seed_all(1000 * a.seed + pnum, threads=4)
    rng = np.random.RandomState(1000 * a.seed + pnum)
    dev = student_device()
    M = parse_mode(a.mode)
    use_adv, use_kl, use_mt = M["adv"], M["kl"], M["mt"]
    g = torch.Generator(device=dev).manual_seed(1000 * a.seed + pnum)

    sfx = "" if a.teacher == "teacher" else f"_{a.teacher}"
    # Real bags do not depend on a teacher (nobody's policy drove them), so one target_real for all.
    tgt = load_stream(run_path("data", "target_real" if a.profile == "real" else f"target_p{a.profile}{sfx}"))
    cln = load_stream(run_path("data", f"clean_s{a.seed}{sfx}"))
    t_tr, t_va = split(tgt)
    c_tr, c_va = split(cln)
    t_pairs = pairs(tgt, t_tr)
    sel_t = rng.choice(t_va, min(C.SEL_N, len(t_va)), replace=False)
    sel_c = rng.choice(c_va, min(C.SEL_N, len(c_va)), replace=False)
    print(f"[{name}] target train pairs {len(t_pairs)}, held-out {len(t_va)} | clean train {len(c_tr)}, "
          f"held-out {len(c_va)} | device {dev}", flush=True)

    teacher = Teacher(teacher_zip(a.teacher, a.seed), dev)
    student = StudentFusion(C.Z_DIM, C.FEAT_DIM, tgt["lidar"].shape[1], tgt["prop"].shape[1]).to(dev)
    student.load_state_dict(teacher.enc.student.state_dict(), strict=True)
    if C.FREEZE_FUSE:
        for p in student.fuse.parameters():
            p.requires_grad_(False)
    zs = lambda o: student(o["depth"], o["lidar"], o["prop"])[0]
    disc = Disc(C.Z_DIM, 2 if M["cond"] else 0).to(dev)
    ema = None
    if use_mt:
        ema = StudentFusion(C.Z_DIM, C.FEAT_DIM, tgt["lidar"].shape[1], tgt["prop"].shape[1]).to(dev)
        ema.load_state_dict(student.state_dict())
        ema.eval()
        for p in ema.parameters():
            p.requires_grad_(False)
        z_ema = lambda o: ema(o["depth"], o["lidar"], o["prop"])[0]
    opt_s = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=C.S_LR)
    opt_d = torch.optim.Adam(disc.parameters(), lr=C.D_LR, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    # fixed reference for the score: teacher latents of the held-out clean frames
    zt_val = encode(teacher.z, cln, sel_c, dev)                    # true goal: KL reference
    zt_val_al = (encode(lambda o: teacher.z(hindsight_view(o)), cln, sel_c, dev)
                 if C.ALIGN_HINDSIGHT else zt_val)                   # alignment reference for the MMD
    with torch.no_grad():
        med = torch.cdist(zt_val_al, zt_val_al).median().clamp_min(1e-3).item()
    bws = [0.5 * med, med, 2 * med]
    a_t_val = teacher.dist(zt_val).mean
    # noise floor of the gap: MMD2 between two random halves of the held-out clean latents
    nrng = np.random.RandomState(7)
    null = []
    for _ in range(5):
        i = nrng.permutation(len(zt_val_al))
        null.append(mmd2(zt_val_al[i[: len(i) // 2]], zt_val_al[i[len(i) // 2:]], bws))
    floor = max(float(np.mean(null) + 2 * np.std(null)), 1e-8)

    state = dict(best=float("inf"), best_epoch=None, mmd0=None, floor=floor)
    hist_path = os.path.join(folder, "history.csv")
    cols = ["epoch", "loss_s", "adv", "kl", "mt", "nce", "loss_d", "d_acc", "w_adv",
            "val_mmd_z", "val_mmd_z_ratio", "val_kl", "val_mmd_action", "score", "new_best"]
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(cols)

    def save(path, epoch, score):
        atomic_torch_save({"state_dict": student.state_dict(), "z_dim": C.Z_DIM, "feat_dim": C.FEAT_DIM,
                           "epoch": epoch, "score": score, "mode": a.mode, "profile": a.profile,
                           "seed": a.seed, "teacher": teacher_zip(a.teacher, a.seed)}, path)

    def evaluate(epoch, logs):
        student.eval()
        with torch.no_grad():
            zs_t = encode(zs, tgt, sel_t, dev)
            zs_c = encode(zs, cln, sel_c, dev)
            m = mmd2(zs_t, zt_val_al, bws)
            kl = float(torch.distributions.kl_divergence(teacher.dist(zt_val), teacher.dist(zs_c)).sum(-1).mean())
            am = mmd2(teacher.dist(zs_t).mean, a_t_val, [0.25, 0.5, 1.0])
        student.train()
        if C.FREEZE_FUSE:
            student.fuse.eval()
        if state["mmd0"] is None:
            state["mmd0"] = m
            print(f"[{name}] epoch-0 gap {m:.5f}, noise floor {floor:.5f}"
                  + ("  (gap below noise: domains look alike in latent space)" if m <= floor else ""), flush=True)
        ratio = m / max(state["mmd0"], floor)
        score = ratio + kl / C.SEL_KL_TOL
        new = epoch >= C.SEL_MIN_EPOCH and score < state["best"]
        if new:
            state["best"], state["best_epoch"] = score, epoch
            save(os.path.join(folder, "best.pt"), epoch, score)
        save(os.path.join(folder, "last.pt"), epoch, score)
        if a.diag and epoch % C.DIAG_EVERY == 0:
            os.makedirs(os.path.join(folder, "diag"), exist_ok=True)
            save(os.path.join(folder, "diag", f"ep{epoch:03d}.pt"), epoch, score)
        row = dict(epoch=epoch, **logs, val_mmd_z=round(m, 6), val_mmd_z_ratio=round(ratio, 4),
                   val_kl=round(kl, 5), val_mmd_action=round(am, 6), score=round(score, 4), new_best=int(new))
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in cols])
        print(f"[ep {epoch:03d}] " + " ".join(f"{k}={v}" for k, v in row.items() if k != "epoch"), flush=True)

    evaluate(0, {})                      # epoch 0 = unadapted teacher encoder (logged, candidate only if SEL_MIN_EPOCH=0)
    steps = max(1, len(t_pairs) // C.S_BATCH)
    student.train()
    if C.FREEZE_FUSE:
        student.fuse.eval()
    for ep in range(1, a.epochs + 1):
        w_adv = C.W_ADV * min(1.0, ep / max(1, C.ADV_WARMUP_EPOCHS)) if use_adv else 0.0
        acc = {k: 0.0 for k in ("loss_s", "adv", "kl", "mt", "nce", "loss_d", "d_acc")}
        perm = rng.permutation(t_pairs)
        for s in range(steps):
            it = perm[s * C.S_BATCH:(s + 1) * C.S_BATCH]
            ic = rng.choice(c_tr, len(it), replace=False)     # independent draw: no pairing
            o0, o1, oc = batch(tgt, it, dev), batch(tgt, it + 1, dev), batch(cln, ic, dev)
            with torch.no_grad():
                zt = teacher.z(oc)                            # true goal: KL target
                zt_al = teacher.z(hindsight_view(oc)) if C.ALIGN_HINDSIGHT else zt   # compared with target
            z0 = zs(o0)

            if use_adv:                                       # 1) discriminator
                lr_, lf_ = disc(zt_al, oc), disc(z0.detach(), o0)
                loss_d = bce(lr_, torch.full_like(lr_, C.D_REAL_LABEL)) + bce(lf_, torch.zeros_like(lf_))
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()
                acc["loss_d"] += loss_d.item()
                acc["d_acc"] += 0.5 * ((lr_ > 0).float().mean() + (lf_ < 0).float().mean()).item()

            loss = torch.zeros((), device=dev)                # 2) student
            if use_adv:
                lf = disc(z0, o0)
                adv = bce(lf, torch.ones_like(lf))
                loss = loss + w_adv * adv
                acc["adv"] += adv.item()
            if use_kl:
                kl = kl_tq(teacher, zt, zs(oc))
                loss = loss + C.W_KL * kl
                acc["kl"] += kl.item()
            if use_mt:                                        # per-frame signal on target frames
                with torch.no_grad():
                    d_ema = teacher.dist(z_ema(o0))
                d_s = teacher.dist(zs(disturb(o0, g)))
                mt = torch.distributions.kl_divergence(d_ema, d_s).sum(-1).mean()
                loss = loss + C.W_MT * mt
                acc["mt"] += mt.item()
            if C.USE_NCE:
                nce = info_nce(z0, zs(o1))
                loss = loss + C.W_NCE * nce
                acc["nce"] += nce.item()
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            if use_mt:
                with torch.no_grad():
                    for pe, ps in zip(ema.parameters(), student.parameters()):
                        pe.mul_(C.MT_EMA).add_(ps.detach(), alpha=1 - C.MT_EMA)
            acc["loss_s"] += loss.item()
        logs = {k: round(v / steps, 5) for k, v in acc.items()}
        logs["w_adv"] = round(w_adv, 3)
        evaluate(ep, logs)

    if state["best_epoch"] is None:                           # fewer epochs than SEL_MIN_EPOCH
        import shutil
        shutil.copy2(os.path.join(folder, "last.pt"), os.path.join(folder, "best.pt"))
        state["best_epoch"], state["best"] = a.epochs, float("nan")
    mark_done(folder, dict(best_epoch=state["best_epoch"], best_score=state["best"], mmd0=state["mmd0"],
                           noise_floor=floor, sel_min_epoch=C.SEL_MIN_EPOCH,
                           align_hindsight=bool(C.ALIGN_HINDSIGHT),
                           mode=a.mode, profile=a.profile, seed=a.seed, teacher=a.teacher,
                           epochs=a.epochs, steps_per_epoch=steps))
    print(f"[done] {name}: best epoch {state['best_epoch']} (score {state['best']:.4f}) -> {folder}/best.pt")


if __name__ == "__main__":
    main()
