#!/usr/bin/env python3
import glob
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from stable_baselines3 import PPO

from nets_student import StudentFusion, MultiModalExtractor

TMP = "./_align_tmp"
OUT = "./student_fusion.pt"
CKPT_DIR = "./student_checkpoints"
SAVE_EVERY = 10
TEACHER = "../simreal2/models/PPO_teacher.zip"
EPOCHS = 100
BATCH = 2048
LR = 1e-4
LR_d = 1e-5
TAU = 0.1
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Disc(nn.Module):
    def __init__(self, zdim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(zdim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, z):
        return self.net(z)


def load_chunk(i):
    load = lambda k: np.load(f"{TMP}/{k}_{i:05d}.npy")
    return [load(k) for k in ["d0", "l0", "p0", "d1", "l1", "p1", "z0", "z1", "cd", "cl", "cp"]]


def nce(z0, z1):
    z0 = F.normalize(z0, dim=1)
    z1 = F.normalize(z1, dim=1)

    logits = z0 @ z1.T / TAU
    y = torch.arange(z0.size(0), device=DEVICE)

    loss = 0.5 * (
        F.cross_entropy(logits, y) +
        F.cross_entropy(logits.T, y)
    )
    return loss


def main():
    chunks = len(glob.glob(f"{TMP}/l0_*.npy"))
    assert chunks > 0, f"No alignment dataset found in {TMP}"

    _, l0, p0, _, _, _, z0, _, _, _, _ = load_chunk(0)

    student = StudentFusion(
        z_dim=z0.shape[1],
        feat_dim=32,
        lidar_size=l0.shape[1],
        prop_size=p0.shape[1],
    ).to(DEVICE)

    teacher=PPO.load(TEACHER,device=DEVICE,print_system_info=False)
    for name in ["features_extractor","pi_features_extractor","vf_features_extractor"]:
        ext=getattr(teacher.policy,name,None)
        if isinstance(ext,MultiModalExtractor):
            student.load_state_dict(ext.student.state_dict(),strict=True); break
    else: raise RuntimeError("Teacher encoder not found")
    teacher.policy.eval()
    for p in teacher.policy.parameters():
        p.requires_grad_(False)
    print("[student initialized from teacher encoder; teacher policy frozen]")

    for p in student.fuse.parameters():
        p.requires_grad = False
    student.fuse.eval()
    print("[teacher fusion mapping frozen; depth_cnn + lidar_mlp + prop_mlp trainable]")

    disc = Disc(z0.shape[1]).to(DEVICE)

    opt_s = torch.optim.Adam(
        [p for p in student.parameters() if p.requires_grad], lr=LR
    )
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR_d)
    bce = nn.BCEWithLogitsLoss()

    os.makedirs(CKPT_DIR, exist_ok=True)
    # Only clear checkpoints from this previous run, not other model files.
    for old in glob.glob(f"{CKPT_DIR}/student_fusion_ep*.pt"):
        os.remove(old)

    def save_student(epoch):
        path = f"{CKPT_DIR}/student_fusion_ep{epoch:03d}.pt"
        torch.save({"z_dim": z0.shape[1], "feat_dim": 32,
                    "state_dict": student.state_dict(), "epoch": epoch}, path)
        print(f"[checkpoint] {path}")

    save_student(0)  # Untrained Student (Teacher initialization) baseline.

    for ep in range(1, EPOCHS + 1):
        total_s = 0.0
        total_d = 0.0
        total_temp = 0.0
        total_adv = 0.0
        total_kl = 0.0
        total_d_correct = 0
        total_d_count = 0
        num = 0

        for ci in range(chunks):
            arrays = [torch.from_numpy(x).float() for x in load_chunk(ci)]
            loader = DataLoader(
                TensorDataset(*arrays),
                batch_size=BATCH,
                shuffle=True,
                drop_last=False,
            )

            for d0, l0, p0, d1, l1, p1, zt0, zt1, cd, cl, cp in loader:
                d0, l0, p0, d1, l1, p1, zt0, zt1, cd, cl, cp = [
                    x.to(DEVICE) for x in [d0, l0, p0, d1, l1, p1, zt0, zt1, cd, cl, cp]
                ]
                bs = l0.size(0)

                zs0 = student(d0, l0, p0)[0]
                zs1 = student(d1, l1, p1)[0]

                # 1) Train discriminator:
                # clean teacher latent = 1, corrupted student latent = 0
                real = torch.cat([zt0, zt1], dim=0)
                fake = torch.cat([zs0.detach(), zs1.detach()], dim=0)

                x = torch.cat([real, fake], dim=0)
                y = torch.cat([
                    torch.ones(real.size(0), 1, device=DEVICE),
                    torch.zeros(fake.size(0), 1, device=DEVICE),
                ], dim=0)

                logits_d = disc(x)
                loss_d = bce(logits_d, y)
                total_d_correct += ((torch.sigmoid(logits_d) >= 0.5) == (y >= 0.5)).sum().item()
                total_d_count += y.numel()
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()

                # 2) Train student:
                # keep temporal structure + fool discriminator
                loss_temp = nce(zs0, zs1)

                fake_for_student = torch.cat([zs0, zs1], dim=0)
                loss_adv = bce(
                    disc(fake_for_student),
                    torch.ones(fake_for_student.size(0), 1, device=DEVICE),
                )

                # Same clean simulation observations, no clean-corrupted pairing:
                clean = {"depth": cd, "lidar": cl, "prop": cp}
                with torch.no_grad():
                    dist_t = teacher.policy.get_distribution(clean).distribution
                z_clean_s = student(cd, cl, cp)[0]
                latent_s = teacher.policy.mlp_extractor.forward_actor(z_clean_s)
                dist_s = teacher.policy._get_action_dist_from_latent(latent_s).distribution
                loss_kl = torch.distributions.kl_divergence(dist_t, dist_s).sum(-1).mean()

                loss_s = .01 * loss_temp + .1 * loss_adv + 0.0 * loss_kl

                opt_s.zero_grad(set_to_none=True)
                loss_s.backward()
                opt_s.step()

                total_s += loss_s.item() * bs
                total_d += loss_d.item() * bs
                total_temp += loss_temp.item() * bs
                total_adv += loss_adv.item() * bs
                total_kl += loss_kl.item() * bs
                num += bs

        print(
            f"[ep {ep:03d}] "
            f"student={total_s/max(1,num):.4f} "
            f"temp={total_temp/max(1,num):.4f} "
            f"adv={total_adv/max(1,num):.4f} "
            f"kl={total_kl/max(1,num):.4f} "
            f"disc={total_d/max(1,num):.4f} "
            f"disc_acc={total_d_correct/max(1,total_d_count):.4f}"
        )

        if ep % SAVE_EVERY == 0 or ep == EPOCHS:
            save_student(ep)

    print("[done] checkpoints:", CKPT_DIR)


if __name__ == "__main__":
    main()
