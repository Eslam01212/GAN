#!/usr/bin/env python3
import subprocess, sys
PY = sys.executable

for f in [
    #"pretrain_teacher_contrastive_depth.py",
    #"ppo_frozen_teacher_encoder_depth.py",
    #"make_alignment_dataset_policy_kl.py",
    "train_alignment_student_teacher_init_frozen_fuse_policy_kl.py",
    "ppo_student_zeroshot_teacher_heads_profile3.py",
]:
    subprocess.run([PY, f], check=True)

print("\n✅ FULL PIPELINE DONE")
