#!/usr/bin/env python3
"""PPO training for the Teacher, its no-contrastive ablation, the PPO-S baseline and the optional oracle.
All four use the SAME network (config.NET_ARCH), PPO settings and step budget.

    python3 train_ppo.py --kind teacher      --seed 0   # clean obs, encoder from contrastive_encoder.pt
    python3 train_ppo.py --kind teacher_nocl --seed 0   # clean obs, encoder from scratch (ablation)
    python3 train_ppo.py --kind baseline     --seed 0   # PPO-S on corrupted profile 0
    python3 train_ppo.py --kind oracle --profile 2 --seed 0   # PPO-S on profile 2 (in-domain upper bound)

Checkpoint choice: success on the 40 VALIDATION goals (never the test goals), in the run's own
training domain (clean for teachers, its own profile for PPO-S / oracle). Only best.zip is kept.
A rolling last.zip (+ optimizer) lets a run that hung resume; it is deleted when the run finishes.
"""
import argparse
import csv
import os
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import config as C
from common import (PPOEncoderLR, atomic_torch_save, baseline_name, is_done, load_encoder_into,
                    mark_done, oracle_name, policy_kwargs, read_json, run_path, save_ppo, seed_all,
                    setup_optimizer, teacher_name, write_json)


class Validate(BaseCallback):
    def __init__(self, folder, state):
        super().__init__()
        self.folder, self.state = folder, state

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        k = self.num_timesteps // self.model.n_steps
        if self.num_timesteps >= C.VAL_START_STEPS and k % C.VAL_EVERY_ROLLOUTS == 0:
            self.validate()

    def validate(self):
        from sim import success_rate
        env = self.training_env.envs[0]
        score = success_rate(self.model, env, "val")
        st = self.state
        improved = score > st["best"]
        if improved:
            st["best"], st["best_step"] = score, int(self.num_timesteps)
            save_ppo(self.model, os.path.join(self.folder, "best.zip"))
        save_ppo(self.model, os.path.join(self.folder, "last.zip"))
        atomic_torch_save(self.model.policy.optimizer.state_dict(), os.path.join(self.folder, "last_opt.pt"))
        st["last_step"] = int(self.num_timesteps)
        write_json(os.path.join(self.folder, "state.json"), st)
        with open(os.path.join(self.folder, "val_history.csv"), "a", newline="") as f:
            csv.writer(f).writerow([int(self.num_timesteps), round(score, 4), int(improved)])
        self.logger.record("val/success", score)
        print(f"[val] {self.num_timesteps}: {score:.3f} (best {st['best']:.3f} @ {st['best_step']})", flush=True)
        # Validation moved the robot: start the next rollout from a fresh episode.
        self.model._last_obs = self.training_env.reset()
        self.model._last_episode_starts = np.ones((self.training_env.num_envs,), dtype=bool)


def tb_dir():
    try:
        import tensorboard  # noqa: F401
        return C.run_dir("tb")
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("teacher", "teacher_nocl", "baseline", "oracle"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--profile", type=int, default=None, help="oracle only")
    ap.add_argument("--steps", type=int, default=C.PPO_STEPS)
    a = ap.parse_args()

    if a.kind.startswith("teacher"):
        group, name, profile = "teacher", teacher_name(a.kind, a.seed), None
    elif a.kind == "baseline":
        group, name, profile = "baseline", baseline_name(a.seed), C.BASELINE_PROFILE
    else:
        assert a.profile is not None, "--profile is required for the oracle"
        group, name, profile = "oracle", oracle_name(a.profile, a.seed), a.profile
    folder = run_path(group, name)
    if is_done(folder):
        print(f"[skip] {name} is done (delete {folder} to redo)")
        return
    os.makedirs(folder, exist_ok=True)
    seed_all(a.seed)

    from sim import make_env
    env = DummyVecEnv([lambda: Monitor(make_env(profile))])
    enc_lr = C.PPO_ENC_LR_PRETRAINED if a.kind == "teacher" else C.PPO_ENC_LR_SCRATCH
    last, opt_path = os.path.join(folder, "last.zip"), os.path.join(folder, "last_opt.pt")
    state = read_json(os.path.join(folder, "state.json"))

    if state and os.path.exists(last) and os.path.exists(opt_path):
        model = PPOEncoderLR.load(last, env=env, device=C.DEVICE_PPO, print_system_info=False)
        setup_optimizer(model, enc_lr)
        model.policy.optimizer.load_state_dict(torch.load(opt_path, map_location=C.DEVICE_PPO))
        model.tensorboard_log = tb_dir()
        print(f"[resume] {name} from step {model.num_timesteps} (best {state['best']:.3f})", flush=True)
    else:
        state = dict(best=-1.0, best_step=None, last_step=0, kind=a.kind, seed=a.seed, profile=profile,
                     enc_lr=enc_lr, head_lr=C.PPO_HEAD_LR, steps=a.steps)
        open(os.path.join(folder, "val_history.csv"), "w").write("step,val_success,new_best\n")
        model = PPOEncoderLR("MultiInputPolicy", env, seed=a.seed, device=C.DEVICE_PPO, verbose=0,
                             learning_rate=C.PPO_HEAD_LR, policy_kwargs=policy_kwargs(),
                             tensorboard_log=tb_dir(), **C.PPO_KW)
        if a.kind == "teacher":
            ck = os.path.join(run_path("teacher", teacher_name("teacher", a.seed)), "contrastive_encoder.pt")
            if not os.path.exists(ck):
                raise FileNotFoundError(f"{ck} missing: run pretrain_contrastive.py --seed {a.seed} first")
            load_encoder_into(model, torch.load(ck, map_location=C.DEVICE_PPO)["state_dict"])
            print(f"[teacher] encoder from {ck}", flush=True)
        setup_optimizer(model, enc_lr)
    print(f"[{name}] profile={profile} encoder lr={enc_lr} heads lr={C.PPO_HEAD_LR}", flush=True)

    cb = Validate(folder, state)
    remaining = a.steps - model.num_timesteps
    if remaining > 0:
        model.learn(remaining, callback=cb, tb_log_name=name, reset_num_timesteps=False)
    if state.get("last_step") != model.num_timesteps:
        cb.init_callback(model)
        cb.validate()                                     # always score the final policy too
    env.close()
    for f in (last, opt_path):                            # keep only the best checkpoint
        if os.path.exists(f):
            os.remove(f)
    mark_done(folder, dict(best_val_success=state["best"], best_step=state["best_step"],
                           total_steps=int(model.num_timesteps), profile=profile, kind=a.kind,
                           seed=a.seed, enc_lr=enc_lr))
    print(f"[done] {name}: best validation success {state['best']:.3f} at {state['best_step']}")


if __name__ == "__main__":
    main()
