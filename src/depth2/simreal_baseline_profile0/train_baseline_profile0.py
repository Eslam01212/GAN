#!/usr/bin/env python3
import os, random, shutil, numpy as np, torch
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
import env_core
from corruption_profiles import sample_profile

PROFILE=1; SEED=42; STEPS=200_000; OUT_DIR="./PPO_baseline"; OUT="./ppo_baseline.zip"; GOALS_FILE="./models/fair_eval_goals_50.npy"
SAVE_N=10_000; EVAL_START=50_000; N_EVAL=50; DEVICE="cuda" if torch.cuda.is_available() else "cpu"


def make_env():
    env_core.sample_aug=lambda rng:sample_profile(rng,PROFILE); env=Monitor(RosNavEnv(use_corruption=True)); env.reset(seed=SEED); env.action_space.seed(SEED); return env

class SaveEveryN(BaseCallback):
    def __init__(self):
        super().__init__()
        self.best=-1
        self.best_step=None
        self.e=None
        self.goals=None

    def _on_training_start(self):
        self.e=self.training_env.envs[0]
        self.goals=get_goals(self.e)

    def _on_step(self):
        if self.num_timesteps>=EVAL_START and self.num_timesteps%SAVE_N==0:
            p=f"{OUT_DIR}/ppo_baseline_{self.num_timesteps}.zip"
            self.model.save(p)

            s=test_model(p,self.e,self.goals)
            print(f"[eval] {self.num_timesteps}: {s}/{N_EVAL}")

            if s>self.best:
                self.best,self.best_step=s,self.num_timesteps
                shutil.copy2(p,OUT)
                print(f"[BEST] {self.num_timesteps}: {s}/{N_EVAL} -> {OUT}")

            self.model._last_obs=self.training_env.reset()
            self.model._last_episode_starts=np.ones((self.training_env.num_envs,),dtype=bool)

        return True

def get_goals(e):
    if os.path.exists(GOALS_FILE): return np.load(GOALS_FILE)
    c=e.unwrapped.core; c.rng.seed(12345); g=np.stack([c.sample_goal() for _ in range(N_EVAL)]).astype(np.float32); os.makedirs("./models",exist_ok=True); np.save(GOALS_FILE,g); return g

def test_model(path,e,goals):
    m=PPO.load(path,device=DEVICE); success=0
    for i,g in enumerate(goals):
        obs,_=e.reset(seed=10_000+i,options={"goal":g}); done=trunc=False
        while not(done or trunc): a,_=m.predict(obs,deterministic=True); obs,_,done,trunc,info=e.step(a)
        success+=int(info["is_success"])
    return success

def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    os.makedirs(OUT_DIR,exist_ok=True); env=DummyVecEnv([make_env])
    model=PPO("MultiInputPolicy",env,policy_kwargs=dict(features_extractor_class=MultiModalExtractor,features_extractor_kwargs=dict(features_dim=64)),
              device=DEVICE,seed=SEED,tensorboard_log="./tb",verbose=0)
    cb=SaveEveryN()
    model.learn(STEPS,callback=cb,tb_log_name="ppo_baseline")
    env.close(); print(f"[done] best={cb.best}/{N_EVAL} at {cb.best_step} steps -> {OUT}")

if __name__=="__main__": main()
