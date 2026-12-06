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

PRETRAIN="./teacher_encoder_contrastive.pt"; OUT="./models/PPO_teacher.zip"; GOALS_FILE="./models/fair_eval_goals_50.npy"
SEED=42; STEPS=200_000; SAVE_N=10_000; EVAL_START=50_000; N_EVAL=50
HEAD_LR=3e-4; ENC_LR=3e-5
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

def make_env(rank, seed):
    def _init():
        env=Monitor(RosNavEnv(use_corruption=False)); env.reset(seed=seed+rank); env.action_space.seed(seed+rank); return env
    return _init

class PPOEncoderLR(PPO):
    def _update_learning_rate(self, optimizers):
        lr=float(self.lr_schedule(self._current_progress_remaining)); self.logger.record("train/learning_rate",lr)
        if not isinstance(optimizers,list): optimizers=[optimizers]
        for opt in optimizers:
            for g in opt.param_groups: g["lr"]=ENC_LR if g.get("enc",False) else lr

def save_compatible(model,path):
    opt=model.policy.optimizer
    model.policy.optimizer=torch.optim.Adam(model.policy.parameters(),lr=HEAD_LR,eps=1e-5)
    try: model.save(path)
    finally: model.policy.optimizer=opt

class SaveEveryN(BaseCallback):
    def __init__(self,n=SAVE_N):
        super().__init__()
        self.n=n
        self.best=-1
        self.best_step=None
        self.e=None
        self.goals=None

    def _on_training_start(self):
        self.e=self.training_env.envs[0]
        self.goals=get_goals(self.e)

    def _on_step(self):
        if self.num_timesteps>=EVAL_START and self.num_timesteps%self.n==0:
            path=f"./models/PPO_{self.num_timesteps}.zip"
            save_compatible(self.model,path)

            score=test_model(path,self.e,self.goals)
            print(f"[eval] {self.num_timesteps}: {score}/{N_EVAL}")

            if score>self.best:
                self.best,self.best_step=score,self.num_timesteps
                shutil.copy2(path,OUT)
                print(f"[BEST] {self.num_timesteps}: {score}/{N_EVAL} -> {OUT}")

            self.model._last_obs=self.training_env.reset()
            self.model._last_episode_starts=np.ones((self.training_env.num_envs,),dtype=bool)

        return True

def setup_encoder(model):
    sd=torch.load(PRETRAIN,map_location=model.device)["state_dict"]; seen=set(); enc=[]
    for n in ["features_extractor","pi_features_extractor","vf_features_extractor"]:
        e=getattr(model.policy,n,None)
        if isinstance(e,MultiModalExtractor) and id(e) not in seen:
            e.load_state_dict(sd,strict=True); e.train()
            for p in e.parameters(): p.requires_grad=True
            enc+=list(e.parameters()); seen.add(id(e))
    ids={id(p) for p in enc}; heads=[p for p in model.policy.parameters() if id(p) not in ids]
    model.policy.optimizer=torch.optim.Adam([
        {"params":heads,"lr":HEAD_LR,"enc":False},
        {"params":enc,"lr":ENC_LR,"enc":True}],eps=1e-5)
    print(f"[encoder trainable] all encoder lr={ENC_LR}; PPO heads lr={HEAD_LR}")

def get_goals(e):
    if os.path.exists(GOALS_FILE): return np.load(GOALS_FILE)
    c=e.unwrapped.core; c.rng.seed(12345); goals=np.stack([c.sample_goal() for _ in range(N_EVAL)]).astype(np.float32)
    np.save(GOALS_FILE,goals); return goals

def test_model(path,e,goals):
    m=PPO.load(path,device=DEVICE); success=0
    for i,g in enumerate(goals):
        obs,_=e.reset(seed=10_000+i,options={"goal":g}); done=trunc=False
        while not (done or trunc):
            a,_=m.predict(obs,deterministic=True); obs,_,done,trunc,info=e.step(a)
        success+=int(info["is_success"])
    return success

def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); os.makedirs("./models",exist_ok=True)
    env=DummyVecEnv([make_env(0,SEED)])
    model=PPOEncoderLR("MultiInputPolicy",env,policy_kwargs=dict(features_extractor_class=MultiModalExtractor,
        features_extractor_kwargs=dict(features_dim=64),net_arch=dict(pi=[256,256,128],vf=[256,256,128])),
        verbose=0,tensorboard_log="./tb",device=DEVICE,seed=SEED,learning_rate=HEAD_LR)
    setup_encoder(model)
    cb=SaveEveryN()
    model.learn(STEPS,callback=cb,tb_log_name="PPO_gentle_encoder")
    env.close(); print(f"[done] best={cb.best}/{N_EVAL} at {cb.best_step} steps -> {OUT}")

if __name__=="__main__": main()
