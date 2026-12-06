#!/usr/bin/env python3
import os, random, numpy as np, torch
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor

OUT="./teacher_encoder_contrastive.pt"
SEED=42; UPDATES=400; BATCH=128; LR=3e-4; TAU=0.1
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

def make_env(rank, seed):
    def _init():
        os.environ["ROS_DOMAIN_ID"] = "1"
        os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"
        env=Monitor(RosNavEnv(use_corruption=False))
        env.reset(seed=seed+rank); env.action_space.seed(seed+rank)
        return env
    return _init

def bt(xs):
    return {k:torch.as_tensor(np.stack([x[k] for x in xs]), dtype=torch.float32, device=DEVICE) for k in xs[0]}

def nce(z0,z1):
    z0,z1=F.normalize(z0,dim=1),F.normalize(z1,dim=1)
    y=torch.arange(z0.size(0),device=DEVICE)
    return .5*(F.cross_entropy(z0@z1.T/TAU,y)+F.cross_entropy(z1@z0.T/TAU,y))

def pairs(env, obs):
    A=[]; B=[]
    while len(A)<BATCH:
        a=env.action_space.sample()
        nxt,_,done,trunc,_=env.step(a)
        if done or trunc:
            obs,_=env.reset(); continue
        A.append(obs); B.append(nxt); obs=nxt
    return obs,A,B

def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    env=make_env(0,SEED)()
    enc=MultiModalExtractor(env.observation_space,features_dim=64).to(DEVICE)
    opt=torch.optim.Adam(enc.parameters(),lr=LR)
    obs,_=env.reset(seed=SEED)
    for i in range(1,UPDATES+1):
        obs,A,B=pairs(env,obs)
        loss=nce(enc(bt(A)),enc(bt(B)))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if i%20==0: print(f"[pretrain] {i}/{UPDATES} loss={loss.item():.4f}")
    torch.save({"state_dict":enc.state_dict(),"features_dim":64},OUT)
    env.close(); print("[done]",OUT)

if __name__=="__main__": main()
