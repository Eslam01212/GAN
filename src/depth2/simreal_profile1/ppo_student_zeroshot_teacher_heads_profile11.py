#!/usr/bin/env python3
import os, random, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from env_teacher import RosNavEnv
from nets_student import MultiModalExtractor
import env_core
from corruption_profiles import sample_profile

TEACHER_PPO="../simreal2/models/PPO_teacher.zip"; STUDENT="./student_fusion.pt"; PROFILE=1
OUT_DIR="./PPO_student_zeroshot"; OUT=f"{OUT_DIR}/student_zeroshot_profile{PROFILE}.zip"; GOALS_FILE="./models/fair_eval_goals_50.npy"
SEED=42; N_EVAL=50; DEVICE="cuda" if torch.cuda.is_available() else "cpu"
os.environ["ROS_DOMAIN_ID"] = "1"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:1"

def make_env():
    env_core.sample_aug=lambda rng:sample_profile(rng,PROFILE); env=Monitor(RosNavEnv(use_corruption=True)); env.reset(seed=SEED); env.action_space.seed(SEED); return env

def replace_with_student(model):
    sd=torch.load(STUDENT,map_location=model.device,weights_only=False)["state_dict"]; seen=set()
    for name in ["features_extractor","pi_features_extractor","vf_features_extractor"]:
        ext=getattr(model.policy,name,None)
        if isinstance(ext,MultiModalExtractor) and id(ext) not in seen:
            ext.student.load_state_dict(sd,strict=True); ext.eval()
            for p in ext.parameters(): p.requires_grad=False
            seen.add(id(ext))
    if not seen: raise RuntimeError("MultiModalExtractor not found in PPO teacher")
    print("[student encoder loaded and frozen]",len(seen))


def get_goals(e):
    if os.path.exists(GOALS_FILE): return np.load(GOALS_FILE)
    c=e.unwrapped.core; c.rng.seed(12345); g=np.stack([c.sample_goal() for _ in range(N_EVAL)]).astype(np.float32); os.makedirs("./models",exist_ok=True); np.save(GOALS_FILE,g); return g

def test_model(model,e,goals):
    success=0
    for i,g in enumerate(goals):
        obs,_=e.reset(seed=10_000+i,options={"goal":g}); done=trunc=False
        while not(done or trunc):
            a,_=model.predict(obs,deterministic=True)
            obs,_,done,trunc,info=e.step(a)
        success+=int(info["is_success"])
    return success


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    os.makedirs(OUT_DIR,exist_ok=True); env=DummyVecEnv([make_env])

    model=PPO.load(TEACHER_PPO,env=env,device=DEVICE,print_system_info=False)
    replace_with_student(model)
    print("[ZERO-SHOT: frozen aligned student + pretrained teacher PPO heads]")

    model.save(OUT)

    e=env.envs[0]
    goals=get_goals(e)
    success=test_model(model,e,goals)

    env.close()
    print(f"[zero-shot eval] {success}/{N_EVAL}")
    print("[saved]",OUT)


if __name__=="__main__": main()
