"""gan_v1: every setting in one place. Imported first by every script.

Change values here (or the switches in zmain.py), never inside the stage scripts.
"""
import os

# --- ROS / Gazebo isolation: domain 2 and port 2, so the other project (1) is never touched -----
os.environ["ROS_DOMAIN_ID"] = "2"
os.environ["GAZEBO_MASTER_URI"] = "http://127.0.0.1:2"

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")                      # everything produced goes here (git-ignored)

SEEDS = [0, 1, 2]
PROFILES_STUDENT = [1, 2, 3]                           # one student per profile
BASELINE_PROFILE = 0                                   # PPO-S is trained on corrupted profile 0
REAL_PROFILE_ID = 9                                    # random-seed id of the real-bag students (profile "real")
EVAL_PROFILES = [0, 1, 2, 3]                           # fair_eval test profiles
EVAL_CLEAN = True                                      # also test every model on clean observations
EVAL_STUDENT_LAST = False                              # also test the students' LAST epoch (no selection)
EVAL_STUDENT_CROSS = False                             # also test each student on the other profiles

# --- Network, shared by teacher, PPO-S baseline and oracle (fair: identical architecture) ------
Z_DIM, FEAT_DIM = 64, 32
NET_ARCH = dict(pi=[256, 256, 128], vf=[256, 256, 128])

# --- PPO (teacher, baseline, oracle) --------------------------------------------------------------
PPO_STEPS = 200_000
PPO_HEAD_LR = 3e-4                                     # SB3 default
PPO_ENC_LR_PRETRAINED = 3e-5                           # gentle fine-tuning of a contrastive encoder
PPO_ENC_LR_SCRATCH = 3e-4                              # encoder from scratch: normal PPO learning rate
PPO_KW = dict(n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2)
VAL_EVERY_ROLLOUTS = 5                                 # validate every 5 x 2048 = ~10k steps
VAL_START_STEPS = 20_000                               # no validation before this

# --- Teacher contrastive pre-training (temporal InfoNCE on clean observations) -------------------
CL_ENV_STEPS = 20_000                                  # random-action transitions collected once
CL_UPDATES = 2_000                                     # Adam steps over that buffer
CL_BATCH, CL_LR, CL_TAU = 256, 3e-4, 0.1

# --- Goal sets: separate seeds, never shared between roles ---------------------------------------
N_VAL, VAL_GOAL_SEED, VAL_RESET_SEED = 40, 1001, 30_000      # teacher / baseline checkpoint choice
N_DIAG, DIAG_GOAL_SEED, DIAG_RESET_SEED = 40, 3003, 50_000   # optional sim check of the student score
N_TEST = int(os.getenv("N_TEST", "100"))
TEST_GOAL_SEED, TEST_RESET_SEED = 2002, 40_000               # fair_eval only
# World used by fair_eval. Gazebo must be started with that world. map1 = training world.
# Another map gets its own test goals (runs/goals/test_goals_N_<MAP>.npy) and results (runs/eval_<MAP>/).
MAP = os.getenv("MAP", "map1")

# --- Unpaired datasets ---------------------------------------------------------------------------
# clean stream  : teacher s drives on clean observations; clean frames stored (sim side).
# target stream : a separate set of episodes per profile, driven by the teachers in turn on clean
#                 observations (like a person driving for a bag), recorded ONLY after corruption.
N_CLEAN = 40_000                                       # frames per clean stream (one per teacher seed)
N_TARGET = 40_000                                      # frames per target stream (one per profile)
CHUNK = 5_000
CLEAN_RESET_BASE, TARGET_RESET_BASE = 1_000_000, 2_000_000   # reset seeds far from val/diag/test
HELDOUT_MOD = 7                                        # episode_id % 7 == 0 -> held out (~14%)
# Real bags have no goal, so the goal of every target frame is HINDSIGHT: where the robot is HINDSIGHT_S
# seconds later (or at the end of the episode). The sim target stream does the same, so it rehearses the
# bags exactly. The clean stream keeps its true goal (for KL) and stores hindsight (d, psi) as "c", the
# discriminator's condition, so both sides of the discriminator see the same kind of goal.
HINDSIGHT_S = 5.0
# Latents compared with target latents (discriminator "real" side, score MMD) are computed from the clean
# frames with prop[0:2] = hindsight goal c, the same kind of goal the target frames carry. With False (first
# gan_v1 rerun), clean latents had the TRUE goal (median 8.6 m) and target latents the hindsight goal
# (median 1.7 m): goal distance alone told the streams apart ~89% of the time, so the GAN and the score
# partly aligned goal encodings instead of sensor corruption. KL always uses the true goal.
ALIGN_HINDSIGHT = True

# --- Student (GAN + Policy KL) -------------------------------------------------------------------
# A mode is a combination of parts, joined by "_":
#   gan  = adversarial latent alignment          cgan = same, discriminator also sees the clean goal (d, psi)
#   kl   = policy KL on clean frames (anti-drift) mt   = mean-teacher consistency on target frames
PROPOSED_MODE = "cgan_kl_mt"
STUDENT_MODES = ("cgan_kl_mt", "cgan_kl", "kl_mt", "gan_kl", "gan", "kl")   # gan_kl = first gan_v1 run
FREEZE_FUSE = True                                     # keep the teacher fusion layer (anchors z)
S_EPOCHS = 100                                         # was 60: 9 of 20 students in the first rerun picked epoch >= 58, score still falling
S_BATCH = 256
S_LR = 1e-4
D_LR = 2e-4                                            # discriminator a bit faster (TTUR)
D_HIDDEN = 128
D_REAL_LABEL = 0.9                                     # one-sided label smoothing
W_ADV = 1.0
ADV_WARMUP_EPOCHS = 10                                 # adversarial weight ramps 0 -> W_ADV
W_KL = 1.0
# Mean teacher: an EMA copy of the student labels each TARGET frame (its action distribution); the
# student must give the same distribution when that frame gets an extra generic disturbance. This is
# the only per-frame signal on target data and needs no clean copy, so it works on real bags too.
W_MT = 1.0
MT_EMA = 0.99                                          # EMA decay per update
MT_NOISE, MT_DROP = 0.05, 0.10                         # generic disturbance: Gaussian std, beam/pixel dropout
USE_NCE = False                                        # temporal InfoNCE moved the student AWAY from the
W_NCE = 0.1                                            # teacher in the first run (p2: gap x4-6 at epoch 1)
NCE_TAU = 0.1
# Label-free checkpoint score on the held-out split (lower is better):
#   score = MMD2(z_S(target), z_T(clean)) / max(MMD2 at epoch 0, noise floor)  +  KL_val / SEL_KL_TOL
# noise floor = MMD2 between two random halves of the held-out CLEAN latents (mean + 2 SD over 5 splits):
# a gap below it cannot be told apart from sampling noise.
SEL_KL_TOL = 0.1                                       # nats; 0.1 nats of drift costs as much as no alignment
SEL_N = 2_000                                          # held-out frames per side used for the score
# Candidates start after the adversarial warm-up. Epoch 0 (= the unadapted teacher) is NOT a candidate:
# the teacher is its own row in fair_eval, so whether adaptation helps is decided on the test set, in the
# open. Set 0 to allow epoch 0 again (first gan_v1 run).
SEL_MIN_EPOCH = 10
DIAG_EVERY = 5                                         # snapshot interval when the sim check is on

DEVICE_PPO = os.getenv("GAN_DEVICE_PPO", "cpu")
DEVICE_STUDENT = os.getenv("GAN_DEVICE_STUDENT", "auto")   # auto = cuda if available


def run_dir(*parts):
    p = os.path.join(RUNS, *parts)
    os.makedirs(p, exist_ok=True)
    return p

