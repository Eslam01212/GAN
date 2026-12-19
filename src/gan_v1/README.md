# gan_v1: Teacher, PPO-S baseline and zero-shot GAN + Policy KL students (3 seeds)

This is the rerun of the whole pipeline on the new `teacher_safe` environment from phygra. It runs on ROS domain **2** and Gazebo port **2**, so it never touches the other project, which uses 1.

## Files
| file | what it does |
|---|---|
| `zmain.py` | **The only file you edit to choose what runs.** It has on/off switches and skips anything already finished. It stops and lists what to delete if a result is older than what it was built from |
| `config.py` | every number: seeds, steps, goal sets, hyperparameters, paths |
| `pretrain_contrastive.py` | teacher step 1: temporal InfoNCE on clean observations (20k random steps collected once, then 2,000 updates) |
| `train_ppo.py` | teacher / teacher_nocl (ablation) / PPO-S baseline (profile 0) / optional oracle. All use the same network and PPO settings. It keeps only `best.zip`, and a rolling `last.zip` lets a run resume after a hang |
| `collect_dataset.py` | the two **unpaired** streams: `clean_s<seed>` (teacher s, clean frames) and `target_p<k>` (separate episodes, saved **corrupted only**, like a bag) |
| `train_student.py` | student = copy of the teacher encoder; the teacher heads stay frozen. Modes are combinations of `gan` / `cgan` (goal-conditioned GAN), `kl`, `mt` (mean teacher): `cgan_kl_mt` (proposed), `gan_kl` (first gan_v1 loss), `cgan_kl`, `kl_mt`, `gan`, `kl`. The checkpoint is chosen with **no target-domain rollout or label** |
| `diag_selection.py` | optional sim check that the label-free score ranks checkpoints like real success (it never chooses anything) |
| `fair_eval.py` | every model on every profile with the same test goals, reset seeds and per-episode corruption. Writes per-episode CSVs and statistics |
| `stats.py` | Wilson CI, exact McNemar, goal-level paired bootstrap, Holm |
| `env_*.py`, `nets_student.py` | from phygra `src/teacher_safe` (v_max 0.8, w_max 9.3, turning scaled by the wheel limit). One change: prop has 6 values `[d, ψ, roll, pitch, v, ω]` (roll/pitch from `/imu`, scaled by the 30° tilt limit). Goal distance and heading stay clean; the profiles corrupt roll, pitch, v and ω |
| `corruption_profiles.py` | profiles 0–3, unchanged from `src/depth` |
| `gz.sh` | one Gazebo on domain/port 2. It only kills Gazebo processes started on port 2 |

## Run
```bash
cd src/gan_v1
./gz.sh                # terminal 1: Gazebo on ROS_DOMAIN_ID=2, port 2
python3 zmain.py       # terminal 2: everything switched on in zmain.py
```
Order: teachers (contrastive, then PPO) → PPO-S baseline → datasets → students → fair_eval. The target streams are driven by all three teachers in turn, so they wait for all teacher seeds.
Quick smoke test: `N_TEST=10 python3 zmain.py`, with `PPO_STEPS`, `N_CLEAN` and `N_TARGET` lowered in `config.py`, using a throwaway `runs/` folder.

## Outputs (`runs/`, git-ignored)
```
runs/goals/{val,diag,test}_goals_N.npy      fixed goal sets, separate seeds
runs/teacher/teacher_s<s>/                  contrastive_encoder.pt, best.zip, val_history.csv, DONE
runs/baseline/baseline_p0_s<s>/             best.zip, val_history.csv, DONE
runs/data/clean_s<s>/, target_p<k>/         chunk_*.npz (float16), meta.json, DONE
runs/students/<mode>_p<k>_s<s>/             best.pt (selected), last.pt, history.csv, DONE
runs/eval/cells/<method>__s<seed>__<profile>.csv   one row per episode
runs/eval/summary.csv, comparisons.csv, episodes.csv, fair_eval.png
```

## Redoing something: delete it first
Nothing is overwritten silently. A finished folder (one with `DONE`) is always skipped.
- Teacher s: `rm -r runs/teacher/teacher_s<s>`. Then also delete `runs/data/clean_s<s>`, **all** `runs/data/target_p*` (all teachers drive them), the students built on them and their eval cells. `zmain` lists them for you.
- One student: `rm -r runs/students/gan_kl_p1_s0 runs/eval/cells/gan_kl_p1__s0__*`
- Only the statistics or figure: `python3 fair_eval.py --aggregate-only`

## Testing in another world
Start Gazebo with the other world, then `MAP=map2 python3 fair_eval.py`. It uses only the trained models (no retraining), keeps its own
test goal file (`runs/goals/test_goals_100_map2.npy`, same seed 2002) and writes to `runs/eval_map2/`, so map1 results are untouched.
Goals are checked against the `env*` obstacle models and terrain meshes of ALL worlds in `ugv_gazebo/models` (not only the loaded one),
so they avoid every world's obstacles; with the same model set the map2 goal positions can therefore match map1's.

## Protocol choices (why)
- **Goal sets.** Validation (40 goals, seed 1001) is used to choose teacher and PPO-S checkpoints, each in its own training domain. Diag (40, seed 3003) is the optional sim check. Test (100, seed 2002) is used **only** by fair_eval. The old code chose the teacher and baseline on `fair_eval_goals_50.npy`, the same file the zero-shot script reported as TEST.
- **Student checkpoint, label-free.** Each epoch is scored on held-out episodes (`ep % 7 == 0`) of both streams: `MMD²(z_S(target), z_T(clean)) / max(MMD²(epoch 0), noise floor) + KL_val / 0.1`. The noise floor is the MMD² between two random halves of the held-out clean latents, so a gap smaller than sampling noise is not over-weighted. Candidates are epochs ≥ 10 (end of the GAN warm-up). Epoch 0, the unadapted teacher, is not a candidate: the teacher is its own row in fair_eval, so whether adaptation helps is shown on the test set. The same rule works on real bags with no field rollout. `last.pt` is kept for a "no selection" comparison (`EVAL_STUDENT_LAST` in config).
- **Why the student changed (first run).** In the first run all p2 students picked epoch 0 (identical to the teacher), and where the student did adapt (p1, p3) the gain over the teacher was not significant. The temporal InfoNCE moved latents away from the teacher (p2: gap ×4–6 at epoch 1, when the GAN weight was still 0.1), KL only acts on clean frames, and the GAN only matches the overall distribution. Now: InfoNCE off, the discriminator also sees the clean goal features, and a mean teacher gives a per-frame signal on target frames.
- **Hindsight goals (bags have no goal).** In `target_p<k>`, the goal distance and heading of each frame come from where the robot is 5 s later (`HINDSIGHT_S`), exactly as a bag converter will compute them from `/odom`. `clean_s<seed>` keeps the true goal (needed for KL) and stores the hindsight (d, ψ) as `c`, which is the `cgan` discriminator's condition in both streams.
- **Same kind of goal on both sides of the alignment (`ALIGN_HINDSIGHT`, added after the first full rerun).** Target frames carry the hindsight goal (median 1.7 m in `target_p1/p2`), clean frames the true goal (median 8.6 m, often saturated at 10 m). In the rerun the discriminator's clean latents and the score's MMD reference used the true goal, so goal distance alone separated the streams in ~89% of frames, and alignment partly pushed the target goal encoding instead of removing sensor corruption. Now the clean latents used for the discriminator and the score MMD are computed with prop[0:2] = c (hindsight). KL still uses the true goal. Students trained before this change have no `align_hindsight` in their DONE.
- **Unpaired by construction.** The target frames come from other episodes than the clean ones and exist only in corrupted form. The robot is driven on clean observations, the way a person drives while a bag records, so target episodes are not cut short by a corrupted policy.
- **Same network** (256-256-128 heads) for teacher, PPO-S and oracle. The old baseline used SB3's 64×64 default.
- Teacher env interaction is 20k contrastive steps plus 200k PPO steps; PPO-S gets 200k. Report this.

## Hyperparameters changed from `src/depth` (starting points, not tuned)
| | old | new | why |
|---|---|---|---|
| discriminator | 1 hidden layer, lr 1e-5 | 2 layers + spectral norm, lr 2e-4, betas (0.5, 0.999), real label 0.9 | a 10× slower discriminator gives the student almost no adversarial signal |
| adversarial weight | 0.1 | 1.0, linear warm-up over 10 epochs | KL (1.0) dominated. KL is on clean frames, so it only limits drift |
| InfoNCE weight | 0.01 | off (`USE_NCE`, weight 0.1 if on) | it moved the student away from the teacher in the first run |
| mean teacher | none | weight 1.0, EMA 0.99, extra noise 0.05 + 10% dropout | per-frame signal on target frames |
| discriminator input | z | z + clean goal (d, ψ) (`cgan`) | compare latents in similar situations |
| batch / epochs | 2048 / 100 (≈25 updates per epoch) | 256 / 100 (60 in the first rerun) | more GAN updates; at 60, 9 of 20 students picked epoch ≥ 58 |
| checkpoints | every 10 epochs, picked by target-profile rollouts | best by label-free score + last | zero-shot must not depend on target labels |
| PPO-S heads | 64×64 | 256-256-128 | fair architecture |
| teacher contrastive | 400 updates, 51k random steps | 2,000 updates on 20k steps | less sim time, more updates |

If you tune anything, tune it with the label-free score or the validation goals, never with `runs/eval`.

## Recording real bags (`real/record_bags.py`)
Run it on the robot (its own ROS_DOMAIN_ID, not 2), with ROS 2 sourced:
```bash
python3 real/record_bags.py --check --imu-filter     # only check topics (rates, 16UC1 depth, IMU orientation)
python3 real/record_bags.py day --imu-filter         # ENTER = start a segment, ENTER = stop, Ctrl+C = quit
python3 real/record_bags.py night --imu-filter
```
Each segment is its own bag (`bags/day/seg_000`, ...) and counts as one episode; `bags/<condition>/log.csv`
keeps the durations and the total is shown before each segment. Segments stop by themselves after 180 s.
`--imu-filter` starts `imu_filter_madgwick` (no magnetometer), so `/imu/data` has the roll / pitch the student
needs. Recorded topics: `/oak/stereo/image_raw /scan /odom /imu/data /imu/data_raw`. Depth costs ~20 MB/s,
so 60 min is ~70 GB; the script checks free disk before each segment.

How to drive: short trips to a target (5-30 s each), forward only at 0.3-0.7 m/s (the policy cannot reverse;
turning on the spot is fine), pass obstacles at 0.5-1.5 m without touching, cover slopes and rough ground,
turn left and right about equally, vary routes, no stops longer than ~2 s, people out of view.
Aim for 30-60 min in total, half day and half night.

## Converting real bags (`real/bags_to_chunks.py`)

```
cd src/gan_v1
python3 real/bags_to_chunks.py <bag folders...>     # -> runs/data/target_real/
```
Each argument is a bag folder or a folder holding bag folders; `static` folders are skipped. One sample per
depth frame, built like `env_core._obs`: depth cropped to exactly what the sim camera sees (from both
`camera_info`: real HFOV 64.9 deg, sim 59.0 deg; `SIM_CAM` / `REAL_CAM` in the script) -> 80x60; lidar = nearest beam to each of -130..+130 deg, inf = 3.5 m; prop =
[hindsight d, hindsight psi, roll, pitch, v, w]. Roll / pitch come from a complementary filter on
`/imu/data_raw` (old bags have no `/imu/data`), w from the gyro, v = |odom twist|.

The hindsight path is dead-reckoned from the odom speed and the gyro, not taken from the odom positions:
in the December 2026 bags the odom positions do not follow the robot's heading (hindsight goals ~100 deg off),
while on the October bags both ways agree within 3 cm / 3 deg.

Dropped: reversing frames, standing still with the hindsight goal < 0.2 m away, no scan within 0.15 s, tilt
> 30 deg, segments with < 50 usable frames. `segments.csv` lists every bag with what was kept and why.
Same chunk format as `target_p<k>`; long segments are cut into 30 s episodes for the held-out split.

## Students on the real bags, and the robot test
1. Put the converted bags in `runs/data/target_real/` (`real/bags_to_chunks.py`, or unzip `target_real.zip` into `runs/data/`).
2. `zmain.py`: `RUN_REAL_STUDENTS = True`. It trains `<mode>_preal_s<seed>` for every mode in `STUDENT_MODES` and seed,
   from the same teachers and `clean_s<seed>` streams as the sim students (needs those finished). No Gazebo is used;
   the checkpoint is chosen by the same label-free score. Sim eval and the sim check skip these students.
   Single run: `python3 train_student.py --mode cgan_kl_mt --profile real --seed 0`.
3. On the robot: `real/deploy.py` (see its header). It builds the observation exactly as the converter
   (checked on a real bag: depth identical, roll / pitch within ~1 deg, same dead-reckoned path), maps actions
   to `/cmd_vel` as `env_teacher.step`, and logs every trial to `real_runs/trials.csv` (+ a per-step CSV).
   It keeps the shell's `ROS_DOMAIN_ID`.
