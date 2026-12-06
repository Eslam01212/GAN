# env_utils.py

import math
import numpy as np
import cv2


def quat_to_rpy(qx, qy, qz, qw):
    """Quaternion → roll, pitch, yaw (ROS convention)."""
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qz)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (qw * qy - qz * qx)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= math.pi * 2.0
    while a < -math.pi:
        a += math.pi * 2.0
    return a

def depth_image_norm(depth, h: int, w: int) -> np.ndarray:
    if depth is None:
        return np.zeros((1, h, w), dtype=np.float32)

    d = depth.astype(np.float32)

    # treat invalid/<=0 as FAR (5m) so it becomes +1 after normalization
    invalid = (~np.isfinite(d)) | (d <= 0.0)
    d[invalid] = 5.0

    d = np.clip(d, 0.0, 5.0)

    if d.shape != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_AREA)

    d_norm = (d / 5.0) * 2.0 - 1.0
    return d_norm[np.newaxis, :, :]


def show_depth_pair(depth_obs_clean: np.ndarray,
                    depth_obs_corrupt: np.ndarray,
                    win: str = "depth clean | corrupt") -> None:
    """
    Visualize (1,H,W) depth in [-1,1] side-by-side using OpenCV.

    Convention:
      - near (-1) -> white
      - far (+1)  -> black
      - invalid/outliers/NaN/Inf are assumed to already be mapped to FAR (+1)
    """
    if depth_obs_clean is None or depth_obs_corrupt is None:
        return

    a = np.nan_to_num(depth_obs_clean[0].astype(np.float32), nan=1.0, posinf=1.0, neginf=1.0)
    b = np.nan_to_num(depth_obs_corrupt[0].astype(np.float32), nan=1.0, posinf=1.0, neginf=1.0)

    a = np.clip(a, -1.0, 1.0)
    b = np.clip(b, -1.0, 1.0)

    # [-1,1] -> [0,255], then invert so near=white, far=black
    a8 = 255 - ((a + 1.0) * 127.5).astype(np.uint8)
    b8 = 255 - ((b + 1.0) * 127.5).astype(np.uint8)

    cv2.imshow(win, np.concatenate([a8, b8], axis=1))
    cv2.waitKey(1)

# --- Corruption calibrated from five depth/LiDAR recordings, three IMU
# orientations, three unloaded-wheel odometry speeds, and external GPS SD.
# Sample one profile per episode; sample depth regions anew for each frame.



def sample_depth_aug(rng: np.random.RandomState) -> dict:
    return dict(
        depth_sd=0.004800,
        depth_outlier_p=float(rng.uniform(0.001005, 0.635895)),
        depth_regions=(5, 18),
        depth_region_density=(0.000150, 0.063435),
        lidar_sd=0.001530,
        lidar_outlier_p=float(rng.uniform(0.118470, 0.969165)),
        lidar_dropout_p=float(rng.uniform(0.003000, 0.033570)),
        imu_sd=(0.004815, 0.004275, 0.006375),
        odom_sd=(0.101295, 0.517410),
        gps_sd_m=0.20,
    )


def _apply_outliers(x, valid, p, fence, sd, rng):
    """Model outliers beyond the recorded global IQR residual fence.

    Their occurrence probabilities and IQR thresholds are empirical. The
    exceedance magnitudes use a folded Gaussian assumption (not measured).
    """
    marked = valid & (rng.rand(*x.shape) < p)
    n = int(marked.sum())
    if n:
        delta = fence + np.abs(rng.normal(0.0, sd, n))
        sign = np.where(rng.rand(n) < 0.5, -1.0, 1.0)
        x[marked] += (sign * delta).astype(np.float32)


def _stamp_depth_region(x, n_pixels, valid_positions, rng):
    """Stamp one compact, irregular, eight-connected missing-pixel region."""
    h, w = x.shape
    radius = min(max(3, int(np.ceil(1.6 * np.sqrt(n_pixels / np.pi))) + 2),
                 (min(h, w) - 1) // 2)
    if len(valid_positions):
        cy, cx = valid_positions[rng.randint(len(valid_positions))]
        cy = int(np.clip(cy, radius, h - radius - 1))
        cx = int(np.clip(cx, radius, w - radius - 1))
    else:
        cy = int(rng.randint(radius, h - radius))
        cx = int(rng.randint(radius, w - radius))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    angle = np.arctan2(yy, xx)
    phase1, phase2 = rng.uniform(-np.pi, np.pi, size=2)
    shape = 1.0 + 0.15 * np.sin(3.0 * angle + phase1) + 0.08 * np.sin(5.0 * angle + phase2)
    score = (xx * xx + yy * yy) / (shape * shape)
    n_pixels = min(n_pixels, score.size)
    ids = np.argpartition(score.ravel(), n_pixels - 1)[:n_pixels]
    ry, rx = np.unravel_index(ids, score.shape)
    x[cy - radius + ry, cx - radius + rx] = 1.0  # FAR = missing


def augment_depth_norm(depth_norm: np.ndarray, params: dict,
                       rng: np.random.RandomState) -> np.ndarray:
    if depth_norm is None:
        return None
    x = depth_norm.astype(np.float32).copy()
    assert x.ndim == 3 and x.shape[0] == 1, f"Expected (1,H,W), got {x.shape}"
    d = x[0]
    valid = np.isfinite(d) & (d < 1.0)  # do not perturb existing FAR/invalid pixels
    sd = float(params['depth_sd'])
    if sd > 0 and valid.any():
        d[valid] += rng.normal(0.0, sd, size=int(valid.sum())).astype(np.float32)
    # Recorded global depth residual fence: +/- 0.020 m; normalization = 2 / 5.
    _apply_outliers(d, valid, params['depth_outlier_p'], 0.020 * (2.0 / 5.0), sd, rng)
    lo, hi = params['depth_regions']
    valid_positions = np.argwhere(valid)
    for _ in range(int(rng.randint(lo, hi + 1))):
        # Uniform region density within the measured range (not an empirical PDF).
        density = rng.uniform(*params['depth_region_density'])
        n_pixels = max(2, min(d.size, int(round(density * d.size))))
        _stamp_depth_region(d, n_pixels, valid_positions, rng)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def augment_lidar_norm(lidar_norm: np.ndarray, params: dict,
                       rng: np.random.RandomState) -> np.ndarray:
    if lidar_norm is None:
        return None
    x = lidar_norm.astype(np.float32).copy()
    valid = np.isfinite(x) & (x < 1.0)
    sd = float(params['lidar_sd'])
    if sd > 0 and valid.any():
        x[valid] += rng.normal(0.0, sd, size=int(valid.sum())).astype(np.float32)
    # Recorded global LiDAR residual fence: +/- 0.004 m; normalization = 2 / 3.5.
    _apply_outliers(x, valid, params['lidar_outlier_p'], 0.004 * (2.0 / 3.5), sd, rng)
    dropout = valid & (rng.rand(*x.shape) < params['lidar_dropout_p'])
    x[dropout] = 1.0
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def augment_prop_norm(prop_norm: np.ndarray, params: dict,
                      rng: np.random.RandomState) -> np.ndarray:
    if prop_norm is None:
        return None
    x = prop_norm.astype(np.float32).copy()
    # Policy features: [goal distance, relative heading, roll, pitch, |v|, yaw rate].
    # GPS is approximated in goal-relative coordinates because this 6-vector
    # contains no raw x/y. An isotropic 0.20-m error has the same local effect.
    dist = max(0.0, float((x[0] + 1.0) * 0.5 * 10.0))  # env_core.dist_norm = 10 m
    heading = float(x[1]) * np.pi
    ex, ey = rng.normal(0.0, float(params['gps_sd_m']), size=2)
    dx = dist * np.cos(heading) - ex
    dy = dist * np.sin(heading) - ey
    x[0] = 2.0 * min(float(np.hypot(dx, dy)) / 10.0, 1.0) - 1.0
    # No yaw feature exists: heading noise is a proxy for IMU yaw variation.
    roll_sd, pitch_sd, yaw_sd = params['imu_sd']
    new_heading = np.arctan2(dy, dx) + rng.normal(0.0, yaw_sd * np.pi)
    x[1] = np.arctan2(np.sin(new_heading), np.cos(new_heading)) / np.pi
    x[2] += rng.normal(0.0, roll_sd)
    x[3] += rng.normal(0.0, pitch_sd)
    # Table SD is normalized using 0.8 m/s; existing env_core.v_max = 0.2 m/s.
    # Preserve the trained policy's normalization, injecting the SAME 0.054-m/s SD.
    lin_sd, ang_sd = params['odom_sd']
    x[4] += rng.normal(0.0, lin_sd * 0.8 / 0.2)
    x[5] += rng.normal(0.0, ang_sd)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def lidar_full_norm(scan, lidar_size: int, rmin: float, rmax: float) -> np.ndarray:
    """
    Normalize LiDAR scan to length lidar_size in [-1,1].
    If scan is None, return zeros (neutral).
    """
    if scan is None:
        return np.zeros(lidar_size, dtype=np.float32)

    arr = np.array(scan, dtype=np.float32)
    if len(arr) == lidar_size:
        s = arr
    else:
        idx = np.linspace(0, len(arr) - 1, lidar_size).astype(int)
        s = arr[idx]

    s = np.clip(s, rmin, rmax)
    max_range = max(rmax, 1e-3)

    # 0..max_range → 0..1 → -1..1
    s_norm01 = s / max_range
    s_norm = s_norm01 * 2.0 - 1.0

    return s_norm.astype(np.float32)



def goal_feats(x: float, y: float, yaw: float,
               goal_x: float, goal_y: float):
    dx = goal_x - x
    dy = goal_y - y
    dist = math.hypot(dx, dy)
    head_to_goal = math.atan2(dy, dx)
    hdiff = wrap_angle(head_to_goal - yaw)
    return hdiff, dist

def locomotion_feats(
    dist: float,
    hdiff: float,
    roll: float,
    pitch: float,
    v_meas: float,
    ang_vel: float,
    dist_norm: float,
    v_max: float,
    w_max: float,
) -> np.ndarray:
    """
    [d, ψ, φ, θ, v, ω] with simple normalization.
    """
    d_norm01 = min(dist / dist_norm, 1.0)
    d_norm = 2.0 * d_norm01 - 1.0  # now in [-1,1]
    psi_norm = hdiff / math.pi
    phi_norm = roll / math.pi
    theta_norm = pitch / math.pi
    v_norm = np.clip(v_meas / max(v_max, 1e-3), -1.0, 1.0)
    w_norm = np.clip(ang_vel / max(w_max, 1e-3), -1.0, 1.0)

    return np.array(
        [d_norm, psi_norm, phi_norm, theta_norm, v_norm, w_norm],
        dtype=np.float32,
    )


def compute_reward(
    hdiff: float,
    prev_dist: float,
    dist: float,
    roll: float,
    pitch: float,
    min_scan: float,
    prev_min_scan: float,
    step_i: int,
    max_steps: int,
    max_safe: float,
):
    import math
    import numpy as np

    done = False
    trunc = False

    # -----------------------------
    # Weights
    # -----------------------------
    alpha_p = 10.0   # progress
    alpha_i = 0.1   # inclination penalty
    alpha_h = 0.1   # heading penalty
    alpha_c = 0.1   # clearance shaping over full range
    alpha_e = 0.1   # escape shaping over full range

    # -----------------------------
    # Terminal thresholds / rewards
    # -----------------------------
    goal_radius = 0.50
    safe_tilt = math.radians(30.0)

    Rg = 100.0
    Ro = -10.0
    Rs = -10.0

    lidar_max = 3.5

    # -----------------------------
    # 1) Progress reward
    # -----------------------------
    if step_i > 1:
        delta_d = float(prev_dist - dist)
        delta_d = float(np.clip(delta_d, -0.05, 0.05))
    else:
        delta_d = 0.0
    r_progress = alpha_p * delta_d

    # -----------------------------
    # 2) Inclination penalty
    # -----------------------------
    r_incl = -alpha_i * (abs(roll) + abs(pitch))

    # -----------------------------
    # 3) Heading penalty
    # -----------------------------
    r_heading = -alpha_h * abs(hdiff)

    # -----------------------------
    # 4) Clearance shaping over full scan range
    # close -> negative, far -> positive
    # -----------------------------
    min_scan_clip = float(np.clip(min_scan, 0.0, lidar_max))
    c_t = 2.0 * (min_scan_clip / lidar_max) - 1.0
    r_clearance = alpha_c * c_t

    # -----------------------------
    # 5) Escape shaping over full scan range
    # getting farther from obstacles -> positive
    # getting closer to obstacles -> negative
    # -----------------------------
    prev_min_scan_clip = float(np.clip(prev_min_scan, 0.0, lidar_max))
    dmin = float(np.clip(min_scan_clip - prev_min_scan_clip, -0.10, 0.10))
    e_t = dmin / 0.10
    r_escape = alpha_e * e_t

    # -----------------------------
    # Total shaped reward
    # -----------------------------
    r = r_progress + r_incl + r_heading + r_clearance + r_escape

    """print(
        f"r_progress: {r_progress:.3f}, "
        f"r_incl: {r_incl:.3f}, "
        f"r_heading: {r_heading:.3f}, "
        f"r_clearance: {r_clearance:.3f}, "
        f"r_escape: {r_escape:.3f}, "
        f"prev_min_scan: {prev_min_scan_clip:.3f}, "
        f"min_scan: {min_scan_clip:.3f}"
    )"""

    # -----------------------------
    # Terminal conditions
    # -----------------------------
    if dist < goal_radius:
        r += Rg
        #print("OK")
        done = True

    elif (prev_min_scan < max_safe) and (min_scan < max_safe):
        r += Ro
        #print("Collision")
        done = True

    elif (abs(roll) > safe_tilt) or (abs(pitch) > safe_tilt):
        r += Rs
        #print("Tilt")
        done = True

    if step_i >= max_steps:
        #print("Steps")
        trunc = True

    return float(r), done, trunc
