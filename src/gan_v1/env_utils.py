import math
import numpy as np
import cv2


def rpy_from_quat(qx, qy, qz, qw):
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    s = 2 * (qw * qy - qz * qx)
    pitch = math.copysign(math.pi / 2, s) if abs(s) >= 1 else math.asin(s)
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return roll, pitch, yaw


def yaw_from_quat(qx, qy, qz, qw):
    return rpy_from_quat(qx, qy, qz, qw)[2]


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def sample_aug(rng):
    return {
        "lidar_noise_std": float(rng.uniform(0.80, 1.0)),
        "lidar_dropout": float(rng.uniform(0.80, 1.00)),
        "lidar_outlier": float(rng.uniform(0.80, 1.00)),
        "lidar_bias": float(rng.uniform(-0.8, 0.8)),

        "prop_noise_std": float(rng.uniform(0.00, 0.80)),
        "prop_bias": float(rng.uniform(-0.80, 0.80)),

        "depth_noise_std": float(rng.uniform(0.80, 1.00)),
        "depth_dropout": float(rng.uniform(0.80, 1.00)),
        "depth_outlier": float(rng.uniform(0.80, 1.00)),
        "depth_bias": float(rng.uniform(-0.80, 0.80)),
    }

def depth_image_norm(depth, h, w, max_depth=5.0):
    if depth is None:
        return np.zeros((1, h, w), np.float32)
    x = np.asarray(depth, np.float32).copy()
    x[(~np.isfinite(x)) | (x <= 0.0)] = max_depth
    x = np.clip(x, 0.0, max_depth)
    if x.shape != (h, w):
        x = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    return ((2.0 * x / max_depth) - 1.0)[None].astype(np.float32)


def _shift_image(x, dx, dy, fill=1.0):
    y = np.roll(x, (dy, dx), axis=(-2, -1))
    if dy > 0: y[..., :dy, :] = fill
    elif dy < 0: y[..., dy:, :] = fill
    if dx > 0: y[..., :, :dx] = fill
    elif dx < 0: y[..., :, dx:] = fill
    return y


def augment_depth_norm(x, p, rng):
    x = np.asarray(x, np.float32).copy()
    H, W = x.shape[-2:]

    u = np.clip((x + 1.0) * 0.5, 0.0, 1.0)
    u = np.clip(u * float(p.get("depth_scale", 1.0)), 0.0, 1.0)
    gamma = float(p.get("depth_gamma", 1.0))
    if gamma != 1.0:
        u = np.power(u, gamma).astype(np.float32)
    x = 2.0 * u - 1.0
    x += float(p.get("depth_bias", 0.0))

    dx = int(round(float(p.get("depth_shift_x", 0.0)) * W))
    dy = int(round(float(p.get("depth_shift_y", 0.0)) * H))
    if dx or dy:
        x = _shift_image(x, dx, dy)

    s = float(p.get("depth_noise_std", 0.0))
    if s:
        x += rng.normal(0.0, s, x.shape).astype(np.float32)
    s = float(p.get("depth_speckle_std", 0.0))
    if s:
        u = np.clip((x + 1.0) * 0.5, 0.0, 1.0)
        u *= 1.0 + rng.normal(0.0, s, u.shape).astype(np.float32)
        x = 2.0 * u - 1.0

    q = float(p.get("depth_dropout", 0.0))
    if q:
        x[rng.rand(*x.shape) < q] = 1.0
    q = float(p.get("depth_outlier", 0.0))
    if q:
        m = rng.rand(*x.shape) < q
        x[m] = rng.uniform(-1.0, 1.0, m.sum())

    q = float(p.get("depth_row_dropout", 0.0))
    if q:
        x[:, rng.rand(H) < q, :] = 1.0
    q = float(p.get("depth_col_dropout", 0.0))
    if q:
        x[:, :, rng.rand(W) < q] = 1.0

    frac = float(p.get("depth_occlusion_frac", 0.0))
    n = int(p.get("depth_occlusion_rects", 0))
    if frac and n:
        side = np.sqrt(frac / n)
        rh, rw = max(1, int(H * side)), max(1, int(W * side))
        for _ in range(n):
            y0 = int(rng.randint(0, max(1, H - rh + 1)))
            x0 = int(rng.randint(0, max(1, W - rw + 1)))
            x[:, y0:y0 + rh, x0:x0 + rw] = 1.0

    k = int(p.get("depth_blur_ks", 0))
    if k >= 3:
        x[0] = cv2.GaussianBlur(x[0], (k, k), 0)
    levels = int(p.get("depth_quant_levels", 0))
    if levels >= 2:
        x = np.round((x + 1.0) * 0.5 * (levels - 1)) / (levels - 1) * 2.0 - 1.0
    clip = float(p.get("depth_clip", 1.0))
    return np.clip(x, -clip, clip).astype(np.float32)


def augment_lidar_norm(x, p, rng):
    x = np.asarray(x, np.float32).copy()
    n = len(x)

    shift = int(round(float(p.get("lidar_shift_frac", 0.0)) * n))
    if shift:
        x = np.roll(x, shift)

    u = np.clip((x + 1.0) * 0.5, 0.0, 1.0)
    u = u * float(p.get("lidar_range_scale", 1.0)) + float(p.get("lidar_range_bias", 0.0))
    x = 2.0 * np.clip(u, 0.0, 1.0) - 1.0
    x += float(p.get("lidar_bias", 0.0))

    s = float(p.get("lidar_noise_std", 0.0))
    if s:
        x += rng.normal(0.0, s, x.shape).astype(np.float32)
    q = float(p.get("lidar_dropout", 0.0))
    if q:
        x[rng.rand(*x.shape) < q] = 1.0
    q = float(p.get("lidar_outlier", 0.0))
    if q:
        m = rng.rand(*x.shape) < q
        x[m] = rng.uniform(-1.0, 1.0, m.sum())

    frac = float(p.get("lidar_sector_dropout", 0.0))
    if frac:
        k = max(1, min(n, int(round(frac * n))))
        i = int(rng.randint(0, n))
        x[(np.arange(k) + i) % n] = 1.0

    frac = float(p.get("lidar_stuck_frac", 0.0))
    if frac:
        k = max(1, min(n, int(round(frac * n))))
        i = int(rng.randint(0, n))
        x[(np.arange(k) + i) % n] = float(p.get("lidar_stuck_value", 1.0))

    levels = int(p.get("lidar_quant_levels", 0))
    if levels >= 2:
        x = np.round((x + 1.0) * 0.5 * (levels - 1)) / (levels - 1) * 2.0 - 1.0
    clip = float(p.get("lidar_clip", 1.0))
    return np.clip(x, -clip, clip).astype(np.float32)


def augment_prop_norm(x, p, rng):
    x = np.asarray(x, np.float32).copy()

    # Keep [goal distance, goal heading] clean; corrupt the measured part [roll, pitch, v, w].
    y = x[2:].copy()
    y = y * float(p.get("prop_vw_scale", 1.0)) + float(p.get("prop_vw_bias", 0.0))

    s = float(p.get("prop_vw_noise_std", p.get("prop_noise_std", 0.0)))
    if s:
        y += rng.normal(0.0, s, y.shape).astype(np.float32)

    q = float(p.get("prop_vw_dropout", 0.0))
    if q:
        y[rng.rand(*y.shape) < q] = 0.0

    levels = int(p.get("prop_vw_quant_levels", 0))
    if levels >= 2:
        y = np.round((y + 1.0) * 0.5 * (levels - 1)) / (levels - 1) * 2.0 - 1.0

    x[2:] = np.clip(y, -1.0, 1.0)
    return x.astype(np.float32)


# LiDAR beams fed to the policy, by robot-frame angle (0 = forward, + = left), right to left.
# The real lidar is always NaN from 135.6 to 223.7 deg (rear) and goes dead at -136 deg on the right,
# so +-130 deg keeps a margin. Selected by angle, so the sim (360 x 1 deg) and real (~500 x 0.72 deg) match.
LIDAR_DEG = np.arange(-130, 131).astype(np.float64)
FRONT90_DEG = np.arange(-45, 45).astype(np.float64)


def scan_angles(msg):
    return float(msg.angle_min) + np.arange(len(msg.ranges)) * float(msg.angle_increment)


def pick_deg(scan, ang, degs):
    """Nearest beam to each wanted angle (deg); ang is each beam's angle in rad."""
    d = (ang[None, :] - np.radians(degs)[:, None] + math.pi) % (2.0 * math.pi) - math.pi
    return np.asarray(scan)[np.argmin(np.abs(d), axis=1)]


def lidar_full_norm(scan, size, rmin, rmax):
    if scan is None:
        return np.zeros(size, np.float32)
    x = np.asarray(scan, np.float32)
    if len(x) != size:
        x = x[np.linspace(0, len(x) - 1, size).astype(int)]
    return (2.0 * np.clip(x, rmin, rmax) / max(rmax, 1e-3) - 1.0).astype(np.float32)


def goal_feats(x, y, yaw, goal_x, goal_y):
    dx, dy = goal_x - x, goal_y - y
    dist = math.hypot(dx, dy)
    return wrap_angle(math.atan2(dy, dx) - yaw), dist


def navigation_feats(dist, hdiff, roll, pitch, linear_vel, angular_vel, dist_norm, v_max, w_max,
                     tilt_norm=math.radians(30.0)):
    """prop = [d, psi, roll, pitch, v, w], each in [-1, 1]. Roll / pitch are scaled by the 30 deg
    tilt limit at which an episode ends (compute_reward), so the full range is used."""
    return np.array([
        2.0 * min(dist / dist_norm, 1.0) - 1.0,
        hdiff / math.pi,
        np.clip(roll / tilt_norm, -1.0, 1.0),
        np.clip(pitch / tilt_norm, -1.0, 1.0),
        np.clip(linear_vel / max(v_max, 1e-3), -1.0, 1.0),
        np.clip(angular_vel / max(w_max, 1e-3), -1.0, 1.0),
    ], np.float32)


def compute_reward(hdiff, prev_dist, dist, roll, pitch, min_scan, prev_min_scan,
                   step_i, max_steps, max_safe, action, lidar_max=3.5):

    progress = np.clip(prev_dist - dist, -0.05, 0.05) if step_i > 1 else 0.0
    clearance = 2.0 * np.clip(min_scan, 0.0, lidar_max) / lidar_max - 1.0
    escape = np.clip(min_scan - prev_min_scan, -0.10, 0.10) / 0.10
    tilt = abs(roll) + abs(pitch)

    reward = (
        10.0 * progress
        - 0.1 * abs(hdiff)
        + 0.1 * clearance
        + 0.1 * escape
        - 0.1 * tilt
        - 0.0 * max(0.0, -float(action[0]))
    )

    done = False

    if dist < 0.5:
        reward += 100.0
        done = True
    elif prev_min_scan < max_safe and min_scan < max_safe:
        reward -= 10.0
        done = True
    elif abs(roll) > math.radians(30.0) or abs(pitch) > math.radians(30.0):
        reward -= 10.0
        done = True

    return float(reward), done, step_i >= max_steps