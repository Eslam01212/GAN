import numpy as np

def _signed(rng, lo, hi):
    return float(rng.choice([-1.0, 1.0]) * rng.uniform(lo, hi))

def _base():
    return dict(
        lidar_noise_std=0.0, lidar_dropout=0.0, lidar_outlier=0.0, lidar_bias=0.0,
        prop_noise_std=0.0, prop_bias=0.0,
        depth_noise_std=0.0, depth_dropout=0.0, depth_outlier=0.0, depth_bias=0.0,
        lidar_severity=0.0, depth_severity=0.0, prop_severity=0.0,
    )

def sample_profile(rng, profile):
    p = int(profile)
    a = _base()

    if p == 0:  # aggressive analog/random noise
        a.update(
            lidar_noise_std=float(rng.uniform(0.65, 1.00)),
            depth_noise_std=float(rng.uniform(0.60, 0.95)),
            depth_speckle_std=float(rng.uniform(0.50, 0.85)),
            prop_vw_noise_std=float(rng.uniform(0.15, 0.30)),
            lidar_severity=0.95, depth_severity=0.95, prop_severity=0.25,
        )
    elif p == 1:  # moderate structured missing regions
        a.update(
            lidar_sector_dropout=float(rng.uniform(0.30, 0.55)),
            depth_occlusion_frac=float(rng.uniform(0.20, 0.40)),
            depth_occlusion_rects=int(rng.randint(2, 5)),
            depth_row_dropout=float(rng.uniform(0.10, 0.25)),
            depth_col_dropout=float(rng.uniform(0.10, 0.25)),
            prop_vw_dropout=float(rng.uniform(0.15, 0.35)),
            lidar_severity=0.65, depth_severity=0.65, prop_severity=0.15,
        )
        
    elif p == 2:  # mild calibration/geometric mismatch
        a.update(
            lidar_range_bias=_signed(rng, 0.02, 0.05),

            depth_scale=float(rng.uniform(0.95, 1.05)),
            depth_gamma=float(rng.uniform(0.90, 1.10)),

            lidar_severity=0.40,
            depth_severity=0.40,
            prop_severity=0.0,
        )

    elif p == 3:  # moderate nonlinear/digital faults
        a.update(
            lidar_quant_levels=int(rng.choice([8, 12, 16])),
            lidar_stuck_frac=float(rng.uniform(0.10, 0.25)),
            lidar_stuck_value=float(rng.choice([-1.0, 1.0])),
            lidar_clip=float(rng.uniform(0.70, 0.90)),
            depth_quant_levels=int(rng.choice([8, 12, 16])),
            depth_blur_ks=int(rng.choice([3, 5, 7])),
            depth_clip=float(rng.uniform(0.70, 0.90)),
            prop_vw_quant_levels=int(rng.choice([8, 12, 16])),
            prop_vw_bias=_signed(rng, 0.03, 0.10),
            lidar_severity=0.65, depth_severity=0.65, prop_severity=0.12,
        )

    else:
        raise ValueError(f"Unknown corruption profile: {profile}")

    return a
