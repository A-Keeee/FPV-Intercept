from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import yaml

def _to_ns(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _to_ns(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_ns(v) for v in value]
    return value

def load_config(path=None):
    if path is None:
        path = Path(__file__).resolve().parents[1] / "configs" / "svpn_ttc_v5_2.yaml"
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    cfg = _to_ns(data)
    validate_config(cfg)
    return cfg

def validate_config(c):
    if c.model.obs_dim != 26 or c.model.act_dim != 4:
        raise ValueError("This release fixes the actor contract at obs_dim=26, act_dim=4.")
    if c.model.gru_hidden != 128:
        raise ValueError("This release fixes the deployment GRU hidden size at 128.")
    cam = c.camera
    if cam.frame_id != "roc_fpv_camera_optical" or cam.rotation != "clockwise_90":
        raise ValueError("V5 requires camera.frame_id=roc_fpv_camera_optical and rotation=clockwise_90.")
    expected = (1080.0, 1440.0, 1739.13043, 1739.13043, 539.5, 719.5)
    actual = (float(cam.width), float(cam.height), float(cam.fx), float(cam.fy),
              float(cam.cx), float(cam.cy))
    if any(abs(a - b) > 1e-3 for a, b in zip(actual, expected)):
        raise ValueError(
            "V5 requires roc_fpv_camera portrait calibration: 1080x1440, "
            "fx=fy=1739.13043, cx=539.5, cy=719.5; got " + repr(actual))
    if c.ppo.burn_in_steps < c.env.episode_max_steps:
        raise ValueError(
            "ppo.burn_in_steps must cover episode_max_steps so GRU hidden replay "
            "is reconstructed from the last recurrent reset without truncation.")
    if c.bc.burn_in_steps < c.env.episode_max_steps:
        raise ValueError("bc.burn_in_steps must cover episode_max_steps for exact GRU context replay.")
    if abs(float(c.env.reward.potential_gamma) - float(c.ppo.gamma)) > 1e-8:
        raise ValueError("env.reward.potential_gamma must equal ppo.gamma for potential-based shaping.")
    if abs(c.dynamics.dt - 0.05) > 1e-8:
        raise ValueError("The current feature/teacher timing contract assumes dt=0.05 s (20 Hz).")
    if c.dynamics.control_dt <= 0 or abs(c.dynamics.dt / c.dynamics.control_dt -
            round(c.dynamics.dt / c.dynamics.control_dt)) > 1e-8:
        raise ValueError("dynamics.control_dt must divide the 20 Hz policy interval exactly.")
    if (c.action.accel_xy_max <= 0 or c.action.accel_z_max <= 0 or
            abs(float(c.action.yaw_delta_max_rad) - 3.141592653589793) > 1e-8):
        raise ValueError("V5.2 action scales require positive acceleration limits and yaw_delta_max_rad=pi.")
    if (c.safety.yaw_filter_tau_s <= 0 or
            c.safety.max_yaw_ref_slew_rate <= 0 or c.dynamics.max_yaw_rate <= 0):
        raise ValueError("Yaw-reference filter and dynamics limits must be positive.")
    if c.ppo.num_envs < 1 or c.ppo.rollout_steps < 1:
        raise ValueError("PPO num_envs and rollout_steps must be positive.")
    if c.ppo.burn_in_steps < 0:
        raise ValueError("burn_in_steps cannot be negative.")
    if not (0.0 < c.bc.val_frac < 0.5):
        raise ValueError("bc.val_frac must be in (0, 0.5).")
    # Keep the simulator's action-override state machine identical to the ROS
    # deployment node (src/uav_rl_guidance/config/params.yaml).
    if int(c.loss.coast_steps) != 30 or int(c.loss.lost_steps) != 90:
        raise ValueError(
            "V5 requires loss.coast_steps=30 and loss.lost_steps=90 to match "
            "ROS coast_thresh=30 / lost_thresh=90.")

    if not (0.0 <= float(c.bc.fov_risk_threshold) < 1.0):
        raise ValueError("bc.fov_risk_threshold must be in [0,1).")
    if not (0.0 < float(c.bc.ttc_urgent_threshold) <= 1.0):
        raise ValueError("bc.ttc_urgent_threshold must be in (0,1].")
    if float(c.bc.fov_risk_weight) < 0.0 or float(c.bc.ttc_urgent_weight) < 0.0:
        raise ValueError("BC risk weights must be non-negative.")
    if not (0.0 <= float(c.dagger.teacher_mix_start) <= 1.0 and
            0.0 <= float(c.dagger.teacher_mix_end) <= 1.0):
        raise ValueError("DAgger teacher mixing probabilities must be in [0,1].")
    if int(c.dagger.rounds) < 1 or int(c.dagger.episodes_per_round) < 1:
        raise ValueError("dagger.rounds and dagger.episodes_per_round must be positive.")
    if int(c.evaluation.test_episodes_mixed) < 1 or int(c.evaluation.test_episodes_per_mode) < 1:
        raise ValueError("evaluation episode counts must be positive.")
    if int(c.evaluation.test_episodes_per_mode) >= 10000 or int(c.evaluation.test_episodes_mixed) >= 10000:
        raise ValueError("test episode counts must be < 10000 because seed blocks are spaced by 10000.")

    # Optional V5.2-PPO reward extensions. Absence of these keys keeps the
    # delivered V5.2 baseline reward unchanged; present keys must be valid.
    rw = c.env.reward
    for key in ("w_close", "w_cpa", "w_fov", "w_fov_risk", "w_truncated",
                "w_smooth", "w_ttc_progress", "w_close_terminal",
                "loss_commit_penalty", "w_hit_quality", "w_fov_risk_guard",
                "w_fov_cx", "w_fov_cy", "w_fov_edge", "w_visible_hit"):
        if hasattr(rw, key) and float(getattr(rw, key)) < 0.0:
            raise ValueError(f"env.reward.{key} must be non-negative.")
    if int(getattr(rw, "loss_commit_steps", 0)) < 0:
        raise ValueError("env.reward.loss_commit_steps must be >= 0.")
    gate_lo = float(getattr(rw, "fov_risk_gate_min_dist_m", 0.0))
    gate_hi = float(getattr(rw, "fov_risk_gate_max_dist_m", 0.0))
    if gate_lo < 0.0 or (gate_hi > 0.0 and gate_hi <= gate_lo):
        raise ValueError("FOV-risk distance gate requires 0 <= min < max (or disabled at 0/0).")
    band = float(getattr(rw, "terminal_band_m", 1.5))
    if float(getattr(rw, "w_close_terminal", 0.0)) > 0.0 and band <= float(c.env.hit_radius):
        raise ValueError("env.reward.terminal_band_m must be larger than env.hit_radius.")
    if float(getattr(rw, "terminal_close_power", 1.0)) <= 0.0:
        raise ValueError("env.reward.terminal_close_power must be positive.")
    if hasattr(c.ppo, "critic_lr") and float(c.ppo.critic_lr) <= 0.0:
        raise ValueError("ppo.critic_lr must be positive.")
    if hasattr(c.ppo, "reward_scale") and float(c.ppo.reward_scale) <= 0.0:
        raise ValueError("ppo.reward_scale must be positive.")
    if hasattr(c.ppo, "init_log_std"):
        values = c.ppo.init_log_std
        if not isinstance(values, list):
            values = [values]
        if len(values) not in (1, int(c.model.act_dim)):
            raise ValueError("ppo.init_log_std must be scalar or one value per action dimension.")
    if hasattr(c.ppo, "close_bc_band_m") and float(c.ppo.close_bc_band_m) < 0.0:
        raise ValueError("ppo.close_bc_band_m must be non-negative.")
    if hasattr(c.ppo, "close_bc_boost") and float(c.ppo.close_bc_boost) <= 0.0:
        raise ValueError("ppo.close_bc_boost must be positive.")
    if hasattr(c.ppo, "close_anchor_scale") and float(c.ppo.close_anchor_scale) < 0.0:
        raise ValueError("ppo.close_anchor_scale must be non-negative.")

    # Optional SITL-domain perception impairments.  Absent section keeps the
    # delivered clean V5.2 environment bit-for-bit unchanged.
    if getattr(c.env, "impairment", None) is not None:
        from .envs.impairment import validate_impairment_section
        validate_impairment_section(c.env.impairment)

    # Keep collection, validation, DAgger, PPO model-selection and final-test
    # episode seeds in disjoint ranges. This prevents the V4 seed reuse issue.
    ranges = [
        ("train", int(c.bc.train_seed), int(c.bc.train_seed) + int(c.bc.episodes)),
        ("validation", int(c.bc.validation_seed),
         int(c.bc.validation_seed) + int(c.bc.validation_episodes)),
        ("dagger", int(c.dagger.seed_start),
         int(c.dagger.seed_start) + int(c.dagger.rounds) * int(c.dagger.episodes_per_round)),
        ("ppo_selection", int(c.ppo.eval_seed),
         int(c.ppo.eval_seed) + int(c.ppo.eval_episodes)),
        ("test", int(c.evaluation.test_seed),
         int(c.evaluation.test_seed) + 40000 + int(c.evaluation.test_episodes_per_mode)),
    ]
    for i, (name_a, start_a, end_a) in enumerate(ranges):
        if end_a <= start_a:
            raise ValueError(f"Invalid {name_a} seed range.")
        for name_b, start_b, end_b in ranges[i + 1:]:
            if max(start_a, start_b) < min(end_a, end_b):
                raise ValueError(
                    f"Seed ranges overlap: {name_a}=[{start_a},{end_a}) and "
                    f"{name_b}=[{start_b},{end_b}). Use disjoint seeds.")
