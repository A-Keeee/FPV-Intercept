from __future__ import annotations
import math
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
    # V5.2 used a 20 Hz policy (dt=0.05 s). V5.3 generalizes the timing contract
    # to 50 Hz (dt=0.02 s) and keeps 20 Hz backward compatibility. Time-based
    # state-machine/impairment values are validated in seconds below.
    dt = float(c.dynamics.dt)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("dynamics.dt must be positive and finite.")
    policy_rate_hz = 1.0 / dt
    allowed_rates = (20.0, 50.0, 60.0)
    if not any(abs(policy_rate_hz - r) < 0.05 for r in allowed_rates):
        raise ValueError(
            f"Unsupported policy rate {policy_rate_hz:.3f} Hz; supported rates are "
            "20 Hz (V5.2), 50 Hz (V5.3 default) and 60 Hz (optional V5.3).")
    if c.dynamics.control_dt <= 0 or abs(dt / c.dynamics.control_dt -
            round(dt / c.dynamics.control_dt)) > 1e-8:
        raise ValueError("dynamics.control_dt must divide the policy interval exactly.")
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
    # deployment node. V5.2 used 30/90 frames at 20 Hz (1.5 s/4.5 s); V5.3 keeps
    # the same wall-clock semantics at 50 Hz (75/225 frames). Validate in seconds
    # so both rate versions stay synchronized with the ROS node.
    coast_s = float(c.loss.coast_steps) * dt
    lost_s = float(c.loss.lost_steps) * dt
    timeout_s = float(c.loss.search_timeout_steps) * dt
    if abs(coast_s - 1.5) > 1e-6:
        raise ValueError(
            f"loss.coast_steps*dt must equal 1.5 s; got {coast_s:.4f} s "
            f"(coast_steps={c.loss.coast_steps}, dt={dt}).")
    if abs(lost_s - 4.5) > 1e-6:
        raise ValueError(
            f"loss.lost_steps*dt must equal 4.5 s; got {lost_s:.4f} s "
            f"(lost_steps={c.loss.lost_steps}, dt={dt}).")
    if abs(timeout_s - 6.0) > 1e-6:
        raise ValueError(
            f"loss.search_timeout_steps*dt must equal 6.0 s; got {timeout_s:.4f} s.")
    recovery_steps = int(getattr(c.loss, "policy_recovery_steps", 0))
    if recovery_steps < 0:
        raise ValueError("loss.policy_recovery_steps must be >= 0.")
    if recovery_steps > 0:
        recovery_s = float(recovery_steps) * dt
        if recovery_s < 1.5 - 1e-6 or recovery_s > 2.0 + 1e-6:
            raise ValueError(
                f"loss.policy_recovery_steps*dt must be in [1.5, 2.0] s; got {recovery_s:.4f} s.")
        if recovery_steps >= int(c.loss.lost_steps):
            raise ValueError("loss.policy_recovery_steps must be smaller than loss.lost_steps.")
    # Optional safety envelope for blind recovery commands.  Absent in V5.2
    # (no recovery); V5.3 constrains vertical/horizontal acceleration while the
    # Actor flies without a valid detection so blind recovery cannot dive into
    # the ground or depart the engagement.
    for key in ("recovery_accel_z_limit_mps2", "recovery_accel_xy_limit_mps2"):
        if hasattr(c.loss, key) and getattr(c.loss, key) is not None:
            value = float(getattr(c.loss, key))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"loss.{key} must be a non-negative finite number.")
            if key.endswith("_xy_limit_mps2") and value <= 0.0:
                raise ValueError("loss.recovery_accel_xy_limit_mps2 must be positive.")
    if recovery_steps > 0:
        # V5.3.0 trained the clean PPO before the blind-recovery envelope was
        # added to the config (train/deploy mismatch, P0-2).  V5.3.1 makes the
        # envelope mandatory whenever the Actor owns blind frames so a
        # training config can no longer silently omit it.
        for key in ("recovery_accel_z_limit_mps2", "recovery_accel_xy_limit_mps2"):
            if (not hasattr(c.loss, key)) or getattr(c.loss, key) is None:
                raise ValueError(
                    f"loss.{key} is required when loss.policy_recovery_steps > 0; "
                    "the training and deployment blind-recovery envelopes must match.")

    if not (0.0 <= float(c.bc.fov_risk_threshold) < 1.0):
        raise ValueError("bc.fov_risk_threshold must be in [0,1).")
    if not (0.0 < float(c.bc.ttc_urgent_threshold) <= 1.0):
        raise ValueError("bc.ttc_urgent_threshold must be in (0,1].")
    if float(c.bc.fov_risk_weight) < 0.0 or float(c.bc.ttc_urgent_weight) < 0.0:
        raise ValueError("BC risk weights must be non-negative.")
    if float(getattr(c.bc, "action_smooth_weight", 0.0)) < 0.0:
        raise ValueError("bc.action_smooth_weight must be non-negative.")
    if not (0.0 <= float(c.dagger.teacher_mix_start) <= 1.0 and
            0.0 <= float(c.dagger.teacher_mix_end) <= 1.0):
        raise ValueError("DAgger teacher mixing probabilities must be in [0,1].")
    if int(c.dagger.rounds) < 1 or int(c.dagger.episodes_per_round) < 1:
        raise ValueError("dagger.rounds and dagger.episodes_per_round must be positive.")
    if int(c.evaluation.test_episodes_mixed) < 1 or int(c.evaluation.test_episodes_per_mode) < 1:
        raise ValueError("evaluation episode counts must be positive.")
    if int(c.evaluation.test_episodes_per_mode) >= 10000 or int(c.evaluation.test_episodes_mixed) >= 10000:
        raise ValueError("test episode counts must be < 10000 because seed blocks are spaced by 10000.")

    # Optional global target speed envelope (high-speed configs). Absence keeps
    # historical configs bit-for-bit compatible with the original target model.
    target_max_speed = getattr(c.target, "max_speed", None)
    if target_max_speed is not None:
        if (not isinstance(target_max_speed, (int, float)) or
                not math.isfinite(float(target_max_speed)) or float(target_max_speed) <= 0.0):
            raise ValueError("target.max_speed must be a positive finite number when provided.")

    # Optional V5.3.1 per-episode target speed tiers.  The target motion model
    # normalises probabilities, so only non-negativity/positivity is checked
    # here.  Absence keeps historical configs bit-for-bit unchanged.
    speed_tiers = getattr(c.target, "speed_tiers", None)
    if speed_tiers is not None:
        if not isinstance(speed_tiers, list) or not speed_tiers:
            raise ValueError("target.speed_tiers must be a non-empty list when provided.")
        positive_prob = False
        for item in speed_tiers:
            if isinstance(item, dict) or hasattr(item, "__dict__"):
                data = dict(item) if isinstance(item, dict) else vars(item)
                scale = data.get("scale")
                prob = data.get("prob", 1.0)
                unknown = set(data) - {"scale", "prob"}
                if unknown or scale is None:
                    raise ValueError(
                        "target.speed_tiers entries must be numbers or {scale, prob} "
                        f"dicts; got {item!r}.")
            else:
                scale, prob = item, 1.0
            try:
                scale_f, prob_f = float(scale), float(prob)
            except (TypeError, ValueError):
                raise ValueError(f"target.speed_tiers entry is not numeric: {item!r}")
            if not math.isfinite(scale_f) or scale_f <= 0.0:
                raise ValueError("target.speed_tiers scale must be positive and finite.")
            if not math.isfinite(prob_f) or prob_f < 0.0:
                raise ValueError("target.speed_tiers prob must be non-negative and finite.")
            positive_prob = positive_prob or prob_f > 0.0
        if not positive_prob:
            raise ValueError("target.speed_tiers needs at least one positive probability.")
    if hasattr(c.target, "modes") and hasattr(c.target, "mode_probs"):
        if len(c.target.modes) != len(c.target.mode_probs):
            raise ValueError("target.modes and target.mode_probs must have equal length.")
        probs = [float(v) for v in c.target.mode_probs]
        if any(not math.isfinite(v) or v < 0.0 for v in probs):
            raise ValueError("target.mode_probs must be non-negative and finite.")
        if abs(sum(probs) - 1.0) > 1e-6:
            raise ValueError(f"target.mode_probs must sum to 1; got {sum(probs)}.")

    # Optional V5.2-PPO reward extensions. Absence of these keys keeps the
    # delivered V5.2 baseline reward unchanged; present keys must be valid.
    rw = c.env.reward
    for key in ("w_close", "w_cpa", "w_fov", "w_fov_risk", "w_truncated",
                "w_smooth", "w_ttc_progress", "w_close_terminal",
                "loss_commit_penalty", "w_hit_quality", "w_fov_risk_guard",
                "w_fov_cx", "w_fov_cy", "w_fov_edge", "w_visible_hit",
                # V5.3 / PUFO-inspired reward v5.0 terms.
                "w_los_error", "w_los_improve", "w_visible",
                "w_approach_speed", "w_lateral_speed",
                "w_roll_soft", "w_pitch_soft", "w_body_rate",
                "w_hit_accuracy", "w_hit_safety", "w_hit_approach",
                "w_reacquire_bonus", "w_roll_rate", "w_pitch_rate",
                "w_smooth_z", "w_smooth_xy"):
        if hasattr(rw, key) and float(getattr(rw, key)) < 0.0:
            raise ValueError(f"env.reward.{key} must be non-negative.")
    for key in ("roll_soft_rad", "pitch_soft_rad", "approach_speed_scale_mps",
                "lateral_speed_scale_mps", "body_rate_scale_rad_s",
                "hit_safety_roll_scale", "hit_safety_rate_scale",
                "hit_safety_action_scale", "attitude_rate_scale_rad_s"):
        if hasattr(rw, key) and float(getattr(rw, key)) <= 0.0:
            raise ValueError(f"env.reward.{key} must be positive.")
    if int(getattr(rw, "loss_commit_steps", 0)) < 0:
        raise ValueError("env.reward.loss_commit_steps must be >= 0.")
    if int(getattr(rw, "reacquire_min_lost_steps", 0)) < 0:
        raise ValueError("env.reward.reacquire_min_lost_steps must be >= 0.")
    payout = str(getattr(rw, "reacquire_payout", "immediate"))
    if payout not in ("immediate", "sustained", "hit"):
        raise ValueError(
            "env.reward.reacquire_payout must be immediate, sustained, or hit; "
            f"got {payout!r}.")
    if int(getattr(rw, "reacquire_sustained_steps", 0)) < 0:
        raise ValueError("env.reward.reacquire_sustained_steps must be >= 0.")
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

    # Optional V5.3.1 teacher-label low-pass filter for BC/DAgger data
    # collection.  Absent/disabled => historical teacher actions unchanged.
    teacher_filter = getattr(c.env, "teacher_filter", None)
    if teacher_filter is not None:
        keys = vars(teacher_filter) if hasattr(teacher_filter, "__dict__") else dict(teacher_filter)
        unknown = sorted(set(keys) - {"enabled", "accel_xy_tau_s", "accel_z_tau_s", "yaw_tau_s"})
        if unknown:
            raise ValueError(
                "Unknown env.teacher_filter keys: " + ", ".join(unknown) +
                ". Allowed: enabled, accel_xy_tau_s, accel_z_tau_s, yaw_tau_s.")
        if not isinstance(keys.get("enabled", False), bool):
            raise ValueError("env.teacher_filter.enabled must be a boolean.")
        for key in ("accel_xy_tau_s", "accel_z_tau_s", "yaw_tau_s"):
            if key in keys:
                value = float(keys[key])
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError(f"env.teacher_filter.{key} must be non-negative and finite.")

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
        # The evaluator assigns one 10k-separated seed block per target mode
        # (build_eval_modes: seed + 10000*(i+1)), so the protected range must
        # cover every configured target mode, not a fixed four-mode assumption.
        ("test", int(c.evaluation.test_seed),
         int(c.evaluation.test_seed) +
         (len(c.target.modes) + 1) * 10000 +
         int(c.evaluation.test_episodes_per_mode)),
    ]
    selection_seeds = getattr(c.ppo, "selection_seeds", None)
    if selection_seeds:
        if not isinstance(selection_seeds, list) or not selection_seeds:
            raise ValueError("ppo.selection_seeds must be a non-empty list when provided.")
        # The multi-seed selection protocol replaces the single-block range.
        ranges = [r for r in ranges if r[0] != "ppo_selection"]
        circle_offset = (int(getattr(c.ppo, "eval_circle_seed", 0)) - int(c.ppo.eval_seed)
                         if getattr(c.ppo, "eval_circle_episodes", 0) else 0)
        max_mixed = max(int(c.ppo.eval_episodes), int(getattr(c.ppo, "baseline_eval_episodes",
                                                            c.ppo.eval_episodes)))
        for index, start in enumerate(selection_seeds):
            start = int(start)
            ranges.append((f"ppo_selection_{index}", start, start + max_mixed))
            if int(getattr(c.ppo, "eval_circle_episodes", 0)) > 0:
                ranges.append((f"ppo_selection_circle_{index}",
                               start + circle_offset,
                               start + circle_offset + int(c.ppo.eval_circle_episodes)))
    for i, (name_a, start_a, end_a) in enumerate(ranges):
        if end_a <= start_a:
            raise ValueError(f"Invalid {name_a} seed range.")
        for name_b, start_b, end_b in ranges[i + 1:]:
            if max(start_a, start_b) < min(end_a, end_b):
                raise ValueError(
                    f"Seed ranges overlap: {name_a}=[{start_a},{end_a}) and "
                    f"{name_b}=[{start_b},{end_b}). Use disjoint seeds.")
