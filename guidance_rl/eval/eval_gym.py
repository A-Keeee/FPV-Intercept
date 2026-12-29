"""Fixed-seed episode evaluation for SVPN-TTC, BC and recurrent PPO policies."""
import argparse
import csv
import math
import multiprocessing
from pathlib import Path
import numpy as np
import torch

from ..config import load_config
from ..envs import SVPNTTCInterceptEnv
from ..models.policy import ActorCritic, load_actor_checkpoint
from ..features import OBS_INDEX

def _safe_mean(values):
    return float(np.mean(values)) if values else float("nan")

def wilson_interval(successes, trials, z=1.959963984540054):
    """Wilson score 95% CI for a binomial rate (returns [lo, hi])."""
    n = int(trials)
    if n <= 0:
        return [float("nan"), float("nan")]
    p = float(successes) / float(n)
    den = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / den
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]

def _summarize_rows(rows):
    def mean(key):
        clean = []
        for r in rows:
            try:
                clean.append(float(r.get(key, float("nan"))))
            except (TypeError, ValueError):
                clean.append(float("nan"))
        vals = np.asarray(clean, dtype=np.float64)
        return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    loss_rows = [r for r in rows if int(r.get("max_lost_count", 0)) > 0]
    def finite_mean(values):
        vals = [float(v) for v in values if v is not None and np.isfinite(float(v))]
        return float(np.mean(vals)) if vals else float("nan")
    def loss_mean(getter):
        vals = [float(getter(r)) for r in loss_rows]
        vals = [v for v in vals if np.isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")
    summary = {
        "episodes": len(rows),
        "hit_rate": mean("hit"),
        "fov_lost_rate": mean("fov_lost"),
        "ground_rate": mean("ground"),
        "timeout_rate": mean("timeout"),
        "mean_min_dist": mean("min_dist"),
        "mean_steps": mean("steps"),
        "visible_rate": mean("visible_rate"),
        "true_visible_rate": mean("true_visible_rate"),
        "ttc_valid_rate": mean("ttc_valid_rate"),
        "mean_ttc_confidence": mean("mean_ttc_confidence"),
        "mean_fov_risk": mean("mean_fov_risk"),
        "mean_fov_margin_x_rad": mean("mean_fov_margin_x_rad"),
        "mean_fov_margin_y_rad": mean("mean_fov_margin_y_rad"),
        "bbox_truncated_rate": mean("bbox_truncated_rate"),
        "action_saturation_rate": mean("action_saturation_rate"),
        "mean_action_delta_sq": mean("mean_action_delta_sq"),
        "action_override_rate": mean("action_override_rate"),
        "hit_visible_rate": mean("hit_pre_valid"),
        "blind_hit_rate": mean("hit_blind"),
        "blind_hit_share": (
            float(np.sum([r["hit_blind"] for r in rows]) /
                  max(1, int(np.sum([r["hit"] for r in rows]))))
            if np.sum([r["hit"] for r in rows]) > 0 else float("nan")),
        "mean_fov_risk_valid_only": mean("mean_fov_risk_valid_only"),
        "mean_fov_risk_last_1s_visible": mean("mean_fov_risk_last_1s_visible"),
        "mean_teacher_student_action_delta_l2": mean("mean_teacher_student_action_delta_l2"),
        # SITL-domain diagnostics (weaker/stronger close-range behaviour,
        # oscillation and GPS-lag proxy; see analysis/domain_gap/README.md).
        "mean_min_dist_20hz": mean("min_dist_20hz"),
        "mean_closing_speed_at_min": mean("closing_speed_at_min"),
        "mean_gps_proxy_min": mean("gps_proxy_min"),
        "mean_roll_rms_deg": mean("roll_rms_deg"),
        "mean_lateral_accel_rms": mean("lateral_accel_rms"),
        "mean_lateral_accel_p95": mean("lateral_accel_p95"),
        "mean_lateral_accel_gt43_frac": mean("lateral_accel_gt43_frac"),
        "mean_lateral_action_delta_rms": mean("lateral_action_delta_rms"),
        "mean_lateral_turn_gt60_per_s": mean("lateral_turn_gt60_per_s"),
        "committed_loss_rate": mean("committed_loss"),
        "mean_max_lost_count": mean("max_lost_count"),
        "mean_reacquire_count": mean("reacquire_count"),
        "mean_recovery_owned_rate": mean("recovery_owned_rate"),
        "recovery_episode_rate": mean("recovery_episode"),
        "mean_reacquire_time_s": mean("mean_reacquire_time_s"),
        "reacquire_within_1s_rate": mean("reacquire_within_1s"),
        "reacquire_within_2s_rate": mean("reacquire_within_2s"),
        "hit_after_reacquire_rate": mean("hit_after_reacquire"),
        "loss_episode_rate": (float(len(loss_rows) / len(rows)) if rows else float("nan")),
        "reacquire_given_loss_rate": (
            float(np.mean([r["reacquire_count"] > 0 for r in loss_rows]))
            if loss_rows else float("nan")),
        "reacquire_within_2s_given_loss_rate": (
            float(np.mean([r["reacquire_within_2s"] > 0 for r in loss_rows]))
            if loss_rows else float("nan")),
        "recovery_owned_given_loss_rate": (
            float(np.mean([r["recovery_owned_steps"] > 0 for r in loss_rows]))
            if loss_rows else float("nan")),
        "mean_reacquire_time_given_loss_s": loss_mean(
            lambda r: r["mean_reacquire_time_s"] if r.get("mean_reacquire_time_s") is not None
            and np.isfinite(r.get("mean_reacquire_time_s", float("nan"))) else float("nan")),
        "hit_given_loss_rate": (
            float(np.mean([r["hit"] for r in loss_rows])) if loss_rows else float("nan")),
        "committed_loss_episode_rate": (
            float(np.mean([r["committed_loss"] > 0 for r in rows])) if rows else float("nan")),
        "reacquire_given_committed_loss_rate": (
            float(np.mean([r.get("committed_reacquire_count", 0) > 0
                           for r in rows if r["committed_loss"] > 0]))
            if any(r["committed_loss"] > 0 for r in rows) else float("nan")),
        "reacquire_within_2s_given_committed_loss_rate": (
            float(np.mean([r.get("committed_reacquire_within_2s", 0) > 0
                           for r in rows if r["committed_loss"] > 0]))
            if any(r["committed_loss"] > 0 for r in rows) else float("nan")),
        "mean_committed_reacquire_time_s": (
            finite_mean([r.get("committed_reacquire_time_s", float("nan"))
                         for r in rows if r["committed_loss"] > 0])
            if any(r["committed_loss"] > 0 for r in rows) else float("nan")),
        "hit_given_committed_loss_rate": (
            float(np.mean([r["hit"] for r in rows if r["committed_loss"] > 0]))
            if any(r["committed_loss"] > 0 for r in rows) else float("nan")),
        "true_fov_lost_episode_rate": (
            float(np.mean([r.get("true_fov_lost_episode", 0) > 0 for r in rows]))
            if rows else float("nan")),
        "true_fov_loss_reacquire_within_2s_rate": (
            float(np.mean([r.get("true_fov_reacquire_within_2s", 0) > 0
                           for r in rows if r.get("true_fov_lost_episode", 0) > 0]))
            if any(r.get("true_fov_lost_episode", 0) > 0 for r in rows) else float("nan")),
        "mean_impairment_bursts": mean("impairment_bursts"),
        "mean_impairment_dropped_raw_frames": mean("impairment_dropped_raw_frames"),
        "loss_event_count": int(sum(int(r.get("loss_event_count", 0) or 0) for r in rows)),
        "mean_loss_dist_m": mean("loss_event_dist_m"),
        "mean_loss_bearing_rad": mean("loss_event_bearing_rad"),
        "mean_loss_elevation_rad": mean("loss_event_elevation_rad"),
        "mean_loss_roll_deg": mean("loss_event_roll_deg"),
        "mean_loss_yaw_rate_rad_s": mean("loss_event_yaw_rate_rad_s"),
        "mean_loss_target_speed_mps": mean("loss_event_target_speed_mps"),
        "mean_loss_fov_margin_x_rad": mean("loss_event_fov_margin_x_rad"),
        "mean_loss_fov_margin_y_rad": mean("loss_event_fov_margin_y_rad"),
        "mean_loss_actor_owned_rate": mean("loss_event_actor_owned"),
        "mean_loss_true_visible_rate": mean("loss_event_true_visible"),
        "true_fov_loss_event_count": int(
            sum(int(r.get("true_fov_loss_event_count", 0) or 0) for r in rows)),
        "mean_true_fov_loss_dist_m": mean("true_fov_loss_event_dist_m"),
        "mean_true_fov_loss_bearing_rad": mean("true_fov_loss_event_bearing_rad"),
        "mean_true_fov_loss_elevation_rad": mean("true_fov_loss_event_elevation_rad"),
        "mean_true_fov_loss_target_speed_mps": mean("true_fov_loss_event_target_speed_mps"),
        "mean_true_fov_loss_roll_deg": mean("true_fov_loss_event_roll_deg"),
        "mean_true_fov_loss_fov_margin_x_rad": mean("true_fov_loss_event_fov_margin_x_rad"),
        "mean_true_fov_loss_los_rate_rad_s": mean("true_fov_loss_event_los_rate_rad_s"),
        "p95_true_fov_loss_los_rate_rad_s": float(np.nanpercentile(
            [float(r.get("true_fov_loss_event_los_rate_rad_s", np.nan)) for r in rows
             if np.isfinite(float(r.get("true_fov_loss_event_los_rate_rad_s", np.nan)))],
            95)) if any(np.isfinite(float(r.get("true_fov_loss_event_los_rate_rad_s", np.nan)))
                        for r in rows) else float("nan"),
        "max_true_fov_loss_los_rate_rad_s": float(np.nanmax(
            [float(r.get("true_fov_loss_event_los_rate_rad_s", np.nan)) for r in rows
             if np.isfinite(float(r.get("true_fov_loss_event_los_rate_rad_s", np.nan)))]))
            if any(np.isfinite(float(r.get("true_fov_loss_event_los_rate_rad_s", np.nan)))
                   for r in rows) else float("nan"),
        "true_fov_loss_los_rate_gt08_rate": (
            float(np.mean([float(r.get("true_fov_loss_event_los_rate_rad_s", np.nan)) > 0.8
                           for r in rows if int(r.get("true_fov_loss_event_count", 0) or 0) > 0]))
            if any(int(r.get("true_fov_loss_event_count", 0) or 0) > 0 for r in rows)
            else float("nan")),
    }
    n = len(rows)
    summary["hit_rate_ci95"] = wilson_interval(sum(int(r["hit"]) for r in rows), n)
    summary["fov_lost_rate_ci95"] = wilson_interval(
        sum(int(r["fov_lost"]) for r in rows), n)
    summary["ground_rate_ci95"] = wilson_interval(
        sum(int(r["ground"]) for r in rows), n)
    summary["timeout_rate_ci95"] = wilson_interval(
        sum(int(r["timeout"]) for r in rows), n)
    summary["committed_loss_rate_ci95"] = wilson_interval(
        sum(int(r.get("committed_loss", 0)) for r in rows), n)
    return summary

def _write_trace(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_episode(env, model, device, policy, seed, trace_path=None,
                action_divergence_threshold=0.15):
    obs, info = env.reset(seed=seed)
    hidden = model.actor.initial_hidden(1, device) if model is not None else None
    rewards = []
    visible, ttc_valid, ttc_conf, fov_risk = [], [], [], []
    valid_fov_risk, risk_by_step = [], []
    margin_x, margin_y, bbox_truncated = [], [], []
    action_saturation, action_deltas, teacher_action_deltas = [], [], []
    previous_valid_action = np.zeros(4, dtype=np.float32)
    previous_valid = False
    override_steps = 0
    components = {}
    trace_rows = []
    first_action_divergence = None
    first_high_fov_risk = None
    first_detection_invalid = None
    first_ttc_invalid = None
    first_ttc_urgent = None
    first_bbox_truncated = None
    max_teacher_action_delta = 0.0
    end_pre_valid = bool(info["valid"])
    step = 0
    done = False
    # SITL-domain diagnostics (do not affect policy/control).
    dt = float(env.dt)
    gps_lag_s = 0.10  # measured GPS/local distance lag, see deployment_audit.md
    prev_dist = float(info.get("dist", np.nan))
    prev_xy = np.zeros(2, dtype=np.float64)
    prev_xy_valid = False
    prev_dir = None
    roll_vals, pitch_vals = [], []
    lat_accel, lat_delta, lat_turns = [], [], []
    min_dist_20hz = float("inf")
    closing_at_min = 0.0
    gps_proxy_min = float("inf")
    max_lost_count = 0
    committed_loss = 0
    reacquire_count = 0
    recovery_owned_steps = 0
    reacquire_times = []
    committed_reacquire_times = []
    loss_started_t = None
    loss_was_true_fov_exit = False
    true_fov_reacquire_times = []
    true_visible_vals = []
    true_fov_loss_steps = 0
    detector_only_loss_steps = 0
    true_fov_lost_episode = 0
    first_loss_event = None
    first_true_fov_loss = None
    loss_event_count = 0

    while not done:
        valid_now = bool(info["valid"])
        end_pre_valid = valid_now
        teacher_action = np.asarray(info["teacher_action"], dtype=np.float32).reshape(4)
        if policy == "svpn":
            action = teacher_action.copy()
        else:
            if info.get("recurrent_reset", False):
                hidden.zero_()
            x = torch.from_numpy(obs[None]).to(device)
            priv = torch.from_numpy(info["priv_obs"][None]).to(device)
            with torch.no_grad():
                action_t, _logp, _value, hidden = model.act(
                    x, priv, hidden, deterministic=True)
            action = action_t[0].cpu().numpy().astype(np.float32)

        delta = action - teacher_action
        delta_norm = float(np.linalg.norm(delta))
        if valid_now:
            max_teacher_action_delta = max(max_teacher_action_delta, delta_norm)
            teacher_action_deltas.append(delta_norm)
            if first_action_divergence is None and float(np.max(np.abs(delta))) >= float(action_divergence_threshold):
                first_action_divergence = step
            action_saturation.append(float(np.mean(np.abs(action) >= 0.98)))
            if previous_valid:
                action_deltas.append(float(np.mean((action - previous_valid_action) ** 2)))
            previous_valid_action = action.copy()
            previous_valid = True
            risk_now = float(info.get("fov_risk", 1.0))
            valid_fov_risk.append(risk_now)
            risk_by_step.append((step, True, risk_now))
            if first_high_fov_risk is None and risk_now >= 0.8:
                first_high_fov_risk = step
            if first_bbox_truncated is None and bool(info.get("bbox_truncated", False)):
                first_bbox_truncated = step
            if first_ttc_invalid is None and not bool(info.get("ttc_valid", False)):
                first_ttc_invalid = step
            if first_ttc_urgent is None and bool(info.get("ttc_valid", False)):
                if float(obs[OBS_INDEX["ttc_norm"]]) <= 0.05:
                    first_ttc_urgent = step
        else:
            override_steps += 1
            if loss_started_t is None:
                loss_started_t = float(env.t)
                loss_was_true_fov_exit = False
            if float(info.get("policy_action_mask", 0.0)) > 0.5:
                recovery_owned_steps += 1
            previous_valid = False
            risk_by_step.append((step, False, 1.0))
            if first_detection_invalid is None:
                first_detection_invalid = step

        trace_row = None
        if trace_path is not None:
            trace_row = {
                "episode_seed": int(seed),
                "mode": str(env.episode_mode),
                "step": int(step),
                "time_s": float(env.t),
                "valid": int(valid_now),
                "policy_action_mask": float(info.get("policy_action_mask", 0.0)),
                "lost_count": int(info.get("lost_count", 0)),
                "distance_m": float(info.get("dist", np.nan)),
                "ttc_valid": int(bool(info.get("ttc_valid", False))),
                "ttc_s": float(info.get("ttc_s", np.nan)),
                "ttc_confidence": float(info.get("ttc_confidence", 0.0)),
                "fov_risk": float(info.get("fov_risk", 1.0)),
                "fov_margin_x_rad": float(info.get("fov_margin_x", np.nan)),
                "fov_margin_y_rad": float(info.get("fov_margin_y", np.nan)),
                "bbox_truncated": int(bool(info.get("bbox_truncated", False))),
                "recurrent_reset": int(bool(info.get("recurrent_reset", False))),
                "recurrent_reset_reason": str(info.get("recurrent_reset_reason", "none")),
                "action_source": str(info.get("action_source", "")),
                "behavior_source": ("state_machine_override" if not valid_now else
                                    ("teacher" if policy == "svpn" else "student")),
                "teacher_student_action_delta_l2": delta_norm,
                "teacher_student_action_delta_max_abs": float(np.max(np.abs(delta))),
            }
            for j in range(len(obs)):
                trace_row[f"obs_{j:02d}"] = float(obs[j])
            for j in range(4):
                trace_row[f"student_action_{j}"] = float(action[j])
                trace_row[f"teacher_action_{j}"] = float(teacher_action[j])
                trace_row[f"action_delta_{j}"] = float(delta[j])

        obs_next, reward, term, trunc, next_info = env.step(action)
        if "loss_event" in next_info:
            loss_event_count += 1
            if first_loss_event is None:
                first_loss_event = dict(next_info["loss_event"])
            if (first_true_fov_loss is None
                    and not bool(next_info["loss_event"].get("true_visible", True))):
                first_true_fov_loss = dict(next_info["loss_event"])
        rewards.append(float(reward))
        for key, value in next_info.get("reward_components", {}).items():
            components[key] = components.get(key, 0.0) + float(value)
        visible.append(float(next_info["valid"]))
        true_vis_now = bool(next_info.get("true_visible", next_info["valid"]))
        true_visible_vals.append(float(true_vis_now))
        if not next_info["valid"]:
            if true_vis_now:
                detector_only_loss_steps += 1
            else:
                true_fov_loss_steps += 1
                if loss_started_t is not None:
                    loss_was_true_fov_exit = True
        if not true_vis_now:
            true_fov_lost_episode = 1
        ttc_valid.append(float(next_info["ttc_valid"]))
        ttc_conf.append(float(next_info.get("ttc_confidence", 0.0)))
        fov_risk.append(float(next_info["fov_risk"]))
        if next_info["valid"]:
            margin_x.append(float(next_info.get("fov_margin_x", -np.pi)))
            margin_y.append(float(next_info.get("fov_margin_y", -np.pi)))
        bbox_truncated.append(float(next_info["bbox_truncated"]))

        if trace_row is not None:
            applied = np.asarray(next_info.get("action_applied", np.zeros(4)), dtype=np.float32)
            for j in range(4):
                trace_row[f"action_applied_{j}"] = float(applied[j])
            trace_row["reward"] = float(reward)
            trace_row["terminated"] = int(bool(term))
            trace_row["truncated"] = int(bool(trunc))
            trace_row["outcome"] = str(next_info.get("outcome", ""))
            if "loss_event" in next_info:
                for key, value in next_info["loss_event"].items():
                    trace_row[f"loss_event_{key}"] = value
            trace_rows.append(trace_row)

        # --- SITL-domain diagnostics (deterministic, no RNG) ---------------
        dist_now = float(next_info.get("dist", np.nan))
        if np.isfinite(dist_now):
            if np.isfinite(prev_dist):
                d_dot = (dist_now - prev_dist) / max(dt, 1e-9)
                closing = max(0.0, -d_dot)
                gps_proxy_min = min(gps_proxy_min, dist_now + gps_lag_s * closing)
            if dist_now < min_dist_20hz:
                min_dist_20hz = dist_now
                if np.isfinite(prev_dist):
                    closing_at_min = max(0.0, -(dist_now - prev_dist) / max(dt, 1e-9))
                else:
                    closing_at_min = 0.0
            prev_dist = dist_now
        lost_now = int(next_info.get("lost_count", 0))
        max_lost_count = max(max_lost_count, lost_now)
        if lost_now >= max(1, int(round(0.5 / max(dt, 1e-9)))):
            committed_loss = 1
        if str(next_info.get("recurrent_reset_reason", "")) == "reacquired":
            reacquire_count += 1
            if loss_started_t is not None:
                dur = max(0.0, float(env.t) - loss_started_t)
                reacquire_times.append(dur)
                if dur >= 0.5:
                    committed_reacquire_times.append(dur)
                if loss_was_true_fov_exit and dur >= 0.5:
                    true_fov_reacquire_times.append(dur)
            loss_started_t = None
            loss_was_true_fov_exit = False
        applied = np.asarray(next_info.get("action_applied", np.zeros(4)), dtype=np.float64)
        axy = applied[:2] * float(env.action_cfg.accel_xy_max)
        if next_info["valid"]:
            roll_vals.append(math.degrees(float(env.dynamics.roll)))
            pitch_vals.append(math.degrees(float(env.dynamics.pitch)))
            lat_accel.append(float(np.linalg.norm(axy)))
            if prev_xy_valid:
                lat_delta.append(float(np.linalg.norm(axy - prev_xy)))
            if prev_dir is not None:
                n_now = float(np.linalg.norm(axy))
                n_prev = float(np.linalg.norm(prev_dir))
                if n_now > 1.0 and n_prev > 1.0:
                    cosang = float(np.clip((axy @ prev_dir) / (n_now * n_prev), -1.0, 1.0))
                    if math.degrees(math.acos(cosang)) > 60.0:
                        lat_turns.append(1)
            prev_dir = axy.copy()
            prev_xy = axy.copy()
            prev_xy_valid = True
        else:
            prev_xy_valid = False
            prev_dir = None

        obs, info = obs_next, next_info
        step += 1
        done = bool(term or trunc)

    outcome = info.get("outcome", "unknown")
    last_window_start = max(0, step - 20)
    last_window_risk = [risk for idx, valid, risk in risk_by_step
                        if idx >= last_window_start and valid]
    row = {
        "outcome": outcome,
        "hit": int(outcome == "hit"),
        # "Blind hit": the episode terminates with a hit while the last
        # pre-step observation was already invalid (state-machine coast/brake
        # happened to carry the interceptor inside the hit radius). This
        # matches the trace-based definition used in the baseline audit.
        "hit_pre_valid": int(outcome == "hit" and end_pre_valid),
        "hit_blind": int(outcome == "hit" and not end_pre_valid),
        "fov_lost": int(outcome == "fov_lost"),
        "ground": int(outcome == "ground"),
        "timeout": int(outcome == "timeout"),
        "min_dist": float(info.get("min_dist", env.min_dist)),
        "steps": int(info.get("episode_steps", env.steps)),
        "reward": float(np.sum(rewards)),
        "visible_rate": _safe_mean(visible),
        "true_visible_rate": _safe_mean(true_visible_vals),
        "ttc_valid_rate": _safe_mean(ttc_valid),
        "mean_ttc_confidence": _safe_mean(ttc_conf),
        "mean_fov_risk": _safe_mean(fov_risk),
        "mean_fov_risk_valid_only": _safe_mean(valid_fov_risk),
        "mean_fov_risk_last_1s_visible": _safe_mean(last_window_risk),
        "mean_fov_margin_x_rad": _safe_mean(margin_x),
        "mean_fov_margin_y_rad": _safe_mean(margin_y),
        "bbox_truncated_rate": _safe_mean(bbox_truncated),
        "action_saturation_rate": float(np.mean(action_saturation)) if action_saturation else float("nan"),
        "mean_action_delta_sq": float(np.mean(action_deltas)) if action_deltas else float("nan"),
        "mean_teacher_student_action_delta_l2": _safe_mean(teacher_action_deltas),
        "max_teacher_student_action_delta_l2": float(max_teacher_action_delta),
        "first_action_divergence_step": first_action_divergence,
        "first_high_fov_risk_step": first_high_fov_risk,
        "first_detection_invalid_step": first_detection_invalid,
        "first_ttc_invalid_step": first_ttc_invalid,
        "first_ttc_urgent_step": first_ttc_urgent,
        "first_bbox_truncated_step": first_bbox_truncated,
        "action_stats_valid": int(bool(action_saturation)),
        "action_override_rate": float(override_steps / max(1, len(visible))),
        "mode": env.episode_mode,
        "episode_seed": int(seed),
        # SITL-domain diagnostics:
        "min_dist_20hz": float(min_dist_20hz) if np.isfinite(min_dist_20hz) else float("nan"),
        "closing_speed_at_min": float(closing_at_min),
        "gps_proxy_min": float(gps_proxy_min) if np.isfinite(gps_proxy_min) else float("nan"),
        "roll_rms_deg": float(np.sqrt(np.mean(np.square(roll_vals)))) if roll_vals else float("nan"),
        "roll_p95_deg": float(np.percentile(roll_vals, 95)) if roll_vals else float("nan"),
        "roll_max_deg": float(np.max(roll_vals)) if roll_vals else float("nan"),
        "pitch_mean_deg": float(np.mean(pitch_vals)) if pitch_vals else float("nan"),
        "lateral_accel_rms": float(np.sqrt(np.mean(np.square(lat_accel)))) if lat_accel else float("nan"),
        "lateral_accel_p95": float(np.percentile(lat_accel, 95)) if lat_accel else float("nan"),
        "lateral_accel_gt43_frac": float(np.mean(np.asarray(lat_accel) > 4.3)) if lat_accel else float("nan"),
        "lateral_action_delta_rms": float(np.sqrt(np.mean(np.square(lat_delta)))) if lat_delta else float("nan"),
        "lateral_turn_gt60_per_s": (
            float(len(lat_turns) / max(step * dt, 1e-9))
            if lat_accel else float("nan")),
        "max_lost_count": int(max_lost_count),
        "committed_loss": int(committed_loss),
        "reacquire_count": int(reacquire_count),
        "recovery_owned_steps": int(recovery_owned_steps),
        "recovery_owned_rate": float(recovery_owned_steps / max(1, len(visible))),
        "recovery_episode": int(recovery_owned_steps > 0),
        "mean_reacquire_time_s": _safe_mean(reacquire_times),
        "reacquire_within_1s": int(any(t <= 1.0 for t in reacquire_times)),
        "reacquire_within_2s": int(any(t <= 2.0 for t in reacquire_times)),
        "hit_after_reacquire": int(outcome == "hit" and reacquire_count > 0),
        "committed_reacquire_count": int(len(committed_reacquire_times)),
        "committed_reacquire_within_2s": int(any(t <= 2.0 for t in committed_reacquire_times)),
        "committed_reacquire_time_s": (
            float(np.mean(committed_reacquire_times)) if committed_reacquire_times else float("nan")),
        "true_fov_loss_steps": int(true_fov_loss_steps),
        "detector_only_loss_steps": int(detector_only_loss_steps),
        "true_fov_lost_episode": int(true_fov_lost_episode),
        "true_fov_reacquire_within_2s": int(
            outcome == "hit" or any(t <= 2.0 for t in true_fov_reacquire_times))
            if true_fov_lost_episode else 0,
        "impairment_bursts": int(getattr(getattr(env, "impairment", None), "bursts", 0)),
        "impairment_dropped_raw_frames": int(
            getattr(getattr(env, "impairment", None), "dropped_raw_frames", 0)),
        "loss_event_count": int(loss_event_count),
        "loss_event_dist_m": float(
            first_loss_event.get("dist_m", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_bearing_rad": float(
            first_loss_event.get("bearing_rad", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_elevation_rad": float(
            first_loss_event.get("elevation_rad", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_roll_deg": float(
            first_loss_event.get("roll_deg", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_yaw_rate_rad_s": float(
            first_loss_event.get("yaw_rate_rad_s", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_target_speed_mps": float(
            first_loss_event.get("target_speed_mps", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_fov_margin_x_rad": float(
            first_loss_event.get("fov_margin_x_rad", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_fov_margin_y_rad": float(
            first_loss_event.get("fov_margin_y_rad", float("nan"))) if first_loss_event else float("nan"),
        "loss_event_actor_owned": (
            int(bool(first_loss_event.get("actor_owned", False))) if first_loss_event else 0),
        "loss_event_true_visible": (
            int(bool(first_loss_event.get("true_visible", False))) if first_loss_event else 0),
        "true_fov_loss_event_count": int(1 if first_true_fov_loss is not None else 0),
        "true_fov_loss_event_dist_m": float(
            first_true_fov_loss.get("dist_m", float("nan"))) if first_true_fov_loss else float("nan"),
        "true_fov_loss_event_bearing_rad": float(
            first_true_fov_loss.get("bearing_rad", float("nan"))) if first_true_fov_loss else float("nan"),
        "true_fov_loss_event_elevation_rad": float(
            first_true_fov_loss.get("elevation_rad", float("nan"))) if first_true_fov_loss else float("nan"),
        "true_fov_loss_event_target_speed_mps": float(
            first_true_fov_loss.get("target_speed_mps", float("nan"))) if first_true_fov_loss else float("nan"),
        "true_fov_loss_event_roll_deg": float(
            first_true_fov_loss.get("roll_deg", float("nan"))) if first_true_fov_loss else float("nan"),
        "true_fov_loss_event_fov_margin_x_rad": float(
            first_true_fov_loss.get("fov_margin_x_rad", float("nan"))) if first_true_fov_loss else float("nan"),
        "true_fov_loss_event_los_rate_rad_s": float(
            first_true_fov_loss.get("los_rate_rad_s", float("nan"))) if first_true_fov_loss else float("nan"),
        "reward_components": components,
    }
    if trace_path is not None:
        _write_trace(trace_rows, trace_path)
    return row

# ---------------------------------------------------------------------------
# Batched / parallel full-episode evaluation
#
# Why process-parallel episodes instead of one batched GRU forward pass?
# A batched recurrent forward pass is not bit-identical to batch-1 inference
# (PyTorch uses different GEMM/GEMV kernels per batch size), so closed-loop
# trajectories diverge by ~1e-6 in actions and can shift min_dist by millimetres
# or even flip a boundary outcome. The environment step (pure Python/numpy) is
# also ~80-90% of wall time on both CPU and GPU, so batching the actor alone
# barely helps. Running each episode through the exact `run_episode` code path
# in an independent worker process gives (a) per-episode results identical to
# `evaluate_policy` down to the last bit, and (b) real speed-up from parallel
# environment stepping.
# ---------------------------------------------------------------------------
_BATCHED_WORKER = None
_BATCHED_DEFAULT_GPU_WORKERS = 8


def _batched_worker_init(cfg, state_dict, device, threads=1):
    """Initialise one worker process: own RNG, own model copy, own device."""
    global _BATCHED_WORKER
    try:
        torch.set_num_threads(max(1, int(threads)))
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass
    dev = torch.device(device)
    model = None
    if state_dict is not None:
        model = ActorCritic(cfg.model).to(dev)
        model.load_state_dict(state_dict)
        model.eval()
    _BATCHED_WORKER = (cfg, model, dev)


def _batched_worker_run(task):
    """Run one fixed-seed episode through the exact sequential code path."""
    episode, seed, mode, policy, threshold = task
    cfg, model, dev = _BATCHED_WORKER
    env = SVPNTTCInterceptEnv(cfg, mode=mode, seed=seed)
    row = run_episode(env, model, dev, policy, seed, None, threshold)
    row["episode"] = int(episode)
    return row


def evaluate_policy_batched(cfg, model, policy="rl", episodes=100, mode="mixed",
                            seed=800000, device="cpu", batch_size=16,
                            action_divergence_threshold=0.15, trace_dir=None,
                            workers=None, mp_context=None):
    """Fixed-seed evaluation with ``batch_size`` concurrent episode workers.

    Returns ``(rows, summary)`` identical to ``evaluate_policy`` for the same
    arguments: episode ``i`` always uses seed ``seed + i`` and its own env RNG
    and recurrent hidden state, and every row is produced by the exact
    ``run_episode`` code path.

    ``batch_size`` is the number of episodes evaluated concurrently. On CPU
    workers are forked (cheap, shared memory); on CUDA they are spawned and
    default to at most ``_BATCHED_DEFAULT_GPU_WORKERS`` processes to bound GPU
    memory (pass ``workers`` explicitly to override).

    A non-empty ``trace_dir`` is not batched: it falls back to the sequential
    implementation so per-step trace CSVs are bit-identical to before.
    """
    episodes = int(episodes)
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if policy != "svpn" and model is None:
        raise ValueError(f"model is required for policy={policy!r}")
    if trace_dir or episodes == 1 or batch_size == 1:
        return evaluate_policy(
            cfg, model, policy=policy, episodes=episodes, mode=mode, seed=seed,
            device=device, trace_dir=trace_dir,
            action_divergence_threshold=action_divergence_threshold, batch_size=1)

    device_obj = torch.device(device)
    # Only CUDA-model policies need CUDA in workers; SVPN and CPU evaluation
    # never touch the GPU, so they can always use lightweight forked workers.
    needs_cuda_model = policy != "svpn" and device_obj.type == "cuda"
    worker_device = str(device_obj) if needs_cuda_model else "cpu"
    if workers is None:
        n_workers = min(batch_size, episodes)
        if needs_cuda_model:
            n_workers = min(n_workers, _BATCHED_DEFAULT_GPU_WORKERS)
    else:
        n_workers = min(int(workers), episodes)
    n_workers = max(1, int(n_workers))
    if n_workers <= 1:
        return evaluate_policy(
            cfg, model, policy=policy, episodes=episodes, mode=mode, seed=seed,
            device=device, trace_dir=None,
            action_divergence_threshold=action_divergence_threshold, batch_size=1)

    state_dict = None
    if policy != "svpn" and model is not None:
        state_dict = {k: v.detach().to("cpu").clone()
                      for k, v in model.state_dict().items()}

    if mp_context is None:
        mp_context = "spawn" if needs_cuda_model else "fork"
    ctx = multiprocessing.get_context(mp_context)
    tasks = [(i, seed + i, mode, policy, float(action_divergence_threshold))
             for i in range(episodes)]
    with ctx.Pool(processes=n_workers, initializer=_batched_worker_init,
                  initargs=(cfg, state_dict, worker_device, 1)) as pool:
        rows = list(pool.map(_batched_worker_run, tasks, chunksize=1))
    for i, row in enumerate(rows):
        row["episode"] = int(i)
    return rows, _summarize_rows(rows)


def evaluate_policy(cfg, model, policy="rl", episodes=100, mode="mixed",
                    seed=800000, device="cpu", trace_dir=None,
                    action_divergence_threshold=0.15, batch_size=1):
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    # ``batch_size=1`` (default) keeps the historical sequential behaviour
    # bit-for-bit. ``trace_dir`` always uses the sequential path.
    if batch_size > 1 and trace_dir is None:
        return evaluate_policy_batched(
            cfg, model, policy=policy, episodes=episodes, mode=mode, seed=seed,
            device=device, batch_size=batch_size,
            action_divergence_threshold=action_divergence_threshold)
    rows = []
    for i in range(int(episodes)):
        env = SVPNTTCInterceptEnv(cfg, mode=mode, seed=seed + i)
        trace_path = None
        if trace_dir:
            trace_path = Path(trace_dir) / f"{mode}_episode_{seed+i}.csv"
        row = run_episode(
            env, model, device, policy, seed + i, trace_path,
            action_divergence_threshold)
        row["episode"] = i
        rows.append(row)
    if not rows:
        raise ValueError("episodes must be positive")
    return rows, _summarize_rows(rows)

def write_rows(rows, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    flat = []
    for row in rows:
        item = {k: v for k, v in row.items() if k != "reward_components"}
        item.update({f"reward_{k}": v for k, v in row["reward_components"].items()})
        flat.append(item)
    fields = sorted({k for row in flat for k in row})
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--policy", choices=["svpn", "bc", "rl"], default="rl")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--mode", default="mixed")
    ap.add_argument("--seed", type=int, default=800000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/v5_eval.csv")
    ap.add_argument("--trace-dir", default=None)
    ap.add_argument("--action-divergence-threshold", type=float, default=0.15)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Concurrent evaluation workers (1 = historical sequential mode)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    model = None
    if a.policy != "svpn":
        if not a.ckpt:
            ap.error("--ckpt is required for --policy bc or rl")
        model = ActorCritic(cfg.model).to(a.device)
        ckpt = load_actor_checkpoint(model, a.ckpt, map_location=a.device)
        from ..models.policy import validate_checkpoint_for_config
        validate_checkpoint_for_config(ckpt, cfg)
        model.eval()
    else:
        # SVPN has no teacher label during loss; evaluate its state-machine
        # fallback, not the PPO-owned recovery window.
        cfg.loss.policy_recovery_steps = 0
    rows, summary = evaluate_policy(
        cfg, model, policy=a.policy, episodes=a.episodes, mode=a.mode,
        seed=a.seed, device=a.device, trace_dir=a.trace_dir,
        action_divergence_threshold=a.action_divergence_threshold,
        batch_size=a.batch_size)
    write_rows(rows, a.out)
    print(f"policy={a.policy} mode={a.mode} seed={a.seed} episodes={a.episodes}")
    for key, value in summary.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    print(f"Saved episode-level results: {a.out}")

if __name__ == "__main__":
    main()
