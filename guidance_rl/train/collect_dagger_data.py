"""DAgger aggregation with explicit action-ownership and GRU-reset metadata.

The student visits states using a teacher/student mixture. The label stored for
every observation is the strict SVPN-TTC action; state-machine override frames
are retained for audit and excluded from BC by policy_action_mask.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from ..config import load_config
from ..envs.impairment import validate_impairment_section
from ..features import (FEATURE_VERSION, FEATURE_NAMES,
                        ACTION_CONTRACT_VERSION, ACTION_CONTRACT)
from ..estimator_aux import (
    ESTIMATOR_AUX_VERSION, INPUT_FIELDS, LABEL_FIELDS, euler_rates_to_body_rates,
)
from ..data_contract import (
    DATASET_SCHEMA_VERSION, RECURRENT_RESET_CONTRACT_VERSION, CAMERA_FRAME,
    camera_signature, validate_dataset,
)
from ..geometry import R_C2B
from ..envs import SVPNTTCInterceptEnv
from ..eval.state_diagnostics import REFERENCE_SPECS, reference_action
from ..models.policy import ActorCritic, load_actor_checkpoint


def _impairment_metadata(cfg):
    """Provenance string for the SITL-domain impairment profile (if any)."""
    section = getattr(cfg.env, "impairment", None)
    return json.dumps({
        "configured": section is not None,
        "params": (validate_impairment_section(section)
                   if section is not None else None),
    }, sort_keys=True)


def _teacher_filter_metadata(cfg):
    """Provenance string for the V5.3.1 teacher-label low-pass filter."""
    section = getattr(cfg.env, "teacher_filter", None)
    if section is None:
        return json.dumps({"configured": False})
    values = vars(section) if hasattr(section, "__dict__") else dict(section)
    return json.dumps({"configured": True, "params": values}, sort_keys=True, default=str)


def _load_base(path, cfg):
    if not path:
        return None
    with np.load(path, allow_pickle=False) as data:
        return validate_dataset(data, cfg)


def collect(cfg, policy, episodes, out, seed, mode, beta_start, beta_end,
            device, base_data=None, failure_outcomes=None, min_max_lost=0,
            max_max_lost=-1, min_min_dist=None, max_min_dist=None,
            aux_labels=False, aux_estimator=False):
    # BC/DAgger cannot supervise blind recovery frames; collect with the
    # state-machine fallback exactly like V5.2 (PPO trains recovery on-policy).
    cfg = copy.deepcopy(cfg)
    if int(getattr(cfg.loss, "policy_recovery_steps", 0)) != 0:
        print("[DAgger] collection disables loss.policy_recovery_steps "
              f"({cfg.loss.policy_recovery_steps} -> 0) because lost frames have no teacher label")
        cfg.loss.policy_recovery_steps = 0
    if int(episodes) < 1:
        raise ValueError("episodes must be positive")
    signature = camera_signature(cfg)
    base = _load_base(base_data, cfg)
    if (aux_labels or aux_estimator) and base is not None:
        raise ValueError(
            "--aux-labels/--aux-estimator currently support a fresh collection "
            "(no --base-data); legacy base rows have no raw estimator signals "
            "or privileged omega labels.")

    names = (
        "obs", "action", "behavior_action", "action_applied", "done", "episode_id",
        "policy_action_mask", "transition_policy_mask", "recurrent_reset",
        "recurrent_reset_reason", "action_source", "student_action", "behavior_source",
        "transition_episode_seed",
    )
    buffers = {key: [] for key in names}
    aux_buffers = {
        "action_true_omega": [],
        "true_los_omega_ned": [],
    } if aux_labels else None
    est_buffers = {
        key: [] for key in (
            "bbox_xywh", "bbox_valid", "bbox_truncated", "observation_time_s",
            "own_pos_ned", "own_vel_ned", "own_euler_rpy", "own_body_rates",
            "own_accel_ned", "true_los_omega_ned", "true_target_pos_ned",
            "true_target_vel_ned",
        )
    } if aux_estimator else None
    episode_ends, episode_modes, episode_outcomes, episode_seeds = [], [], [], []
    if base is not None:
        for key in names:
            buffers[key] = base[key].tolist()
        episode_ends = base["episode_ends"].tolist()
        episode_modes = base["episode_modes"].tolist()
        episode_outcomes = base["episode_outcomes"].tolist()
        episode_seeds = base["episode_seeds"].tolist()
    base_offset = len(buffers["obs"])
    first_new_episode_id = len(episode_ends)

    env = SVPNTTCInterceptEnv(cfg, mode=mode, seed=seed)
    policy.eval()
    rng = np.random.default_rng(seed + 7919)
    failure_outcomes = set(failure_outcomes or [])
    kept_new_episodes = 0

    for ep in range(int(episodes)):
        episode_seed = int(seed + ep)
        if episode_seed in set(map(int, episode_seeds)):
            raise ValueError(f"DAgger episode seed {episode_seed} overlaps the base dataset.")
        obs, info = env.reset(seed=episode_seed)
        hidden = policy.actor.initial_hidden(1, device)
        done = False
        episode_id = first_new_episode_id + kept_new_episodes
        episode_start = len(buffers["obs"])
        max_lost = 0
        beta = float(beta_start + (beta_end - beta_start) * (ep / max(episodes - 1, 1)))
        while not done:
            if info.get("recurrent_reset", False):
                hidden.zero_()
            x = torch.from_numpy(obs[None]).to(device)
            priv = torch.from_numpy(info["priv_obs"][None]).to(device)
            with torch.no_grad():
                student_t, _logp, _value, hidden = policy.act(
                    x, priv, hidden, deterministic=True)
            student_action = student_t[0].cpu().numpy().astype(np.float32)
            teacher_action = np.asarray(info["teacher_action"], dtype=np.float32)
            policy_mask = float(info["policy_action_mask"])
            if aux_buffers is not None or est_buffers is not None:
                if policy_mask > 0.5 and env.last_output is not None:
                    rel = np.asarray(env.target_pos - env.dynamics.pos, dtype=np.float64)
                    relv = np.asarray(env.target_vel - env.dynamics.vel, dtype=np.float64)
                    dist = float(np.linalg.norm(rel))
                    omega = (np.cross(rel, relv) / (dist * dist)
                             if dist > 1e-9 else np.zeros(3, dtype=np.float64))
                else:
                    omega = np.zeros(3, dtype=np.float64)
                if aux_buffers is not None:
                    if policy_mask > 0.5 and env.last_output is not None:
                        true_action = reference_action(
                            env, info, REFERENCE_SPECS["true_omega"])
                    else:
                        true_action = np.zeros(4, dtype=np.float32)
                    aux_buffers["action_true_omega"].append(
                        np.asarray(true_action, dtype=np.float32).tolist())
                    aux_buffers["true_los_omega_ned"].append(
                        np.asarray(omega, dtype=np.float32).tolist())
                if est_buffers is not None:
                    valid = bool(policy_mask > 0.5)
                    det = env.last_det if valid else None
                    box = env.last_box if valid else None
                    bbox = (np.asarray(det, dtype=np.float64)
                            if det is not None else np.zeros(4, dtype=np.float64))
                    euler = np.asarray([
                        env.dynamics.roll, env.dynamics.pitch, env.dynamics.yaw
                    ], dtype=np.float64)
                    euler_rates = np.asarray([
                        env.dynamics.roll_rate, env.dynamics.pitch_rate,
                        env.dynamics.yaw_rate,
                    ], dtype=np.float64)
                    own_accel = (np.asarray(env.dynamics.acc, dtype=np.float64)
                                 - float(env.dynamics.drag)
                                 * np.asarray(env.dynamics.vel, dtype=np.float64))
                    est_buffers["bbox_xywh"].append(bbox.astype(np.float32).tolist())
                    est_buffers["bbox_valid"].append(1.0 if valid else 0.0)
                    est_buffers["bbox_truncated"].append(
                        1.0 if (valid and box is not None and bool(box.truncated)) else 0.0)
                    est_buffers["observation_time_s"].append(float(env.t))
                    est_buffers["own_pos_ned"].append(
                        np.asarray(env.dynamics.pos, dtype=np.float32).tolist())
                    est_buffers["own_vel_ned"].append(
                        np.asarray(env.dynamics.vel, dtype=np.float32).tolist())
                    est_buffers["own_euler_rpy"].append(
                        euler.astype(np.float32).tolist())
                    est_buffers["own_body_rates"].append(
                        euler_rates_to_body_rates(euler, euler_rates)
                        .astype(np.float32).tolist())
                    est_buffers["own_accel_ned"].append(
                        own_accel.astype(np.float32).tolist())
                    est_buffers["true_los_omega_ned"].append(
                        np.asarray(omega, dtype=np.float32).tolist())
                    est_buffers["true_target_pos_ned"].append(
                        np.asarray(env.target_pos, dtype=np.float32).tolist())
                    est_buffers["true_target_vel_ned"].append(
                        np.asarray(env.target_vel, dtype=np.float32).tolist())

            # Teacher mix is sampled only where the Actor owns the action.
            # Invalid/lost frames always use the state-machine override path.
            if policy_mask < 0.5:
                behavior_action = teacher_action.copy()
                behavior_source = "state_machine_override"
            elif rng.random() < beta:
                behavior_action = teacher_action.copy()
                behavior_source = "teacher"
            else:
                behavior_action = student_action.copy()
                behavior_source = "student"

            buffers["obs"].append(obs.astype(np.float32).tolist())
            buffers["action"].append(teacher_action.tolist())
            buffers["behavior_action"].append(behavior_action.tolist())
            buffers["policy_action_mask"].append(policy_mask)
            buffers["recurrent_reset"].append(float(info["recurrent_reset"]))
            buffers["recurrent_reset_reason"].append(str(info["recurrent_reset_reason"]))
            buffers["action_source"].append(str(info["action_source"]))
            buffers["student_action"].append(student_action.tolist())
            buffers["behavior_source"].append(behavior_source)
            buffers["transition_episode_seed"].append(episode_seed)
            buffers["episode_id"].append(episode_id)
            buffers["done"].append(0.0)

            obs2, _reward, term, trunc, info2 = env.step(behavior_action)
            done = bool(term or trunc)
            max_lost = max(max_lost, int(info2.get("lost_count", 0) or 0))
            transition_mask = float(info2["transition_policy_mask"])
            if abs(transition_mask - policy_mask) > 1e-6:
                raise RuntimeError("DAgger action-mask alignment mismatch.")
            buffers["transition_policy_mask"].append(transition_mask)
            buffers["action_applied"].append(
                np.asarray(info2["action_applied"], dtype=np.float32).tolist())
            if done:
                buffers["done"][-1] = 1.0
                outcome = str(info2.get("outcome", "unknown"))
                keep = True
                if failure_outcomes:
                    if "miss" in failure_outcomes:
                        keep = outcome != "hit"
                    else:
                        keep = outcome in failure_outcomes
                if int(min_max_lost) > 0:
                    keep = keep and max_lost >= int(min_max_lost)
                if int(max_max_lost) >= 0:
                    keep = keep and max_lost <= int(max_max_lost)
                terminal_min_dist = float(info2.get("min_dist", float("nan")))
                if min_min_dist is not None:
                    keep = keep and np.isfinite(terminal_min_dist) and terminal_min_dist >= float(min_min_dist)
                if max_min_dist is not None:
                    keep = keep and np.isfinite(terminal_min_dist) and terminal_min_dist <= float(max_min_dist)
                if keep:
                    episode_ends.append(len(buffers["obs"]))
                    episode_modes.append(str(env.episode_mode))
                    episode_outcomes.append(outcome)
                    episode_seeds.append(episode_seed)
                    kept_new_episodes += 1
                else:
                    # Failure-state targeted DAgger: drop trajectories that do
                    # not match the requested failure signature (schema-8
                    # episode_ids/ends must stay contiguous).
                    for key in names:
                        del buffers[key][episode_start:]
                    if aux_buffers is not None:
                        for key in aux_buffers:
                            del aux_buffers[key][episode_start:]
                    if est_buffers is not None:
                        for key in est_buffers:
                            del est_buffers[key][episode_start:]
            else:
                obs, info = obs2, info2

        if (ep + 1) % max(1, min(25, episodes // 5 or 1)) == 0:
            print(f"[DAgger] {ep+1}/{episodes} episodes beta={beta:.3f} "
                  f"new_transitions={len(buffers['obs'])-base_offset:,}")

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "teacher_dataset.npz"
    payload = {
        "obs": np.asarray(buffers["obs"], dtype=np.float32),
        "action": np.asarray(buffers["action"], dtype=np.float32),
        "behavior_action": np.asarray(buffers["behavior_action"], dtype=np.float32),
        "action_applied": np.asarray(buffers["action_applied"], dtype=np.float32),
        "done": np.asarray(buffers["done"], dtype=np.float32),
        "episode_ends": np.asarray(episode_ends, dtype=np.int64),
        "episode_id": np.asarray(buffers["episode_id"], dtype=np.int64),
        "episode_modes": np.asarray(episode_modes, dtype="U32"),
        "episode_outcomes": np.asarray(episode_outcomes, dtype="U32"),
        "policy_action_mask": np.asarray(buffers["policy_action_mask"], dtype=np.float32),
        "transition_policy_mask": np.asarray(buffers["transition_policy_mask"], dtype=np.float32),
        "recurrent_reset": np.asarray(buffers["recurrent_reset"], dtype=np.float32),
        "recurrent_reset_reason": np.asarray(buffers["recurrent_reset_reason"], dtype="U32"),
        "action_source": np.asarray(buffers["action_source"], dtype="U32"),
        "student_action": np.asarray(buffers["student_action"], dtype=np.float32),
        "behavior_source": np.asarray(buffers["behavior_source"], dtype="U32"),
        "episode_seeds": np.asarray(episode_seeds, dtype=np.int64),
        "transition_episode_seed": np.asarray(buffers["transition_episode_seed"], dtype=np.int64),
        "feature_version": np.asarray(FEATURE_VERSION, dtype=np.int64),
        "feature_names": np.asarray(FEATURE_NAMES, dtype="U64"),
        "dataset_schema_version": np.asarray(DATASET_SCHEMA_VERSION, dtype=np.int64),
        "recurrent_reset_contract_version": np.asarray(RECURRENT_RESET_CONTRACT_VERSION, dtype=np.int64),
        "camera_signature": signature,
        "camera_frame": np.asarray(CAMERA_FRAME),
        "camera_to_body": np.asarray(R_C2B, dtype=np.float64),
        "action_contract_version": np.asarray(ACTION_CONTRACT_VERSION, dtype=np.int64),
        "action_contract": np.asarray(ACTION_CONTRACT),
        "yaw_delta_max_rad": np.asarray(np.pi, dtype=np.float32),
        "seed": np.asarray(seed, dtype=np.int64),
        "collection_mode": np.asarray(mode),
        "dataset_kind": np.asarray("dagger_aggregate"),
        "dagger_policy": np.asarray("student"),
        "dagger_teacher_mix": np.asarray([beta_start, beta_end], dtype=np.float32),
        "base_data": np.asarray(str(base_data or "")),
        "state_machine_coast_steps": np.asarray(cfg.loss.coast_steps, dtype=np.int64),
        "state_machine_lost_steps": np.asarray(cfg.loss.lost_steps, dtype=np.int64),
        "policy_rate_hz": np.asarray(1.0 / float(cfg.dynamics.dt), dtype=np.float64),
        "collection_impairment": np.asarray(_impairment_metadata(cfg)),
        "collection_teacher_filter": np.asarray(_teacher_filter_metadata(cfg)),
        "dagger_filter": np.asarray(json.dumps({
            "failure_outcomes": sorted(failure_outcomes),
            "min_max_lost": int(min_max_lost),
            "max_max_lost": int(max_max_lost),
            "min_min_dist": None if min_min_dist is None else float(min_min_dist),
            "max_min_dist": None if max_min_dist is None else float(max_min_dist),
            "requested_episodes": int(episodes),
            "kept_new_episodes": int(kept_new_episodes),
        }, sort_keys=True)),
    }
    validate_dataset(payload, cfg)
    np.savez_compressed(output, **payload)
    if aux_buffers is not None:
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        aux_payload = {
            "action_true_omega": np.asarray(
                aux_buffers["action_true_omega"], dtype=np.float32),
            "true_los_omega_ned": np.asarray(
                aux_buffers["true_los_omega_ned"], dtype=np.float32),
            "policy_action_mask": np.asarray(
                buffers["policy_action_mask"], dtype=np.float32),
            "episode_ends": np.asarray(episode_ends, dtype=np.int64),
            "episode_seeds": np.asarray(episode_seeds, dtype=np.int64),
            "dataset_sha256": np.asarray(digest),
        }
        if len(aux_payload["action_true_omega"]) != len(payload["obs"]):
            raise RuntimeError("Auxiliary labels are not transition-aligned.")
        np.savez_compressed(out_dir / "aux_labels.npz", **aux_payload)
        print(f"Saved auxiliary privileged labels: {out_dir / 'aux_labels.npz'}")
    if est_buffers is not None:
        digest = hashlib.sha256(output.read_bytes()).hexdigest()
        aux_payload = {
            key: np.asarray(est_buffers[key], dtype=np.float32)
            for key in INPUT_FIELDS + LABEL_FIELDS
        }
        aux_payload.update({
            "policy_action_mask": np.asarray(
                buffers["policy_action_mask"], dtype=np.float32),
            "episode_ends": np.asarray(episode_ends, dtype=np.int64),
            "episode_seeds": np.asarray(episode_seeds, dtype=np.int64),
            "dataset_sha256": np.asarray(digest),
            "estimator_aux_version": np.asarray(
                ESTIMATOR_AUX_VERSION, dtype=np.int64),
            "signal_names": np.asarray(INPUT_FIELDS),
            "target_size_w_m": np.asarray(
                float(cfg.camera.target_size_w), dtype=np.float32),
            "target_size_h_m": np.asarray(
                float(cfg.camera.target_size_h), dtype=np.float32),
            "target_size_jitter": np.asarray(
                float(cfg.camera.target_size_jitter), dtype=np.float32),
            "pixel_noise_frac": np.asarray(
                float(cfg.camera.pixel_noise_frac), dtype=np.float32),
            "size_noise_frac": np.asarray(
                float(cfg.camera.size_noise_frac), dtype=np.float32),
            "pixel_noise_floor_px": np.asarray(
                float(getattr(env.impairment, "pixel_noise_floor_px", 0.0)),
                dtype=np.float32),
            "observation_rate_hz": np.asarray(
                1.0 / float(cfg.dynamics.dt), dtype=np.float32),
        })
        if len(aux_payload["true_los_omega_ned"]) != len(payload["obs"]):
            raise RuntimeError("Estimator auxiliary data is not transition-aligned.")
        np.savez_compressed(out_dir / "aux_estimator.npz", **aux_payload)
        print(f"Saved estimator auxiliary observations: {out_dir / 'aux_estimator.npz'}")
    print(f"Saved aggregated V5 dataset: {output} ({len(buffers['obs']):,} transitions)")
    print(f"Actor-owned frames: {int(np.sum(payload['policy_action_mask'])):,}; "
          f"state-machine override frames: {len(payload['policy_action_mask'])-int(np.sum(payload['policy_action_mask'])):,}; "
          f"recurrent resets: {int(np.sum(payload['recurrent_reset']))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--policy-ckpt", required=True)
    ap.add_argument("--base-data", default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--mode", default="mixed")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--round-index", type=int, default=0,
                    help="Zero-based DAgger round; selects a disjoint seed block by default.")
    ap.add_argument("--beta-start", type=float, default=None)
    ap.add_argument("--beta-end", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--failure-outcomes", default="",
                    help="Comma-separated outcomes to keep (fov_lost,ground,timeout) "
                         "or 'miss' for every non-hit episode. Empty keeps all.")
    ap.add_argument("--min-max-lost", type=int, default=0,
                    help="Keep only episodes whose maximum consecutive loss "
                         "reached this many policy frames (e.g. 25 = committed loss).")
    ap.add_argument("--max-max-lost", type=int, default=-1,
                    help="Optional upper bound on max consecutive loss frames "
                         "(e.g. 24 = no committed loss).")
    ap.add_argument("--min-min-dist", type=float, default=None,
                    help="Optional minimum terminal/segment min distance (m).")
    ap.add_argument("--max-min-dist", type=float, default=None,
                    help="Optional maximum terminal/segment min distance (m).")
    ap.add_argument("--aux-labels", action="store_true",
                    help="Write privileged true-omega/true-omega-teacher labels "
                         "to aux_labels.npz (fresh collection only).")
    ap.add_argument("--aux-estimator", action="store_true",
                    help="Write deployable raw estimator observations plus "
                         "privileged labels to aux_estimator.npz (fresh collection only).")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.episodes is not None and a.episodes < 1:
        ap.error("--episodes must be positive")
    model = ActorCritic(cfg.model).to(a.device)
    load_actor_checkpoint(model, a.policy_ckpt, map_location=a.device)
    beta_start = cfg.dagger.teacher_mix_start if a.beta_start is None else a.beta_start
    beta_end = cfg.dagger.teacher_mix_end if a.beta_end is None else a.beta_end
    if not (0.0 <= beta_start <= 1.0 and 0.0 <= beta_end <= 1.0):
        ap.error("teacher mix probabilities must be in [0,1]")
    episodes = int(a.episodes or cfg.dagger.episodes_per_round)
    seed = int(a.seed if a.seed is not None else
               cfg.dagger.seed_start + a.round_index * episodes)
    out = a.out or f"data/v5_2/dagger/round{a.round_index + 1}"
    failure_outcomes = [v.strip() for v in str(a.failure_outcomes).replace(",", " ").split()
                        if v.strip()]
    collect(cfg, model, episodes, out, seed, a.mode,
            beta_start, beta_end, a.device, a.base_data,
            failure_outcomes=failure_outcomes, min_max_lost=int(a.min_max_lost),
            max_max_lost=int(a.max_max_lost),
            min_min_dist=a.min_min_dist, max_min_dist=a.max_min_dist,
            aux_labels=bool(a.aux_labels), aux_estimator=bool(a.aux_estimator))


if __name__ == "__main__":
    main()
