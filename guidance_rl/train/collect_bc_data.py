"""Collect schema-8 V5.2 demonstrations from the strict SVPN-TTC teacher.

Each record is aligned to the observation on which the actor would run. The
record explicitly stores action ownership, the applied action, and recurrent
reset events; state-machine override labels are retained for audit but masked
from the BC loss.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np

from ..config import load_config
from ..envs.impairment import validate_impairment_section
from ..features import (FEATURE_VERSION, FEATURE_NAMES,
                        ACTION_CONTRACT_VERSION, ACTION_CONTRACT)
from ..data_contract import (
    DATASET_SCHEMA_VERSION, RECURRENT_RESET_CONTRACT_VERSION, CAMERA_FRAME,
    camera_signature, validate_dataset,
)
from ..geometry import R_C2B
from ..envs import SVPNTTCInterceptEnv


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


def collect(cfg, episodes, out, seed=0, mode="mixed"):
    # V5.3 policies may have a PPO-owned loss-recovery window. BC/DAgger data
    # cannot provide teacher labels on blind recovery frames, so demonstration
    # collection intentionally uses the state-machine fallback on lost frames
    # (identical to V5.2 collection). PPO later trains recovery on-policy.
    cfg = copy.deepcopy(cfg)
    if int(getattr(cfg.loss, "policy_recovery_steps", 0)) != 0:
        print("[BC data] collection disables loss.policy_recovery_steps "
              f"({cfg.loss.policy_recovery_steps} -> 0) because lost frames have no teacher label")
        cfg.loss.policy_recovery_steps = 0
    if int(episodes) < 2:
        raise ValueError("At least 2 episodes are required for an episode-level train/validation split.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = SVPNTTCInterceptEnv(cfg, mode=mode, seed=seed)

    obs_all, act_all, behavior_all, applied_all = [], [], [], []
    done_all, episode_id_all = [], []
    policy_mask_all, transition_mask_all = [], []
    recurrent_reset_all, reset_reason_all, action_source_all = [], [], []
    student_action_all, behavior_source_all, transition_seed_all = [], [], []
    episode_ends, episode_modes, episode_outcomes, episode_seeds = [], [], [], []

    for ep in range(int(episodes)):
        obs, info = env.reset(seed=seed + ep)
        ep_done = False
        while not ep_done:
            # All metadata below describes the CURRENT observation. Do not use
            # info2's reset flag or transition mask for this same row: info2
            # describes the NEXT observation / just-completed transition.
            teacher_action = np.asarray(info["teacher_action"], dtype=np.float32)
            policy_mask = float(info["policy_action_mask"])
            behavior_action = teacher_action.copy()

            obs_all.append(obs.astype(np.float32))
            act_all.append(teacher_action)
            behavior_all.append(behavior_action)
            policy_mask_all.append(policy_mask)
            recurrent_reset_all.append(float(info["recurrent_reset"]))
            reset_reason_all.append(str(info["recurrent_reset_reason"]))
            action_source_all.append(str(info["action_source"]))
            student_action_all.append(teacher_action.copy())
            behavior_source_all.append("teacher" if policy_mask > 0.5 else "state_machine_override")
            transition_seed_all.append(int(seed + ep))
            episode_id_all.append(ep)
            done_all.append(0.0)

            obs2, _reward, terminated, truncated, info2 = env.step(behavior_action)
            ep_done = bool(terminated or truncated)
            transition_mask = float(info2["transition_policy_mask"])
            if abs(transition_mask - policy_mask) > 1e-6:
                raise RuntimeError(
                    "Collector alignment error: current policy_action_mask does not "
                    "match the transition_policy_mask returned by env.step().")
            transition_mask_all.append(transition_mask)
            applied_all.append(np.asarray(info2["action_applied"], dtype=np.float32))

            if ep_done:
                done_all[-1] = 1.0
                episode_ends.append(len(obs_all))
                episode_outcomes.append(str(info2.get("outcome", "unknown")))
                episode_modes.append(str(env.episode_mode))
                episode_seeds.append(int(seed + ep))
            else:
                obs, info = obs2, info2

        if (ep + 1) % max(1, min(100, int(episodes) // 10 or 1)) == 0:
            hits = sum(x == "hit" for x in episode_outcomes)
            print(f"[BC data] {ep+1}/{episodes} episodes, frames={len(obs_all):,}, "
                  f"teacher hit={hits/(ep+1):.1%}")

    output = out / "teacher_dataset.npz"
    payload = dict(
        obs=np.asarray(obs_all, dtype=np.float32),
        action=np.asarray(act_all, dtype=np.float32),
        behavior_action=np.asarray(behavior_all, dtype=np.float32),
        action_applied=np.asarray(applied_all, dtype=np.float32),
        done=np.asarray(done_all, dtype=np.float32),
        episode_ends=np.asarray(episode_ends, dtype=np.int64),
        episode_id=np.asarray(episode_id_all, dtype=np.int64),
        episode_modes=np.asarray(episode_modes, dtype="U32"),
        episode_outcomes=np.asarray(episode_outcomes, dtype="U32"),
        policy_action_mask=np.asarray(policy_mask_all, dtype=np.float32),
        transition_policy_mask=np.asarray(transition_mask_all, dtype=np.float32),
        recurrent_reset=np.asarray(recurrent_reset_all, dtype=np.float32),
        recurrent_reset_reason=np.asarray(reset_reason_all, dtype="U32"),
        action_source=np.asarray(action_source_all, dtype="U32"),
        student_action=np.asarray(student_action_all, dtype=np.float32),
        behavior_source=np.asarray(behavior_source_all, dtype="U32"),
        episode_seeds=np.asarray(episode_seeds, dtype=np.int64),
        transition_episode_seed=np.asarray(transition_seed_all, dtype=np.int64),
        feature_version=np.asarray(FEATURE_VERSION, dtype=np.int64),
        feature_names=np.asarray(FEATURE_NAMES, dtype="U64"),
        dataset_schema_version=np.asarray(DATASET_SCHEMA_VERSION, dtype=np.int64),
        recurrent_reset_contract_version=np.asarray(RECURRENT_RESET_CONTRACT_VERSION, dtype=np.int64),
        camera_signature=camera_signature(cfg),
        camera_frame=np.asarray(CAMERA_FRAME),
        camera_to_body=np.asarray(R_C2B, dtype=np.float64),
        action_contract_version=np.asarray(ACTION_CONTRACT_VERSION, dtype=np.int64),
        action_contract=np.asarray(ACTION_CONTRACT),
        yaw_delta_max_rad=np.asarray(np.pi, dtype=np.float32),
        seed=np.asarray(seed, dtype=np.int64),
        collection_mode=np.asarray(mode),
        dataset_kind=np.asarray("svpn_ttc_teacher"),
        state_machine_coast_steps=np.asarray(cfg.loss.coast_steps, dtype=np.int64),
        state_machine_lost_steps=np.asarray(cfg.loss.lost_steps, dtype=np.int64),
        policy_rate_hz=np.asarray(1.0 / float(cfg.dynamics.dt), dtype=np.float64),
        collection_impairment=np.asarray(_impairment_metadata(cfg)),
        collection_teacher_filter=np.asarray(_teacher_filter_metadata(cfg)),
    )
    validate_dataset(payload, cfg)
    np.savez_compressed(output, **payload)
    print(f"Saved {len(obs_all):,} transitions from {episodes} episodes to {output}")
    print(f"Actor-owned frames: {int(np.sum(policy_mask_all)):,}; "
          f"state-machine override frames: {len(policy_mask_all)-int(np.sum(policy_mask_all)):,}; "
          f"recurrent resets: {int(np.sum(recurrent_reset_all))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--mode", default="mixed")
    ap.add_argument("--seed", type=int, default=500000)
    ap.add_argument("--out", default="data/v5_2/teacher/round0")
    a = ap.parse_args()
    cfg = load_config(a.config)
    collect(cfg, a.episodes or cfg.bc.episodes, a.out, a.seed, a.mode)


if __name__ == "__main__":
    main()
