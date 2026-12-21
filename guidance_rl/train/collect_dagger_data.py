"""DAgger aggregation with explicit action-ownership and GRU-reset metadata.

The student visits states using a teacher/student mixture. The label stored for
every observation is the strict SVPN-TTC action; state-machine override frames
are retained for audit and excluded from BC by policy_action_mask.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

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
from ..models.policy import ActorCritic, load_actor_checkpoint


def _impairment_metadata(cfg):
    """Provenance string for the SITL-domain impairment profile (if any)."""
    section = getattr(cfg.env, "impairment", None)
    return json.dumps({
        "configured": section is not None,
        "params": (validate_impairment_section(section)
                   if section is not None else None),
    }, sort_keys=True)


def _load_base(path, cfg):
    if not path:
        return None
    with np.load(path, allow_pickle=False) as data:
        return validate_dataset(data, cfg)


def collect(cfg, policy, episodes, out, seed, mode, beta_start, beta_end,
            device, base_data=None):
    if int(episodes) < 1:
        raise ValueError("episodes must be positive")
    signature = camera_signature(cfg)
    base = _load_base(base_data, cfg)

    names = (
        "obs", "action", "behavior_action", "action_applied", "done", "episode_id",
        "policy_action_mask", "transition_policy_mask", "recurrent_reset",
        "recurrent_reset_reason", "action_source", "student_action", "behavior_source",
        "transition_episode_seed",
    )
    buffers = {key: [] for key in names}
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

    for ep in range(int(episodes)):
        episode_seed = int(seed + ep)
        if episode_seed in set(map(int, episode_seeds)):
            raise ValueError(f"DAgger episode seed {episode_seed} overlaps the base dataset.")
        obs, info = env.reset(seed=episode_seed)
        hidden = policy.actor.initial_hidden(1, device)
        done = False
        episode_id = first_new_episode_id + ep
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
            transition_mask = float(info2["transition_policy_mask"])
            if abs(transition_mask - policy_mask) > 1e-6:
                raise RuntimeError("DAgger action-mask alignment mismatch.")
            buffers["transition_policy_mask"].append(transition_mask)
            buffers["action_applied"].append(
                np.asarray(info2["action_applied"], dtype=np.float32).tolist())
            if done:
                buffers["done"][-1] = 1.0
                episode_ends.append(len(buffers["obs"]))
                episode_modes.append(str(env.episode_mode))
                episode_outcomes.append(str(info2.get("outcome", "unknown")))
                episode_seeds.append(episode_seed)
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
        "collection_impairment": np.asarray(_impairment_metadata(cfg)),
    }
    validate_dataset(payload, cfg)
    np.savez_compressed(output, **payload)
    print(f"Saved aggregated V5.2 dataset: {output} ({len(buffers['obs']):,} transitions)")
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
    collect(cfg, model, episodes, out, seed, a.mode,
            beta_start, beta_end, a.device, a.base_data)


if __name__ == "__main__":
    main()
