"""V5.2 BC-anchored recurrent PPO fine-tuning for hit-radius compression.

The trainer starts from the delivered V5.2 BC Actor (0.8 m baseline) and
fine-tunes it in the calibrated Gym with a tighter terminal hit radius
(default 0.5 m) and an opt-in reward-v4 shaping (see configs/svpn_ttc_v5_2_ppo.yaml).

Design highlights
-----------------
* Frozen BC anchor Actor + on-policy SVPN-TTC teacher MSE, both linearly
  annealed; the BC baseline is always saved and starts as `best_eval.pt`.
* Separate Actor/Critic Adam LRs and separate gradient clipping: the V5.1 safe
  PPO used a single 1e-5 LR and the privileged critic barely learned
  (explained variance ~0.02), which made advantages noisy.
* Reward scaling (`ppo.reward_scale`) keeps value targets O(1-10) without
  changing the optimal policy.
* Multi-radius selection: every evaluation reports target-radius mixed,
  target-radius circle and baseline-radius mixed hit rates. A candidate is
  eligible only if baseline-radius hit rate does not regress beyond tolerance.
* Sustained target-radius regression can stop training early (best checkpoint
  is never worse than the BC baseline on the selection seed block).
* All seeds (BC train/val, DAgger, selection, circle-selection, final test) are
  audited for overlap before training.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - tensorboard is optional at runtime
    class SummaryWriter:
        def __init__(self, *args, **kwargs): pass
        def add_scalar(self, *args, **kwargs): pass
        def close(self): pass

from ..config import load_config
from ..features import (FEATURE_VERSION, FEATURE_NAMES, ACTION_CONTRACT_VERSION,
                        ACTION_CONTRACT, YAW_DELTA_MAX_RAD)
from ..data_contract import (RECURRENT_RESET_CONTRACT_VERSION,
                             DATASET_SCHEMA_VERSION, validate_dataset)
from ..geometry import R_C2B
from ..envs import VecInterceptEnv
from ..eval.eval_gym import evaluate_policy, _summarize_rows
from ..models.policy import (ActorCritic, load_actor_checkpoint,
                             validate_checkpoint_for_config)
from .ppo_v52 import PPO, RolloutBuffer

TRAINING_PIPELINE_VERSION = 9  # V5.2/V5.3-PPO fine-tuning (export accepts >= 7)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _pack_histories(histories, max_len, obs_dim, device):
    x = np.zeros((len(histories), max_len, obs_dim), dtype=np.float32)
    lengths = np.zeros(len(histories), dtype=np.int64)
    if max_len:
        for i, hist in enumerate(histories):
            seq = list(hist)[-max_len:]
            if seq:
                x[i, :len(seq)] = np.asarray(seq, dtype=np.float32)
                lengths[i] = len(seq)
    return torch.from_numpy(x).to(device), torch.from_numpy(lengths).to(device)


def _to_plain(obj):
    if isinstance(obj, SimpleNamespace):
        return {k: _to_plain(v) for k, v in vars(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _linear_schedule(base, decay_steps, step):
    base = float(base)
    if base <= 0.0:
        return 0.0
    decay_steps = int(decay_steps)
    if decay_steps <= 0:
        return base
    return base * max(0.0, 1.0 - float(step) / float(decay_steps))


def _parse_log_std(value, act_dim=4):
    if value is None:
        return None
    if isinstance(value, str):
        value = [float(v) for v in value.replace(",", " ").split()]
    if isinstance(value, (int, float)):
        return [float(value)] * act_dim
    values = [float(v) for v in value]
    if len(values) == 1:
        return values * act_dim
    if len(values) != act_dim:
        raise ValueError(f"init_log_std must be scalar or {act_dim} values, got {values}")
    return values


def _stage_hit_radius(global_step, stages, final_radius):
    if not stages:
        return float(final_radius)
    for stage in stages:
        until = int(stage["until_steps"])
        if int(global_step) < until:
            return float(stage["hit_radius"])
    return float(stages[-1]["hit_radius"])


def _finite_metric(summary, key, default):
    try:
        value = float(summary.get(key, default))
    except (TypeError, ValueError):
        return float(default)
    return value if math.isfinite(value) else float(default)


def _score(target, circle, baseline):
    """Multi-metric model-selection score (higher is better).

    V5.3.0 used the 0.5 m target hit rate as the only primary key, which let a
    checkpoint that was slightly better on the training radius win even when
    the 0.8 m validation radius, recovery or jitter regressed.  V5.3.1 makes
    the 0.8 m validation radius primary and uses tighter-radius hit, recovery,
    FOV-loss, ground, roll and action-smoothness as ordered tie-breaks.  All
    keys stay finite so tuple comparison never depends on NaN ordering.
    """
    return (
        _finite_metric(baseline, "hit_rate", 0.0),
        _finite_metric(target, "hit_rate", 0.0),
        _finite_metric(baseline, "hit_given_committed_loss_rate", 0.0),
        _finite_metric(baseline, "reacquire_within_2s_given_committed_loss_rate", 0.0),
        -_finite_metric(baseline, "fov_lost_rate", 1.0),
        -_finite_metric(baseline, "ground_rate", 1.0),
        -_finite_metric(baseline, "mean_roll_rms_deg", 180.0),
        -_finite_metric(baseline, "mean_action_delta_sq", 10.0),
        _finite_metric(circle, "hit_rate", 0.0) if circle is not None else 0.0,
        -_finite_metric(target, "mean_min_dist", 1e3),
    )


def _compact_summary(summary):
    keys = ("episodes", "hit_rate", "fov_lost_rate", "ground_rate", "timeout_rate",
            "mean_min_dist", "mean_steps", "visible_rate", "action_saturation_rate",
            "action_override_rate", "mean_ttc_confidence", "mean_fov_risk_valid_only",
            "mean_roll_rms_deg", "mean_action_delta_sq",
            "mean_recovery_owned_rate", "recovery_episode_rate",
            "mean_reacquire_count", "reacquire_within_2s_rate",
            "hit_after_reacquire_rate", "loss_episode_rate",
            "reacquire_given_loss_rate", "reacquire_within_2s_given_loss_rate",
            "recovery_owned_given_loss_rate", "mean_reacquire_time_given_loss_s",
            "hit_given_loss_rate", "committed_loss_rate",
            "hit_given_committed_loss_rate",
            "reacquire_within_2s_given_committed_loss_rate")
    return {k: (round(float(summary[k]), 6) if isinstance(summary.get(k), (int, float))
                and not isinstance(summary.get(k), bool) else summary.get(k))
            for k in keys if k in summary}


def _evaluate(model, cfg, episodes, mode, seed, radius, device, workers=16,
              seeds=None):
    """Evaluate with CPU fork workers and per-episode batch=1 exactness.

    The model is small; running the episode workers on CPU avoids one CUDA
    context per worker and keeps results bit-identical to the sequential
    evaluator (the GRU is evaluated batch=1 inside each episode).
    """
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg.env.hit_radius = float(radius)
    cpu_model = ActorCritic(cfg.model).cpu().eval()
    cpu_model.load_state_dict({k: v.detach().to("cpu").clone()
                               for k, v in model.state_dict().items()})
    cpu_model.eval()
    seed_list = [int(seed)] if seeds is None else [int(s) for s in seeds]
    all_rows = []
    summary = None
    for one_seed in seed_list:
        rows, one_summary = evaluate_policy(
            eval_cfg, cpu_model, policy="rl", episodes=int(episodes), mode=mode,
            seed=one_seed, device="cpu", batch_size=max(1, int(workers)))
        all_rows.extend(rows)
        summary = one_summary
    if len(seed_list) > 1:
        summary = _summarize_rows(all_rows)
    model.train()
    return summary


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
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
        for row in rows:
            writer.writerow(row)


def _checkpoint_state(model, optimizer, cfg, *, global_step, update,
                      eval_history, best_score, best_summary, bc_meta,
                      baseline_summary, run_meta, anchor_actor=None,
                      hparams=None, eval_seed=None, eval_episodes=None,
                      extra=None):
    state = {
        "model": model.state_dict(),
        "cfg_model": vars(cfg.model),
        "feature_version": FEATURE_VERSION,
        "feature_names": FEATURE_NAMES,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT,
        "yaw_delta_max_rad": YAW_DELTA_MAX_RAD,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "camera_to_body": np.asarray(R_C2B, dtype=np.float64).tolist(),
        "training_pipeline_version": TRAINING_PIPELINE_VERSION,
        "recurrent_reset_contract_version": RECURRENT_RESET_CONTRACT_VERSION,
        "camera_frame": "roc_fpv_camera_optical",
        "camera_signature": [cfg.camera.width, cfg.camera.height, cfg.camera.fx,
                             cfg.camera.fy, cfg.camera.cx, cfg.camera.cy],
        "policy_rate_hz": 1.0 / float(cfg.dynamics.dt),
        "loss_recovery_steps": int(getattr(cfg.loss, "policy_recovery_steps", 0)),
        "loss_recovery_window_s": float(
            int(getattr(cfg.loss, "policy_recovery_steps", 0)) * float(cfg.dynamics.dt)),
        "safety_envelope": {
            "recovery_accel_z_limit_mps2": getattr(
                cfg.loss, "recovery_accel_z_limit_mps2", None),
            "recovery_accel_xy_limit_mps2": getattr(
                cfg.loss, "recovery_accel_xy_limit_mps2", None),
        },
        "target_distribution": {
            "modes": list(cfg.target.modes),
            "mode_probs": [float(v) for v in cfg.target.mode_probs],
            "speed_tiers": _to_plain(getattr(cfg.target, "speed_tiers", None)),
            "spawn_range": [float(v) for v in cfg.env.spawn_range],
            "spawn_az_jitter": float(cfg.env.spawn_az_jitter),
            "spawn_alt_offset_range": list(getattr(cfg.target, "spawn_alt_offset_range", [])),
            "max_speed": float(getattr(cfg.target, "max_speed", float("nan"))),
        },
        "teacher_filter": _to_plain(getattr(cfg.env, "teacher_filter", None)),
        "global_step": int(global_step),
        "update": int(update),
        "optimizer": optimizer.state_dict(),
        "eval_summary": best_summary,
        "best_score": list(best_score) if best_score is not None else None,
        "train_episode_seeds": list(map(int, bc_meta.get("train_episode_seeds", []))),
        "val_episode_seeds": list(map(int, bc_meta.get("val_episode_seeds", []))),
        "selection_eval_seed": int(eval_seed if eval_seed is not None else cfg.ppo.eval_seed),
        "selection_eval_episodes": int(
            eval_episodes if eval_episodes is not None else cfg.ppo.eval_episodes),
        "selection_eval_seeds": list(map(int, getattr(
            cfg.ppo, "selection_seeds", None) or [cfg.ppo.eval_seed])),
        "bc_init_checkpoint": str(bc_meta.get("bc_init_checkpoint", "")),
        "ppo_hparams": dict(hparams or {}),
        "bc_baseline_summary": baseline_summary,
        "eval_history": list(eval_history),
        "run_meta": dict(run_meta or {}),
        "note": (
            "V5.2-PPO BC-anchored fine-tuning checkpoint. Selection uses "
            "disjoint seeds; final test seeds are never used for model selection."),
    }
    if anchor_actor is not None:
        state["anchor_actor"] = anchor_actor.state_dict()
    if extra:
        state.update(extra)
    return state


def _check_eval_seeds(eval_ranges, protected, label="evaluation"):
    seen = {}
    for name, start, count in eval_ranges:
        if count <= 0:
            continue
        seeds = set(range(int(start), int(start) + int(count)))
        overlap = sorted(seeds.intersection(protected))
        if overlap:
            raise ValueError(
                f"{label} seed block {name} overlaps training/validation data: "
                f"{overlap[:10]} (use a disjoint --eval-seed).")
        for other_name, (other_start, other_seeds) in seen.items():
            # Re-evaluating the same seed block at a different hit radius
            # (target 0.5 m vs baseline 0.8 m) is intentional and disjoint from
            # every other seed block only by start seed.
            if int(other_start) == int(start):
                continue
            both = sorted(seeds.intersection(other_seeds))
            if both:
                raise ValueError(
                    f"{label} seed blocks {name} and {other_name} overlap: {both[:10]}.")
        seen[name] = (int(start), seeds)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/svpn_ttc_v5_2_ppo.yaml")
    ap.add_argument("--bc-init", default="checkpoints/bc_policy_v5_2.pt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out-dir", default="checkpoints/ppo_v5_2")
    ap.add_argument("--logdir", default="runs/ppo_v5_2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", default="mixed")
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--rollout-steps", type=int, default=None)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None,
                    help="Evaluate every N PPO updates; 0 disables periodic evaluation.")
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--eval-circle-episodes", type=int, default=None)
    ap.add_argument("--eval-seed", type=int, default=None)
    ap.add_argument("--eval-circle-seed", type=int, default=None)
    ap.add_argument("--selection-seeds", default=None,
                    help="Comma-separated mixed-target selection seed blocks. "
                         "Defaults to ppo.selection_seeds or --eval-seed.")
    ap.add_argument("--eval-workers", type=int, default=None,
                    help="Parallel CPU episode workers for batched evaluation.")
    ap.add_argument("--baseline-hit-radius", type=float, default=None)
    ap.add_argument("--baseline-eval-episodes", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=None)
    ap.add_argument("--hit-radius", type=float, default=None)
    ap.add_argument("--eval-hit-radius", type=float, default=None,
                    help="Radius used for model-selection evaluation (default: config hit_radius).")
    ap.add_argument("--lr", type=float, default=None, help="Actor learning rate")
    ap.add_argument("--critic-lr", type=float, default=None)
    ap.add_argument("--bc-reg-coef", type=float, default=None)
    ap.add_argument("--bc-reg-decay-steps", type=int, default=None)
    ap.add_argument("--bc-anchor-coef", type=float, default=None)
    ap.add_argument("--bc-anchor-decay-steps", type=int, default=None)
    ap.add_argument("--init-log-std", default=None,
                    help="Comma separated 4 values or one scalar; overrides BC log_std.")
    ap.add_argument("--reward-scale", type=float, default=None)
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--clip-eps", type=float, default=None)
    ap.add_argument("--ent-coef", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--num-minibatches", type=int, default=None)
    ap.add_argument("--pi-weight", type=float, default=None,
                    help="Weight on the PPO policy-gradient loss (0 = regularised BC/DAgger only).")
    ap.add_argument("--gru-lr-mult", type=float, default=None,
                    help="Actor GRU learning-rate multiplier (0 freezes the GRU encoder).")
    ap.add_argument("--log-std-lr-mult", type=float, default=None,
                    help="Actor log_std learning-rate multiplier (separate optimizer group).")
    ap.add_argument("--force-hparams", action="store_true",
                    help="Apply CLI hparam overrides even when resuming.")
    ap.add_argument("--eval-regression-tolerance", type=float, default=0.05,
                    help="Stop if target hit rate stays below BC baseline by more than this.")
    ap.add_argument("--eval-regression-patience", type=int, default=3)
    ap.add_argument("--target-regression-tolerance", type=float, default=0.05,
                    help="A candidate is ineligible if target-radius hit drops "
                         "below the BC baseline by more than this.")
    ap.add_argument("--fov-regression-tolerance", type=float, default=0.05,
                    help="A candidate is ineligible if 0.8 m FOV-loss rate exceeds "
                         "the BC baseline by more than this.")
    ap.add_argument("--baseline-regression-tolerance", type=float, default=0.05,
                    help="A candidate is ineligible if baseline-radius hit drops by more than this.")
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--keep-eval-checkpoints", action="store_true",
                    help="Save upd<NN>.pt at every periodic evaluation for "
                         "offline multi-criteria (clean vs DR) model selection.")
    ap.add_argument("--critic-warmup-updates", type=int, default=None,
                    help="Freeze the actor for the first N updates while the critic fits.")
    ap.add_argument("--critic-warmup-epochs", type=int, default=None)
    ap.add_argument("--close-bc-band-m", type=float, default=None,
                    help="Distance band where teacher BC is boosted / BC anchor is shrunk.")
    ap.add_argument("--close-bc-boost", type=float, default=None,
                    help="Teacher-action weight multiplier inside the close band (1 = off).")
    ap.add_argument("--close-anchor-scale", type=float, default=None,
                    help="BC-anchor weight multiplier inside the close band (1 = unchanged).")
    ap.add_argument("--audit-data", action="append", default=[])
    a = ap.parse_args()

    cfg = load_config(a.config)
    p = cfg.ppo
    if a.seed is not None:
        run_seed = int(a.seed)
    else:
        run_seed = int(getattr(p, "seed", 43))
    if a.hit_radius is not None:
        cfg.env.hit_radius = float(a.hit_radius)
    train_hit_radius = float(cfg.env.hit_radius)
    target_radius = float(
        a.eval_hit_radius if a.eval_hit_radius is not None else train_hit_radius)
    baseline_radius = float(
        a.baseline_hit_radius if a.baseline_hit_radius is not None
        else getattr(p, "baseline_hit_radius", 0.8))
    reward_scale = float(
        a.reward_scale if a.reward_scale is not None
        else getattr(p, "reward_scale", 1.0))
    batch_size = int(a.num_envs or p.num_envs) * int(a.rollout_steps or p.rollout_steps)
    if a.total_steps is not None:
        total_steps = int(a.total_steps)
    elif getattr(p, "total_steps", None) is not None:
        total_steps = int(p.total_steps)
    else:
        # PPO config may store the budget in updates for easier reading.
        total_steps = int(getattr(p, "total_updates", 0)) * batch_size
    if total_steps <= 0:
        ap.error("total steps must be positive")
    device = torch.device(a.device)
    burn_in = int(p.burn_in_steps)

    # ------------------------------------------------------------------
    # Model, BC initialization and anchor
    # ------------------------------------------------------------------
    model = ActorCritic(cfg.model).to(device)
    if a.resume:
        ckpt = torch.load(a.resume, map_location=device, weights_only=False)
        from ..models.policy import validate_checkpoint_contract
        validate_checkpoint_contract(ckpt)
        validate_checkpoint_for_config(ckpt, cfg)
        model.load_state_dict(ckpt["model"], strict=True)
        bc_meta = {
            "train_episode_seeds": ckpt.get("train_episode_seeds", []),
            "val_episode_seeds": ckpt.get("val_episode_seeds", []),
            "bc_init_checkpoint": ckpt.get("bc_init_checkpoint", ""),
        }
        print(f"Resumed PPO checkpoint {a.resume} at step={ckpt.get('global_step')}")
        bc_ckpt = None
    else:
        bc_ckpt = load_actor_checkpoint(model, a.bc_init, map_location=device)
        validate_checkpoint_for_config(bc_ckpt, cfg)
        bc_meta = {
            "train_episode_seeds": bc_ckpt.get("train_episode_seeds", []),
            "val_episode_seeds": bc_ckpt.get("val_episode_seeds", []),
            "bc_init_checkpoint": str(a.bc_init),
        }
        print(f"Loaded BC actor: {a.bc_init}; "
              f"val_mse={bc_ckpt.get('bc_val_loss', bc_ckpt.get('bc_val_mse', 'unknown'))}; "
              "critic initialized independently.")

    # Seed audit before training/evaluation.
    protected = set(map(int, bc_meta["train_episode_seeds"]))
    protected.update(map(int, bc_meta["val_episode_seeds"]))
    protected.update(range(int(cfg.bc.train_seed), int(cfg.bc.train_seed) + int(cfg.bc.episodes)))
    protected.update(range(int(cfg.bc.validation_seed),
                           int(cfg.bc.validation_seed) + int(cfg.bc.validation_episodes)))
    protected.update(range(int(cfg.dagger.seed_start),
                           int(cfg.dagger.seed_start) +
                           int(cfg.dagger.rounds) * int(cfg.dagger.episodes_per_round)))
    for audit_path in a.audit_data:
        with np.load(audit_path, allow_pickle=False) as raw:
            audited = validate_dataset(raw, cfg)
        protected.update(map(int, audited["episode_seeds"]))

    eval_seed = int(a.eval_seed if a.eval_seed is not None else p.eval_seed)
    eval_episodes = int(a.eval_episodes if a.eval_episodes is not None else p.eval_episodes)
    circle_episodes = int(
        a.eval_circle_episodes if a.eval_circle_episodes is not None
        else getattr(p, "eval_circle_episodes", 0))
    config_eval_seed = int(getattr(p, "eval_seed", eval_seed))
    config_circle_seed = int(getattr(p, "eval_circle_seed", config_eval_seed + 10000))
    if a.selection_seeds:
        selection_seeds = [int(v) for v in str(a.selection_seeds).replace(",", " ").split()]
    elif a.eval_seed is not None:
        selection_seeds = [int(eval_seed)]
    else:
        selection_seeds = [int(v) for v in (
            getattr(p, "selection_seeds", None) or [eval_seed])]
    if not selection_seeds or len(set(selection_seeds)) != len(selection_seeds):
        ap.error("selection seeds must be non-empty and unique")
    if a.eval_seed is not None:
        circle_offset = (int(a.eval_circle_seed) - int(a.eval_seed)
                         if a.eval_circle_seed is not None else 10000)
    else:
        circle_offset = config_circle_seed - config_eval_seed
    eval_seed = selection_seeds[0]
    circle_seeds = [int(s) + circle_offset for s in selection_seeds]
    circle_seed = circle_seeds[0]
    # Record the resolved selection protocol on the config so checkpoints and
    # run_meta cannot disagree with a CLI override.
    p.selection_seeds = list(selection_seeds)
    p.eval_seed = int(eval_seed)
    p.eval_circle_seed = int(circle_seed)
    baseline_episodes = int(
        a.baseline_eval_episodes if a.baseline_eval_episodes is not None
        else getattr(p, "baseline_eval_episodes", eval_episodes))
    eval_every = int(
        a.eval_every if a.eval_every is not None
        else getattr(p, "eval_every_updates", 25))
    save_every = int(a.save_every if a.save_every is not None
                     else getattr(p, "save_every_updates", 25))
    eval_workers = int(
        a.eval_workers if a.eval_workers is not None
        else getattr(p, "eval_workers", 16))
    selection_blocks = []
    for index, one_seed in enumerate(selection_seeds):
        selection_blocks.append((f"target_mixed_{index}", one_seed, eval_episodes))
        selection_blocks.append((f"baseline_mixed_{index}", one_seed, baseline_episodes))
        if circle_episodes > 0:
            selection_blocks.append((f"target_circle_{index}", circle_seeds[index],
                                     circle_episodes))
    _check_eval_seeds(selection_blocks, protected, label="PPO selection")
    if baseline_radius <= target_radius:
        print(f"[warn] baseline_hit_radius={baseline_radius} <= target {target_radius}; "
              "baseline regression gate is less meaningful.")

    # Hparam overrides (also recorded in checkpoints).
    overrides = {
        "lr": a.lr,
        "critic_lr": a.critic_lr,
        "bc_reg_coef": a.bc_reg_coef,
        "bc_reg_decay_steps": a.bc_reg_decay_steps,
        "bc_anchor_coef": a.bc_anchor_coef,
        "bc_anchor_decay_steps": a.bc_anchor_decay_steps,
        "target_kl": a.target_kl,
        "clip_eps": a.clip_eps,
        "ent_coef": a.ent_coef,
        "epochs": a.epochs,
        "num_minibatches": a.num_minibatches,
        "pi_weight": a.pi_weight,
        "gru_lr_mult": a.gru_lr_mult,
        "log_std_lr_mult": a.log_std_lr_mult,
    }
    if a.resume and not a.force_hparams:
        overrides = {k: None for k in overrides}
    for key, value in overrides.items():
        if value is not None:
            setattr(p, key, value)
    p.reward_scale = reward_scale
    if a.init_log_std is not None:
        init_log_std = _parse_log_std(a.init_log_std, int(cfg.model.act_dim))
    elif a.resume:
        init_log_std = None
    else:
        init_log_std = _parse_log_std(getattr(p, "init_log_std", None), int(cfg.model.act_dim))
    if init_log_std is not None and not a.resume:
        with torch.no_grad():
            model.actor.log_std.copy_(torch.tensor(init_log_std, device=device))
        print(f"Initial log_std overridden: {init_log_std}")

    anchor_actor = copy.deepcopy(model.actor).to(device).eval()
    for parameter in anchor_actor.parameters():
        parameter.requires_grad_(False)
    if a.resume and "anchor_actor" in ckpt:
        anchor_actor.load_state_dict(ckpt["anchor_actor"])

    # Resolve curriculum if configured. The last stage must end at the target.
    stage_cfg = getattr(p, "curriculum", None) or []
    stages = []
    for item in stage_cfg:
        if isinstance(item, dict):
            until = int(item.get("until_steps", item.get("steps", 0)))
            radius = float(item.get("hit_radius", target_radius))
        else:
            until, radius = int(item[0]), float(item[1])
        stages.append({"until_steps": until, "hit_radius": radius})
    stages = sorted(stages, key=lambda s: s["until_steps"])
    if stages and abs(stages[-1]["hit_radius"] - train_hit_radius) > 1e-9:
        stages[-1]["hit_radius"] = train_hit_radius
    if a.hit_radius is not None and not stages:
        stages = []

    critic_warmup_updates = int(
        a.critic_warmup_updates if a.critic_warmup_updates is not None
        else getattr(p, "critic_warmup_updates", 0))
    critic_warmup_epochs = int(
        a.critic_warmup_epochs if a.critic_warmup_epochs is not None
        else getattr(p, "critic_warmup_epochs", p.epochs))
    close_bc_band_m = float(
        a.close_bc_band_m if a.close_bc_band_m is not None
        else getattr(p, "close_bc_band_m", 0.0))
    close_bc_boost = float(
        a.close_bc_boost if a.close_bc_boost is not None
        else getattr(p, "close_bc_boost", 1.0))
    close_anchor_scale = float(
        a.close_anchor_scale if a.close_anchor_scale is not None
        else getattr(p, "close_anchor_scale", 1.0))
    gru_lr_mult = float(
        a.gru_lr_mult if a.gru_lr_mult is not None
        else getattr(p, "gru_lr_mult", 1.0))
    log_std_lr_mult = float(
        a.log_std_lr_mult if a.log_std_lr_mult is not None
        else getattr(p, "log_std_lr_mult", 1.0))
    base_actor_lr = float(p.lr)
    base_epochs = int(p.epochs)

    hparams = {
        "num_envs": int(a.num_envs or p.num_envs),
        "rollout_steps": int(a.rollout_steps or p.rollout_steps),
        "total_steps": int(total_steps),
        "epochs": base_epochs,
        "num_minibatches": int(p.num_minibatches),
        "gamma": float(p.gamma),
        "gae_lambda": float(p.gae_lambda),
        "clip_eps": float(p.clip_eps),
        "ent_coef": float(p.ent_coef),
        "vf_coef": float(p.vf_coef),
        "lr": float(p.lr),
        "critic_lr": float(getattr(p, "critic_lr", p.lr)),
        "max_grad_norm": float(getattr(p, "max_grad_norm", 0.5)),
        "target_kl": None if p.target_kl is None else float(p.target_kl),
        "log_std_min": float(p.log_std_min),
        "log_std_max": float(p.log_std_max),
        "init_log_std": init_log_std,
        "burn_in_steps": int(burn_in),
        "reward_scale": float(reward_scale),
        "bc_reg_coef": float(getattr(p, "bc_reg_coef", 0.0)),
        "bc_reg_decay_steps": int(getattr(p, "bc_reg_decay_steps", 0)),
        "bc_anchor_coef": float(getattr(p, "bc_anchor_coef", 0.0)),
        "bc_anchor_decay_steps": int(getattr(p, "bc_anchor_decay_steps", 0)),
        "critic_warmup_updates": critic_warmup_updates,
        "critic_warmup_epochs": critic_warmup_epochs,
        "close_bc_band_m": close_bc_band_m,
        "close_bc_boost": close_bc_boost,
        "close_anchor_scale": close_anchor_scale,
        "pi_weight": float(getattr(p, "pi_weight", 1.0)),
        "gru_lr_mult": float(gru_lr_mult),
        "log_std_lr_mult": float(log_std_lr_mult),
        "vf_clip_eps": float(getattr(p, "vf_clip_eps", 0.0)),
        "actor_gru_lr": float(p.lr) * float(gru_lr_mult),
        "actor_log_std_lr": float(p.lr) * float(log_std_lr_mult),
        "recovery_accel_z_limit_mps2": getattr(
            cfg.loss, "recovery_accel_z_limit_mps2", None),
        "recovery_accel_xy_limit_mps2": getattr(
            cfg.loss, "recovery_accel_xy_limit_mps2", None),
        "selection_seeds": list(map(int, selection_seeds)),
        "selection_circle_seeds": list(map(int, circle_seeds)),
        "target_modes": list(cfg.target.modes),
        "target_mode_probs": [float(v) for v in cfg.target.mode_probs],
        "target_speed_tiers": _to_plain(getattr(cfg.target, "speed_tiers", None)),
        "teacher_filter": _to_plain(getattr(cfg.env, "teacher_filter", None)),
        "train_hit_radius": float(train_hit_radius),
        "target_hit_radius": float(target_radius),
        "baseline_hit_radius": float(baseline_radius),
        "curriculum": stages,
        "seed": int(run_seed),
        "train_env_mode": a.mode,
        "eval_seed": int(eval_seed),
        "eval_episodes": int(eval_episodes),
        "eval_circle_seed": int(circle_seed),
        "eval_circle_episodes": int(circle_episodes),
        "baseline_eval_episodes": int(baseline_episodes),
        "eval_workers": int(eval_workers),
        "reward": _to_plain(cfg.env.reward),
        "impairment": _to_plain(getattr(cfg.env, "impairment", None)),
    }

    random.seed(run_seed)
    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run_seed)

    optimizer_algo = PPO(model, p, device, anchor_actor=anchor_actor)
    env = VecInterceptEnv(hparams["num_envs"], cfg, mode=a.mode, seed=run_seed)
    env.set_hit_radius(_stage_hit_radius(0, stages, train_hit_radius))

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logdir = Path(a.logdir)
    writer = SummaryWriter(str(logdir))

    # ------------------------------------------------------------------
    # BC baseline evaluation (target radius, circle, baseline radius)
    # ------------------------------------------------------------------
    t_eval0 = time.time()
    if a.resume:
        # On resume the "BC baseline" must remain the original BC model, not
        # the resumed PPO actor. Reuse the baseline summaries stored in the
        # checkpoint instead of re-evaluating the resumed actor.
        stored_baseline = ckpt.get("bc_baseline_summary") or {}
        if "target_mixed" not in stored_baseline or "baseline_mixed" not in stored_baseline:
            raise ValueError(
                "Resume checkpoint has no stored BC baseline summary; cannot "
                "preserve model-selection provenance. Start a fresh run instead.")
        bc_target = stored_baseline.get("target_mixed", {})
        bc_circle = stored_baseline.get("target_circle")
        bc_baseline = stored_baseline.get("baseline_mixed", {})
    else:
        bc_target = _evaluate(model, cfg, eval_episodes, "mixed", eval_seed, target_radius,
                              device, eval_workers, seeds=selection_seeds)
        bc_circle = (_evaluate(model, cfg, circle_episodes, "circle", circle_seed, target_radius,
                               device, eval_workers, seeds=circle_seeds)
                     if circle_episodes > 0 else None)
        bc_baseline = _evaluate(model, cfg, baseline_episodes, "mixed", eval_seed,
                                baseline_radius, device, eval_workers, seeds=selection_seeds)
        model.train()
    bc_target_hit = float(bc_target["hit_rate"])
    bc_baseline_hit = float(bc_baseline["hit_rate"])
    bc_target_fov_lost = float(bc_target.get("fov_lost_rate", 0.0))
    bc_baseline_fov_lost = float(bc_baseline.get("fov_lost_rate", 0.0))
    best_score = _score(bc_target, bc_circle, bc_baseline)
    baseline_summary = {
        "target_mixed": (_compact_summary(bc_target) if not a.resume else bc_target),
        "target_circle": (_compact_summary(bc_circle) if bc_circle and not a.resume else bc_circle),
        "baseline_mixed": (_compact_summary(bc_baseline) if not a.resume else bc_baseline),
    }
    best_summary = {"kind": "bc_baseline", **baseline_summary}
    print(f"[BC baseline] target@{target_radius:.2f}m hit={bc_target_hit:.1%} "
          f"fov_lost={bc_target['fov_lost_rate']:.1%} "
          f"min_dist={bc_target['mean_min_dist']:.3f}m"
          + (f" circle_hit={bc_circle['hit_rate']:.1%}" if bc_circle else "")
          + f" | baseline@{baseline_radius:.2f}m hit={bc_baseline_hit:.1%} "
            f"min_dist={bc_baseline['mean_min_dist']:.3f}m "
            f"({time.time() - t_eval0:.1f}s)"
            + (" [stored from resume checkpoint]" if a.resume else ""))
    run_meta = {
        "config": str(a.config),
        "bc_init": str(a.bc_init),
        "resumed_from": str(a.resume) if a.resume else None,
        "out_dir": str(out_dir),
        "logdir": str(logdir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "hparams": hparams,
        "reward": _to_plain(cfg.env.reward),
        "impairment": _to_plain(getattr(cfg.env, "impairment", None)),
        "safety_envelope": {
            "recovery_accel_z_limit_mps2": getattr(
                cfg.loss, "recovery_accel_z_limit_mps2", None),
            "recovery_accel_xy_limit_mps2": getattr(
                cfg.loss, "recovery_accel_xy_limit_mps2", None),
        },
        "target_distribution": {
            "modes": list(cfg.target.modes),
            "mode_probs": [float(v) for v in cfg.target.mode_probs],
            "speed_tiers": _to_plain(getattr(cfg.target, "speed_tiers", None)),
            "spawn_range": [float(v) for v in cfg.env.spawn_range],
            "spawn_az_jitter": float(cfg.env.spawn_az_jitter),
        },
        "teacher_filter": _to_plain(getattr(cfg.env, "teacher_filter", None)),
        "selection": {
            "seeds": list(map(int, selection_seeds)),
            "circle_seeds": list(map(int, circle_seeds)),
            "episodes": int(eval_episodes),
            "circle_episodes": int(circle_episodes),
            "baseline_episodes": int(baseline_episodes),
            "primary_hit_radius": float(baseline_radius),
            "target_hit_radius": float(target_radius),
        },
        "bc_baseline": baseline_summary,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    if not a.resume:
        baseline_state = _checkpoint_state(
            model, optimizer_algo.opt, cfg, global_step=0, update=0,
            eval_history=[], best_score=best_score, best_summary=best_summary,
            bc_meta=bc_meta, baseline_summary=run_meta["bc_baseline"],
            run_meta=run_meta, anchor_actor=anchor_actor, hparams=hparams,
            eval_seed=eval_seed, eval_episodes=eval_episodes,
            extra={"baseline_target_hit_rate": bc_target_hit,
                   "baseline_baseline_hit_rate": bc_baseline_hit})
        torch.save(baseline_state, out_dir / "bc_baseline.pt")
        torch.save(baseline_state, out_dir / "best_eval.pt")
    else:
        if not (out_dir / "best_eval.pt").exists():
            torch.save(ckpt, out_dir / "best_eval.pt")
        if not (out_dir / "bc_baseline.pt").exists():
            torch.save(ckpt, out_dir / "bc_baseline.pt")

    # ------------------------------------------------------------------
    # Training state
    # ------------------------------------------------------------------
    global_step = 0
    start_update = 1
    eval_history = []
    if a.resume:
        global_step = int(ckpt.get("global_step", 0))
        start_update = int(ckpt.get("update", 0)) + 1
        eval_history = list(ckpt.get("eval_history", []))
        if ckpt.get("best_score") is not None:
            best_score = tuple(ckpt["best_score"])
            best_summary = ckpt.get("eval_summary", best_summary)
        if ckpt.get("baseline_target_hit_rate") is not None:
            bc_target_hit = float(ckpt["baseline_target_hit_rate"])
        if ckpt.get("baseline_baseline_hit_rate") is not None:
            bc_baseline_hit = float(ckpt["baseline_baseline_hit_rate"])
        if "optimizer" in ckpt:
            try:
                optimizer_algo.opt.load_state_dict(ckpt["optimizer"])
            except Exception as exc:  # pragma: no cover - resume robustness
                print(f"[warn] could not restore optimizer state: {exc}")

    obs_np, priv_np, infos = env.reset()
    obs = torch.from_numpy(obs_np).to(device)
    priv = torch.from_numpy(priv_np).to(device)
    h = model.actor.initial_hidden(hparams["num_envs"], device)
    reset_next = np.ones(hparams["num_envs"], dtype=np.float32)
    histories = [[] for _ in range(hparams["num_envs"])]
    episode_returns = np.zeros(hparams["num_envs"], dtype=np.float64)
    recent_returns = deque(maxlen=200)
    recent_outcomes = deque(maxlen=200)
    recent_min_dists = deque(maxlen=200)

    updates_total = int(math.ceil(total_steps / max(1, batch_size)))
    updates_end = int(math.ceil((global_step + total_steps) / max(1, batch_size))) \
        if a.resume else updates_total
    t0 = time.time()
    regression_streak = 0
    stopped_for_regression = False
    last_eval_summary = best_summary
    train_rows = []
    eval_rows = []
    last_update = start_update - 1
    current_radius = _stage_hit_radius(global_step, stages, train_hit_radius)
    env.set_hit_radius(current_radius)
    print(f"[PPO] target_radius={target_radius}m baseline_radius={baseline_radius}m "
          f"updates={updates_end - start_update + 1} batch={batch_size} "
          f"reward_scale={reward_scale} lr={p.lr:g} critic_lr={getattr(p, 'critic_lr', p.lr):g} "
          f"bc={getattr(p, 'bc_reg_coef', 0):g} anchor={getattr(p, 'bc_anchor_coef', 0):g} "
          f"log_std={init_log_std if init_log_std is not None else 'loaded'}")

    for update in range(start_update, updates_end + 1):
        # Curriculum stage (updated at update boundaries only).
        new_radius = _stage_hit_radius(global_step, stages, train_hit_radius)
        if abs(new_radius - current_radius) > 1e-12:
            current_radius = new_radius
            env.set_hit_radius(current_radius)
            print(f"[curriculum] step={global_step:,} hit_radius -> {current_radius:.2f} m")
        for i, reset in enumerate(reset_next):
            if reset > 0.5:
                histories[i].clear()

        buf = RolloutBuffer(
            hparams["rollout_steps"], hparams["num_envs"],
            cfg.model.obs_dim, cfg.model.priv_dim,
            cfg.model.act_dim, cfg.model.gru_hidden, burn_in, device)
        buf.set_burn_in(histories)
        reward_component_values = {}
        saturation_values = []
        action_abs_values = []

        for _t in range(hparams["rollout_steps"]):
            reset_before_np = reset_next.copy()
            reset_before = torch.from_numpy(reset_before_np).to(device)
            h = h * (1.0 - reset_before).view(1, hparams["num_envs"], 1)

            teacher_action_np = np.stack(
                [np.asarray(info["teacher_action"], dtype=np.float32) for info in infos])
            # Policy ownership (actor loss mask) and teacher-label availability
            # are separate in V5.3: during the loss-recovery window the Actor
            # owns the action but no SVPN teacher label exists. V5.2 never has
            # recovery steps, so both masks are identical there.
            teacher_mask_np = np.asarray(
                [float(info.get("teacher_action_mask", info["policy_action_mask"]))
                 for info in infos], dtype=np.float32)
            # State-conditioned regularisation weights. Inside the close band
            # (default 1.2 m) the original BC data has little/no coverage, so
            # on-policy teacher labels are up-weighted and the frozen BC anchor
            # is down-weighted; outside the band the base coefficients apply.
            dist_np = np.asarray(
                [float(info.get("dist", 1e9)) for info in infos], dtype=np.float32)
            if close_bc_band_m > 0.0:
                close_ind = (dist_np < close_bc_band_m).astype(np.float32) * teacher_mask_np
            else:
                close_ind = np.zeros_like(teacher_mask_np)
            teacher_weight_np = teacher_mask_np * (
                1.0 + (close_bc_boost - 1.0) * close_ind)
            anchor_weight_np = teacher_mask_np * (
                1.0 - (1.0 - close_anchor_scale) * close_ind)
            with torch.no_grad():
                action, logprob, value, h_new = model.act(
                    obs, priv, h, deterministic=False,
                    log_std_min=p.log_std_min, log_std_max=p.log_std_max)

            action_np = action.cpu().numpy()
            visible_now = np.asarray([float(info["valid"]) for info in infos], dtype=np.float32)
            if visible_now.sum() > 0:
                saturation_values.append(
                    float(np.mean(np.abs(action_np[visible_now > 0.5]) >= 0.98)))
                action_abs_values.append(
                    np.mean(np.abs(action_np[visible_now > 0.5]), axis=0))
            next_obs_np, next_priv_np, reward_np, term_np, trunc_np, next_infos = env.step(action_np)
            episode_end_np = np.logical_or(term_np > 0.5, trunc_np > 0.5).astype(np.float32)

            # Timeout is a truncation, not a terminal MDP state: bootstrap from
            # the final pre-reset observation, then stop the GAE trace at reset.
            bootstrap_obs = next_obs_np.copy()
            bootstrap_priv = next_priv_np.copy()
            for i, info in enumerate(next_infos):
                if info.get("final_truncated", False):
                    bootstrap_obs[i] = info["final_observation"]
                    bootstrap_priv[i] = info["final_priv"]
            with torch.no_grad():
                bootstrap_value = model.critic(
                    torch.from_numpy(bootstrap_obs).to(device),
                    torch.from_numpy(bootstrap_priv).to(device))

            transition_policy_mask = np.asarray(
                [float(info.get("transition_policy_mask", 1.0)) for info in next_infos],
                dtype=np.float32)
            buf.add(
                obs, priv, action,
                torch.from_numpy(teacher_action_np).to(device),
                torch.from_numpy(teacher_weight_np).to(device),
                logprob,
                torch.from_numpy(reward_np * reward_scale).to(device),
                value, bootstrap_value,
                torch.from_numpy(term_np).to(device),
                torch.from_numpy(episode_end_np).to(device),
                torch.from_numpy(transition_policy_mask).to(device),
                reset_before,
                anchor_mask=torch.from_numpy(anchor_weight_np).to(device))

            episode_returns += reward_np
            for i, info in enumerate(next_infos):
                for key, val in info.get("reward_components", {}).items():
                    reward_component_values.setdefault(key, []).append(float(val))
                if "final" in info:
                    final = info["final"]
                    recent_returns.append(float(episode_returns[i]))
                    recent_outcomes.append(final.get("outcome", "unknown"))
                    recent_min_dists.append(float(final.get("min_dist", float("nan"))))
                    episode_returns[i] = 0.0

            for i in range(hparams["num_envs"]):
                histories[i].append(obs_np[i].copy())
                if episode_end_np[i] > 0.5 or next_infos[i].get("recurrent_reset", False):
                    histories[i].clear()
                    reset_next[i] = 1.0
                else:
                    reset_next[i] = 0.0

            h = h_new
            obs_np, priv_np, infos = next_obs_np, next_priv_np, next_infos
            obs = torch.from_numpy(obs_np).to(device)
            priv = torch.from_numpy(priv_np).to(device)
            global_step += hparams["num_envs"]

        # ------------------------------------------------------------------
        # PPO update with annealed BC regularisation / anchor
        # ------------------------------------------------------------------
        buf.compute_gae(p.gamma, p.gae_lambda)
        in_warmup = bool(
            critic_warmup_updates > 0 and
            global_step <= critic_warmup_updates * batch_size)
        if in_warmup:
            p.epochs = critic_warmup_epochs
            bc_coef = 0.0
            anchor_coef = 0.0
        else:
            p.epochs = base_epochs
            bc_coef = _linear_schedule(
                getattr(p, "bc_reg_coef", 0.0), getattr(p, "bc_reg_decay_steps", 0),
                global_step)
            anchor_coef = _linear_schedule(
                getattr(p, "bc_anchor_coef", 0.0), getattr(p, "bc_anchor_decay_steps", 0),
                global_step)
        actor_scale = 0.0 if in_warmup else 1.0
        for pg in optimizer_algo.opt.param_groups:
            name = pg.get("name", "")
            if name == "actor_gru":
                pg["lr"] = base_actor_lr * gru_lr_mult * actor_scale
            elif name == "actor_head":
                pg["lr"] = base_actor_lr * actor_scale
        stats = optimizer_algo.update(buf, bc_coef=bc_coef, anchor_coef=anchor_coef)
        p.epochs = base_epochs
        for pg in optimizer_algo.opt.param_groups:
            name = pg.get("name", "")
            if name == "actor_gru":
                pg["lr"] = base_actor_lr * gru_lr_mult
            elif name == "actor_head":
                pg["lr"] = base_actor_lr

        # Full-rollout explained variance (cheap feed-forward critic pass).
        with torch.no_grad():
            value_all = model.critic(
                buf.obs.reshape(-1, cfg.model.obs_dim),
                buf.priv.reshape(-1, cfg.model.priv_dim))
            ret_all = buf.ret.reshape(-1)
            var_ret = ret_all.var(unbiased=False)
            ev_full = float((1.0 - (ret_all - value_all).var(unbiased=False) /
                             var_ret.clamp_min(1e-8)).item()) if float(var_ret) > 0 else 0.0
            mask_all = buf.policy_mask.reshape(-1) > 0.5
            if mask_all.any() and float(ret_all[mask_all].var(unbiased=False)) > 0:
                ev_full_masked = float(
                    1.0 - (ret_all[mask_all] - value_all[mask_all]).var(unbiased=False) /
                    ret_all[mask_all].var(unbiased=False).clamp_min(1e-8))
            else:
                ev_full_masked = ev_full

        # Rebuild live hidden states under the updated actor parameters.
        context_t, lengths_t = _pack_histories(histories, burn_in, cfg.model.obs_dim, device)
        with torch.no_grad():
            h = model.actor.encode_context(context_t, lengths_t)
            h = h * (1.0 - torch.from_numpy(reset_next).to(device)).view(1, hparams["num_envs"], 1)

        recent_hit_rate = (
            sum(x == "hit" for x in recent_outcomes) / len(recent_outcomes)
            if recent_outcomes else 0.0)
        mean_recent_return = float(np.mean(recent_returns)) if recent_returns else 0.0
        mean_recent_min_dist = (
            float(np.nanmean(list(recent_min_dists))) if recent_min_dists else float("nan"))
        saturation_rate = float(np.mean(saturation_values)) if saturation_values else float("nan")
        action_mean_abs = (
            np.mean(np.stack(action_abs_values), axis=0).tolist()
            if action_abs_values else [float("nan")] * cfg.model.act_dim)

        row = {
            "update": int(update),
            "global_step": int(global_step),
            "rollout_hit_radius": float(current_radius),
            "recent_hit_rate": recent_hit_rate,
            "recent_mean_return": mean_recent_return,
            "recent_mean_min_dist": mean_recent_min_dist,
            "action_saturation_rate": saturation_rate,
            "action_mean_abs_0": float(action_mean_abs[0]),
            "action_mean_abs_1": float(action_mean_abs[1]),
            "action_mean_abs_2": float(action_mean_abs[2]),
            "action_mean_abs_3": float(action_mean_abs[3]),
            "bc_coef": float(bc_coef),
            "anchor_coef": float(anchor_coef),
            "critic_warmup_active": int(in_warmup),
            "ppo_epochs": int(critic_warmup_epochs if in_warmup else base_epochs),
            "actor_lr": 0.0 if in_warmup else float(base_actor_lr),
            "actor_gru_lr": (0.0 if in_warmup else
                             float(base_actor_lr) * float(gru_lr_mult)),
            "actor_head_lr": 0.0 if in_warmup else float(base_actor_lr),
            "log_std_0": float(model.actor.log_std[0].item()),
            "log_std_1": float(model.actor.log_std[1].item()),
            "log_std_2": float(model.actor.log_std[2].item()),
            "log_std_3": float(model.actor.log_std[3].item()),
            "explained_variance_full": ev_full,
            "explained_variance_full_masked": ev_full_masked,
        }
        for key, val in stats.items():
            row["train_" + key] = float(val)
        for key, values in reward_component_values.items():
            if values:
                row["reward_" + key] = float(np.mean(values))
        train_rows.append(row)
        if update % 5 == 0 or update == start_update:
            _write_csv(out_dir / "train_metrics.csv", train_rows)

        at_start = update == start_update
        last_update = update
        writer.add_scalar("rollout/recent_hit_rate", recent_hit_rate, global_step)
        writer.add_scalar("rollout/recent_episode_return", mean_recent_return, global_step)
        writer.add_scalar("rollout/recent_mean_min_dist", mean_recent_min_dist, global_step)
        writer.add_scalar("train/bc_regularization_coef", bc_coef, global_step)
        writer.add_scalar("train/bc_anchor_coef", anchor_coef, global_step)
        writer.add_scalar("train/log_std_mean", model.actor.log_std.mean().item(), global_step)
        writer.add_scalar("train/explained_variance_full", ev_full, global_step)
        writer.add_scalar("train/explained_variance_full_masked", ev_full_masked, global_step)
        writer.add_scalar("train/action_saturation_rate", saturation_rate, global_step)
        for key, val in stats.items():
            writer.add_scalar("train/" + key, val, global_step)
        for key, values in reward_component_values.items():
            if values:
                writer.add_scalar("reward/" + key, float(np.mean(values)), global_step)

        if update % 10 == 0 or at_start:
            sps = global_step / max(time.time() - t0, 1e-6)
            warm = " warmup" if in_warmup else ""
            print(f"update={update} steps={global_step:,} radius={current_radius:.2f}{warm} "
                  f"recent_hit={recent_hit_rate:.1%} return={mean_recent_return:.2f} "
                  f"min_d={mean_recent_min_dist:.3f} pi={stats['pi_loss']:.4f} "
                  f"vf={stats['vf_loss']:.4f} ev={ev_full:.2f} kl={stats['approx_kl']:.4f} "
                  f"std={stats['log_std_mean']:.2f} bc={bc_coef:.3f} anchor={anchor_coef:.3f} "
                  f"sps={sps:.0f}")

        if save_every > 0 and (update % save_every == 0):
            state = _checkpoint_state(
                model, optimizer_algo.opt, cfg, global_step=global_step, update=update,
                eval_history=eval_history, best_score=best_score, best_summary=best_summary,
                bc_meta=bc_meta, baseline_summary=run_meta["bc_baseline"],
                run_meta=run_meta, anchor_actor=anchor_actor, hparams=hparams,
                eval_seed=eval_seed, eval_episodes=eval_episodes,
                extra={"baseline_target_hit_rate": bc_target_hit,
                       "baseline_baseline_hit_rate": bc_baseline_hit,
                       "stopped_for_regression": stopped_for_regression})
            torch.save(state, out_dir / "last.pt")

        # ------------------------------------------------------------------
        # Periodic multi-radius evaluation
        # ------------------------------------------------------------------
        do_eval = (eval_every > 0 and update % eval_every == 0) or (update == updates_end)
        if do_eval:
            t_ev = time.time()
            target_summary = _evaluate(
                model, cfg, eval_episodes, "mixed", eval_seed, target_radius,
                device, eval_workers, seeds=selection_seeds)
            circle_summary = (
                _evaluate(model, cfg, circle_episodes, "circle", circle_seed,
                          target_radius, device, eval_workers, seeds=circle_seeds)
                if circle_episodes > 0 else None)
            baseline_summary = _evaluate(
                model, cfg, baseline_episodes, "mixed", eval_seed, baseline_radius,
                device, eval_workers, seeds=selection_seeds)
            model.train()
            score = _score(target_summary, circle_summary, baseline_summary)
            baseline_feasible = (
                float(baseline_summary["hit_rate"]) >=
                bc_baseline_hit - float(a.baseline_regression_tolerance))
            target_feasible = (
                float(target_summary["hit_rate"]) >=
                bc_target_hit - float(a.target_regression_tolerance))
            fov_feasible = (
                float(baseline_summary["fov_lost_rate"]) <=
                bc_baseline_fov_lost + float(a.fov_regression_tolerance))
            improved = baseline_feasible and target_feasible and fov_feasible and (
                best_score is None or score > tuple(best_score))
            if improved:
                best_score = score
                best_summary = {
                    "kind": "ppo",
                    "update": int(update),
                    "global_step": int(global_step),
                    "target_mixed": _compact_summary(target_summary),
                    "target_circle": _compact_summary(circle_summary) if circle_summary else None,
                    "baseline_mixed": _compact_summary(baseline_summary),
                }
                best_state = _checkpoint_state(
                    model, optimizer_algo.opt, cfg, global_step=global_step, update=update,
                    eval_history=eval_history + [best_summary], best_score=best_score,
                    best_summary=best_summary, bc_meta=bc_meta,
                    baseline_summary=run_meta["bc_baseline"], run_meta=run_meta,
                    anchor_actor=anchor_actor, hparams=hparams,
                    eval_seed=eval_seed, eval_episodes=eval_episodes,
                    extra={"baseline_target_hit_rate": bc_target_hit,
                           "baseline_baseline_hit_rate": bc_baseline_hit})
                torch.save(best_state, out_dir / "best_eval.pt")

            if a.keep_eval_checkpoints:
                eval_state = _checkpoint_state(
                    model, optimizer_algo.opt, cfg, global_step=global_step, update=update,
                    eval_history=eval_history, best_score=best_score,
                    best_summary=best_summary, bc_meta=bc_meta,
                    baseline_summary=run_meta["bc_baseline"], run_meta=run_meta,
                    anchor_actor=anchor_actor, hparams=hparams,
                    eval_seed=eval_seed, eval_episodes=eval_episodes,
                    extra={"baseline_target_hit_rate": bc_target_hit,
                           "baseline_baseline_hit_rate": bc_baseline_hit,
                           "eval_at_save": {
                               "target_mixed": _compact_summary(target_summary),
                               "target_circle": (_compact_summary(circle_summary)
                                                 if circle_summary else None),
                               "baseline_mixed": _compact_summary(baseline_summary),
                           }})
                torch.save(eval_state, out_dir / f"upd{int(update):02d}.pt")

            eval_row = {
                "update": int(update),
                "global_step": int(global_step),
                "target_hit_radius": float(target_radius),
                "baseline_hit_radius": float(baseline_radius),
                "target_mixed_hit": float(target_summary["hit_rate"]),
                "target_mixed_fov_lost": float(target_summary["fov_lost_rate"]),
                "target_mixed_visible": float(target_summary["visible_rate"]),
                "target_mixed_mean_min_dist": float(target_summary["mean_min_dist"]),
                "target_mixed_mean_steps": float(target_summary["mean_steps"]),
                "target_mixed_action_saturation": float(
                    target_summary.get("action_saturation_rate", float("nan"))),
                "target_circle_hit": (
                    float(circle_summary["hit_rate"]) if circle_summary else float("nan")),
                "target_circle_mean_min_dist": (
                    float(circle_summary["mean_min_dist"]) if circle_summary else float("nan")),
                "baseline_mixed_hit": float(baseline_summary["hit_rate"]),
                "baseline_mixed_fov_lost": float(baseline_summary["fov_lost_rate"]),
                "baseline_mixed_mean_min_dist": float(baseline_summary["mean_min_dist"]),
                "bc_target_hit": bc_target_hit,
                "bc_baseline_hit": bc_baseline_hit,
                "baseline_feasible": int(baseline_feasible),
                "target_feasible": int(target_feasible),
                "fov_feasible": int(fov_feasible),
                "improved_best": int(improved),
                "score": json.dumps(list(score)),
            }
            eval_rows.append(eval_row)
            _write_csv(out_dir / "eval_metrics.csv", eval_rows)
            eval_history.append({
                "update": int(update), "global_step": int(global_step),
                "target_mixed": _compact_summary(target_summary),
                "target_circle": _compact_summary(circle_summary) if circle_summary else None,
                "baseline_mixed": _compact_summary(baseline_summary),
                "baseline_feasible": bool(baseline_feasible),
                "target_feasible": bool(target_feasible),
                "fov_feasible": bool(fov_feasible),
                "improved_best": bool(improved),
            })

            writer.add_scalar("eval/target_mixed_hit", float(target_summary["hit_rate"]), global_step)
            writer.add_scalar("eval/target_mean_min_dist",
                              float(target_summary["mean_min_dist"]), global_step)
            writer.add_scalar("eval/target_visible_rate",
                              float(target_summary["visible_rate"]), global_step)
            writer.add_scalar("eval/baseline_mixed_hit",
                              float(baseline_summary["hit_rate"]), global_step)
            writer.add_scalar("eval/bc_target_hit", bc_target_hit, global_step)
            writer.add_scalar("eval/bc_baseline_hit", bc_baseline_hit, global_step)
            if circle_summary:
                writer.add_scalar("eval/target_circle_hit",
                                  float(circle_summary["hit_rate"]), global_step)
            writer.add_scalar("eval/regression_streak", regression_streak, global_step)

            circle_text = (f"circle={circle_summary['hit_rate']:.1%} "
                           if circle_summary is not None else "circle=n/a ")
            print(f"[eval] upd={update} step={global_step:,} "
                  f"@{target_radius:.2f}m hit={target_summary['hit_rate']:.1%} "
                  f"fov_lost={target_summary['fov_lost_rate']:.1%} "
                  f"min_d={target_summary['mean_min_dist']:.3f}m "
                  f"{circle_text}"
                  f"| @{baseline_radius:.2f}m hit={baseline_summary['hit_rate']:.1%} "
                  f"(BC {bc_target_hit:.1%}/{bc_baseline_hit:.1%}) "
                  f"feasible={baseline_feasible} best={improved} "
                  f"({time.time() - t_ev:.1f}s)")

            if not a.no_early_stop:
                below = float(target_summary["hit_rate"]) < (
                    bc_target_hit - float(a.eval_regression_tolerance))
                regression_streak = regression_streak + 1 if below else 0
                if (a.eval_regression_patience > 0 and
                        regression_streak >= int(a.eval_regression_patience)):
                    stopped_for_regression = True
                    print("[early_stop] Sustained target-radius regression vs BC baseline; "
                          "stopping PPO. best_eval.pt is retained.")
                    break
            else:
                regression_streak = 0

        if update == updates_end:
            break

    # ------------------------------------------------------------------
    # Final artifacts
    # ------------------------------------------------------------------
    state = _checkpoint_state(
        model, optimizer_algo.opt, cfg, global_step=global_step, update=last_update,
        eval_history=eval_history, best_score=best_score, best_summary=best_summary,
        bc_meta=bc_meta, baseline_summary=run_meta["bc_baseline"], run_meta=run_meta,
        anchor_actor=anchor_actor, hparams=hparams, eval_seed=eval_seed,
        eval_episodes=eval_episodes,
        extra={"baseline_target_hit_rate": bc_target_hit,
               "baseline_baseline_hit_rate": bc_baseline_hit,
               "baseline_target_fov_lost_rate": bc_target_fov_lost,
               "baseline_baseline_fov_lost_rate": bc_baseline_fov_lost,
               "stopped_for_regression": stopped_for_regression,
               "stopped_early": bool(stopped_for_regression)})
    torch.save(state, out_dir / "last.pt")
    _write_csv(out_dir / "train_metrics.csv", train_rows)
    _write_csv(out_dir / "eval_metrics.csv", eval_rows)
    run_meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    run_meta["elapsed_seconds"] = round(time.time() - t0, 1)
    run_meta["updates_completed"] = int(last_update - start_update + 1)
    run_meta["global_step_final"] = int(global_step)
    run_meta["stopped_for_regression"] = bool(stopped_for_regression)
    run_meta["best_summary"] = best_summary
    run_meta["best_score"] = list(best_score) if best_score is not None else None
    ratio_values = [r.get("train_bc_over_pi_ratio") for r in train_rows]
    ratio_values = [float(v) for v in ratio_values if v is not None and np.isfinite(float(v))]
    run_meta["learning_diagnostics"] = {
        "mean_bc_over_pi_weighted_ratio": (
            float(np.mean(ratio_values)) if ratio_values else None),
        "median_bc_over_pi_weighted_ratio": (
            float(np.median(ratio_values)) if ratio_values else None),
        "bc_dominance_warning": bool(
            ratio_values and float(np.mean(ratio_values)) > 3.0),
        "final_log_std": [float(v) for v in model.actor.log_std.detach().cpu().tolist()],
        "actor_gru_lr": float(base_actor_lr * gru_lr_mult),
        "actor_head_lr": float(base_actor_lr),
        "gru_updated": bool(gru_lr_mult > 0.0),
        "pi_weight": float(getattr(p, "pi_weight", 1.0)),
        "final_bc_coef": float(bc_coef) if train_rows else None,
        "final_anchor_coef": float(anchor_coef) if train_rows else None,
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    writer.close()

    print(f"PPO V5.2 finished: update={last_update}, steps={global_step:,}, "
          f"early_stopped={stopped_for_regression}, elapsed={run_meta['elapsed_seconds']}s")
    print(f"BC baseline checkpoint: {out_dir / 'bc_baseline.pt'}")
    print(f"Best checkpoint:        {out_dir / 'best_eval.pt'}")
    print(f"Last checkpoint:        {out_dir / 'last.pt'}")
    if best_summary and best_summary.get("kind") == "ppo":
        tm = best_summary["target_mixed"]
        print(f"[best] update={best_summary['update']} "
              f"target@{target_radius:.2f}m hit={tm['hit_rate']:.1%} "
              f"min_dist={tm['mean_min_dist']:.3f}m")


if __name__ == "__main__":
    main()
