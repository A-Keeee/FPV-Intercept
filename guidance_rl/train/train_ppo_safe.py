"""Conservative BC-anchored recurrent PPO fine-tuning for V5.

This trainer is intentionally separate from train_ppo.py. It:
- evaluates and saves the DAgger3 BC baseline before any PPO update;
- anchors the trainable actor to a frozen copy of the DAgger3 actor;
- keeps teacher-action BC regularization constant by default;
- uses conservative PPO defaults and early-stops on sustained regression;
- stores the actual CLI evaluation seed/count in checkpoint metadata.
"""
import argparse
import copy
import math
import random
import time
from collections import deque
from pathlib import Path
import json

import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class SummaryWriter:
        def __init__(self, *args, **kwargs): pass
        def add_scalar(self, *args, **kwargs): pass
        def close(self): pass

from ..config import load_config
from ..features import FEATURE_VERSION, FEATURE_NAMES
from ..data_contract import RECURRENT_RESET_CONTRACT_VERSION, DATASET_SCHEMA_VERSION, validate_dataset
from ..geometry import R_C2B
from ..envs import VecInterceptEnv
from ..eval.eval_gym import evaluate_policy
from ..models.policy import ActorCritic, load_actor_checkpoint
from .ppo_safe import PPO, RolloutBuffer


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


def _checkpoint_state(model, optimizer, cfg, global_step, update,
                      eval_summary=None, best_score=None, bc_meta=None,
                      eval_seed=None, eval_episodes=None, baseline_hit_rate=None,
                      safe_hparams=None):
    bc_meta = bc_meta or {}
    return {
        "model": model.state_dict(),
        "cfg_model": vars(cfg.model),
        "feature_version": FEATURE_VERSION,
        "feature_names": FEATURE_NAMES,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "camera_to_body": np.asarray(R_C2B, dtype=np.float64).tolist(),
        "training_pipeline_version": 7,
        "recurrent_reset_contract_version": RECURRENT_RESET_CONTRACT_VERSION,
        "camera_frame": "roc_fpv_camera_optical",
        "camera_signature": [cfg.camera.width, cfg.camera.height, cfg.camera.fx,
                             cfg.camera.fy, cfg.camera.cx, cfg.camera.cy],
        "global_step": int(global_step),
        "update": int(update),
        "optimizer": optimizer.state_dict(),
        "eval_summary": eval_summary,
        "best_score": best_score,
        "train_episode_seeds": list(map(int, bc_meta.get("train_episode_seeds", []))),
        "val_episode_seeds": list(map(int, bc_meta.get("val_episode_seeds", []))),
        "selection_eval_seed": int(eval_seed if eval_seed is not None else cfg.ppo.eval_seed),
        "selection_eval_episodes": int(
            eval_episodes if eval_episodes is not None else cfg.ppo.eval_episodes),
        "selection_baseline_hit_rate": (
            None if baseline_hit_rate is None else float(baseline_hit_rate)),
        "bc_init_checkpoint": str(bc_meta.get("bc_init_checkpoint", "")),
        "ppo_safe_hparams": dict(safe_hparams or {}),
        "note": "Conservative PPO checkpoint anchored to frozen DAgger3 BC; final test seeds must be disjoint.",
    }


def _score(summary):
    return (float(summary["hit_rate"]), -float(summary["fov_lost_rate"]),
            float(summary["visible_rate"]), -float(summary["mean_min_dist"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/svpn_ttc_v5_2.yaml")
    ap.add_argument("--bc-init", required=True)
    ap.add_argument("--out-dir", default="checkpoints/ppo_v5_dagger3_safe")
    ap.add_argument("--logdir", default="runs/ppo_v5_dagger3_safe")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=43)
    ap.add_argument("--mode", default="mixed")
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--rollout-steps", type=int, default=None)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--eval-seed", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bc-reg-coef", type=float, default=None)
    ap.add_argument("--bc-reg-decay-steps", type=int, default=None,
                    help="0 means no decay; keep teacher BC regularization constant.")
    ap.add_argument("--bc-anchor-coef", type=float, default=None,
                    help="MSE penalty to a frozen copy of the DAgger3 actor.")
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--clip-eps", type=float, default=None)
    ap.add_argument("--ent-coef", type=float, default=None)
    ap.add_argument("--log-std-max", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--eval-regression-tolerance", type=float, default=0.05)
    ap.add_argument("--eval-regression-patience", type=int, default=2)
    ap.add_argument("--audit-data", action="append", default=[])
    a = ap.parse_args()

    cfg = load_config(a.config)
    p = cfg.ppo
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    # Conservative overrides are explicit and are recorded in each checkpoint.
    overrides = {
        "lr": a.lr,
        "bc_reg_coef": a.bc_reg_coef,
        "bc_reg_decay_steps": a.bc_reg_decay_steps,
        "bc_anchor_coef": a.bc_anchor_coef,
        "target_kl": a.target_kl,
        "clip_eps": a.clip_eps,
        "ent_coef": a.ent_coef,
        "log_std_max": a.log_std_max,
        "epochs": a.epochs,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(p, key, value)

    n_envs = int(a.num_envs or p.num_envs)
    rollout_steps = int(a.rollout_steps or p.rollout_steps)
    total_steps = int(a.total_steps or p.total_steps)
    eval_every = int(a.eval_every if a.eval_every is not None else p.eval_every_updates)
    eval_episodes = int(a.eval_episodes or p.eval_episodes)
    eval_seed = int(a.eval_seed if a.eval_seed is not None else p.eval_seed)
    burn_in = int(p.burn_in_steps)
    device = torch.device(a.device)
    if a.eval_regression_tolerance < 0:
        ap.error("--eval-regression-tolerance must be non-negative")
    if a.eval_regression_patience < 1:
        ap.error("--eval-regression-patience must be >= 1")
    if float(p.bc_reg_coef) < 0 or float(p.bc_anchor_coef) < 0:
        ap.error("BC and anchor coefficients must be non-negative")
    if int(p.bc_reg_decay_steps) < 0:
        ap.error("--bc-reg-decay-steps must be >= 0")

    # Protect the fixed model-selection seed block from BC/DAgger data leakage.
    protected = set()
    model = ActorCritic(cfg.model).to(device)
    bc_ckpt = load_actor_checkpoint(model, a.bc_init, map_location=device)
    bc_meta = {
        "train_episode_seeds": bc_ckpt.get("train_episode_seeds", []),
        "val_episode_seeds": bc_ckpt.get("val_episode_seeds", []),
        "bc_init_checkpoint": str(a.bc_init),
    }
    protected.update(map(int, bc_meta["train_episode_seeds"]))
    protected.update(map(int, bc_meta["val_episode_seeds"]))
    selection_seeds = set(range(eval_seed, eval_seed + eval_episodes))
    for audit_path in a.audit_data:
        with np.load(audit_path, allow_pickle=False) as raw:
            audited = validate_dataset(raw, cfg)
        protected.update(map(int, audited["episode_seeds"]))
    overlap = sorted(protected.intersection(selection_seeds))
    if overlap:
        raise ValueError(
            f"PPO selection seeds overlap BC/DAgger data: {overlap[:10]}. "
            "Choose a disjoint --eval-seed.")

    # Keep an immutable reference actor. PPO updates only model.actor/model.critic.
    anchor_actor = copy.deepcopy(model.actor).to(device).eval()
    for parameter in anchor_actor.parameters():
        parameter.requires_grad_(False)

    optimizer_algo = PPO(model, p, device, anchor_actor=anchor_actor)
    env = VecInterceptEnv(n_envs, cfg, mode=a.mode, seed=a.seed)

    safe_hparams = {
        "lr": float(p.lr),
        "bc_reg_coef": float(p.bc_reg_coef),
        "bc_reg_decay_steps": int(p.bc_reg_decay_steps),
        "bc_anchor_coef": float(p.bc_anchor_coef),
        "target_kl": None if p.target_kl is None else float(p.target_kl),
        "clip_eps": float(p.clip_eps),
        "ent_coef": float(p.ent_coef),
        "log_std_min": float(p.log_std_min),
        "log_std_max": float(p.log_std_max),
        "epochs": int(p.epochs),
        "eval_regression_tolerance": float(a.eval_regression_tolerance),
        "eval_regression_patience": int(a.eval_regression_patience),
    }

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(a.logdir)

    # Establish a deterministic BC reference on the exact model-selection seed block.
    model.eval()
    _baseline_rows, baseline_summary = evaluate_policy(
        cfg, model, policy="rl", episodes=eval_episodes,
        mode="mixed", seed=eval_seed, device=device)
    # evaluate_policy is inference-only. Restore train mode before rollout/update;
    # in particular, cuDNN GRU backward fails if the actor remains in eval mode.
    model.train()
    baseline_hit = float(baseline_summary["hit_rate"])
    best_score = _score(baseline_summary)
    best_summary = baseline_summary
    baseline_state = _checkpoint_state(
        model, optimizer_algo.opt, cfg, 0, 0,
        eval_summary=baseline_summary, best_score=best_score, bc_meta=bc_meta,
        eval_seed=eval_seed, eval_episodes=eval_episodes,
        baseline_hit_rate=baseline_hit, safe_hparams=safe_hparams)
    torch.save(baseline_state, out_dir / "bc_baseline.pt")
    torch.save(baseline_state, out_dir / "best_eval.pt")
    print(f"[BC baseline] episodes={eval_episodes} hit={baseline_hit:.1%} "
          f"fov_lost={baseline_summary['fov_lost_rate']:.1%} "
          f"min_dist={baseline_summary['mean_min_dist']:.3f} m")
    print(f"[safe PPO] lr={p.lr:g} bc_coef={p.bc_reg_coef:g} "
          f"anchor_coef={p.bc_anchor_coef:g} decay_steps={p.bc_reg_decay_steps} "
          f"target_kl={p.target_kl} clip_eps={p.clip_eps:g} "
          f"log_std_max={p.log_std_max:g}")

    obs_np, priv_np, infos = env.reset()
    obs = torch.from_numpy(obs_np).to(device)
    priv = torch.from_numpy(priv_np).to(device)
    h = model.actor.initial_hidden(n_envs, device)
    reset_next = np.ones(n_envs, dtype=np.float32)
    histories = [[] for _ in range(n_envs)]
    episode_returns = np.zeros(n_envs, dtype=np.float64)
    recent_returns = deque(maxlen=200)
    recent_outcomes = deque(maxlen=200)

    updates = int(math.ceil(total_steps / max(1, n_envs * rollout_steps)))
    global_step = 0
    t0 = time.time()
    regression_streak = 0
    stopped_for_regression = False
    last_eval_summary = baseline_summary
    last_update = 0

    for update in range(1, updates + 1):
        for i, reset in enumerate(reset_next):
            if reset > 0.5:
                histories[i].clear()

        buf = RolloutBuffer(
            rollout_steps, n_envs, cfg.model.obs_dim, cfg.model.priv_dim,
            cfg.model.act_dim, cfg.model.gru_hidden, burn_in, device)
        buf.set_burn_in(histories)
        reward_component_values = {}
        saturation_values = []

        for _t in range(rollout_steps):
            reset_before_np = reset_next.copy()
            reset_before = torch.from_numpy(reset_before_np).to(device)
            h = h * (1.0 - reset_before).view(1, n_envs, 1)

            teacher_action_np = np.stack(
                [np.asarray(info["teacher_action"], dtype=np.float32) for info in infos])
            teacher_mask_np = np.asarray(
                [float(info["policy_action_mask"]) for info in infos], dtype=np.float32)
            with torch.no_grad():
                action, logprob, value, h_new = model.act(
                    obs, priv, h, deterministic=False,
                    log_std_min=p.log_std_min, log_std_max=p.log_std_max)

            action_np = action.cpu().numpy()
            visible_now = np.asarray([float(info["valid"]) for info in infos], dtype=np.float32)
            if visible_now.sum() > 0:
                saturation_values.append(float(np.mean(np.abs(action_np[visible_now > 0.5]) >= 0.98)))
            next_obs_np, next_priv_np, reward_np, term_np, trunc_np, next_infos = env.step(action_np)
            episode_end_np = np.logical_or(term_np > 0.5, trunc_np > 0.5).astype(np.float32)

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
                torch.from_numpy(teacher_mask_np).to(device),
                logprob, torch.from_numpy(reward_np).to(device),
                value, bootstrap_value,
                torch.from_numpy(term_np).to(device),
                torch.from_numpy(episode_end_np).to(device),
                torch.from_numpy(transition_policy_mask).to(device),
                reset_before)

            episode_returns += reward_np
            for i, info in enumerate(next_infos):
                for key, val in info.get("reward_components", {}).items():
                    reward_component_values.setdefault(key, []).append(float(val))
                if "final" in info:
                    final = info["final"]
                    recent_returns.append(float(episode_returns[i]))
                    recent_outcomes.append(final.get("outcome", "unknown"))
                    episode_returns[i] = 0.0

            for i in range(n_envs):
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
            global_step += n_envs

        buf.compute_gae(p.gamma, p.gae_lambda)
        if int(p.bc_reg_decay_steps) <= 0:
            bc_coef = float(p.bc_reg_coef)
        else:
            bc_decay = max(0.0, 1.0 - global_step / max(1, int(p.bc_reg_decay_steps)))
            bc_coef = float(p.bc_reg_coef) * bc_decay
        stats = optimizer_algo.update(
            buf, bc_coef=bc_coef, anchor_coef=float(p.bc_anchor_coef))

        context_t, lengths_t = _pack_histories(
            histories, burn_in, cfg.model.obs_dim, device)
        with torch.no_grad():
            h = model.actor.encode_context(context_t, lengths_t)
            h = h * (1.0 - torch.from_numpy(reset_next).to(device)).view(1, n_envs, 1)

        recent_hit_rate = (sum(x == "hit" for x in recent_outcomes) /
                           len(recent_outcomes)) if recent_outcomes else 0.0
        mean_recent_return = float(np.mean(recent_returns)) if recent_returns else 0.0
        writer.add_scalar("rollout/recent_hit_rate", recent_hit_rate, global_step)
        writer.add_scalar("rollout/recent_episode_return", mean_recent_return, global_step)
        writer.add_scalar("train/bc_regularization_coef", bc_coef, global_step)
        writer.add_scalar("train/bc_anchor_coef", float(p.bc_anchor_coef), global_step)
        writer.add_scalar("train/log_std_mean", model.actor.log_std.mean().item(), global_step)
        if saturation_values:
            writer.add_scalar("train/action_saturation_rate", float(np.mean(saturation_values)), global_step)
        for key, val in stats.items():
            writer.add_scalar("train/" + key, val, global_step)
        for key, values in reward_component_values.items():
            if values:
                writer.add_scalar("reward/" + key, float(np.mean(values)), global_step)

        last_update = update
        if update % 10 == 0 or update == 1:
            sps = global_step / max(time.time() - t0, 1e-6)
            print(f"update={update} steps={global_step:,} "
                  f"recent_hit={recent_hit_rate:.1%} return={mean_recent_return:.2f} "
                  f"pi={stats['pi_loss']:.4f} vf={stats['vf_loss']:.4f} "
                  f"kl={stats['approx_kl']:.4f} bc={stats['bc_loss']:.4f} "
                  f"anchor={stats['anchor_loss']:.4f} mask={stats['policy_mask_rate']:.2f} "
                  f"bc_coef={bc_coef:.3f} anchor_coef={p.bc_anchor_coef:.3f} sps={sps:.0f}")

        state = _checkpoint_state(
            model, optimizer_algo.opt, cfg, global_step, update,
            eval_summary=last_eval_summary, best_score=best_score, bc_meta=bc_meta,
            eval_seed=eval_seed, eval_episodes=eval_episodes,
            baseline_hit_rate=baseline_hit, safe_hparams=safe_hparams)
        if update % int(p.save_every_updates) == 0:
            torch.save(state, out_dir / "last.pt")

        if eval_every > 0 and update % eval_every == 0:
            model.eval()
            _rows, eval_summary = evaluate_policy(
                cfg, model, policy="rl", episodes=eval_episodes,
                mode="mixed", seed=eval_seed, device=device)
            model.train()
            last_eval_summary = eval_summary
            writer.add_scalar("eval/hit_rate", eval_summary["hit_rate"], global_step)
            writer.add_scalar("eval/baseline_hit_rate", baseline_hit, global_step)
            writer.add_scalar("eval/mean_min_dist", eval_summary["mean_min_dist"], global_step)
            writer.add_scalar("eval/visible_rate", eval_summary["visible_rate"], global_step)
            writer.add_scalar("eval/mean_fov_risk", eval_summary["mean_fov_risk"], global_step)

            score = _score(eval_summary)
            if score > tuple(best_score):
                best_score = score
                best_state = _checkpoint_state(
                    model, optimizer_algo.opt, cfg, global_step, update,
                    eval_summary=eval_summary, best_score=best_score, bc_meta=bc_meta,
                    eval_seed=eval_seed, eval_episodes=eval_episodes,
                    baseline_hit_rate=baseline_hit, safe_hparams=safe_hparams)
                torch.save(best_state, out_dir / "best_eval.pt")
                print(f"[best_eval] hit={eval_summary['hit_rate']:.1%} "
                      f"mean_min_dist={eval_summary['mean_min_dist']:.3f} m")

            below_baseline = (
                float(eval_summary["hit_rate"]) <
                baseline_hit - float(a.eval_regression_tolerance))
            regression_streak = regression_streak + 1 if below_baseline else 0
            writer.add_scalar("eval/regression_streak", regression_streak, global_step)
            print(f"[eval] episodes={eval_episodes} hit={eval_summary['hit_rate']:.1%} "
                  f"baseline={baseline_hit:.1%} fov_lost={eval_summary['fov_lost_rate']:.1%} "
                  f"min_dist={eval_summary['mean_min_dist']:.3f} m "
                  f"visible={eval_summary['visible_rate']:.1%} "
                  f"regression_streak={regression_streak}/{a.eval_regression_patience}")

            if regression_streak >= int(a.eval_regression_patience):
                stopped_for_regression = True
                print("[early_stop] Evaluation stayed below the BC baseline tolerance. "
                      "Stopping PPO to preserve the BC checkpoint.")
                # Persist current state for diagnosis; best_eval.pt remains at least BC baseline.
                state = _checkpoint_state(
                    model, optimizer_algo.opt, cfg, global_step, update,
                    eval_summary=last_eval_summary, best_score=best_score, bc_meta=bc_meta,
                    eval_seed=eval_seed, eval_episodes=eval_episodes,
                    baseline_hit_rate=baseline_hit, safe_hparams=safe_hparams)
                torch.save(state, out_dir / "last.pt")
                break

        if update % int(p.save_every_updates) == 0 or update == updates:
            state = _checkpoint_state(
                model, optimizer_algo.opt, cfg, global_step, update,
                eval_summary=last_eval_summary, best_score=best_score, bc_meta=bc_meta,
                eval_seed=eval_seed, eval_episodes=eval_episodes,
                baseline_hit_rate=baseline_hit, safe_hparams=safe_hparams)
            torch.save(state, out_dir / "last.pt")

    writer.close()
    print(f"Safe PPO finished at update={last_update}, steps={global_step:,}. "
          f"early_stopped={stopped_for_regression}.")
    print(f"BC baseline checkpoint: {out_dir / 'bc_baseline.pt'}")
    print(f"Best checkpoint (never worse than initial BC on selection set): {out_dir / 'best_eval.pt'}")
    print(f"Last checkpoint (for diagnosis only): {out_dir / 'last.pt'}")


if __name__ == "__main__":
    main()
