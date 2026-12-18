"""BC-regularized recurrent PPO with masked actions and independent evaluation."""
import argparse
import math
import random
import time
from collections import deque
from pathlib import Path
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
from ..data_contract import RECURRENT_RESET_CONTRACT_VERSION, DATASET_SCHEMA_VERSION
from ..geometry import R_C2B
from ..envs import VecInterceptEnv
from ..eval.eval_gym import evaluate_policy
from ..models.policy import ActorCritic, load_actor_checkpoint
from .ppo import PPO, RolloutBuffer

def _pack_histories(histories, max_len, obs_dim, device):
    x = np.zeros((len(histories), max_len, obs_dim), dtype=np.float32)
    lengths = np.zeros(len(histories), dtype=np.int64)
    if max_len:
        for i, hist in enumerate(histories):
            seq = list(hist)[-max_len:]
            if seq:
                x[i, :len(seq)] = np.asarray(seq, dtype=np.float32)
                lengths[i] = len(seq)
    return (torch.from_numpy(x).to(device),
            torch.from_numpy(lengths).to(device))

def _checkpoint_state(model, optimizer, cfg, global_step, update,
                      eval_summary=None, best_score=None, bc_meta=None):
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
        "selection_eval_seed": int(cfg.ppo.eval_seed),
        "selection_eval_episodes": int(cfg.ppo.eval_episodes),
        "bc_init_checkpoint": str(bc_meta.get("bc_init_checkpoint", "")),
        "note": "PPO model-selection checkpoint; final test seeds must be disjoint.",
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--bc-init", default="checkpoints/bc_policy_v5.pt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out-dir", default="checkpoints/ppo_v5")
    ap.add_argument("--logdir", default="runs/ppo_v5")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", default="mixed")
    ap.add_argument("--num-envs", type=int, default=None)
    ap.add_argument("--rollout-steps", type=int, default=None)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None)
    ap.add_argument("--eval-episodes", type=int, default=None)
    ap.add_argument("--eval-seed", type=int, default=None)
    a = ap.parse_args()

    cfg = load_config(a.config)
    p = cfg.ppo
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    n_envs = int(a.num_envs or p.num_envs)
    rollout_steps = int(a.rollout_steps or p.rollout_steps)
    total_steps = int(a.total_steps or p.total_steps)
    eval_every = int(a.eval_every if a.eval_every is not None else p.eval_every_updates)
    eval_episodes = int(a.eval_episodes or p.eval_episodes)
    eval_seed = int(a.eval_seed if a.eval_seed is not None else p.eval_seed)
    burn_in = int(p.burn_in_steps)
    device = torch.device(a.device)

    env = VecInterceptEnv(n_envs, cfg, mode=a.mode, seed=a.seed)
    model = ActorCritic(cfg.model).to(device)
    optimizer_algo = PPO(model, p, device)
    global_step = 0
    start_update = 1
    best_score = None
    best_summary = None
    bc_meta = {}

    if a.resume:
        ckpt = torch.load(a.resume, map_location=device, weights_only=False)
        from ..models.policy import validate_checkpoint_contract
        validate_checkpoint_contract(ckpt)
        model.load_state_dict(ckpt["model"], strict=True)
        if "optimizer" in ckpt:
            optimizer_algo.opt.load_state_dict(ckpt["optimizer"])
        global_step = int(ckpt.get("global_step", 0))
        start_update = int(ckpt.get("update", 0)) + 1
        best_score = ckpt.get("best_score")
        best_summary = ckpt.get("eval_summary")
        bc_meta = {
            "train_episode_seeds": ckpt.get("train_episode_seeds", []),
            "val_episode_seeds": ckpt.get("val_episode_seeds", []),
            "bc_init_checkpoint": ckpt.get("bc_init_checkpoint", ""),
        }
        print(f"Resumed model/optimizer from {a.resume} at step={global_step:,}. "
              "Environment episodes restart from reset.")

    elif a.bc_init:
        bc_ckpt = load_actor_checkpoint(model, a.bc_init, map_location=device)
        bc_meta = {
            "train_episode_seeds": bc_ckpt.get("train_episode_seeds", []),
            "val_episode_seeds": bc_ckpt.get("val_episode_seeds", []),
            "bc_init_checkpoint": str(a.bc_init),
        }
        protected = set(map(int, bc_meta["train_episode_seeds"]))
        protected.update(map(int, bc_meta["val_episode_seeds"]))
        selection_seeds = set(range(eval_seed, eval_seed + eval_episodes))
        overlap = sorted(protected.intersection(selection_seeds))
        if overlap:
            raise ValueError(
                f"PPO selection evaluation seeds overlap BC data: {overlap[:10]}. "
                "Use an independent ppo.eval_seed.")
        print(f"Loaded BC actor only: {a.bc_init}; "
              f"val_mse={bc_ckpt.get('bc_val_loss', bc_ckpt.get('bc_val_mse', 'unknown'))}. Critic initialized independently.")
    else:
        print("No BC initialization requested; actor starts from random initialization.")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(a.logdir)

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
    t0 = time.time()
    last_eval_summary = best_summary

    for update in range(start_update, start_update + updates):
        # Recurrent reset is applied before the current observation. Context
        # contains only observations since the most recent episode/reacquisition.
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

            # Timeout is a truncation, not a terminal MDP state. Bootstrap from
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

            # The just-consumed observation becomes the burn-in context for the
            # next state. Reacquisition and episode boundaries clear that context.
            for i in range(n_envs):
                histories[i].append(obs_np[i].copy())
                # Keep the complete prefix since the last recurrent reset.
                # Config validation guarantees burn_in covers episode_max_steps.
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
        # bc_decay = max(0.0, 1.0 - global_step / max(1, int(p.bc_reg_decay_steps)))
        # bc_coef = float(p.bc_reg_coef) * bc_decay

        # bc_reg_decay_steps <= 0 means constant BC regularization.
        if int(p.bc_reg_decay_steps) <= 0:
            bc_coef = float(p.bc_reg_coef)
        else:
            bc_decay = max(
                0.0,
                1.0 - global_step / float(p.bc_reg_decay_steps)
            )
            bc_coef = float(p.bc_reg_coef) * bc_decay

        stats = optimizer_algo.update(buf, bc_coef=bc_coef)

        # Rebuild live hidden states under the UPDATED actor parameters. This
        # prevents stale rollout hidden states from crossing optimizer updates.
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
        writer.add_scalar("train/log_std_mean", model.actor.log_std.mean().item(), global_step)
        if saturation_values:
            writer.add_scalar("train/action_saturation_rate", float(np.mean(saturation_values)), global_step)
        for key, val in stats.items():
            writer.add_scalar("train/" + key, val, global_step)
        for key, values in reward_component_values.items():
            if values:
                writer.add_scalar("reward/" + key, float(np.mean(values)), global_step)

        if update % 10 == 0 or update == start_update:
            sps = global_step / max(time.time() - t0, 1e-6)
            print(f"update={update} steps={global_step:,} "
                  f"recent_hit={recent_hit_rate:.1%} return={mean_recent_return:.2f} "
                  f"pi={stats['pi_loss']:.4f} vf={stats['vf_loss']:.4f} "
                  f"kl={stats['approx_kl']:.4f} mask={stats['policy_mask_rate']:.2f} "
                  f"bc_coef={bc_coef:.4f} sps={sps:.0f}")

        state = _checkpoint_state(
            model, optimizer_algo.opt, cfg, global_step, update,
            eval_summary=last_eval_summary, best_score=best_score, bc_meta=bc_meta)
        if update % int(p.save_every_updates) == 0:
            torch.save(state, out_dir / "last.pt")

        if eval_every > 0 and update % eval_every == 0:
            _rows, eval_summary = evaluate_policy(
                cfg, model, policy="rl", episodes=eval_episodes,
                mode="mixed", seed=eval_seed, device=device)
            last_eval_summary = eval_summary
            writer.add_scalar("eval/hit_rate", eval_summary["hit_rate"], global_step)
            writer.add_scalar("eval/mean_min_dist", eval_summary["mean_min_dist"], global_step)
            writer.add_scalar("eval/visible_rate", eval_summary["visible_rate"], global_step)
            writer.add_scalar("eval/mean_fov_risk", eval_summary["mean_fov_risk"], global_step)
            score = (eval_summary["hit_rate"], -eval_summary["fov_lost_rate"],
                     eval_summary["visible_rate"], -eval_summary["mean_min_dist"])
            if best_score is None or score > tuple(best_score):
                best_score = score
                best_state = _checkpoint_state(
                    model, optimizer_algo.opt, cfg, global_step, update,
                    eval_summary=eval_summary, best_score=best_score, bc_meta=bc_meta)
                torch.save(best_state, out_dir / "best_eval.pt")
                print(f"[best_eval] hit={eval_summary['hit_rate']:.1%} "
                      f"mean_min_dist={eval_summary['mean_min_dist']:.3f} m")
            print(f"[eval] episodes={eval_episodes} hit={eval_summary['hit_rate']:.1%} "
                  f"fov_lost={eval_summary['fov_lost_rate']:.1%} "
                  f"min_dist={eval_summary['mean_min_dist']:.3f} m "
                  f"visible={eval_summary['visible_rate']:.1%}")

        # Update the latest checkpoint after evaluation metadata has been updated.
        if update % int(p.save_every_updates) == 0 or update == start_update + updates - 1:
            state = _checkpoint_state(
                model, optimizer_algo.opt, cfg, global_step, update,
                eval_summary=last_eval_summary, best_score=best_score, bc_meta=bc_meta)
            torch.save(state, out_dir / "last.pt")

    writer.close()
    if not (out_dir / "last.pt").exists():
        state = _checkpoint_state(
            model, optimizer_algo.opt, cfg, global_step, start_update + updates - 1,
            eval_summary=last_eval_summary, best_score=best_score, bc_meta=bc_meta)
        torch.save(state, out_dir / "last.pt")
    print(f"PPO V5 complete. Last checkpoint: {out_dir / 'last.pt'}")
    if (out_dir / "best_eval.pt").exists():
        print(f"Best fixed-seed evaluation checkpoint: {out_dir / 'best_eval.pt'}")
    else:
        print("No independent evaluation checkpoint was created (eval-every may be 0).")

if __name__ == "__main__":
    main()
