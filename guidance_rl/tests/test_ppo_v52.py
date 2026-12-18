"""Contracts and reward-shaping tests for the V5.2-PPO 0.5 m tuning."""
import copy
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

from guidance_rl.config import load_config
from guidance_rl.envs import SVPNTTCInterceptEnv
from guidance_rl.features import OBS_DIM, OBS_INDEX
from guidance_rl.models.policy import (ActorCritic, load_actor_checkpoint,
                                       validate_checkpoint_contract)
from guidance_rl.train.ppo_v52 import PPO, RolloutBuffer
from guidance_rl.train.train_ppo_v52 import _checkpoint_state


def _cfg(name="configs/svpn_ttc_v5_2_ppo.yaml"):
    return load_config(name)


def test_baseline_config_reward_has_no_optin_components():
    """Reward-v4 keys are opt-in: the delivered V5.2 baseline is unchanged."""
    cfg = load_config("configs/svpn_ttc_v5_2.yaml")
    assert cfg.env.hit_radius == 0.8
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=700000)
    obs, info = env.reset()
    seen = set()
    for _ in range(120):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        comps = info["reward_components"]
        seen.update(comps)
        assert np.isclose(reward, sum(comps.values()), atol=1e-5)
        if term or trunc:
            break
    assert not (seen & {"terminal_close_progress", "loss_entry", "loss_commit",
                        "fov_risk_guard", "terminal_hit_quality"})


def test_ppo_config_enables_reward_v4_and_radius_gate():
    cfg = _cfg()
    assert cfg.env.hit_radius == 0.5
    rw = cfg.env.reward
    assert rw.w_close_terminal > 0.0
    assert rw.loss_commit_steps == 10 and rw.loss_commit_penalty > 0.0
    assert rw.fov_risk_gate_min_dist_m < rw.fov_risk_gate_max_dist_m
    assert cfg.ppo.critic_lr is not None and cfg.ppo.critic_lr != cfg.ppo.lr
    assert cfg.ppo.reward_scale < 1.0
    assert cfg.ppo.baseline_hit_radius == 0.8


def test_terminal_close_potential_rewards_closing_and_is_flat_outside_band():
    env = SVPNTTCInterceptEnv(_cfg(), mode="mixed", seed=1)
    band = float(env.cfg.env.reward.terminal_band_m)
    weight = float(env.cfg.env.reward.w_close_terminal)
    power = float(env.cfg.env.reward.terminal_close_power)
    denom = band - env.hit_radius

    def expected(distance):
        return weight * float(np.clip((band - distance) / denom, 0.0, 1.0)) ** power

    assert env._terminal_close_potential(band + 5.0) == 0.0
    assert env._terminal_close_potential(band) == 0.0
    assert env._terminal_close_potential(band - 0.5) == pytest.approx(expected(band - 0.5))
    assert env._terminal_close_potential(env.hit_radius) == pytest.approx(weight)
    assert env._terminal_close_potential(0.2) == pytest.approx(weight)
    # Higher potential when closer => gamma*Phi(s') - Phi(s) > 0 when closing.
    near = env._terminal_close_potential(0.6)
    far = env._terminal_close_potential(1.1)
    assert near > far


def test_distance_gate_fades_saturated_fov_penalties_near_target():
    env = SVPNTTCInterceptEnv(_cfg(), mode="mixed", seed=2)
    assert env._distance_gate(1.0, 1.5, 2.5) == 0.0
    assert env._distance_gate(3.0, 1.5, 2.5) == 1.0
    assert env._distance_gate(2.0, 1.5, 2.5) == pytest.approx(0.5)
    assert env._distance_gate(1.0, 0.0, 0.0) == 1.0  # disabled
    # Near target (d < 1.4 m) the bbox is larger than the image, so fov_risk
    # and bbox_truncated are ~1 regardless of action. Confirm the PPO config
    # gates those penalties to zero inside the unavoidable-risk band while the
    # baseline config keeps the full penalty (gate disabled).
    rw_base = load_config("configs/svpn_ttc_v5_2.yaml").env.reward
    rw_ppo = _cfg().env.reward
    gate_lo = getattr(rw_base, "fov_risk_gate_min_dist_m", 0.0)
    gate_hi = getattr(rw_base, "fov_risk_gate_max_dist_m", 0.0)
    assert env._distance_gate(0.8, gate_lo, gate_hi) == 1.0
    assert env._distance_gate(0.8, rw_ppo.fov_risk_gate_min_dist_m,
                              rw_ppo.fov_risk_gate_max_dist_m) == 0.0
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[OBS_INDEX["fov_risk"]] = 1.0
    from guidance_rl.envs.intercept_env import fov_risk_penalty
    assert fov_risk_penalty(obs, rw_ppo.w_fov_risk) < 0.0
    assert env._distance_gate(0.8, rw_ppo.fov_risk_gate_min_dist_m,
                              rw_ppo.fov_risk_gate_max_dist_m) * fov_risk_penalty(
        obs, rw_ppo.w_fov_risk) == 0.0


def test_committed_loss_penalty_triggers_once_at_lost_count_10():
    cfg = _cfg()
    # Keep the original delivered teacher gains for this reward-behaviour seed
    # (the PPO config now uses the HG80 teacher, which turns seed 700008 into a
    # hit; these tests are about reward accounting, not teacher strength).
    cfg.svpn_ttc.navigation_gain_base = 3.5
    cfg.svpn_ttc.navigation_gain_min = 2.5
    cfg.svpn_ttc.navigation_gain_max = 4.5
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=700008)
    obs, info = env.reset()
    commit = []
    entry = []
    for t in range(400):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        comps = info["reward_components"]
        if comps.get("loss_commit", 0.0) != 0.0:
            commit.append((t, env.lost_count, comps["loss_commit"]))
        if comps.get("loss_entry", 0.0) != 0.0:
            entry.append(t)
        if term or trunc:
            outcome = info.get("outcome")
            break
    assert outcome == "fov_lost"
    assert commit == [(80, 10, -25.0)]
    assert entry == []  # immediate per-entry penalty disabled in reward v4


def test_short_detection_dropout_on_successful_episode_is_not_penalized_by_commit():
    cfg = _cfg()
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=700000)
    obs, info = env.reset()
    commit_count = 0
    for t in range(400):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        if info["reward_components"].get("loss_commit", 0.0) != 0.0:
            commit_count += 1
        if term or trunc:
            outcome = info.get("outcome")
            break
    assert outcome == "hit"
    assert commit_count == 0


def test_reward_v41_split_center_visible_hit_and_terminal_band_gating():
    cfg = _cfg()
    cfg.svpn_ttc.navigation_gain_base = 3.5
    cfg.svpn_ttc.navigation_gain_min = 2.5
    cfg.svpn_ttc.navigation_gain_max = 4.5
    rw = cfg.env.reward
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=700000)
    obs, info = env.reset()
    checked_center = 0
    for t in range(300):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        comps = info["reward_components"]
        if info["valid"]:
            expected = -(rw.w_fov_cx * float(obs[0]) ** 2 +
                         rw.w_fov_cy * float(obs[1]) ** 2)
            assert comps["bbox_center"] == pytest.approx(expected, abs=1e-6)
            checked_center += 1
        if "terminal_close_progress" in comps and info["valid"] is False and not term:
            assert comps["terminal_close_progress"] == 0.0
        if term or trunc:
            assert info.get("outcome") == "hit"
            assert comps["terminal_hit"] == rw.hit_bonus
            assert comps["terminal_visible_hit"] == rw.w_visible_hit
            assert comps["terminal_close_progress"] > 0.0
            break
    assert checked_center > 50

    # A failing episode must not be paid terminal-band shaping on the loss
    # transition (the final approach to the target is not rewarded if it ends
    # blind) and must receive the committed-loss penalty at 10 lost frames.
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=700008)
    obs, info = env.reset()
    commit_events = []
    for t in range(400):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        comps = info["reward_components"]
        if comps.get("loss_commit", 0.0) != 0.0:
            commit_events.append((t, env.lost_count, comps["loss_commit"]))
        if "terminal_close_progress" in comps and not info["valid"] and not term:
            assert comps["terminal_close_progress"] == 0.0
        if term or trunc:
            assert info.get("outcome") == "fov_lost"
            assert "terminal_visible_hit" not in comps
            assert len(commit_events) == 1
            assert commit_events[0][1] == rw.loss_commit_steps
            assert commit_events[0][2] == -rw.loss_commit_penalty
            break


def test_ppo_v52_rollout_buffer_anchor_mask_and_update_are_finite():
    cfg = _cfg()
    model = ActorCritic(cfg.model)
    anchor = copy.deepcopy(model.actor)
    algo = PPO(model, cfg.ppo, torch.device("cpu"), anchor_actor=anchor)
    n_envs, steps = 2, 3
    buf = RolloutBuffer(
        steps, n_envs, cfg.model.obs_dim, cfg.model.priv_dim,
        cfg.model.act_dim, cfg.model.gru_hidden, cfg.ppo.burn_in_steps, "cpu")
    obs = torch.randn(n_envs, cfg.model.obs_dim)
    priv = torch.randn(n_envs, cfg.model.priv_dim)
    hidden = model.actor.initial_hidden(n_envs, "cpu")
    reset = torch.ones(n_envs)
    for t in range(steps):
        with torch.no_grad():
            action, logprob, value, hidden = model.act(obs, priv, hidden, deterministic=False)
        teacher_action = torch.zeros(n_envs, cfg.model.act_dim)
        teacher_mask = torch.tensor([1.0, 0.0])
        anchor_mask = torch.tensor([0.25, 0.0])
        buf.add(obs, priv, action, teacher_action, teacher_mask, logprob,
                torch.randn(n_envs), value, torch.randn(n_envs),
                torch.zeros(n_envs), torch.zeros(n_envs), teacher_mask, reset,
                anchor_mask=anchor_mask)
        reset = torch.zeros(n_envs)
    assert torch.allclose(buf.anchor_mask[:, 0], torch.full((steps,), 0.25))
    assert torch.allclose(buf.anchor_mask[:, 1], torch.zeros(steps))
    buf.compute_gae(cfg.ppo.gamma, cfg.ppo.gae_lambda)
    model.eval()  # update must restore train mode for cuDNN GRU backward
    stats = algo.update(buf, bc_coef=0.1, anchor_coef=0.25)
    assert model.training
    assert np.isfinite(list(stats.values())).all()
    assert "anchor_mask_rate" in stats
    # Minibatch 1 is fully masked, so only the valid minibatch contributes.
    assert stats["anchor_mask_rate"] == pytest.approx(0.25)


def test_ppo_v52_checkpoint_satisfies_deployment_contract():
    cfg = _cfg()
    model = ActorCritic(cfg.model)
    anchor = copy.deepcopy(model.actor)
    algo = PPO(model, cfg.ppo, torch.device("cpu"), anchor_actor=anchor)
    state = _checkpoint_state(
        model, algo.opt, cfg, global_step=0, update=0, eval_history=[],
        best_score=(0.0, 0.0), best_summary={"kind": "bc_baseline"},
        bc_meta={}, baseline_summary={}, run_meta={}, anchor_actor=anchor,
        hparams={"target_hit_radius": 0.5})
    validate_checkpoint_contract(state)
    assert state["training_pipeline_version"] >= 7
    assert "anchor_actor" in state
    # Loading only the actor from a PPO checkpoint must work for export/eval.
    loaded = ActorCritic(cfg.model).cpu()
    load_actor_checkpoint(loaded, state, map_location="cpu")


def test_sampled_action_logprob_matches_replay_for_saturated_outputs():
    """PPO importance ratios must stay consistent when tanh saturates."""
    cfg = _cfg()
    model = ActorCritic(cfg.model).eval()
    # Force a very large raw mean on the down-acceleration channel, the channel
    # that saturates in practice (BC head bias can exceed +6 for some states).
    with torch.no_grad():
        model.actor.head[-1].bias.copy_(torch.tensor([0.0, 0.0, 9.0, 0.0]))
        model.actor.log_std.copy_(torch.tensor([-1.9, -1.9, -2.1, -2.6]))
    obs = torch.zeros(1, cfg.model.obs_dim)
    h0 = model.actor.initial_hidden(1)
    action, logprob, _ = model.actor.sample_step(
        obs, h0, log_std_min=cfg.ppo.log_std_min, log_std_max=cfg.ppo.log_std_max)
    assert torch.all(action <= 1.0 - 1e-6 + 1e-7) and torch.all(action >= -1.0 + 1e-6 - 1e-7)
    h0_ctx = model.actor.initial_hidden(1)
    replay, _, _ = model.actor.evaluate_actions(
        obs.unsqueeze(1), action.unsqueeze(1), torch.zeros(1, 1), h0_ctx,
        log_std_min=cfg.ppo.log_std_min, log_std_max=cfg.ppo.log_std_max)
    assert torch.allclose(logprob, replay[:, 0], atol=2e-3), (logprob, replay)


def test_train_ppo_v52_smoke_end_to_end(tmp_path):
    """Two-update trainer smoke: files, metrics and deployment contract."""
    root = Path(__file__).resolve().parents[2]
    out_dir = tmp_path / "ppo"
    log_dir = tmp_path / "tb"
    cmd = [
        sys.executable, "-m", "guidance_rl.train.train_ppo_v52",
        "--config", "configs/svpn_ttc_v5_2_ppo.yaml",
        "--bc-init", "checkpoints/bc_policy_v5_2.pt",
        "--out-dir", str(out_dir), "--logdir", str(log_dir),
        "--device", "cpu", "--total-steps", "32",
        "--num-envs", "2", "--rollout-steps", "8",
        "--eval-every", "1", "--eval-episodes", "2",
        "--eval-circle-episodes", "0", "--baseline-eval-episodes", "2",
        "--eval-workers", "2", "--critic-warmup-updates", "1",
        "--critic-warmup-epochs", "1", "--save-every", "1",
        "--init-log-std=-1.9,-1.9,-2.1,-2.6", "--lr", "1e-6",
        "--no-early-stop", "--seed", "7",
    ]
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stdout[-2000:] + "\n" + proc.stderr[-2000:]
    for name in ("bc_baseline.pt", "best_eval.pt", "last.pt",
                 "run_meta.json", "eval_metrics.csv", "train_metrics.csv"):
        assert (out_dir / name).exists(), name
    ckpt = torch.load(out_dir / "best_eval.pt", map_location="cpu", weights_only=False)
    validate_checkpoint_contract(ckpt)
    meta = (out_dir / "run_meta.json").read_text(encoding="utf-8")
    assert "target_hit_radius" in meta and "critic_warmup_updates" in meta
    rows = (out_dir / "eval_metrics.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) >= 2  # header + at least one evaluation
