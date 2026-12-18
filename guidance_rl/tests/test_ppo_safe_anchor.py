import copy
from types import SimpleNamespace

import numpy as np
import torch

from guidance_rl.config import load_config
from guidance_rl.models.policy import ActorCritic
from guidance_rl.train.ppo_safe import PPO, RolloutBuffer


def test_frozen_bc_anchor_is_zero_before_actor_moves():
    cfg = load_config()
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

    for _ in range(steps):
        with torch.no_grad():
            action, logprob, value, hidden = model.act(obs, priv, hidden, deterministic=False)
        teacher_action = torch.zeros(n_envs, cfg.model.act_dim)
        buf.add(
            obs, priv, action, teacher_action, torch.ones(n_envs), logprob,
            torch.randn(n_envs), value, torch.randn(n_envs),
            torch.zeros(n_envs), torch.zeros(n_envs), torch.ones(n_envs), reset)
        reset = torch.zeros(n_envs)

    buf.compute_gae(cfg.ppo.gamma, cfg.ppo.gae_lambda)
    # Reproduce the trainer's initial evaluation state: the trainable model may
    # be left in eval mode before its first recurrent PPO backward pass.
    model.eval()
    stats = algo.update(buf, bc_coef=0.2, anchor_coef=0.5)
    assert model.training, "PPO.update must restore train mode before GRU backward"
    assert "anchor_loss" in stats
    assert np.isfinite(stats["anchor_loss"])
    assert abs(stats["anchor_loss"]) < 1e-4
    assert np.isfinite(stats["approx_kl"])
