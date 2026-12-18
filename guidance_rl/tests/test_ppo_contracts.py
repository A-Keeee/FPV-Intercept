import torch
from types import SimpleNamespace

from guidance_rl.train.ppo import RolloutBuffer, PPO
from guidance_rl.models.policy import ActorCritic
from guidance_rl.config import load_config
from guidance_rl.features import OBS_DIM

def test_timeout_bootstraps_but_terminates_does_not():
    buf = RolloutBuffer(1, 1, OBS_DIM, 9, 4, 128, 0, "cpu")
    zobs = torch.zeros(1, OBS_DIM)
    zpriv = torch.zeros(1, 9)
    zact = torch.zeros(1, 4)
    buf.add(
        zobs, zpriv, zact, zact, torch.zeros(1), torch.zeros(1),
        torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([5.0]),
        torch.tensor([0.0]), torch.tensor([1.0]),
        torch.tensor([1.0]), torch.tensor([0.0]))
    buf.compute_gae(gamma=0.9, lam=0.95)
    assert torch.allclose(buf.adv, torch.tensor([[3.5]]))

    buf2 = RolloutBuffer(1, 1, OBS_DIM, 9, 4, 128, 0, "cpu")
    buf2.add(
        zobs, zpriv, zact, zact, torch.zeros(1), torch.zeros(1),
        torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([5.0]),
        torch.tensor([1.0]), torch.tensor([1.0]),
        torch.tensor([1.0]), torch.tensor([0.0]))
    buf2.compute_gae(gamma=0.9, lam=0.95)
    assert torch.allclose(buf2.adv, torch.tensor([[-1.0]]))

def test_recurrent_reset_is_applied_before_observation():
    cfg = load_config()
    actor = ActorCritic(cfg.model).actor
    obs = torch.randn(1, 2, OBS_DIM)
    h0 = torch.randn(1, 1, 128)
    reset = torch.tensor([[0.0, 1.0]])
    raw, _ = actor.forward_sequence(obs, h0, reset)
    raw_second_from_zero, _ = actor.forward_raw(
        obs[:, 1:2], actor.initial_hidden(1))
    assert torch.allclose(raw[:, 1:2], raw_second_from_zero, atol=1e-6)

def test_masked_ppo_updates_critic_without_actor_samples():
    cfg = load_config()
    model = ActorCritic(cfg.model)
    ppo = PPO(model, cfg.ppo, "cpu")
    buf = RolloutBuffer(2, 1, OBS_DIM, 9, 4, 128, 4, "cpu")
    obs = torch.zeros(1, OBS_DIM)
    priv = torch.zeros(1, 9)
    act = torch.zeros(1, 4)
    for _ in range(2):
        buf.add(obs, priv, act, act, torch.zeros(1), torch.zeros(1),
                torch.ones(1), torch.zeros(1), torch.zeros(1),
                torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1))
    buf.set_burn_in([[]])
    buf.compute_gae(cfg.ppo.gamma, cfg.ppo.gae_lambda)
    stats = ppo.update(buf, bc_coef=0.0)
    assert stats["policy_mask_rate"] == 0.0
    assert torch.isfinite(torch.tensor(list(stats.values()))).all()


def test_full_episode_context_replay_matches_direct_gru_replay():
    cfg = load_config()
    actor = ActorCritic(cfg.model).actor
    actor.eval()
    context = torch.randn(2, 31, cfg.model.obs_dim)
    lengths = torch.tensor([31, 17], dtype=torch.long)
    encoded = actor.encode_context(context, lengths)
    for i, length in enumerate(lengths.tolist()):
        _out, expected = actor.forward_raw(
            context[i:i+1, :length], actor.initial_hidden(1))
        assert torch.allclose(encoded[:, i:i+1, :], expected, atol=1e-6)
