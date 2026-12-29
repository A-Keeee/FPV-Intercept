"""GRU Actor + asymmetric feed-forward Critic.

The Actor receives the 26-D deployable V5.2 features. The Critic receives those
features plus 9-D privileged simulation state. Older weights are rejected by the
feature/camera/action contract even though their tensor dimensions may match.
"""
import os
import math
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from ..features import (FEATURE_NAMES, FEATURE_VERSION, ACTION_CONTRACT_VERSION,
                        ACTION_CONTRACT, YAW_DELTA_MAX_RAD)
from ..geometry import R_C2B
from ..data_contract import RECURRENT_RESET_CONTRACT_VERSION, DATASET_SCHEMA_VERSION

def _atanh(x):
    x = torch.clamp(x, -1.0 + 1e-6, 1.0 - 1e-6)
    return 0.5 * (torch.log1p(x) - torch.log1p(-x))

class RecurrentActor(nn.Module):
    def __init__(self, obs_dim=26, act_dim=4, gru_hidden=128,
                 head_hidden=64, init_log_std=-1.0):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.gru_hidden = int(gru_hidden)
        self.gru = nn.GRU(self.obs_dim, self.gru_hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(self.gru_hidden, int(head_hidden)), nn.Tanh(),
            nn.Linear(int(head_hidden), self.act_dim))
        self.log_std = nn.Parameter(torch.full((self.act_dim,), float(init_log_std)))
        nn.init.uniform_(self.head[-1].weight, -1e-2, 1e-2)
        nn.init.zeros_(self.head[-1].bias)

    def initial_hidden(self, batch_size, device=None):
        return torch.zeros(1, int(batch_size), self.gru_hidden, device=device)

    def forward_raw(self, obs_seq, h0):
        feat, h = self.gru(obs_seq, h0)
        return self.head(feat), h

    def forward_sequence(self, obs_seq, h0, reset_before=None):
        """Replay [B,T,D] sequences; reset hidden before selected observations."""
        batch, steps, _ = obs_seq.shape
        h = h0
        means = []
        if reset_before is None:
            reset_before = torch.zeros(batch, steps, device=obs_seq.device, dtype=obs_seq.dtype)
        for t in range(steps):
            keep = (1.0 - reset_before[:, t]).view(1, batch, 1)
            h = h * keep
            feat, h = self.gru(obs_seq[:, t:t+1, :], h)
            means.append(self.head(feat))
        return torch.cat(means, dim=1), h

    @torch.no_grad()
    def encode_context(self, context_obs, lengths, reset_before=None):
        """Rebuild GRU state from context, applying every recorded reset.

        Context is left-aligned [B,L,D]. When reset_before is omitted, callers
        must provide context beginning at the most recent reset (the V4
        segment sampler and PPO history buffer do this). When supplied, arbitrary
        internal reset events are replayed exactly, row by row.
        """
        batch, steps, _ = context_obs.shape
        h = self.initial_hidden(batch, context_obs.device)
        lengths_cpu = lengths.detach().to(device="cpu", dtype=torch.long)
        if reset_before is None:
            active_cpu = torch.nonzero(lengths_cpu > 0, as_tuple=False).flatten()
            if active_cpu.numel() == 0:
                return h
            active = active_cpu.to(context_obs.device)
            ctx = context_obs.index_select(0, active)
            lens = lengths_cpu.index_select(0, active_cpu)
            packed = pack_padded_sequence(
                ctx, lens, batch_first=True, enforce_sorted=False)
            _output, h_active = self.gru(packed)
            h[:, active, :] = h_active
            return h

        reset_cpu = reset_before.detach().to(device="cpu")
        if reset_cpu.shape != (batch, steps):
            raise ValueError("reset_before must have shape [B,L] matching context_obs.")
        for i, length in enumerate(lengths_cpu.tolist()):
            if length <= 0:
                continue
            row_h = self.initial_hidden(1, context_obs.device)
            row = context_obs[i:i+1, :length]
            reset_indices = torch.nonzero(reset_cpu[i, :length] > 0.5, as_tuple=False).flatten().tolist()
            cursor = 0
            for reset_index in reset_indices:
                if reset_index > cursor:
                    _out, row_h = self.gru(row[:, cursor:reset_index], row_h)
                row_h = self.initial_hidden(1, context_obs.device)
                cursor = int(reset_index)
            if cursor < length:
                _out, row_h = self.gru(row[:, cursor:length], row_h)
            h[:, i:i+1, :] = row_h
        return h

    def deterministic_step(self, obs, h):
        raw, h_new = self.forward_raw(obs.unsqueeze(1), h)
        return torch.tanh(raw[:, 0, :]), h_new

    def sample_step(self, obs, h, log_std_min=-2.5, log_std_max=-0.2):
        raw, h_new = self.forward_raw(obs.unsqueeze(1), h)
        mean = raw[:, 0, :]
        log_std = self.log_std.clamp(log_std_min, log_std_max)
        std = log_std.exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        z = dist.rsample()
        # Clamp the stored action to the same open interval used by `_atanh`
        # in `evaluate_actions`. Without this, a saturated tanh output (which is
        # common on a_D where the raw mean can exceed +/-6) is rounded to
        # +/-1 in float32 and inverted to a different z at replay time,
        # producing spurious log-probability ratios / KL for PPO.
        action = torch.tanh(z).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        z_eval = _atanh(action)
        logprob = (dist.log_prob(z_eval) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(-1)
        return action, logprob, h_new

    def evaluate_actions(self, obs_seq, act_seq, reset_before, h0,
                         log_std_min=-2.5, log_std_max=-0.2):
        raw_mean, _ = self.forward_sequence(obs_seq, h0, reset_before)
        log_std = self.log_std.clamp(log_std_min, log_std_max)
        std = log_std.exp().view(1, 1, -1).expand_as(raw_mean)
        dist = torch.distributions.Normal(raw_mean, std)
        z = _atanh(act_seq)
        logprob = (dist.log_prob(z) - torch.log(1.0 - act_seq.pow(2) + 1e-6)).sum(-1)
        entropy = dist.entropy().sum(-1)
        return logprob, entropy, torch.tanh(raw_mean)

class PrivilegedCritic(nn.Module):
    def __init__(self, obs_dim=26, priv_dim=9, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(obs_dim) + int(priv_dim), int(hidden)), nn.Tanh(),
            nn.Linear(int(hidden), int(hidden)), nn.Tanh(),
            nn.Linear(int(hidden), 1))

    def forward(self, obs, priv):
        return self.net(torch.cat([obs, priv], dim=-1)).squeeze(-1)

class ActorCritic(nn.Module):
    def __init__(self, cfg_model):
        super().__init__()
        self.actor = RecurrentActor(
            cfg_model.obs_dim, cfg_model.act_dim, cfg_model.gru_hidden,
            cfg_model.head_hidden, cfg_model.init_log_std)
        self.critic = PrivilegedCritic(
            cfg_model.obs_dim, cfg_model.priv_dim, cfg_model.critic_hidden)

    @torch.no_grad()
    def act(self, obs, priv, h, deterministic=False,
            log_std_min=-2.5, log_std_max=-0.2):
        if deterministic:
            action, h_new = self.actor.deterministic_step(obs, h)
            logprob = torch.zeros(obs.shape[0], device=obs.device)
        else:
            action, logprob, h_new = self.actor.sample_step(
                obs, h, log_std_min, log_std_max)
        value = self.critic(obs, priv)
        return action, logprob, value, h_new

    def evaluate(self, obs_seq, priv_seq, act_seq, reset_before, h0,
                 log_std_min=-2.5, log_std_max=-0.2):
        logprob, entropy, mean_action = self.actor.evaluate_actions(
            obs_seq, act_seq, reset_before, h0, log_std_min, log_std_max)
        value = self.critic(obs_seq, priv_seq)
        return logprob, entropy, value, mean_action

CAMERA_SIGNATURE = (1080.0, 1440.0, 1739.13043, 1739.13043, 539.5, 719.5)

def validate_checkpoint_contract(ckpt):
    version = ckpt.get("feature_version")
    if version is None or int(version) != FEATURE_VERSION:
        raise ValueError(f"Checkpoint feature_version={version}, expected {FEATURE_VERSION}.")
    reset_contract = ckpt.get("recurrent_reset_contract_version")
    if reset_contract is None or int(reset_contract) != RECURRENT_RESET_CONTRACT_VERSION:
        raise ValueError(
            f"Checkpoint recurrent_reset_contract_version={reset_contract}; "
            f"expected {RECURRENT_RESET_CONTRACT_VERSION}. Re-train with V5.2 reset-exact BC/PPO.")
    signature = ckpt.get("camera_signature")
    if signature is None or len(signature) != 6:
        raise ValueError("Checkpoint has no valid camera_signature metadata.")
    if any(not math.isfinite(float(a)) or abs(float(a) - b) > 1e-3
           for a, b in zip(signature, CAMERA_SIGNATURE)):
        raise ValueError(f"Checkpoint camera_signature={signature}, expected {CAMERA_SIGNATURE}.")
    if ckpt.get("camera_frame") != "roc_fpv_camera_optical":
        raise ValueError("Checkpoint camera_frame must be roc_fpv_camera_optical.")
    if int(ckpt.get("dataset_schema_version", -1)) != DATASET_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint dataset_schema_version={ckpt.get('dataset_schema_version')}; "
            f"expected {DATASET_SCHEMA_VERSION}.")
    camera_to_body = ckpt.get("camera_to_body")
    if (camera_to_body is None or
            np.asarray(camera_to_body, dtype=np.float64).shape != (3, 3) or
            not np.allclose(np.asarray(camera_to_body, dtype=np.float64),
                            R_C2B, rtol=0.0, atol=1e-9)):
        raise ValueError(
            "Checkpoint camera_to_body must be the upright portrait optical-to-FRD matrix "
            "[[0,0,1],[1,0,0],[0,1,0]]; V5.1/V4 checkpoints used a 90-degree-rolled matrix.")
    if int(ckpt.get("action_contract_version", -1)) != ACTION_CONTRACT_VERSION:
        raise ValueError(
            "Checkpoint action contract is incompatible: expected V5.2 acceleration + relative yaw reference. "
            "Do not load a V5.1 yaw-rate checkpoint.")
    if ckpt.get("action_contract") != ACTION_CONTRACT:
        raise ValueError(f"Checkpoint action_contract must be {ACTION_CONTRACT}.")
    if abs(float(ckpt.get("yaw_delta_max_rad", float("nan"))) - YAW_DELTA_MAX_RAD) > 1e-8:
        raise ValueError("Checkpoint yaw_delta_max_rad must equal pi.")
    names = ckpt.get("feature_names")
    if names is None or list(map(str, names)) != FEATURE_NAMES:
        raise ValueError("Checkpoint feature_names do not match the V5.2 26-D feature contract.")


def checkpoint_policy_rate_hz(ckpt, default=20.0):
    """Return the policy rate recorded by a checkpoint (V5.2 checkpoints: 20 Hz)."""
    value = ckpt.get("policy_rate_hz", default)
    try:
        rate = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Checkpoint policy_rate_hz={value!r} is not numeric.")
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"Checkpoint policy_rate_hz={rate!r} must be positive and finite.")
    return rate


def validate_checkpoint_for_config(ckpt, cfg):
    """Reject mixing V5.2 (20 Hz) and V5.3 (50 Hz) checkpoints/policies."""
    expected = 1.0 / float(cfg.dynamics.dt)
    rate = checkpoint_policy_rate_hz(ckpt)
    if abs(rate - expected) > 0.05:
        raise ValueError(
            f"Checkpoint policy_rate_hz={rate:g} Hz does not match config timing "
            f"{expected:g} Hz (dt={cfg.dynamics.dt}); use a checkpoint trained for this V5.x version.")
    return rate

def load_actor_checkpoint(model, checkpoint, map_location="cpu"):
    """Load only actor weights; never import an untrained BC critic into PPO."""
    ckpt = (torch.load(checkpoint, map_location=map_location, weights_only=False)
            if isinstance(checkpoint, (str, bytes, os.PathLike)) else checkpoint)
    validate_checkpoint_contract(ckpt)
    version = ckpt.get("feature_version")
    if "actor" in ckpt:
        actor_state = ckpt["actor"]
    elif "model" in ckpt:
        actor_state = {k.removeprefix("actor."): v
                       for k, v in ckpt["model"].items() if k.startswith("actor.")}
    else:
        actor_state = ckpt
    if not actor_state:
        raise ValueError("No actor weights found in checkpoint.")
    model.actor.load_state_dict(actor_state, strict=True)
    return ckpt
