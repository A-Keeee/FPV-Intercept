"""Recurrent PPO with action-effect masks, timeout bootstrap and burn-in replay."""
import numpy as np
import torch

class RolloutBuffer:
    """Rollout storage uses [time, environment, ...] layout."""
    def __init__(self, T, N, obs_dim, priv_dim, act_dim, gru_hidden,
                 burn_in_steps, device):
        self.T, self.N = int(T), int(N)
        self.obs = torch.zeros(T, N, obs_dim, device=device)
        self.priv = torch.zeros(T, N, priv_dim, device=device)
        self.act = torch.zeros(T, N, act_dim, device=device)
        self.teacher_action = torch.zeros(T, N, act_dim, device=device)
        self.teacher_mask = torch.zeros(T, N, device=device)
        self.logprob = torch.zeros(T, N, device=device)
        self.reward = torch.zeros(T, N, device=device)
        self.value = torch.zeros(T, N, device=device)
        self.next_value = torch.zeros(T, N, device=device)
        self.terminated = torch.zeros(T, N, device=device)
        self.episode_end = torch.zeros(T, N, device=device)
        self.policy_mask = torch.zeros(T, N, device=device)
        self.reset_before = torch.zeros(T, N, device=device)
        self.burn_in_obs = torch.zeros(N, int(burn_in_steps), obs_dim, device=device)
        self.burn_in_lengths = torch.zeros(N, dtype=torch.long, device=device)
        self.step = 0

    def set_burn_in(self, histories):
        max_len = self.burn_in_obs.shape[1]
        self.burn_in_obs.zero_()
        self.burn_in_lengths.zero_()
        for i, history in enumerate(histories):
            seq = list(history)[-max_len:] if max_len else []
            if seq:
                n = len(seq)
                self.burn_in_obs[i, :n] = torch.as_tensor(
                    np.asarray(seq, dtype=np.float32), device=self.burn_in_obs.device)
                self.burn_in_lengths[i] = n

    def add(self, obs, priv, act, teacher_action, teacher_mask, logprob,
            reward, value, next_value, terminated, episode_end,
            policy_mask, reset_before):
        t = self.step
        if t >= self.T:
            raise RuntimeError("RolloutBuffer is full.")
        self.obs[t] = obs
        self.priv[t] = priv
        self.act[t] = act
        self.teacher_action[t] = teacher_action
        self.teacher_mask[t] = teacher_mask
        self.logprob[t] = logprob
        self.reward[t] = reward
        self.value[t] = value
        self.next_value[t] = next_value
        self.terminated[t] = terminated
        self.episode_end[t] = episode_end
        self.policy_mask[t] = policy_mask
        self.reset_before[t] = reset_before
        self.step += 1

    def compute_gae(self, gamma, lam):
        """Terminated states do not bootstrap; timeouts bootstrap but stop traces."""
        adv = torch.zeros_like(self.reward)
        gae = torch.zeros(self.N, device=self.reward.device)
        for t in reversed(range(self.T)):
            bootstrap = 1.0 - self.terminated[t]
            continue_trace = 1.0 - self.episode_end[t]
            delta = (self.reward[t] + gamma * self.next_value[t] * bootstrap
                     - self.value[t])
            gae = delta + gamma * lam * continue_trace * gae
            adv[t] = gae
        self.adv = adv
        self.ret = adv + self.value

class PPO:
    def __init__(self, model, cfg, device, anchor_actor=None):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.anchor_actor = anchor_actor
        if self.anchor_actor is not None:
            self.anchor_actor.eval()
            for parameter in self.anchor_actor.parameters():
                parameter.requires_grad_(False)
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    def update(self, buf, bc_coef=0.0, anchor_coef=0.0):
        # Evaluation (including the initial BC baseline evaluation) may leave the
        # trainable ActorCritic in eval mode. cuDNN GRU backward requires the
        # recurrent module to be in training mode, so enforce this at the update
        # boundary rather than relying on every caller to restore the mode. The
        # frozen anchor intentionally remains in eval mode.
        self.model.train()
        c = self.cfg
        valid_adv = buf.adv[buf.policy_mask > 0.5]
        if valid_adv.numel() > 1:
            adv_mean = valid_adv.mean()
            adv_std = valid_adv.std(unbiased=False).clamp_min(1e-8)
        else:
            adv_mean = buf.adv.mean()
            adv_std = buf.adv.std(unbiased=False).clamp_min(1e-8)
        adv = (buf.adv - adv_mean) / adv_std

        idx = np.arange(buf.N)
        minibatches = max(1, int(c.num_minibatches))
        mb_size = max(1, int(np.ceil(buf.N / minibatches)))
        stats = {k: 0.0 for k in (
            "pi_loss", "vf_loss", "entropy", "bc_loss", "anchor_loss", "approx_kl",
            "clip_frac", "explained_variance", "policy_mask_rate",
            "teacher_mask_rate")}
        stats["n"] = 0
        stop = False

        for _epoch in range(int(c.epochs)):
            if stop:
                break
            np.random.shuffle(idx)
            for start in range(0, buf.N, mb_size):
                ids_np = idx[start:start + mb_size]
                ids = torch.as_tensor(ids_np, device=self.device, dtype=torch.long)

                # Burn-in is replayed with current actor parameters, no gradient.
                # This avoids carrying old-policy hidden states across PPO updates.
                context = buf.burn_in_obs[ids]
                lengths = buf.burn_in_lengths[ids]
                with torch.no_grad():
                    h0 = self.model.actor.encode_context(context, lengths)

                obs = buf.obs[:, ids].transpose(0, 1).contiguous()
                priv = buf.priv[:, ids].transpose(0, 1).contiguous()
                act = buf.act[:, ids].transpose(0, 1).contiguous()
                reset_before = buf.reset_before[:, ids].transpose(0, 1).contiguous()
                old_logprob = buf.logprob[:, ids].transpose(0, 1).contiguous()
                mb_adv = adv[:, ids].transpose(0, 1).contiguous()
                mb_ret = buf.ret[:, ids].transpose(0, 1).contiguous()
                policy_mask = buf.policy_mask[:, ids].transpose(0, 1).contiguous()
                teacher_action = buf.teacher_action[:, ids].transpose(0, 1).contiguous()
                teacher_mask = buf.teacher_mask[:, ids].transpose(0, 1).contiguous()

                logprob, entropy, value, mean_action = self.model.evaluate(
                    obs, priv, act, reset_before, h0,
                    log_std_min=c.log_std_min, log_std_max=c.log_std_max)
                ratio = torch.exp(logprob - old_logprob)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - c.clip_eps, 1.0 + c.clip_eps) * mb_adv

                pi_denom = policy_mask.sum().clamp_min(1.0)
                pi_loss = -(torch.minimum(surr1, surr2) * policy_mask).sum() / pi_denom
                entropy_loss = (entropy * policy_mask).sum() / pi_denom
                vf_loss = 0.5 * (value - mb_ret).pow(2).mean()

                teacher_denom = teacher_mask.sum().clamp_min(1.0)
                bc_loss = (((mean_action - teacher_action).pow(2).mean(-1))
                           * teacher_mask).sum() / teacher_denom

                # Keep the fine-tuned actor close to the frozen DAgger3 actor
                # on the current on-policy state distribution. This complements
                # teacher-action BC and protects against catastrophic drift.
                anchor_loss = torch.zeros((), device=self.device)
                if self.anchor_actor is not None and float(anchor_coef) > 0.0:
                    with torch.no_grad():
                        anchor_h0 = self.anchor_actor.encode_context(context, lengths)
                        anchor_raw, _ = self.anchor_actor.forward_sequence(
                            obs, anchor_h0, reset_before)
                        anchor_mean = torch.tanh(anchor_raw)
                    anchor_loss = (((mean_action - anchor_mean).pow(2).mean(-1))
                                   * teacher_mask).sum() / teacher_denom

                loss = (pi_loss + c.vf_coef * vf_loss
                        - c.ent_coef * entropy_loss
                        + float(bc_coef) * bc_loss
                        + float(anchor_coef) * anchor_loss)

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm)
                self.opt.step()

                # Re-evaluate after the optimizer step. The pre-step ratio is
                # not a valid post-update KL signal and can silently disable
                # target_kl early stopping. Rebuild context with the new actor.
                with torch.no_grad():
                    h0_after = self.model.actor.encode_context(context, lengths)
                    new_logprob, _entropy_after, _mean_after = self.model.actor.evaluate_actions(
                        obs, act, reset_before, h0_after,
                        log_std_min=c.log_std_min, log_std_max=c.log_std_max)
                    ratio_after = torch.exp(new_logprob - old_logprob)
                    kl_each = (ratio_after - 1.0) - torch.log(ratio_after.clamp_min(1e-8))
                    approx_kl = (kl_each * policy_mask).sum() / pi_denom
                    clip_frac = (((ratio_after - 1.0).abs() > c.clip_eps).float()
                                 * policy_mask).sum() / pi_denom
                    ret_var = mb_ret.var(unbiased=False)
                    explained = (1.0 - (mb_ret - value).var(unbiased=False) /
                                 ret_var.clamp_min(1e-8))
                values = {
                    "pi_loss": float(pi_loss.item()),
                    "vf_loss": float(vf_loss.item()),
                    "entropy": float(entropy_loss.item()),
                    "bc_loss": float(bc_loss.item()),
                    "anchor_loss": float(anchor_loss.item()),
                    "approx_kl": float(approx_kl.item()),
                    "clip_frac": float(clip_frac.item()),
                    "explained_variance": float(explained.item()),
                    "policy_mask_rate": float(policy_mask.mean().item()),
                    "teacher_mask_rate": float(teacher_mask.mean().item()),
                }
                for k, v in values.items():
                    stats[k] += v
                stats["n"] += 1
                if c.target_kl is not None and float(approx_kl.item()) > c.target_kl:
                    stop = True
                    break

        n = max(1, stats.pop("n"))
        return {k: v / n for k, v in stats.items()}
