"""V5 reset-exact, seed-auditable, risk-aware recurrent behavior cloning.

Training windows are contiguous sequences. GRU context is reconstructed from
the most recent reset. Only Actor-owned frames are supervised. A separately
collected validation dataset is preferred and its episode seeds must be disjoint.
Training uses moderate FOV/TTC urgency weighting; validation model selection is
unweighted so global regressions cannot be hidden by the sampling weights.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from ..config import load_config
from ..features import (FEATURE_VERSION, FEATURE_NAMES, OBS_DIM, ACT_DIM, OBS_INDEX,
                        ACTION_CONTRACT_VERSION, ACTION_CONTRACT, YAW_DELTA_MAX_RAD)
from ..data_contract import (
    DATASET_SCHEMA_VERSION, RECURRENT_RESET_CONTRACT_VERSION,
    dataset_sha256, validate_dataset, assert_disjoint_episode_seeds,
)
from ..geometry import R_C2B
from ..models.policy import ActorCritic, load_actor_checkpoint


def _episode_bounds(episode_ends):
    starts = np.concatenate(([0], np.asarray(episode_ends[:-1], dtype=np.int64)))
    return [(int(s), int(e)) for s, e in zip(starts, episode_ends)]


def make_segments(episode_ends, seq_len, recurrent_reset):
    """Non-overlapping full-coverage windows: (start,end,episode_id,context_start)."""
    if int(seq_len) < 1:
        raise ValueError("seq_len must be positive")
    segments = []
    resets = np.asarray(recurrent_reset, dtype=np.float32).reshape(-1)
    for episode_id, (episode_start, episode_end) in enumerate(_episode_bounds(episode_ends)):
        local_resets = np.flatnonzero(
            resets[episode_start:episode_end] > 0.5) + episode_start
        if local_resets.size == 0 or int(local_resets[0]) != episode_start:
            raise ValueError(f"Episode {episode_id} must reset before its first observation.")
        for start in range(episode_start, episode_end, int(seq_len)):
            end = min(start + int(seq_len), episode_end)
            prior = local_resets[local_resets <= start]
            segments.append((start, end, episode_id, int(prior[-1])))
    return segments


def make_random_candidates(episode_ends, seq_len, recurrent_reset, episode_modes,
                           obs, policy_mask, risk_stride=None,
                           fov_risk_threshold=0.70, ttc_urgent_threshold=0.15):
    """Overlapping sequence candidates with randomizable start positions."""
    resets = np.asarray(recurrent_reset, dtype=np.float32).reshape(-1)
    mask = np.asarray(policy_mask, dtype=np.float32).reshape(-1)
    modes = np.asarray(episode_modes).astype(str)
    stride = int(risk_stride or max(1, int(seq_len) // 2))
    candidates = []
    for ep_id, (ep_start, ep_end) in enumerate(_episode_bounds(episode_ends)):
        local_resets = np.flatnonzero(resets[ep_start:ep_end] > 0.5) + ep_start
        if local_resets.size == 0 or int(local_resets[0]) != ep_start:
            raise ValueError(f"Episode {ep_id} has no initial recurrent reset.")
        starts = list(range(ep_start, ep_end, stride))
        if starts[-1] != ep_end - 1:
            starts.append(ep_end - 1)
        for start in starts:
            end = min(start + int(seq_len), ep_end)
            if not np.any(mask[start:end] > 0.5):
                continue
            prior = local_resets[local_resets <= start]
            visible = mask[start:end] > 0.5
            risk = np.asarray(obs[start:end, OBS_INDEX["fov_risk"]], dtype=np.float64)
            ttc = np.asarray(obs[start:end, OBS_INDEX["ttc_norm"]], dtype=np.float64)
            ttc_valid = np.asarray(obs[start:end, OBS_INDEX["ttc_valid"]], dtype=np.float64) > 0.5
            fov_urgent = np.clip(
                (risk[visible] - float(fov_risk_threshold)) /
                max(1.0 - float(fov_risk_threshold), 1e-6), 0.0, 1.0)
            local_ttc = ttc[visible]
            local_ttc_valid = ttc_valid[visible]
            ttc_urgent = np.where(
                local_ttc_valid,
                np.clip((float(ttc_urgent_threshold) - local_ttc) /
                        max(float(ttc_urgent_threshold), 1e-6), 0.0, 1.0),
                0.0)
            priority = float(np.mean(np.maximum(fov_urgent, ttc_urgent))) if np.any(visible) else 0.0
            mean_risk = float(np.mean(risk[visible])) if np.any(visible) else 0.0
            candidates.append({
                "segment": (int(start), int(end), int(ep_id), int(prior[-1])),
                "mode": str(modes[ep_id]),
                "risk": priority,
                "mean_fov_risk": mean_risk,
            })
    if not candidates:
        raise ValueError("No sequence candidates contain Actor-owned frames.")
    return candidates


def _split_episode_ids_by_mode(episode_modes, val_frac, seed):
    modes = np.asarray(episode_modes).astype(str)
    if len(modes) < 2:
        raise ValueError("BC needs at least two episodes for an episode-level validation split.")
    rng = np.random.default_rng(seed)
    train_ids, val_ids = set(), set()
    for mode in sorted(set(modes.tolist())):
        ids = np.flatnonzero(modes == mode)
        rng.shuffle(ids)
        if len(ids) == 1:
            # A singleton mode cannot appear in both splits. Keep it in train;
            # report this through the split manifest instead of leaking frames.
            train_ids.add(int(ids[0]))
            continue
        n_val = max(1, min(len(ids) - 1, int(round(len(ids) * float(val_frac)))))
        val_ids.update(map(int, ids[:n_val]))
        train_ids.update(map(int, ids[n_val:]))
    if not val_ids:
        # If every mode occurs only once, a strict within-mode split is impossible.
        # Fall back to a global episode split rather than leaking frames or failing.
        candidates = sorted(train_ids)
        chosen = int(rng.choice(candidates))
        train_ids.remove(chosen)
        val_ids.add(chosen)
    if not train_ids or not val_ids:
        raise ValueError("Episode split produced an empty train or validation partition.")
    return train_ids, val_ids


def _candidate_weights(candidates, mode_balance, risk_weight, weight_clip):
    modes = [c["mode"] for c in candidates]
    mode_counts = Counter(modes)
    weights = []
    for c in candidates:
        mode_w = 1.0 / mode_counts[c["mode"]] if mode_balance else 1.0
        risk_w = 1.0 + max(0.0, float(risk_weight)) * float(np.clip(c["risk"], 0.0, 1.0))
        weights.append(min(float(weight_clip), mode_w * risk_w))
    w = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("Invalid sequence sampling weights")
    return w / w.sum()


def _make_batch(items, obs, actions, policy_mask, resets, seq_len, device):
    b = len(items)
    x = np.zeros((b, seq_len, OBS_DIM), dtype=np.float32)
    y = np.zeros((b, seq_len, ACT_DIM), dtype=np.float32)
    loss_mask = np.zeros((b, seq_len), dtype=np.float32)
    sequence_reset = np.zeros((b, seq_len), dtype=np.float32)
    contexts = []
    max_context = 0
    for i, (start, end, _episode_id, context_start) in enumerate(items):
        n = end - start
        x[i, :n] = obs[start:end]
        y[i, :n] = actions[start:end]
        loss_mask[i, :n] = policy_mask[start:end]
        sequence_reset[i, :n] = resets[start:end]
        if context_start < start:
            if resets[context_start] < 0.5 or np.any(resets[context_start + 1:start] > 0.5):
                raise RuntimeError("GRU context does not exactly start at the latest reset.")
            ctx = obs[context_start:start]
        else:
            ctx = np.empty((0, OBS_DIM), dtype=np.float32)
        contexts.append(ctx)
        max_context = max(max_context, len(ctx))
    context = np.zeros((b, max_context, OBS_DIM), dtype=np.float32)
    lengths = np.zeros(b, dtype=np.int64)
    for i, ctx in enumerate(contexts):
        if len(ctx):
            context[i, :len(ctx)] = ctx
            lengths[i] = len(ctx)
    return (
        torch.from_numpy(x).to(device), torch.from_numpy(y).to(device),
        torch.from_numpy(loss_mask).to(device), torch.from_numpy(sequence_reset).to(device),
        torch.from_numpy(context).to(device), torch.from_numpy(lengths).to(device),
    )


def _make_aux_target(items, values, seq_len, device):
    b = len(items)
    out = np.zeros((b, seq_len, 3), dtype=np.float32)
    for i, (start, end, _episode_id, _context_start) in enumerate(items):
        out[i, :end - start] = values[start:end]
    return torch.from_numpy(out).to(device)


def _metrics_from_accumulators(sq_sum, abs_sum, count):
    denom = max(int(count), 1)
    mse = (sq_sum / denom).tolist()
    mae = (abs_sum / denom).tolist()
    return mse, mae


def _action_smoothness_term(pred, mask, seq_reset):
    """Mean squared predicted-action difference over valid consecutive frames.

    The pair (t-1, t) is excluded when either frame is not Actor-owned or when
    a recurrent reset occurs at t, so the regularizer never penalizes a GRU
    context boundary.  ``pred`` is [B,T,4], ``mask`` and ``seq_reset`` are [B,T].
    """
    pair_mask = (mask[:, 1:] * mask[:, :-1] *
                 (1.0 - seq_reset[:, 1:]).clamp(0.0, 1.0))
    delta = pred[:, 1:, :] - pred[:, :-1, :]
    return ((delta.pow(2).mean(dim=-1) * pair_mask).sum() /
            pair_mask.sum().clamp_min(1.0))


def _load_aux(path: str, data: dict) -> dict:
    """Load and align privileged auxiliary labels; never part of inference."""
    with np.load(path, allow_pickle=False) as raw:
        aux = {k: np.asarray(raw[k]) for k in raw.files}
    if aux.get("episode_ends") is None or not np.array_equal(
            aux["episode_ends"], data["episode_ends"]):
        raise ValueError("Auxiliary episode_ends do not match the action dataset.")
    if aux.get("episode_seeds") is None or not np.array_equal(
            aux["episode_seeds"], data["episode_seeds"]):
        raise ValueError("Auxiliary episode_seeds do not match the action dataset.")
    if aux.get("policy_action_mask") is None or not np.array_equal(
            aux["policy_action_mask"], data["policy_action_mask"]):
        raise ValueError("Auxiliary policy_action_mask does not match the action dataset.")
    action = np.asarray(aux["action_true_omega"], dtype=np.float32)
    omega = np.asarray(aux["true_los_omega_ned"], dtype=np.float32)
    if action.shape != data["action"].shape or omega.shape != (len(data["obs"]), 3):
        raise ValueError("Auxiliary action/omega arrays are not transition-aligned.")
    if not np.isfinite(action).all() or not np.isfinite(omega).all():
        raise ValueError("Auxiliary labels contain non-finite values.")
    aux["action_true_omega"] = action
    aux["omega"] = omega / 2.0
    return aux


def _gru_features(gru, obs_seq, h0, reset_before=None):
    """Replay the policy GRU and return its per-step features (for aux head)."""
    batch, steps, _ = obs_seq.shape
    h = h0
    if reset_before is None:
        reset_before = torch.zeros(
            batch, steps, device=obs_seq.device, dtype=obs_seq.dtype)
    feats = []
    for t in range(steps):
        keep = (1.0 - reset_before[:, t]).view(1, batch, 1)
        h = h * keep
        out, h = gru(obs_seq[:, t:t + 1, :], h)
        feats.append(out)
    return torch.cat(feats, dim=1)


def main():
    ap = argparse.ArgumentParser(description="Train V5 seed-auditable risk-aware recurrent BC")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default="data/v5/seed_split/train/teacher_dataset.npz")
    ap.add_argument("--val-data", default="data/v5/seed_split/validation/teacher_dataset.npz",
                    help="Independent validation dataset; pass an empty string to split one dataset by episode.")
    ap.add_argument("--init-ckpt", default=None,
                    help="Optional compatible actor checkpoint, e.g. checkpoints/bc_policy_v4.pt.")
    ap.add_argument("--out", default="checkpoints/bc_policy_v5.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-mode-balance", action="store_true")
    ap.add_argument("--fov-risk-weight", type=float, default=None)
    ap.add_argument("--action-smooth-weight", type=float, default=None,
                    help="Optional temporal action smoothness weight (train-only; 0 disables).")
    ap.add_argument("--aux-labels", default=None,
                    help="Optional privileged sidecar (action_true_omega, true_los_omega_ned).")
    ap.add_argument("--label-arm", choices=["legacy", "true_omega"], default="legacy",
                    help="Use standard legacy action labels or the aux true-omega teacher labels.")
    ap.add_argument("--aux-omega-weight", type=float, default=0.0,
                    help="Training-only auxiliary LOS-rate loss weight; head is discarded.")
    ap.add_argument("--init-gru-observer", default=None,
                    help="Optional observer checkpoint whose GRU initializes the policy actor.")
    ap.add_argument("--max-train-sequences", type=int, default=None,
                    help="Optional cap for smoke tests; omit for full training.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    with np.load(args.data, allow_pickle=False) as raw:
        train_data = validate_dataset(raw, cfg)
    val_data_path = str(args.val_data or "").strip()
    if val_data_path:
        with np.load(val_data_path, allow_pickle=False) as raw:
            val_data = validate_dataset(raw, cfg)
        train_seed_set, val_seed_set = assert_disjoint_episode_seeds(
            train_data, val_data, label="BC train/validation")
        train_ids = set(range(len(train_data["episode_ends"])))
        val_ids = set(range(len(val_data["episode_ends"])))
        external_validation = True
    else:
        val_data = train_data
        train_ids, val_ids = _split_episode_ids_by_mode(
            train_data["episode_modes"], cfg.bc.val_frac, args.seed)
        train_seed_set = set(map(int, train_data["episode_seeds"][sorted(train_ids)]))
        val_seed_set = set(map(int, train_data["episode_seeds"][sorted(val_ids)]))
        if train_seed_set.intersection(val_seed_set):
            raise RuntimeError("Internal episode split unexpectedly reused an episode seed.")
        external_validation = False

    if args.aux_labels:
        if external_validation:
            raise ValueError(
                "--aux-labels requires the internal episode split; pass --val-data ''.")
        aux = _load_aux(args.aux_labels, train_data)
        if args.label_arm == "true_omega":
            train_data["action"] = aux["action_true_omega"]
            val_data["action"] = aux["action_true_omega"]
        if float(args.aux_omega_weight) > 0.0:
            train_data["omega"] = aux["omega"]
            val_data["omega"] = aux["omega"]
        elif args.label_arm == "true_omega":
            train_data["omega"] = aux["omega"]
            val_data["omega"] = aux["omega"]
    elif args.label_arm == "true_omega":
        raise ValueError("--label-arm true_omega requires --aux-labels.")
    if float(args.aux_omega_weight) > 0.0 and not args.aux_labels:
        raise ValueError("--aux-omega-weight requires --aux-labels.")
    if float(args.aux_omega_weight) < 0.0:
        raise ValueError("--aux-omega-weight must be non-negative.")

    obs, acts = train_data["obs"], train_data["action"]
    ends, modes = train_data["episode_ends"], train_data["episode_modes"]
    policy_mask, resets = train_data["policy_action_mask"], train_data["recurrent_reset"]
    val_obs = val_data["obs"]
    val_acts = val_data["action"]
    val_ends = val_data["episode_ends"]
    val_modes = val_data["episode_modes"]
    val_mask = val_data["policy_action_mask"]
    val_resets = val_data["recurrent_reset"]

    seq_len = int(args.seq_len or cfg.bc.seq_len)
    batch_size = int(args.batch_size or cfg.bc.batch_size)
    epochs = int(args.epochs or cfg.bc.epochs)
    if seq_len < 1 or batch_size < 1 or epochs < 1:
        raise ValueError("epochs, seq_len and batch_size must be positive")

    fov_threshold = float(cfg.bc.fov_risk_threshold)
    ttc_threshold = float(cfg.bc.ttc_urgent_threshold)
    all_candidates = make_random_candidates(
        ends, seq_len, resets, modes, obs, policy_mask,
        fov_risk_threshold=fov_threshold, ttc_urgent_threshold=ttc_threshold)
    if external_validation:
        train_candidates = all_candidates
        val_segments = make_segments(val_ends, seq_len, val_resets)
    else:
        train_candidates = [c for c in all_candidates if c["segment"][2] in train_ids]
        val_segments = [s for s in make_segments(ends, seq_len, resets) if s[2] in val_ids]
    if not train_candidates or not val_segments:
        raise RuntimeError("Train or validation sequence partition is empty")

    mode_balance = bool(cfg.bc.mode_balance) and not args.no_mode_balance
    risk_weight = float(cfg.bc.fov_risk_weight if args.fov_risk_weight is None else args.fov_risk_weight)
    action_smooth_weight = float(
        getattr(cfg.bc, "action_smooth_weight", 0.0)
        if args.action_smooth_weight is None else args.action_smooth_weight)
    if action_smooth_weight < 0.0:
        raise ValueError("action_smooth_weight must be non-negative.")
    weight_clip = float(cfg.bc.weight_clip)
    sample_p = _candidate_weights(train_candidates, mode_balance, risk_weight, weight_clip)
    samples_per_epoch = int(args.max_train_sequences or max(1, len(train_candidates) // 2))
    rng = np.random.default_rng(args.seed + 104729)
    device = torch.device(args.device)

    model = ActorCritic(cfg.model).to(device)
    if args.init_ckpt:
        init_meta = load_actor_checkpoint(model, args.init_ckpt, map_location=device)
        print(f"Warm-started Actor from {args.init_ckpt}; "
              f"source feature_version={init_meta.get('feature_version')}.")
    if args.init_gru_observer:
        observer = torch.load(
            args.init_gru_observer, map_location=device, weights_only=False)
        state = observer["observer"]
        gru_state = {
            key[len("gru."):]: value
            for key, value in state.items() if key.startswith("gru.")
        }
        model.actor.gru.load_state_dict(gru_state, strict=True)
        print(f"Initialized Actor GRU from observer {args.init_gru_observer}.")
    omega_head = None
    if float(args.aux_omega_weight) > 0.0:
        omega_head = torch.nn.Linear(model.actor.gru_hidden, 3).to(device)
        nn_init = omega_head.weight
        torch.nn.init.xavier_uniform_(nn_init)
        torch.nn.init.zeros_(omega_head.bias)
    optimizer = torch.optim.AdamW(
        list(model.actor.parameters()) +
        (list(omega_head.parameters()) if omega_head is not None else []),
        lr=float(cfg.bc.lr),
        weight_decay=float(cfg.bc.weight_decay))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = out.with_suffix(".metrics.csv")
    best_val = float("inf")
    patience = int(cfg.bc.early_stopping_patience)
    stale_epochs = 0
    dataset_hash = dataset_sha256(args.data)
    val_dataset_hash = dataset_sha256(val_data_path) if val_data_path else dataset_hash

    print(f"V5 BC train={args.data} episodes={len(ends)} frames={len(obs):,} obs_dim={OBS_DIM}")
    print(f"validation={val_data_path or 'internal episode split'} "
          f"episodes={len(val_ends)} frames={len(val_obs):,} external={external_validation}")
    print(f"feature_version={FEATURE_VERSION} dataset_schema={DATASET_SCHEMA_VERSION} "
          f"actor_owned={int(policy_mask.sum()):,} reset_events={int(resets.sum()):,}")
    print(f"episode split train={len(train_ids)} val={len(val_ids)} "
          f"train_seq_candidates={len(train_candidates)} val_seq={len(val_segments)} "
          f"seed_overlap={len(train_seed_set.intersection(val_seed_set))}")
    print(f"sampling mode_balance={mode_balance} fov_weight={risk_weight:.3f} "
          f"action_smooth_weight={action_smooth_weight:.4f} "
          f"fov_threshold={fov_threshold:.2f} ttc_urgent_weight={cfg.bc.ttc_urgent_weight:.3f} "
          f"ttc_threshold={ttc_threshold:.2f} sequences_per_epoch={samples_per_epoch} seq_len={seq_len}")

    fieldnames = ["epoch", "train_loss", "val_loss", "train_valid_frames", "val_valid_frames"]
    fieldnames += [f"train_mse_a{i}" for i in range(ACT_DIM)]
    fieldnames += [f"val_mse_a{i}" for i in range(ACT_DIM)]
    fieldnames += [f"train_mae_a{i}" for i in range(ACT_DIM)]
    fieldnames += [f"val_mae_a{i}" for i in range(ACT_DIM)]
    with metrics_path.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
        writer.writeheader()

        for epoch in range(1, epochs + 1):
            chosen_idx = rng.choice(len(train_candidates), size=samples_per_epoch,
                                    replace=True, p=sample_p)
            train_items = [train_candidates[int(i)]["segment"] for i in chosen_idx]
            rng.shuffle(train_items)

            def run_epoch(items, data_arrays, train):
                sq_sum = np.zeros(ACT_DIM, dtype=np.float64)
                abs_sum = np.zeros(ACT_DIM, dtype=np.float64)
                valid_count = 0
                weighted_loss_sum = 0.0
                weight_sum = 0.0
                model.train(train)
                for start_i in range(0, len(items), batch_size):
                    batch_items = items[start_i:start_i + batch_size]
                    x, y, mask, seq_reset, context, lengths = _make_batch(
                        batch_items, data_arrays["obs"], data_arrays["action"],
                        data_arrays["policy_action_mask"], data_arrays["recurrent_reset"],
                        seq_len, device)
                    with torch.no_grad():
                        h0 = model.actor.encode_context(context, lengths)
                    with torch.set_grad_enabled(train):
                        raw, _ = model.actor.forward_sequence(x, h0, seq_reset)
                        pred = torch.tanh(raw)
                        per_dim = (pred - y).pow(2)
                        frame_loss = per_dim.mean(dim=-1)
                        # Risk weighting is applied only to visible, Actor-owned frames.
                        if train:
                            risk = x[:, :, OBS_INDEX["fov_risk"]].clamp(0.0, 1.0)
                            fov_urgent = ((risk - fov_threshold) /
                                          max(1.0 - fov_threshold, 1e-6)).clamp(0.0, 1.0)
                            ttc_norm = x[:, :, OBS_INDEX["ttc_norm"]].clamp(0.0, 1.0)
                            ttc_valid = x[:, :, OBS_INDEX["ttc_valid"]].clamp(0.0, 1.0)
                            ttc_urgent = ttc_valid * (
                                (ttc_threshold - ttc_norm) /
                                max(ttc_threshold, 1e-6)).clamp(0.0, 1.0)
                            frame_weight = mask * (
                                1.0 + risk_weight * fov_urgent +
                                float(cfg.bc.ttc_urgent_weight) * ttc_urgent)
                        else:
                            # Unweighted validation is the checkpoint-selection metric.
                            frame_weight = mask
                        denom = frame_weight.sum().clamp_min(1.0)
                        loss = (frame_loss * frame_weight).sum() / denom
                        if train and action_smooth_weight > 0.0:
                            loss = loss + action_smooth_weight * _action_smoothness_term(
                                pred, mask, seq_reset)
                        if train and float(args.aux_omega_weight) > 0.0:
                            feats = _gru_features(
                                model.actor.gru, x, h0, seq_reset)
                            omega_pred = omega_head(feats)
                            omega_target = _make_aux_target(
                                batch_items, data_arrays["omega"], seq_len, device)
                            aux_err = (omega_pred - omega_target).pow(2).mean(dim=-1)
                            aux_loss = ((aux_err * mask).sum() /
                                        mask.sum().clamp_min(1.0))
                            loss = loss + float(args.aux_omega_weight) * aux_loss
                        valid = mask > 0.5
                        n_valid = int(valid.sum().item())
                        if n_valid:
                            err = (pred - y)[valid].detach().cpu().numpy()
                            sq_sum += np.square(err).sum(axis=0)
                            abs_sum += np.abs(err).sum(axis=0)
                            valid_count += n_valid
                        weighted_loss_sum += float(loss.detach().item()) * float(frame_weight.sum().item())
                        weight_sum += float(frame_weight.sum().item())
                        if train and n_valid:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(
                                list(model.actor.parameters()) +
                                (list(omega_head.parameters())
                                 if omega_head is not None else []),
                                float(cfg.bc.grad_clip_norm))
                            optimizer.step()
                return (weighted_loss_sum / max(weight_sum, 1.0),
                        valid_count, *_metrics_from_accumulators(sq_sum, abs_sum, valid_count))

            train_loss, train_count, train_mse, train_mae = run_epoch(train_items, train_data, True)
            val_loss, val_count, val_mse, val_mae = run_epoch(val_segments, val_data, False)
            if train_count == 0 or val_count == 0:
                raise RuntimeError("BC split has no Actor-owned frames")

            row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                   "train_valid_frames": train_count, "val_valid_frames": val_count}
            row.update({f"train_mse_a{i}": train_mse[i] for i in range(ACT_DIM)})
            row.update({f"val_mse_a{i}": val_mse[i] for i in range(ACT_DIM)})
            row.update({f"train_mae_a{i}": train_mae[i] for i in range(ACT_DIM)})
            row.update({f"val_mae_a{i}": val_mae[i] for i in range(ACT_DIM)})
            writer.writerow(row)
            fcsv.flush()
            print(f"epoch {epoch:03d}/{epochs} train={train_loss:.6f} val={val_loss:.6f} "
                  f"valid={train_count:,}/{val_count:,} "
                  f"val_mse=[{','.join(f'{v:.4f}' for v in val_mse)}]")

            ckpt = {
                "actor": model.actor.state_dict(),
                "cfg_model": vars(cfg.model),
                "feature_version": FEATURE_VERSION,
                "feature_names": FEATURE_NAMES,
                "action_contract_version": ACTION_CONTRACT_VERSION,
                "action_contract": ACTION_CONTRACT,
                "yaw_delta_max_rad": YAW_DELTA_MAX_RAD,
                "camera_frame": "roc_fpv_camera_optical",
                "camera_signature": [cfg.camera.width, cfg.camera.height, cfg.camera.fx,
                                     cfg.camera.fy, cfg.camera.cx, cfg.camera.cy],
                "camera_to_body": np.asarray(R_C2B, dtype=np.float64).tolist(),
                "dataset_schema_version": DATASET_SCHEMA_VERSION,
                "recurrent_reset_contract_version": RECURRENT_RESET_CONTRACT_VERSION,
                "training_pipeline_version": 8,
                "policy_rate_hz": 1.0 / float(cfg.dynamics.dt),
                "bc_training_contract_version": 6,
                "bc_train_loss": float(train_loss),
                "bc_val_loss": float(val_loss),
                "bc_train_mse_per_dim": train_mse,
                "bc_val_mse_per_dim": val_mse,
                "bc_train_mae_per_dim": train_mae,
                "bc_val_mae_per_dim": val_mae,
                "bc_train_valid_frames": train_count,
                "bc_val_valid_frames": val_count,
                "bc_epoch": epoch,
                "bc_seq_len": seq_len,
                "bc_mode_balance": mode_balance,
                "bc_fov_risk_weight": risk_weight,
                "bc_action_smooth_weight": float(action_smooth_weight),
                "bc_aux_labels": str(args.aux_labels or ""),
                "bc_label_arm": str(args.label_arm),
                "bc_aux_omega_weight": float(args.aux_omega_weight),
                "bc_init_gru_observer": str(args.init_gru_observer or ""),
                "source_data": str(Path(args.data)),
                "source_data_sha256": dataset_hash,
                "validation_data": val_data_path or str(Path(args.data)),
                "validation_data_sha256": val_dataset_hash,
                "external_validation": bool(external_validation),
                "train_episode_ids": sorted(train_ids),
                "val_episode_ids": sorted(val_ids),
                "train_episode_seeds": sorted(map(int, train_seed_set)),
                "val_episode_seeds": sorted(map(int, val_seed_set)),
                "bc_init_checkpoint": str(args.init_ckpt or ""),
                "bc_fov_risk_threshold": fov_threshold,
                "bc_ttc_urgent_weight": float(cfg.bc.ttc_urgent_weight),
                "bc_ttc_urgent_threshold": ttc_threshold,
                "validation_loss_unweighted": True,
                "note": "Offline imitation diagnostics only; independent closed-loop evaluation is mandatory.",
            }
            torch.save(ckpt, out.with_name(out.stem + "_last.pt"))
            if val_loss < best_val - float(cfg.bc.min_delta):
                best_val = val_loss
                stale_epochs = 0
                torch.save(ckpt, out)
                print(f"  -> best checkpoint updated: {out}")
            else:
                stale_epochs += 1
                if patience > 0 and stale_epochs >= patience:
                    print(f"Early stopping: no validation improvement for {patience} epochs")
                    break

        print(f"BC V5 finished. best_unweighted_val={best_val:.6f}; checkpoint={out}; metrics={metrics_path}")


if __name__ == "__main__":
    main()
