"""Run a fixed-seed multi-mode evaluation suite and save JSON/CSV artifacts."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from ..config import load_config
from ..models.policy import (ActorCritic, load_actor_checkpoint,
                             validate_checkpoint_for_config)
from ..data_contract import validate_dataset, DATASET_SCHEMA_VERSION
from ..features import FEATURE_VERSION, ACTION_CONTRACT_VERSION, ACTION_CONTRACT
from ..geometry import R_C2B
from .eval_gym import evaluate_policy, write_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--policy", choices=["svpn", "bc", "rl"], default="svpn")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--episodes-mixed", type=int, default=None)
    ap.add_argument("--episodes-per-mode", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--hit-radius", type=float, default=None,
                    help="Override env.hit_radius (e.g. 0.5, 0.6, 0.8) for radius sweeps.")
    ap.add_argument("--split", choices=["selection", "test"], default="test")
    ap.add_argument("--trace-dir", default=None)
    ap.add_argument("--audit-data", action="append", default=[],
                    help="Optional V5 dataset(s) whose episode seeds must be excluded from evaluation.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Parallel episode workers (CPU fork); 1 = sequential legacy path.")
    ap.add_argument("--out-dir", default="results/v5_test_suite")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.hit_radius is not None:
        cfg.env.hit_radius = float(a.hit_radius)
    episodes_mixed = int(a.episodes_mixed or cfg.evaluation.test_episodes_mixed)
    episodes_per_mode = int(
        cfg.evaluation.test_episodes_per_mode if a.episodes_per_mode is None
        else a.episodes_per_mode)
    seed = int(a.seed if a.seed is not None else (
        cfg.ppo.eval_seed if a.split == "selection" else cfg.evaluation.test_seed))
    model = None
    ckpt = None
    if a.policy != "svpn":
        if not a.ckpt:
            ap.error("--ckpt is required for --policy bc or rl")
        model = ActorCritic(cfg.model).to(a.device)
        ckpt = load_actor_checkpoint(model, a.ckpt, map_location=a.device)
        validate_checkpoint_for_config(ckpt, cfg)
        model.eval()
    else:
        # SVPN has no target observation during loss; evaluate its state-machine
        # fallback rather than the PPO-owned recovery window.
        cfg.loss.policy_recovery_steps = 0

    modes = [("mixed", episodes_mixed, seed)] if episodes_mixed > 0 else []
    if episodes_per_mode > 0:
        modes.extend((m, episodes_per_mode, seed + 10000 * (i + 1))
                     for i, m in enumerate(cfg.target.modes))
    if not modes:
        raise ValueError("Both mixed and per-mode episode counts are zero.")

    evaluation_seeds = set()
    for _mode, count, start_seed in modes:
        evaluation_seeds.update(range(int(start_seed), int(start_seed) + int(count)))
    # Protect configured collection / DAgger seed blocks for all policies.
    protected = set(range(int(cfg.bc.train_seed),
                          int(cfg.bc.train_seed) + int(cfg.bc.episodes)))
    protected.update(range(int(cfg.bc.validation_seed),
                           int(cfg.bc.validation_seed) + int(cfg.bc.validation_episodes)))
    protected.update(range(int(cfg.dagger.seed_start),
                           int(cfg.dagger.seed_start) +
                           int(cfg.dagger.rounds) * int(cfg.dagger.episodes_per_round)))
    if a.split == "test":
        selection_seeds = getattr(cfg.ppo, "selection_seeds", None) or [cfg.ppo.eval_seed]
        circle_episodes = int(getattr(cfg.ppo, "eval_circle_episodes", 0))
        circle_offset = (int(getattr(cfg.ppo, "eval_circle_seed", 0))
                         - int(cfg.ppo.eval_seed) if circle_episodes else 0)
        for one_seed in selection_seeds:
            protected.update(range(int(one_seed),
                                   int(one_seed) + int(cfg.ppo.eval_episodes)))
            protected.update(range(int(one_seed),
                                   int(one_seed) + int(getattr(
                                       cfg.ppo, "baseline_eval_episodes",
                                       cfg.ppo.eval_episodes))))
            if circle_episodes:
                protected.update(range(int(one_seed) + circle_offset,
                                       int(one_seed) + circle_offset + circle_episodes))
    if ckpt is not None:
        protected.update(map(int, ckpt.get("train_episode_seeds", [])))
        protected.update(map(int, ckpt.get("val_episode_seeds", [])))
        if a.split == "test":
            selection_start = ckpt.get("selection_eval_seed")
            selection_count = int(ckpt.get("selection_eval_episodes", 0))
            if selection_start is not None and selection_count > 0:
                protected.update(range(int(selection_start), int(selection_start) + selection_count))
            for one_seed in ckpt.get("selection_eval_seeds", []) or []:
                protected.update(range(int(one_seed),
                                       int(one_seed) + max(1, selection_count)))
    for audit_path in a.audit_data:
        with np.load(audit_path, allow_pickle=False) as raw:
            audit_data = validate_dataset(raw, cfg)
        protected.update(map(int, audit_data["episode_seeds"]))
    overlap = sorted(evaluation_seeds.intersection(protected))
    if overlap:
        raise ValueError(
            f"Evaluation seed overlap with training/validation/DAgger/model-selection data: "
            f"{len(overlap)} seeds; examples={overlap[:10]}. Choose an independent seed range.")

    all_rows, summary = [], {
        "policy": a.policy, "checkpoint": a.ckpt, "feature_version": FEATURE_VERSION,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT,
        "dataset_schema_version": DATASET_SCHEMA_VERSION, "evaluation_split": a.split,
        "hit_radius": float(cfg.env.hit_radius),
        "policy_rate_hz": 1.0 / float(cfg.dynamics.dt),
        "policy_recovery_steps": int(getattr(cfg.loss, "policy_recovery_steps", 0)),
        "policy_recovery_window_s": float(
            int(getattr(cfg.loss, "policy_recovery_steps", 0)) * float(cfg.dynamics.dt)),
        "evaluation_device": str(a.device),
        "batch_size": int(a.batch_size),
        "camera_to_body": np.asarray(R_C2B, dtype=np.float64).tolist(),
        "evaluation_seed_ranges": {
            mode: {"start": start, "episodes": count, "end_exclusive": start + count}
            for mode, count, start in modes
        },
    }
    for mode, count, start in modes:
        trace_dir = None
        if a.trace_dir:
            trace_dir = str(Path(a.trace_dir) / mode)
        _rows, stats = evaluate_policy(
            cfg, model, a.policy, count, mode, start, a.device,
            trace_dir=trace_dir,
            action_divergence_threshold=float(cfg.evaluation.action_divergence_threshold),
            batch_size=int(a.batch_size))
        for row in _rows:
            row["suite_mode"] = mode
            all_rows.append(row)
        summary[mode] = stats
        print(f"[{mode}] episodes={count} hit={stats['hit_rate']:.1%} "
              f"fov_lost={stats['fov_lost_rate']:.1%} "
              f"visible={stats['visible_rate']:.1%} "
              f"mean_min_dist={stats['mean_min_dist']:.3f} m")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(all_rows, out_dir / "episodes.csv")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8")
    print(f"Saved {len(all_rows)} episodes and summary to {out_dir}")


if __name__ == "__main__":
    main()
