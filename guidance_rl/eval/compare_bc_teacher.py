"""Compare the V4 BC actor and SVPN-TTC labels on identical dataset observations.

The GRU is replayed sequentially with the recorded reset-before-observation
contract. This is an offline diagnostic, not a closed-loop performance test.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from ..config import load_config
from ..features import OBS_INDEX, ACT_DIM
from ..data_contract import validate_dataset
from ..models.policy import ActorCritic, load_actor_checkpoint


def _action_metrics(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.size == 0:
        return {"count": 0}
    err = pred - target
    metrics = {
        "count": int(len(pred)),
        "mae": np.mean(np.abs(err), axis=0).tolist(),
        "rmse": np.sqrt(np.mean(err ** 2, axis=0)).tolist(),
        "mean_abs_pred": np.mean(np.abs(pred), axis=0).tolist(),
        "mean_abs_teacher": np.mean(np.abs(target), axis=0).tolist(),
        "mean_magnitude_ratio": float(np.mean(np.linalg.norm(pred, axis=1)) /
                                       max(np.mean(np.linalg.norm(target, axis=1)), 1e-8)),
        "sign_agreement": [],
        "pearson": [],
    }
    for d in range(ACT_DIM):
        valid = np.abs(target[:, d]) > 0.02
        metrics["sign_agreement"].append(
            float(np.mean(np.sign(pred[valid, d]) == np.sign(target[valid, d])))
            if np.any(valid) else None)
        if np.std(pred[:, d]) < 1e-9 or np.std(target[:, d]) < 1e-9:
            metrics["pearson"].append(None)
        else:
            metrics["pearson"].append(float(np.corrcoef(pred[:, d], target[:, d])[0, 1]))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["train", "val", "all"], default="val")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default="results/v5_offline_bc")
    args = ap.parse_args()

    cfg = load_config(args.config)
    with np.load(args.data, allow_pickle=False) as raw:
        data = validate_dataset(raw, cfg)
    model = ActorCritic(cfg.model).to(args.device)
    ckpt = load_actor_checkpoint(model, args.ckpt, map_location=args.device)
    model.eval()

    train_seeds = set(map(int, ckpt.get("train_episode_seeds", [])))
    val_seeds = set(map(int, ckpt.get("val_episode_seeds", [])))
    data_seeds = np.asarray(data["episode_seeds"], dtype=np.int64)
    if args.split == "train" and train_seeds:
        selected = {i for i, seed in enumerate(data_seeds) if int(seed) in train_seeds}
    elif args.split == "val" and val_seeds:
        selected = {i for i, seed in enumerate(data_seeds) if int(seed) in val_seeds}
    elif args.split == "train":
        selected = set(map(int, ckpt.get("train_episode_ids", [])))
    elif args.split == "val":
        selected = set(map(int, ckpt.get("val_episode_ids", [])))
    else:
        selected = set(range(len(data["episode_ends"])))
    if not selected:
        raise ValueError(
            f"No episodes in {args.data} match checkpoint split={args.split!r}. "
            "For an external validation file, its episode_seeds must match val_episode_seeds.")

    starts = np.concatenate(([0], data["episode_ends"][:-1]))
    frame_rows = []
    all_pred, all_target = [], []
    by_mode = {}
    by_risk = {"fov_risk_ge_0_8": {"pred": [], "target": []},
               "ttc_valid_and_norm_le_0_05": {"pred": [], "target": []}}
    for ep_id, (start, end) in enumerate(zip(starts, data["episode_ends"])):
        if ep_id not in selected:
            continue
        start, end = int(start), int(end)
        hidden = model.actor.initial_hidden(1, args.device)
        for idx in range(start, end):
            if data["recurrent_reset"][idx] > 0.5:
                hidden.zero_()
            x = torch.from_numpy(data["obs"][idx:idx+1]).to(args.device)
            with torch.no_grad():
                action, hidden = model.actor.deterministic_step(x, hidden)
            pred = action[0].cpu().numpy().astype(np.float32)
            if data["policy_action_mask"][idx] < 0.5:
                continue
            target = data["action"][idx].astype(np.float32)
            mode = str(data["episode_modes"][ep_id])
            row = {
                "episode_id": ep_id,
                "episode_seed": int(data["episode_seeds"][ep_id]),
                "mode": mode, "frame": idx - start,
                "ttc_norm": float(data["obs"][idx, OBS_INDEX["ttc_norm"]]),
                "ttc_valid": float(data["obs"][idx, OBS_INDEX["ttc_valid"]]),
                "fov_risk": float(data["obs"][idx, OBS_INDEX["fov_risk"]]),
                "bbox_cx": float(data["obs"][idx, OBS_INDEX["bbox_cx_norm"]]),
                "bbox_cy": float(data["obs"][idx, OBS_INDEX["bbox_cy_norm"]]),
            }
            for d in range(ACT_DIM):
                row[f"teacher_a{d}"] = float(target[d])
                row[f"bc_a{d}"] = float(pred[d])
                row[f"error_a{d}"] = float(pred[d] - target[d])
            frame_rows.append(row)
            all_pred.append(pred)
            all_target.append(target)
            by_mode.setdefault(mode, {"pred": [], "target": []})
            by_mode[mode]["pred"].append(pred)
            by_mode[mode]["target"].append(target)
            if row["fov_risk"] >= 0.8:
                by_risk["fov_risk_ge_0_8"]["pred"].append(pred)
                by_risk["fov_risk_ge_0_8"]["target"].append(target)
            if row["ttc_valid"] > 0.5 and row["ttc_norm"] <= 0.05:
                by_risk["ttc_valid_and_norm_le_0_05"]["pred"].append(pred)
                by_risk["ttc_valid_and_norm_le_0_05"]["target"].append(target)

    pred_arr = np.asarray(all_pred, dtype=np.float32).reshape(-1, ACT_DIM)
    target_arr = np.asarray(all_target, dtype=np.float32).reshape(-1, ACT_DIM)
    summary = {
        "split": args.split,
        "checkpoint": str(Path(args.ckpt)),
        "feature_version": int(ckpt["feature_version"]),
        "obs_dim": cfg.model.obs_dim,
        "action_metrics": _action_metrics(pred_arr, target_arr),
        "by_mode": {},
        "by_risk": {},
        "episode_seeds": sorted(map(int, data["episode_seeds"][sorted(selected)])),
        "validation_data_sha256": ckpt.get("validation_data_sha256"),
        "warning": "Offline teacher-state action agreement does not establish closed-loop flight performance.",
    }
    for mode, values in by_mode.items():
        summary["by_mode"][mode] = _action_metrics(values["pred"], values["target"])
    for group, values in by_risk.items():
        summary["by_risk"][group] = _action_metrics(values["pred"], values["target"])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if frame_rows:
        with (out_dir / "actions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
            writer.writeheader()
            writer.writerows(frame_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary["action_metrics"], indent=2))
    print(f"Saved {len(frame_rows):,} Actor-owned frames to {out_dir}")


if __name__ == "__main__":
    main()
