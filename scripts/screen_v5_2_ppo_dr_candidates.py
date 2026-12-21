#!/usr/bin/env python3
"""Fast mixed-only screening of PPO iteration-2 candidate checkpoints.

For each checkpoint, evaluates 200-episode SITL-like hover (seed 400000) and
100-episode DR / clean mixed blocks (seed 700000), reporting SITL-domain
diagnostics (roll RMS, lateral action delta, committed loss, GPS-lag proxy,
near-range bursts) next to hit/visible/min-dist.

Usage:
  python3 scripts/screen_v5_2_ppo_dr_candidates.py \
      --ckpt main=checkpoints/ppo_v5_2_dr/main/upd10.pt \
      --ckpt reward=checkpoints/ppo_v5_2_dr/reward_only/upd06.pt \
      --out results/v5_2_ppo_dr/screen.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from guidance_rl.config import load_config
from guidance_rl.eval.eval_gym import evaluate_policy
from guidance_rl.models.policy import ActorCritic, load_actor_checkpoint


def _mean(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def evaluate(cfg, model, episodes, seed):
    rows, s = evaluate_policy(cfg, model, policy="rl", episodes=episodes,
                              mode="mixed", seed=seed, device="cpu",
                              batch_size=12)
    proxy = np.asarray([float(r["gps_proxy_min"]) for r in rows], dtype=float)
    proxy = proxy[np.isfinite(proxy)]
    return {
        "hit": round(float(s["hit_rate"]), 4),
        "hit_visible": round(float(s["hit_visible_rate"]), 4),
        "fov_lost": round(float(s["fov_lost_rate"]), 4),
        "min_dist": round(float(s["mean_min_dist"]), 4),
        "visible_rate": round(float(s["visible_rate"]), 4),
        "roll_rms_deg": round(_mean(rows, "roll_rms_deg"), 3),
        "lateral_accel_rms": round(_mean(rows, "lateral_accel_rms"), 3),
        "lateral_accel_p95": round(_mean(rows, "lateral_accel_p95"), 3),
        "lateral_action_delta_rms": round(_mean(rows, "lateral_action_delta_rms"), 3),
        "lateral_turn_gt60_per_s": round(_mean(rows, "lateral_turn_gt60_per_s"), 3),
        "committed_loss": round(_mean(rows, "committed_loss"), 3),
        "mean_gps_proxy_min": round(_mean(rows, "gps_proxy_min"), 3),
        "gps_proxy_lt_1": round(float(np.mean(proxy < 1.0)), 3) if proxy.size else None,
        "gps_proxy_lt_05": round(float(np.mean(proxy < 0.5)), 3) if proxy.size else None,
        "mean_bursts": round(_mean(rows, "impairment_bursts"), 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True,
                    help="name=path (repeatable)")
    ap.add_argument("--out", default="results/v5_2_ppo_dr/screen.json")
    ap.add_argument("--sitl-episodes", type=int, default=200)
    ap.add_argument("--dr-episodes", type=int, default=100)
    ap.add_argument("--clean-episodes", type=int, default=100)
    a = ap.parse_args()
    configs = {
        "sitl_like": load_config("configs/svpn_ttc_v5_2_ppo_dr_sitl_like.yaml"),
        "dr": load_config("configs/svpn_ttc_v5_2_ppo_dr_eval.yaml"),
        "clean": load_config("configs/svpn_ttc_v5_2_ppo.yaml"),
    }
    results = {}
    for item in a.ckpt:
        name, path = item.split("=", 1)
        entry = {"checkpoint": path}
        for cond, seed, episodes in (
                ("sitl_like", 400000, a.sitl_episodes),
                ("dr", 700000, a.dr_episodes),
                ("clean", 700000, a.clean_episodes)):
            cfg = configs[cond]
            model = ActorCritic(cfg.model).cpu()
            load_actor_checkpoint(model, path, map_location="cpu")
            model.eval()
            entry[cond] = evaluate(cfg, model, episodes, seed)
        results[name] = entry
        print(name, json.dumps(entry, ensure_ascii=False), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
