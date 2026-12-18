#!/usr/bin/env python3
"""Paired comparison of two V5.2 evaluation directories (same seeds required).

Example:
    python3 scripts/compare_v5_2_ppo_eval.py \
        results/v5_2_ppo/final/ppo_hit05_seed950000 \
        results/v5_2_ppo/final/bc_hit05_seed950000

Only the ``mixed`` suite is compared. Reports paired hit difference, flips,
bootstrap 95% CI, mean min-distance difference, and changed-episode details.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def load_mixed(directory):
    rows = list(csv.DictReader(open(Path(directory) / "episodes.csv", encoding="utf-8")))
    # eval_suite writes mixed first; detect mixed rows by seed range from summary.
    import json
    summary = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
    rng = summary["evaluation_seed_ranges"]["mixed"]
    lo, hi = int(rng["start"]), int(rng["start"]) + int(rng["episodes"])
    return {int(r["episode_seed"]): r for r in rows if lo <= int(r["episode_seed"]) < hi}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a")
    ap.add_argument("dir_b")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    A = load_mixed(a.dir_a)
    B = load_mixed(a.dir_b)
    keys = sorted(set(A) & set(B))
    if not keys:
        raise SystemExit("No overlapping mixed seeds between the two directories.")
    ha = np.array([int(A[k]["outcome"] == "hit") for k in keys])
    hb = np.array([int(B[k]["outcome"] == "hit") for k in keys])
    diff = ha - hb
    rng = np.random.default_rng(a.seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                      for _ in range(int(a.bootstrap))])
    da = np.array([float(A[k]["min_dist"]) for k in keys])
    db = np.array([float(B[k]["min_dist"]) for k in keys])
    va = np.array([float(A[k]["visible_rate"]) for k in keys])
    vb = np.array([float(B[k]["visible_rate"]) for k in keys])
    print(f"A = {a.dir_a}")
    print(f"B = {a.dir_b}")
    print(f"paired mixed episodes: {len(keys)}")
    print(f"hit: A={ha.mean()*100:.1f}%  B={hb.mean()*100:.1f}%  "
          f"A-B={(ha.mean()-hb.mean())*100:+.2f} pp  "
          f"95% bootstrap CI=[{np.percentile(boots, 2.5)*100:+.2f}, "
          f"{np.percentile(boots, 97.5)*100:+.2f}] pp")
    print(f"mean min_dist: A={da.mean():.3f} m  B={db.mean():.3f} m  "
          f"A-B={da.mean()-db.mean():+.3f} m")
    print(f"mean visible: A={va.mean()*100:.1f}%  B={vb.mean()*100:.1f}%  "
          f"A-B={(va.mean()-vb.mean())*100:+.2f} pp")
    gained = [k for k in keys if A[k]["outcome"] == "hit" and B[k]["outcome"] != "hit"]
    lost = [k for k in keys if A[k]["outcome"] != "hit" and B[k]["outcome"] == "hit"]
    print(f"flips: A gains {len(gained)} (B miss -> A hit), A loses {len(lost)} (B hit -> A miss)")
    print("seed, mode, A_outcome, B_outcome, A_min_dist, B_min_dist, A_visible, B_visible")
    for k in gained + lost:
        print(f"{k}, {A[k]['mode']}, {A[k]['outcome']}, {B[k]['outcome']}, "
              f"{float(A[k]['min_dist']):.3f}, {float(B[k]['min_dist']):.3f}, "
              f"{float(A[k]['visible_rate']):.2f}, {float(B[k]['visible_rate']):.2f}")


if __name__ == "__main__":
    main()
