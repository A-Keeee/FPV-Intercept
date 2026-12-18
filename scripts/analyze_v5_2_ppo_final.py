#!/usr/bin/env python3
"""Aggregate the frozen final-test matrix (CPU batched) into report tables.

Scans ``<final-dir>/<policy>_hit<radius>_seed<seed>/summary.json`` and
``episodes.csv``; pools the two final seeds, reports mixed + per-mode metrics,
and paired bootstrap comparisons against the delivered BC baseline.

Usage:
    python3 scripts/analyze_v5_2_ppo_final.py results/v5_2_ppo/final \
        --out results/v5_2_ppo/final/analysis.md
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

DIR_RE = re.compile(r"^(?P<policy>.+)_hit(?P<rad>\d+)_seed(?P<seed>\d+)$")
MODES = ["circle", "sinusoidal", "random_walk", "hover_escape"]
POLICY_ORDER = ["ppo", "bc_hg_dagger1", "bc", "svpn_hg", "svpn"]


def read_episodes(directory):
    summary = json.loads((Path(directory) / "summary.json").read_text(encoding="utf-8"))
    ranges = summary["evaluation_seed_ranges"]
    rows = list(csv.DictReader(open(Path(directory) / "episodes.csv", encoding="utf-8")))
    mixed_lo = int(ranges["mixed"]["start"])
    mixed_hi = mixed_lo + int(ranges["mixed"]["episodes"])
    mode_ranges = {}
    for mode in MODES:
        r = ranges[mode]
        mode_ranges[mode] = (int(r["start"]), int(r["start"]) + int(r["episodes"]))
    return summary, rows, (mixed_lo, mixed_hi), mode_ranges


def pooled(stats):
    keys = ["hit_rate", "hit_visible_rate", "blind_hit_rate", "blind_hit_share",
            "fov_lost_rate", "visible_rate", "mean_min_dist", "mean_steps",
            "action_saturation_rate", "action_override_rate"]
    out = {}
    for k in keys:
        vals = [s.get(k) for s in stats if s.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


def pct(x):
    return f"{x*100:.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("final_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bootstrap", type=int, default=5000)
    args = ap.parse_args()
    root = Path(args.final_dir)
    data = defaultdict(lambda: defaultdict(dict))  # policy -> radius -> seed -> ...
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        m = DIR_RE.match(d.name)
        if not m:
            continue
        policy = m.group("policy")
        # eval_suite tags radii as hit{int(radius*10):02d} (hit05 -> 0.5 m).
        rad = int(m.group("rad")) / 10.0
        seed = int(m.group("seed"))
        summary, rows, mixed_range, mode_ranges = read_episodes(d)
        mixed = summary["mixed"]
        modes = {}
        for mode, (lo, hi) in mode_ranges.items():
            mrows = [r for r in rows if lo <= int(r["episode_seed"]) < hi]
            modes[mode] = {"hit": float(np.mean([int(r["hit"]) for r in mrows])),
                           "n": len(mrows)}
        data[policy][rad][seed] = {
            "summary": summary, "mixed": mixed, "modes": modes, "dir": str(d),
            "mixed_rows": [r for r in rows if mixed_range[0] <= int(r["episode_seed"]) < mixed_range[1]],
        }
    if not data:
        raise SystemExit(f"No evaluation directories found under {root}")

    lines = ["# V5.2-PPO final test (pooled over final seeds)", ""]
    radii = sorted({r for p in data.values() for r in p})
    policies = [p for p in POLICY_ORDER if p in data] + sorted(set(data) - set(POLICY_ORDER))

    for rad in radii:
        lines += [f"## hit_radius = {rad:.1f} m", ""]
        lines += ["| policy | n mixed | hit | hit_visible | blind | blind_share | FOV lost | "
                  "mean min_d | visible | steps | sat | override | " + " | ".join(MODES) + " |"]
        lines += ["|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|" +
                  "---:|" * len(MODES)]
        for p in policies:
            if rad not in data[p]:
                continue
            seeds = sorted(data[p][rad])
            stats = [data[p][rad][s]["mixed"] for s in seeds]
            agg = pooled(stats)
            n = int(sum(s["episodes"] for s in stats))
            mode_hits = []
            for mode in MODES:
                vals = [data[p][rad][s]["modes"][mode]["hit"] for s in seeds]
                mode_hits.append(pct(float(np.mean(vals))))
            lines.append(
                f"| {p} | {n} | {pct(agg['hit_rate'])} | {pct(agg['hit_visible_rate'])} | "
                f"{pct(agg['blind_hit_rate'])} | {pct(agg['blind_hit_share'])} | "
                f"{pct(agg['fov_lost_rate'])} | {agg['mean_min_dist']:.3f} m | "
                f"{pct(agg['visible_rate'])} | {agg['mean_steps']:.1f} | "
                f"{pct(agg['action_saturation_rate'])} | {pct(agg['action_override_rate'])} | " +
                " | ".join(mode_hits) + " |")
        lines.append("")

        # Paired comparison against BC (only when both exist on the same seeds).
        if "bc" in data and rad in data["bc"]:
            lines += [f"### Paired comparison vs delivered BC @ {rad:.1f} m", ""]
            lines += ["| policy | paired n | hit diff vs BC | 95% bootstrap CI | flips (gain/loss) | "
                      "min_d diff | visible diff |"]
            lines += ["|---|---:|---:|---|---:|---:|---:|"]
            base_seeds = sorted(data["bc"][rad])
            base_rows = []
            for s in base_seeds:
                base_rows += data["bc"][rad][s]["mixed_rows"]
            base_by_seed = {int(r["episode_seed"]): r for r in base_rows}
            for p in policies:
                if p == "bc" or rad not in data[p]:
                    continue
                rows = []
                for s in sorted(data[p][rad]):
                    rows += data[p][rad][s]["mixed_rows"]
                by_seed = {int(r["episode_seed"]): r for r in rows}
                keys = sorted(set(by_seed) & set(base_by_seed))
                if not keys:
                    continue
                a = np.array([int(by_seed[k]["hit"]) for k in keys])
                b = np.array([int(base_by_seed[k]["hit"]) for k in keys])
                diff = a - b
                rng = np.random.default_rng(0)
                boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                                  for _ in range(args.bootstrap)])
                da = np.array([float(by_seed[k]["min_dist"]) for k in keys])
                db = np.array([float(base_by_seed[k]["min_dist"]) for k in keys])
                va = np.array([float(by_seed[k]["visible_rate"]) for k in keys])
                vb = np.array([float(base_by_seed[k]["visible_rate"]) for k in keys])
                gain = int(np.sum((a == 1) & (b == 0)))
                loss = int(np.sum((a == 0) & (b == 1)))
                lines.append(
                    f"| {p} | {len(keys)} | {(a.mean()-b.mean())*100:+.1f} pp | "
                    f"[{np.percentile(boots, 2.5)*100:+.1f}, {np.percentile(boots, 97.5)*100:+.1f}] pp | "
                    f"{gain}/{loss} | {da.mean()-db.mean():+.3f} m | "
                    f"{(va.mean()-vb.mean())*100:+.1f} pp |")
            lines.append("")

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
