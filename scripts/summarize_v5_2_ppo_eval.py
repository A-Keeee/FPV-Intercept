#!/usr/bin/env python3
"""Summarize V5.2 BC/PPO/SVPN multi-radius evaluation directories.

Scans an output root created by ``scripts/eval_v5_2_ppo.sh`` (directories named
``<policy>_hit<rr>_seed<seed>``) and prints Markdown tables for hit rate,
FOV-lost, mean minimum distance, visible rate and per-mode hit rates.

Example:
    python3 scripts/summarize_v5_2_ppo_eval.py results/v5_2_ppo/final
    python3 scripts/summarize_v5_2_ppo_eval.py results/v5_2_ppo/final --out /tmp/tables.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

MODES = ("mixed", "circle", "sinusoidal", "random_walk", "hover_escape")


def _fmt(x, nd=1, pct=True):
    try:
        v = float(x)
    except Exception:
        return "n/a"
    if v != v:  # NaN
        return "n/a"
    return f"{v * 100:.{nd}f}%" if pct else f"{v:.{nd}f}"


def load_results(root):
    items = []
    for path in sorted(Path(root).glob("*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        name = path.parent.name
        policy = data.get("policy")
        if policy == "rl":
            policy = "ppo" if name.startswith("ppo") else "bc"
        if name.startswith("svpn_hg"):
            policy = "svpn_hg"
        if name.startswith("bc_hg_dagger1"):
            policy = "bc_hg_dagger1"
        if name.startswith("bc_hg_warm"):
            policy = "bc_hg_warm"
        radius = data.get("hit_radius")
        if radius is None:
            # fall back to tag
            try:
                radius = float(name.split("_hit")[1].split("_")[0]) / 100.0
            except Exception:
                radius = float("nan")
        seed = None
        if "_seed" in name:
            try:
                seed = int(name.split("_seed")[1])
            except Exception:
                seed = None
        if seed is None:
            rng = data.get("evaluation_seed_ranges", {}).get("mixed", {})
            seed = rng.get("start")
        items.append({
            "name": name,
            "policy": policy,
            "radius": float(radius),
            "seed": int(seed) if seed is not None else -1,
            "split": data.get("evaluation_split"),
            "device": data.get("evaluation_device"),
            "batch_size": data.get("batch_size"),
            "data": data,
        })
    return items


def table_overall(items):
    lines = [
        "| policy | hit_radius | seed | mixed hit | fov_lost | mean min_d | visible | steps | circle | sinusoidal | random_walk | hover |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(items, key=lambda x: (x["seed"], x["radius"], x["policy"]))
    for it in ordered:
        d = it["data"]
        m = d.get("mixed", {})
        mode_vals = [d.get(k, {}) for k in MODES[1:]]
        lines.append(
            f"| {it['policy']} | {it['radius']:.2f} | {it['seed']} | "
            f"{_fmt(m.get('hit_rate'))} | {_fmt(m.get('fov_lost_rate'))} | "
            f"{_fmt(m.get('mean_min_dist'), 3, False)} m | {_fmt(m.get('visible_rate'))} | "
            f"{_fmt(m.get('mean_steps'), 1, False)} | "
            + " | ".join(_fmt(x.get("hit_rate")) for x in mode_vals) + " |"
        )
    return "\n".join(lines)


def table_paired_by_seed(items):
    """Group by (seed, radius) and list policies side by side."""
    groups = defaultdict(dict)
    for it in items:
        groups[(it["seed"], it["radius"])][it["policy"]] = it
    lines = [
        "| seed | radius | policy | mixed hit | fov_lost | mean min_d | visible | circle hit |",
        "|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(groups):
        seed, radius = key
        for policy in sorted(groups[key]):
            it = groups[key][policy]
            d = it["data"]
            m = d.get("mixed", {})
            c = d.get("circle", {})
            lines.append(
                f"| {seed} | {radius:.2f} | {policy} | {_fmt(m.get('hit_rate'))} | "
                f"{_fmt(m.get('fov_lost_rate'))} | {_fmt(m.get('mean_min_dist'), 3, False)} m | "
                f"{_fmt(m.get('visible_rate'))} | {_fmt(c.get('hit_rate'))} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    items = load_results(a.root)
    if not items:
        raise SystemExit(f"No */summary.json found under {a.root}")
    out = [
        f"# Evaluation summary: `{a.root}`",
        "",
        "## Overall (mixed and per-mode hit rates)",
        "",
        table_overall(items),
        "",
        "## Paired view by (seed, hit_radius)",
        "",
        table_paired_by_seed(items),
        "",
    ]
    text = "\n".join(out)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
