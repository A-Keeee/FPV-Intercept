#!/usr/bin/env python3
"""Aggregate V5.2-PPO iteration-2 (SITL-domain) evaluations.

Scans ``--root`` for ``*/summary.json`` + ``*/episodes.csv`` produced by
``scripts/eval_v5_2_ppo_dr.sh``, computes SITL-domain diagnostics (GPS-lag
proxy min distance, roll/oscillation, committed loss, near-range bursts) and
writes a markdown report + JSON summary.

Usage:
  python3 scripts/analyze_v5_2_ppo_dr.py --root results/v5_2_ppo_dr \
      --out results/v5_2_ppo_dr/analysis/summary.md
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

TAG_RE = re.compile(r"^(?P<model>.+)_hit(?P<radius>\d+)_seed(?P<seed>\d+)$")
CONDITIONS = [
    "selection_clean", "selection_dr", "selection_sitl_like", "selection_sitl_clean",
    "final_clean", "final_dr", "final_sitl_like", "final_sitl_clean",
    "deep_r25_selection",
]
MODE_KEYS = ("circle", "sinusoidal", "random_walk", "hover_escape")


def _mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else float("nan")


def _fmt(value, digits=1, pct=False):
    if value is None or not math.isfinite(float(value)):
        return "—"
    if pct:
        return f"{100.0 * float(value):.{digits}f}%"
    return f"{float(value):.{digits}f}"


def load_run(run_dir: Path):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    episodes_path = run_dir / "episodes.csv"
    rows = []
    if episodes_path.exists():
        with episodes_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    radius = float(summary["hit_radius"])
    hit_radius = radius
    gps_proxy_hits = []
    for row in rows:
        for key in ("min_dist", "min_dist_20hz", "closing_speed_at_min", "gps_proxy_min",
                    "roll_rms_deg", "lateral_accel_rms", "lateral_action_delta_rms",
                    "committed_loss"):
            try:
                row[key] = float(row[key]) if row.get(key) not in (None, "") else float("nan")
            except ValueError:
                row[key] = float("nan")
        gps_proxy_hits.append(
            float("nan") if not math.isfinite(row["gps_proxy_min"])
            else float(row["gps_proxy_min"] < hit_radius))
    mixed = summary.get("mixed", {})
    model = summary.get("checkpoint") or ""
    metrics = {
        "episodes": int(mixed.get("episodes", len(rows))),
        "hit": mixed.get("hit_rate"),
        "hit_visible": mixed.get("hit_visible_rate"),
        "blind_hit": mixed.get("blind_hit_rate"),
        "blind_share": mixed.get("blind_hit_share"),
        "fov_lost": mixed.get("fov_lost_rate"),
        "mean_min_dist": mixed.get("mean_min_dist"),
        "mean_min_dist_20hz": _mean([r.get("min_dist_20hz") for r in rows]),
        "mean_closing_at_min": _mean([r.get("closing_speed_at_min") for r in rows]),
        "mean_gps_proxy_min": _mean([r.get("gps_proxy_min") for r in rows]),
        "gps_proxy_hit": _mean(gps_proxy_hits),
        "visible_rate": mixed.get("visible_rate"),
        "action_override": mixed.get("action_override_rate"),
        "mean_roll_rms_deg": _mean([r.get("roll_rms_deg") for r in rows]),
        "mean_lateral_accel_rms": _mean([r.get("lateral_accel_rms") for r in rows]),
        "mean_lateral_action_delta_rms": _mean([r.get("lateral_action_delta_rms") for r in rows]),
        "mean_lateral_accel_gt43_frac": _mean([r.get("lateral_accel_gt43_frac") for r in rows]),
        "committed_loss": _mean([r.get("committed_loss") for r in rows]),
        "mean_max_lost_count": _mean([r.get("max_lost_count") for r in rows]),
        "mean_bursts": _mean([r.get("impairment_bursts") for r in rows]),
        "mean_reacquire": _mean([r.get("reacquire_count") for r in rows]),
        "min_dist_p95": float(np.percentile([r["min_dist"] for r in rows], 95)) if rows else float("nan"),
    }
    for mode in MODE_KEYS:
        stats = summary.get(mode)
        if isinstance(stats, dict):
            metrics[f"{mode}_hit"] = stats.get("hit_rate")
            metrics[f"{mode}_min_dist"] = stats.get("mean_min_dist")
    return {"radius": radius, "summary": summary, "metrics": metrics}


def scan(root: Path):
    runs = []
    for summary_path in sorted(root.rglob("summary.json")):
        run_dir = summary_path.parent
        rel = run_dir.relative_to(root)
        condition = "root"
        for part in rel.parts[:-1]:
            if part in CONDITIONS:
                condition = part
                break
        if condition == "root" and len(rel.parts) > 1:
            condition = rel.parts[0]
        match = TAG_RE.match(run_dir.name)
        if not match:
            continue
        data = load_run(run_dir)
        runs.append({
            "condition": condition,
            "model": match.group("model"),
            "radius": data["radius"],
            "seed": int(match.group("seed")),
            "dir": str(run_dir),
            "metrics": data["metrics"],
            "checkpoint": data["summary"].get("checkpoint"),
        })
    return runs


def table_for(runs, condition, radius, columns, titles):
    rows = [r for r in runs if r["condition"] == condition and abs(r["radius"] - radius) < 1e-9]
    if not rows:
        return ""
    # aggregate seeds per model
    by_model = {}
    for r in rows:
        by_model.setdefault(r["model"], []).append(r)
    lines = ["| model | seeds | " + " | ".join(titles) + " |",
             "|---|---|" + "---|" * len(titles)]
    for model in sorted(by_model):
        items = by_model[model]
        seeds = ",".join(str(x["seed"]) for x in items)
        cells = []
        for col in columns:
            vals = [x["metrics"].get(col) for x in items]
            if col == "episodes":
                cells.append(str(int(_mean(vals))) if vals else "—")
            elif col in ("hit", "hit_visible", "blind_hit", "blind_share", "fov_lost",
                       "gps_proxy_hit", "visible_rate", "action_override",
                       "committed_loss", "mean_lateral_accel_gt43_frac",
                       "circle_hit", "sinusoidal_hit", "random_walk_hit", "hover_escape_hit"):
                cells.append(_fmt(_mean(vals), 1, pct=True))
            elif col in ("mean_roll_rms_deg", "mean_lateral_accel_rms",
                         "mean_lateral_action_delta_rms", "mean_closing_at_min",
                         "mean_bursts", "mean_reacquire"):
                cells.append(_fmt(_mean(vals), 2, pct=False))
            else:
                cells.append(_fmt(_mean(vals), 3, pct=False))
        lines.append(f"| {model} | {seeds} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", action="append", default=None,
                    help="Evaluation root directory (repeatable; default results/v5_2_ppo_dr)")
    ap.add_argument("--out", default="results/v5_2_ppo_dr/analysis/summary.md")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    all_runs = []
    roots = a.root or ["results/v5_2_ppo_dr"]
    for root in roots:
        root_path = Path(root)
        if root_path.exists():
            all_runs.extend(scan(root_path))
    # De-duplicate by directory path.
    seen, runs = set(), []
    for r in all_runs:
        if r["dir"] in seen:
            continue
        seen.add(r["dir"])
        runs.append(r)

    out = []
    out.append("# V5.2-PPO iteration-2 (SITL-domain) evaluation summary\n")
    out.append(f"Scanned {len(runs)} runs from: " + ", ".join(f"`{p}`" for p in roots) + "\n")
    for condition in CONDITIONS:
        cond_runs = [r for r in runs if r["condition"] == condition]
        if not cond_runs:
            continue
        out.append(f"\n## {condition}\n")
        radii = sorted({r["radius"] for r in cond_runs})
        base_cols = ["episodes", "hit", "hit_visible", "blind_hit", "blind_share",
                     "fov_lost", "mean_min_dist", "mean_min_dist_20hz",
                     "mean_gps_proxy_min", "gps_proxy_hit", "visible_rate",
                     "mean_closing_at_min", "mean_roll_rms_deg",
                     "mean_lateral_accel_rms", "mean_lateral_action_delta_rms",
                     "committed_loss", "mean_bursts", "mean_reacquire",
                     "circle_hit", "hover_escape_hit"]
        titles = ["n", "hit", "visible", "blind", "blind%", "fov_lost", "minD", "minD20",
                  "gps_proxy", "gps_hit%", "visible%", "v@min", "rollRMS°",
                  "latA", "dA", "commit%", "bursts", "reacq", "circle", "hover"]
        for radius in radii:
            out.append(f"\n### hit_radius = {0.1 * round(radius * 10):.1f} m\n")
            out.append(table_for(cond_runs, condition, radius, base_cols, titles))

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    json_path = Path(a.json_out) if a.json_out else out_path.with_suffix(".json")
    json_path.write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path} and {json_path} ({len(runs)} runs)")


if __name__ == "__main__":
    main()
