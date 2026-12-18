"""Consistency tests for parallel/batched fixed-seed evaluation.

``evaluate_policy_batched`` must return exactly the same per-episode rows and
summary as the sequential ``evaluate_policy`` for the same seeds. Because the
closed-loop environment amplifies floating-point differences, the parallel
implementation runs each episode through the exact ``run_episode`` code path
with independent RNG/hidden state (batch-1 actor inference) in worker processes.

Seeds used here (760000 / 765000) are model-adjustment seeds; the final test
seeds (950000 / 1700000) are never touched.
"""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from guidance_rl.config import load_config
from guidance_rl.eval.eval_gym import evaluate_policy, evaluate_policy_batched
from guidance_rl.models.policy import ActorCritic, load_actor_checkpoint

ROOT = Path(__file__).resolve().parents[2]
CFG_BASE = ROOT / "configs" / "svpn_ttc_v5_2.yaml"
CFG_PPO = ROOT / "configs" / "svpn_ttc_v5_2_ppo.yaml"
BC_CKPT = ROOT / "checkpoints" / "bc_policy_v5_2.pt"


@pytest.fixture(autouse=True)
def _single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _load_bc_model(cfg):
    model = ActorCritic(cfg.model)
    load_actor_checkpoint(model, str(BC_CKPT), map_location="cpu")
    model.eval()
    return model


def _same_value(a, b, abs_tol):
    if isinstance(a, float) and isinstance(b, float):
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= abs_tol
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            _same_value(a[k], b[k], abs_tol) for k in a)
    return a == b


def assert_rows_parity(batched_rows, sequential_rows, min_dist_tol=1e-9):
    assert len(batched_rows) == len(sequential_rows)
    for i, (row_b, row_s) in enumerate(zip(batched_rows, sequential_rows)):
        assert row_b.keys() == row_s.keys(), f"row keys differ for episode {i}"
        for key in row_s:
            # Per-episode outcome and seed mapping must match exactly.
            if key in ("outcome", "episode", "episode_seed", "mode",
                       "steps", "hit", "fov_lost", "ground", "timeout",
                       "first_action_divergence_step", "first_high_fov_risk_step",
                       "first_detection_invalid_step", "first_ttc_invalid_step",
                       "first_ttc_urgent_step", "first_bbox_truncated_step",
                       "action_stats_valid"):
                assert row_b[key] == row_s[key], f"episode {i} field {key}: {row_b[key]!r} != {row_s[key]!r}"
            elif key == "reward_components":
                assert row_b[key].keys() == row_s[key].keys()
                for comp in row_s[key]:
                    assert _same_value(row_b[key][comp], row_s[key][comp], 1e-9), (
                        f"episode {i} reward_component {comp}: "
                        f"{row_b[key][comp]!r} != {row_s[key][comp]!r}")
            elif key == "min_dist":
                assert abs(row_b[key] - row_s[key]) <= min_dist_tol, (
                    f"episode {i} min_dist: {row_b[key]!r} != {row_s[key]!r}")
            else:
                assert _same_value(row_b[key], row_s[key], 1e-9), (
                    f"episode {i} field {key}: {row_b[key]!r} != {row_s[key]!r}")


def assert_summary_parity(batched_summary, sequential_summary):
    assert batched_summary.keys() == sequential_summary.keys()
    for key in sequential_summary:
        assert _same_value(batched_summary[key], sequential_summary[key], 1e-12), (
            f"summary field {key}: {batched_summary[key]!r} != {sequential_summary[key]!r}")


def test_batched_svpn_matches_sequential_mixed():
    cfg = load_config(str(CFG_BASE))
    episodes, seed, batch_size = 8, 760000, 4
    rows_seq, summary_seq = evaluate_policy(
        cfg, None, policy="svpn", episodes=episodes, mode="mixed",
        seed=seed, device="cpu")
    rows_bat, summary_bat = evaluate_policy_batched(
        cfg, None, policy="svpn", episodes=episodes, mode="mixed",
        seed=seed, device="cpu", batch_size=batch_size)
    assert_rows_parity(rows_bat, rows_seq)
    assert_summary_parity(summary_bat, summary_seq)
    assert [row["episode_seed"] for row in rows_bat] == [seed + i for i in range(episodes)]
    assert [row["episode"] for row in rows_bat] == list(range(episodes))


def test_batched_bc_matches_sequential_mixed():
    cfg = load_config(str(CFG_BASE))
    model = _load_bc_model(cfg)
    episodes, seed, batch_size = 8, 760000, 4
    rows_seq, summary_seq = evaluate_policy(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu")
    rows_bat, summary_bat = evaluate_policy_batched(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu", batch_size=batch_size)
    assert_rows_parity(rows_bat, rows_seq)
    assert_summary_parity(summary_bat, summary_seq)
    assert [row["episode_seed"] for row in rows_bat] == [seed + i for i in range(episodes)]
    assert all(row["steps"] > 0 for row in rows_bat)


def test_batched_bc_matches_sequential_hit_radius_0p5():
    cfg = load_config(str(CFG_PPO))
    assert math.isclose(float(cfg.env.hit_radius), 0.5, abs_tol=1e-12)
    model = _load_bc_model(cfg)
    episodes, seed, batch_size = 6, 765000, 4
    rows_seq, summary_seq = evaluate_policy(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu")
    rows_bat, summary_bat = evaluate_policy_batched(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu", batch_size=batch_size)
    assert_rows_parity(rows_bat, rows_seq)
    assert_summary_parity(summary_bat, summary_seq)
    # The tighter terminal radius must actually be applied: successful 0.5 m
    # episodes necessarily reach min_dist < 0.5 m.
    hits = [row for row in rows_bat if row["outcome"] == "hit"]
    assert hits and all(row["min_dist"] < 0.5 + 1e-9 for row in hits)


def test_evaluate_policy_batch_size_alias_and_trace_fallback(tmp_path):
    cfg = load_config(str(CFG_BASE))
    model = _load_bc_model(cfg)
    episodes, seed = 4, 760000
    rows_seq, summary_seq = evaluate_policy(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu", batch_size=1)
    rows_alias, summary_alias = evaluate_policy(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu", batch_size=4)
    assert_rows_parity(rows_alias, rows_seq)
    assert_summary_parity(summary_alias, summary_seq)

    # trace_dir must fall back to the sequential path and still be consistent.
    trace_dir = tmp_path / "mixed_traces"
    rows_trace, summary_trace = evaluate_policy(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu", trace_dir=str(trace_dir), batch_size=4)
    assert_rows_parity(rows_trace, rows_seq)
    assert_summary_parity(summary_trace, summary_seq)
    trace_files = sorted(trace_dir.glob("*.csv"))
    assert len(trace_files) == episodes
    assert all(path.stat().st_size > 0 for path in trace_files)


def test_batched_cpu_works_without_cuda(monkeypatch):
    # Guard: the CPU path must not depend on CUDA availability at all.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = load_config(str(CFG_BASE))
    model = _load_bc_model(cfg)
    episodes, seed, batch_size = 4, 760000, 2
    rows_seq, summary_seq = evaluate_policy(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu")
    rows_bat, summary_bat = evaluate_policy_batched(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cpu", batch_size=batch_size)
    assert_rows_parity(rows_bat, rows_seq)
    assert_summary_parity(summary_bat, summary_seq)


def test_cli_batch_size_flag(tmp_path):
    out_csv = tmp_path / "svpn_batch.csv"
    cmd = [
        sys.executable, "-m", "guidance_rl.eval.eval_gym",
        "--config", str(CFG_BASE), "--policy", "svpn", "--episodes", "4",
        "--mode", "mixed", "--seed", "760000", "--device", "cpu",
        "--batch-size", "2", "--out", str(out_csv),
    ]
    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                            timeout=120)
    assert result.returncode == 0, result.stderr
    assert out_csv.exists()
    lines = out_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5  # header + 4 episodes
    assert "episode_seed" in lines[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_batched_bc_matches_sequential_cuda():
    cfg = load_config(str(CFG_BASE))
    model = ActorCritic(cfg.model).to("cuda")
    load_actor_checkpoint(model, str(BC_CKPT), map_location="cuda")
    model.eval()
    episodes, seed, batch_size = 4, 760000, 4
    rows_seq, summary_seq = evaluate_policy(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cuda")
    rows_bat, summary_bat = evaluate_policy_batched(
        cfg, model, policy="rl", episodes=episodes, mode="mixed",
        seed=seed, device="cuda", batch_size=batch_size)
    assert_rows_parity(rows_bat, rows_seq)
    assert_summary_parity(summary_bat, summary_seq)
