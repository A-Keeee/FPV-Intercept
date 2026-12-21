"""SITL-domain perception impairment model: unit and env-contract tests."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from guidance_rl.config import load_config, validate_config
from guidance_rl.envs import SVPNTTCInterceptEnv
from guidance_rl.envs.impairment import (DetectionImpairment,
                                         validate_impairment_section)
from guidance_rl.features import OBS_DIM, OBS_INDEX
from guidance_rl.eval.eval_gym import evaluate_policy
from guidance_rl.models.policy import ActorCritic, load_actor_checkpoint


def _ppo_cfg():
    return load_config("configs/svpn_ttc_v5_2_ppo.yaml")


def _with_impairment(cfg, **kwargs):
    out = copy.deepcopy(cfg)
    out.env.impairment = SimpleNamespace(**kwargs)
    return out


def _teacher_trace(cfg, seed, steps=400):
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=seed)
    obs, info = env.reset()
    rows = [obs.copy()]
    rewards = []
    outcomes = []
    for _ in range(steps):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        rows.append(obs.copy())
        rewards.append(float(reward))
        if term or trunc:
            outcomes.append(str(info.get("outcome")))
            break
    return np.asarray(rows), np.asarray(rewards), outcomes


def test_absent_and_disabled_impairment_are_bit_identical_to_baseline():
    base = _ppo_cfg()
    disabled = _with_impairment(base, enabled=False)
    validate_config(disabled)
    for seed in (0, 1):
        obs_a, rew_a, out_a = _teacher_trace(base, seed)
        obs_b, rew_b, out_b = _teacher_trace(disabled, seed)
        assert out_a == out_b
        assert np.array_equal(obs_a, obs_b)
        assert np.array_equal(rew_a, rew_b)


def test_latency_delays_detections_by_configured_frames():
    imp = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=1.0, latency_frames=2, close_burst_prob=0.0))
    imp.reset(np.random.default_rng(0))
    seq = ["A", "B", "C", "D", "E"]
    out = [imp.apply(token, False, i * 0.05, 10.0)[0] for i, token in enumerate(seq)]
    # First frame is a startup warm-up; then each detection arrives 2 frames late.
    assert out == ["A", "A", "A", "B", "C"]


def test_close_range_burst_triggers_only_inside_range_and_lasts_configured_steps():
    imp = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=1.0, latency_frames=0, close_range_m=2.5,
        close_burst_prob=1.0, close_burst_steps=[3, 3],
        close_burst_long_prob=0.0))
    imp.reset(np.random.default_rng(0))
    distances = [3.0, 2.0, 2.0, 2.0, 2.0, 3.0, 2.0]
    out = [imp.apply("det", False, i * 0.05, d)[0] for i, d in enumerate(distances)]
    # Outside 2.5 m the detector passes through; inside it always starts a
    # 3-frame burst (current frame + 2 more); a burst also runs to completion
    # when the target leaves the close range.
    assert out == ["det", None, None, None, None, None, None]
    assert imp.bursts == 2
    assert imp.dropped_raw_frames == 6


def test_long_burst_mixture_and_episode_probability_sampling():
    imp = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=0.5, latency_frames=1,
        close_burst_prob=0.0, pixel_noise_scale=1.0))
    rng = np.random.default_rng(123)
    active = []
    for _ in range(60):
        imp.reset(rng)
        active.append(imp.active)
    assert 0 < sum(active) < len(active)
    imp_long = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=1.0, latency_frames=0,
        close_burst_prob=1.0, close_burst_steps=[2, 2],
        close_burst_long_prob=1.0, close_burst_long_steps=[5, 5]))
    imp_long.reset(np.random.default_rng(0))
    out = [imp_long.apply("det", False, i * 0.05, 1.0)[0] for i in range(5)]
    assert out == [None] * 5
    assert imp_long.bursts == 1


def test_impairment_keeps_env_contract_and_reward_composition():
    cfg = _with_impairment(
        _ppo_cfg(), enabled=True, episode_prob=1.0, latency_frames=2,
        close_range_m=2.6, close_burst_prob=0.10,
        close_burst_steps=[6, 18], close_burst_long_prob=0.3,
        close_burst_long_steps=[20, 80], transient_miss_scale=2.0,
        pixel_noise_scale=2.0, size_noise_scale=1.5, pixel_ar1_rho=0.5)
    validate_config(cfg)
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=700000)
    obs, info = env.reset()
    assert info["impairment_active"] is True
    assert info["impairment_latency_frames"] == 2
    assert obs.shape == (OBS_DIM,)
    for _ in range(200):
        action = np.asarray(info["teacher_action"], dtype=np.float32)
        obs, reward, term, trunc, info = env.step(action)
        assert obs.shape == (OBS_DIM,)
        assert np.isfinite(obs).all()
        assert np.isfinite(reward)
        assert np.isclose(reward, sum(info["reward_components"].values()), atol=1e-5)
        if term or trunc:
            break


def test_env_impairment_episode_prob_zero_matches_clean_trace():
    clean = _ppo_cfg()
    zero = _with_impairment(
        clean, enabled=True, episode_prob=0.0, latency_frames=2,
        close_burst_prob=0.5, close_burst_steps=[4, 10],
        close_range_m=3.0, pixel_ar1_rho=0.5, pixel_noise_scale=2.0)
    validate_config(zero)
    obs_a, rew_a, out_a = _teacher_trace(clean, 3)
    obs_b, rew_b, out_b = _teacher_trace(zero, 3)
    assert out_a == out_b
    assert np.array_equal(obs_a, obs_b)
    assert np.array_equal(rew_a, rew_b)


def test_impairment_produces_close_range_dropouts_that_clean_env_never_sees():
    clean = _ppo_cfg()
    imp_cfg = _with_impairment(
        clean, enabled=True, episode_prob=1.0, latency_frames=0,
        close_range_m=30.0, close_burst_prob=1.0,
        close_burst_steps=[4, 4], close_burst_long_prob=0.0,
        transient_miss_scale=1.0)
    validate_config(imp_cfg)
    clean_env = SVPNTTCInterceptEnv(clean, mode="mixed", seed=11)
    _, info = clean_env.reset()
    for _ in range(5):
        _, _, term, trunc, info = clean_env.step(info["teacher_action"])
        if term or trunc:
            break
    assert clean_env.impairment.dropped_raw_frames == 0
    assert clean_env.impairment.bursts == 0

    env = SVPNTTCInterceptEnv(imp_cfg, mode="mixed", seed=11)
    obs, info = env.reset()
    # The burst started on the initial detection and hides the target.
    assert env.impairment.bursts >= 1
    assert info["impairment_active"] is True
    assert float(obs[OBS_INDEX["detection_valid"]]) == 0.0
    for _ in range(6):
        obs, _, term, trunc, info = env.step(np.zeros(4, dtype=np.float32))
        assert np.isfinite(obs).all()
        if term or trunc:
            break
    assert env.impairment.dropped_raw_frames >= 4


def test_impairment_validation_rejects_bad_configs():
    with pytest.raises(ValueError, match="Unknown"):
        validate_impairment_section({"enabled": True, "latency_frame": 2})
    with pytest.raises(ValueError, match="non-negative"):
        validate_impairment_section({"enabled": True, "latency_frames": -1})
    with pytest.raises(ValueError, match="<= 10"):
        validate_impairment_section({"enabled": True, "latency_frames": 11})
    with pytest.raises(ValueError, match="episode_prob"):
        validate_impairment_section({"enabled": True, "episode_prob": 1.5})
    with pytest.raises(ValueError, match="close_range_full_m"):
        validate_impairment_section({"enabled": True, "close_range_m": 0.0})
    with pytest.raises(ValueError, match="close_range_start_m"):
        validate_impairment_section({"enabled": True, "close_range_start_m": 2.0,
                                     "close_range_full_m": 2.5})
    with pytest.raises(ValueError, match="pixel_ar1_rho"):
        validate_impairment_section({"enabled": True, "pixel_ar1_rho": 1.0})
    with pytest.raises(ValueError, match="lo <= hi"):
        validate_impairment_section({"enabled": True, "close_burst_steps": [10, 5]})
    with pytest.raises(ValueError, match="enabled"):
        validate_impairment_section({"enabled": "yes"})

    cfg = _with_impairment(_ppo_cfg(), enabled=True, close_burst_prob=2.0)
    with pytest.raises(ValueError, match="close_burst_prob"):
        validate_config(cfg)


def test_close_range_hazard_ramps_between_full_and_start():
    imp = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=1.0, latency_frames=0,
        close_range_start_m=4.0, close_range_full_m=2.0,
        close_burst_prob=0.4, truncated_burst_prob=0.0,
        pixel_noise_floor_px=0.0))
    imp.reset(np.random.default_rng(0))
    assert imp._close_range_factor(4.5) == 0.0
    assert imp._close_range_factor(4.0) == 0.0
    assert imp._close_range_factor(3.0) == pytest.approx(0.5)
    assert imp._close_range_factor(2.5) == pytest.approx(0.75)
    assert imp._close_range_factor(2.0) == 1.0
    assert imp._close_range_factor(0.5) == 1.0


def test_truncated_bbox_triggers_burst_even_at_far_range():
    imp = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=1.0, latency_frames=0,
        close_range_start_m=2.0, close_range_full_m=2.0,
        close_burst_prob=0.0, truncated_burst_prob=1.0,
        close_burst_steps=[2, 2], close_burst_long_prob=0.0))
    imp.reset(np.random.default_rng(0))
    assert imp.apply("det", False, 0.0, 20.0)[0] == "det"
    assert imp.apply("det", True, 0.05, 20.0)[0] is None  # triggers a 2-frame burst
    assert imp.apply("det", False, 0.10, 20.0)[0] is None
    assert imp.apply("det", False, 0.15, 20.0)[0] == "det"
    assert imp.bursts == 1
    assert imp.dropped_raw_frames == 2


def test_reacquire_delay_holds_detection_after_burst_ends():
    imp = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=1.0, latency_frames=0,
        close_range_start_m=2.0, close_range_full_m=2.0,
        close_burst_prob=0.0, truncated_burst_prob=1.0,
        close_burst_steps=[2, 2], close_burst_long_prob=0.0,
        reacquire_delay_steps=[3, 3]))
    imp.reset(np.random.default_rng(0))
    outs = [
        imp.apply("det", False, 0.00, 20.0)[0],   # pass
        imp.apply("det", True, 0.05, 20.0)[0],    # burst frame 1
        imp.apply("det", False, 0.10, 20.0)[0],   # burst frame 2 -> starts reacquire wait
        imp.apply("det", False, 0.15, 20.0)[0],   # reacquire 1
        imp.apply("det", False, 0.20, 20.0)[0],   # reacquire 2
        imp.apply("det", False, 0.25, 20.0)[0],   # reacquire 3
        imp.apply("det", False, 0.30, 20.0)[0],   # detection resumes
    ]
    assert outs == ["det", None, None, None, None, None, "det"]
    assert imp.bursts == 1


def test_pixel_noise_floor_and_angular_bias_accessors():
    clean = DetectionImpairment(SimpleNamespace(enabled=False))
    clean.reset(np.random.default_rng(0))
    assert clean.pixel_noise_floor_px == 0.0
    assert clean.pixel_bias(1000.0, 1000.0) == (0.0, 0.0)
    imp = DetectionImpairment(SimpleNamespace(
        enabled=True, episode_prob=1.0, latency_frames=0,
        close_burst_prob=0.0, pixel_noise_floor_px=6.0,
        angular_bias_u_deg=[1.0, 1.0], angular_bias_v_deg=[0.0, 0.0]))
    imp.reset(np.random.default_rng(0))
    assert imp.pixel_noise_floor_px == 6.0
    bu, bv = imp.pixel_bias(1000.0, 1000.0)
    assert bu == pytest.approx(1000.0 * np.tan(np.radians(1.0)))
    assert bv == 0.0


def test_eval_rows_expose_sitl_domain_diagnostics():
    cfg = _ppo_cfg()
    model = ActorCritic(cfg.model).cpu()
    load_actor_checkpoint(model, "checkpoints/bc_policy_v5_2.pt", map_location="cpu")
    model.eval()
    rows, summary = evaluate_policy(
        cfg, model, policy="bc", episodes=1, mode="mixed", seed=400000,
        device="cpu", batch_size=1)
    row = rows[0]
    for key in ("min_dist_20hz", "closing_speed_at_min", "gps_proxy_min",
                "roll_rms_deg", "roll_p95_deg", "lateral_accel_rms",
                "lateral_accel_p95", "lateral_accel_gt43_frac",
                "lateral_action_delta_rms", "lateral_turn_gt60_per_s",
                "max_lost_count", "committed_loss", "reacquire_count",
                "impairment_bursts", "impairment_dropped_raw_frames"):
        assert key in row, key
        assert np.isfinite(float(row[key])), key
    for key in ("mean_gps_proxy_min", "mean_roll_rms_deg",
                "mean_lateral_accel_rms", "committed_loss_rate",
                "mean_impairment_bursts"):
        assert key in summary, key
        assert np.isfinite(float(summary[key])), key
