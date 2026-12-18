import math
from pathlib import Path
import numpy as np
import pytest
import torch

from guidance_rl.config import load_config
from guidance_rl.features import (OBS_DIM, ACT_DIM, FEATURE_NAMES, FEATURE_VERSION,
                                   ACTION_CONTRACT_VERSION, ACTION_CONTRACT,
                                   YAW_DELTA_MAX_RAD, decode_action,
                                   encode_teacher_action, action_to_yaw_reference, wrap_angle)
from guidance_rl.svpn_ttc import CameraModel, TTCConfig, OpticalTTCObserver, BoxMeasurement
from guidance_rl.geometry import R_C2B, project_to_pixel
from guidance_rl.envs import SVPNTTCInterceptEnv
from guidance_rl.envs.dynamics import AccelerationLimiter
from guidance_rl.models.policy import ActorCritic, load_actor_checkpoint, validate_checkpoint_contract
from guidance_rl.data_contract import DATASET_SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[2]

def test_feature_contract_dimensions_and_action_decode():
    assert FEATURE_VERSION == 5
    assert OBS_DIM == 26
    assert len(FEATURE_NAMES) == OBS_DIM
    assert ACT_DIM == 4
    acc, yaw = decode_action(np.array([1, -1, 1, -1], dtype=np.float32))
    assert np.allclose(acc, [4.5, -4.5, 2.0])
    assert math.isclose(yaw, -math.pi)



def test_relative_yaw_action_is_wrap_safe_across_pi_boundary():
    current_yaw = math.pi - 0.1
    yaw_ref = -math.pi + 0.1
    delta = wrap_angle(yaw_ref - current_yaw)
    action = encode_teacher_action([0.0, 0.0, 0.0], delta)
    _acc, decoded_delta = decode_action(action)
    reconstructed = action_to_yaw_reference(action, current_yaw)
    assert math.isclose(decoded_delta, 0.2, abs_tol=1e-6)
    assert abs(wrap_angle(reconstructed - yaw_ref)) < 1e-6


def test_optical_ttc_observer_recovers_scale_rate():
    cam = CameraModel()
    cfg = TTCConfig()
    observer = OpticalTTCObserver(cam, cfg)
    result = None
    for i in range(20):
        t = i * 0.05
        width = 20.0 * math.exp(0.5 * t)
        result = observer.update(
            BoxMeasurement(t, width, width * 0.6, 1.0, True, False), t)
    assert result["valid"]
    assert abs(result["gamma"] - 0.5) < 1e-5
    assert abs(result["ttc"] - 2.0) < 1e-5

def test_env_step_and_observation_are_finite():
    cfg = load_config()
    env = SVPNTTCInterceptEnv(cfg, seed=4)
    obs, info = env.reset()
    assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all()
    for _ in range(10):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        assert obs.shape == (OBS_DIM,) and np.isfinite(obs).all()
        assert math.isfinite(reward)
        assert len(info["teacher_action"]) == ACT_DIM
        if term or trunc:
            break

def test_actor_outputs_bounded_action_and_gru_state():
    cfg = load_config()
    model = ActorCritic(cfg.model)
    obs = torch.zeros(2, OBS_DIM)
    priv = torch.zeros(2, cfg.model.priv_dim)
    h = model.actor.initial_hidden(2)
    action, logprob, value, h2 = model.act(obs, priv, h, False)
    assert action.shape == (2, ACT_DIM)
    assert torch.all(action <= 1.0) and torch.all(action >= -1.0)
    assert h2.shape == (1, 2, cfg.model.gru_hidden)
    assert torch.isfinite(logprob).all() and torch.isfinite(value).all()

def test_actor_feature_ttc_observer_is_separate_from_strict_teacher():
    cfg = load_config()
    env = SVPNTTCInterceptEnv(cfg, mode="circle", seed=23)
    obs, info = env.reset()
    feature_valid = False
    feature_valid_while_teacher_strict_invalid = False
    for _ in range(25):
        obs, reward, term, trunc, info = env.step(info["teacher_action"])
        fv = bool(env.feature_controller.ttc.estimate["valid"])
        tv = bool(env.controller.ttc.estimate["valid"])
        feature_valid = feature_valid or fv
        feature_valid_while_teacher_strict_invalid |= fv and not tv
        if term or trunc:
            break
    assert env.ttc_cfg.scale_confidence_min == 0.35
    assert env.feature_ttc_cfg.scale_confidence_min == 0.10
    assert feature_valid
    assert feature_valid_while_teacher_strict_invalid

def test_ros_state_machine_override_is_masked_from_actor_loss():
    env = SVPNTTCInterceptEnv(load_config(), seed=12)
    env.reset()
    env.lost_count = 1
    requested = np.array([0.8, -0.7, 0.5, 0.4], dtype=np.float32)
    _obs, _reward, _term, _trunc, info = env.step(requested)
    assert info["transition_policy_mask"] == 0.0
    assert not np.allclose(info["action_applied"], requested)

def test_reacquisition_resets_visual_history_and_recurrent_state_flag():
    env = SVPNTTCInterceptEnv(load_config(), seed=2)
    env.reset()
    env.lost_count = 2
    det = (900, 500, 30, 20)
    box = BoxMeasurement(env.t, 30.0, 20.0, 1.0, True, False)
    env._detect = lambda: (det, box)
    obs, teacher, detected, reacquired = env._observe()
    assert reacquired is True
    assert detected == det
    assert obs[10] == 1.0
    assert env.lost_count == 0
    assert env.prev_ttc is None

def test_roc_fpv_portrait_camera_contract_and_axis_rotation():
    cfg = load_config()
    cam = CameraModel()
    assert (cam.width, cam.height) == (1080.0, 1440.0)
    assert np.allclose([cam.fx, cam.fy, cam.cx, cam.cy],
                       [1739.13043, 1739.13043, 539.5, 719.5])
    # Upright portrait image: image right is body right, image down is body
    # down, optical forward is body forward.
    assert np.allclose(R_C2B @ np.array([1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])
    assert np.allclose(R_C2B @ np.array([0.0, 1.0, 0.0]), [0.0, 0.0, 1.0])
    assert np.allclose(R_C2B @ np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0])
    center = project_to_pixel([1.0, 0.0, 0.0], 0.0, 0.0, 0.0,
                              cam.fx, cam.fy, cam.cx, cam.cy)
    right_body = project_to_pixel([1.0, 0.1, 0.0], 0.0, 0.0, 0.0,
                                  cam.fx, cam.fy, cam.cx, cam.cy)
    down_body = project_to_pixel([1.0, 0.0, 0.1], 0.0, 0.0, 0.0,
                                 cam.fx, cam.fy, cam.cx, cam.cy)
    assert center is not None and np.allclose(center[:2], [cam.cx, cam.cy])
    assert right_body is not None and right_body[0] > cam.cx and abs(right_body[1] - cam.cy) < 1e-6
    assert down_body is not None and down_body[1] > cam.cy and abs(down_body[0] - cam.cx) < 1e-6

def test_v2_checkpoint_is_rejected_by_v5_2_contract():
    ckpt = {"feature_version": 2}
    with pytest.raises(ValueError, match="feature_version"):
        validate_checkpoint_contract(ckpt)

def test_v4_checkpoint_contract_accepts_only_portrait_camera():
    cfg = load_config()
    ckpt = {
        "feature_version": FEATURE_VERSION,
        "recurrent_reset_contract_version": 2,
        "camera_frame": "roc_fpv_camera_optical",
        "camera_signature": [cfg.camera.width, cfg.camera.height, cfg.camera.fx,
                             cfg.camera.fy, cfg.camera.cx, cfg.camera.cy],
        "camera_to_body": R_C2B.tolist(),
        "feature_names": FEATURE_NAMES,
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT,
        "yaw_delta_max_rad": YAW_DELTA_MAX_RAD,
    }
    validate_checkpoint_contract(ckpt)
    ckpt["camera_signature"] = [1920, 1080, 1397.2, 1397.2, 960, 540]
    with pytest.raises(ValueError, match="camera_signature"):
        validate_checkpoint_contract(ckpt)

    ckpt["camera_signature"] = [cfg.camera.width, cfg.camera.height, cfg.camera.fx,
                               cfg.camera.fy, cfg.camera.cx, cfg.camera.cy]
    ckpt["camera_to_body"] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="camera_to_body"):
        validate_checkpoint_contract(ckpt)

def test_cpa_potential_rewards_improved_predicted_closest_approach():
    env = SVPNTTCInterceptEnv(load_config(), seed=7)
    env.reset()
    env.dynamics.pos[:] = 0.0
    env.target_pos[:] = [10.0, 0.0, 0.0]
    env.dynamics.vel[:] = 0.0
    env.target_vel[:] = [-1.0, 0.0, 0.0]
    slower = env._cpa_potential()
    env.target_vel[:] = [-2.0, 0.0, 0.0]
    faster = env._cpa_potential()
    assert faster > slower

def test_200hz_limiter_increment_matches_cpp_contract():
    cfg = load_config()
    limiter = AccelerationLimiter(cfg.safety)
    limited, yaw_ref = limiter.update(np.array([4.5, 0.0, 0.0]), 0.0, 0.005)
    assert np.isclose(np.linalg.norm(limited), 0.125, atol=1e-9)
    assert np.isclose(yaw_ref, 0.0)
    env = SVPNTTCInterceptEnv(cfg, seed=1)
    assert env.substeps == 10
    assert np.isclose(env.dt, 0.05)
    assert np.isclose(env.inner_dt, 0.005)
