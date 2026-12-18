import numpy as np
import pytest
import torch

from guidance_rl.config import load_config
from guidance_rl.data_contract import (
    DATASET_SCHEMA_VERSION, RECURRENT_RESET_CONTRACT_VERSION,
    CAMERA_FRAME, camera_signature, validate_dataset,
)
from guidance_rl.features import (FEATURE_VERSION, FEATURE_NAMES, OBS_DIM, ACT_DIM,
                                  ACTION_CONTRACT_VERSION, ACTION_CONTRACT, YAW_DELTA_MAX_RAD)
from guidance_rl.models.policy import ActorCritic, validate_checkpoint_contract
from guidance_rl.train.train_bc import make_segments
from guidance_rl.envs import SVPNTTCInterceptEnv
from guidance_rl.geometry import R_C2B


def _synthetic_dataset(cfg):
    n = 8
    obs = np.zeros((n, OBS_DIM), dtype=np.float32)
    mask = np.asarray([1, 0, 1, 1, 1, 0, 1, 1], dtype=np.float32)
    obs[:, 10] = mask
    reset = np.asarray([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.float32)
    reason = np.asarray([
        "episode_start", "none", "reacquired", "none",
        "episode_start", "none", "reacquired", "none",
    ], dtype="U32")
    source = np.where(mask > 0.5, "svpn_ttc", "state_machine_override").astype("U32")
    done = np.asarray([0, 0, 0, 1, 0, 0, 0, 1], dtype=np.float32)
    return {
        "obs": obs,
        "action": np.zeros((n, ACT_DIM), dtype=np.float32),
        "student_action": np.zeros((n, ACT_DIM), dtype=np.float32),
        "behavior_action": np.zeros((n, ACT_DIM), dtype=np.float32),
        "action_applied": np.zeros((n, ACT_DIM), dtype=np.float32),
        "done": done,
        "episode_ends": np.asarray([4, 8], dtype=np.int64),
        "episode_id": np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64),
        "episode_modes": np.asarray(["circle", "sinusoidal"], dtype="U32"),
        "episode_outcomes": np.asarray(["hit", "timeout"], dtype="U32"),
        "policy_action_mask": mask,
        "transition_policy_mask": mask.copy(),
        "recurrent_reset": reset,
        "recurrent_reset_reason": reason,
        "action_source": source,
        "behavior_source": np.where(mask > 0.5, "teacher", "state_machine_override").astype("U32"),
        "episode_seeds": np.asarray([123, 124], dtype=np.int64),
        "transition_episode_seed": np.asarray([123, 123, 123, 123, 124, 124, 124, 124], dtype=np.int64),
        "feature_version": np.asarray(FEATURE_VERSION, dtype=np.int64),
        "feature_names": np.asarray(FEATURE_NAMES, dtype="U64"),
        "dataset_schema_version": np.asarray(DATASET_SCHEMA_VERSION, dtype=np.int64),
        "recurrent_reset_contract_version": np.asarray(RECURRENT_RESET_CONTRACT_VERSION, dtype=np.int64),
        "camera_signature": camera_signature(cfg),
        "camera_frame": np.asarray(CAMERA_FRAME),
        "camera_to_body": np.asarray(R_C2B, dtype=np.float64),
        "action_contract_version": np.asarray(ACTION_CONTRACT_VERSION, dtype=np.int64),
        "action_contract": np.asarray(ACTION_CONTRACT),
        "yaw_delta_max_rad": np.asarray(YAW_DELTA_MAX_RAD, dtype=np.float32),
        "dataset_kind": np.asarray("svpn_ttc_teacher"),
        "collection_mode": np.asarray("mixed"),
        "seed": np.asarray(123, dtype=np.int64),
        "state_machine_coast_steps": np.asarray(cfg.loss.coast_steps, dtype=np.int64),
        "state_machine_lost_steps": np.asarray(cfg.loss.lost_steps, dtype=np.int64),
    }


def test_v4_dataset_contract_requires_explicit_mask_reset_and_source():
    cfg = load_config()
    data = _synthetic_dataset(cfg)
    checked = validate_dataset(data, cfg)
    assert len(checked["obs"]) == 8
    assert checked["recurrent_reset"].sum() == 4
    assert checked["policy_action_mask"].sum() == 6


def test_v4_dataset_rejects_schema3_and_mask_misalignment():
    cfg = load_config()
    data = _synthetic_dataset(cfg)
    data["dataset_schema_version"] = np.asarray(3, dtype=np.int64)
    with pytest.raises(ValueError, match="dataset_schema_version"):
        validate_dataset(data, cfg)

    data = _synthetic_dataset(cfg)
    data["policy_action_mask"][0] = 0.0
    with pytest.raises(ValueError, match="policy_action_mask disagrees"):
        validate_dataset(data, cfg)

    data = _synthetic_dataset(cfg)
    data["behavior_action"][0, 0] = 0.25
    with pytest.raises(ValueError, match="action_applied differs"):
        validate_dataset(data, cfg)


def test_bc_segments_replay_from_latest_reset_not_episode_start():
    ends = np.asarray([8], dtype=np.int64)
    resets = np.asarray([1, 0, 0, 1, 0, 0, 0, 1], dtype=np.float32)
    segments = make_segments(ends, 3, resets)
    assert segments == [
        (0, 3, 0, 0),
        (3, 6, 0, 3),
        (6, 8, 0, 3),
    ]


def test_context_replay_with_internal_resets_matches_single_pass():
    cfg = load_config()
    actor = ActorCritic(cfg.model).actor.eval()
    torch.manual_seed(31)
    obs = torch.randn(1, 9, OBS_DIM)
    reset = torch.tensor([[1, 0, 0, 1, 0, 0, 1, 0, 0]], dtype=torch.float32)
    full_raw, _ = actor.forward_sequence(obs, actor.initial_hidden(1), reset)

    prefix_len = 6
    prefix_reset = reset[:, :prefix_len]
    h_prefix = actor.encode_context(
        obs[:, :prefix_len], torch.tensor([prefix_len]), prefix_reset)
    suffix_raw, _ = actor.forward_sequence(
        obs[:, prefix_len:], h_prefix, reset[:, prefix_len:])
    assert torch.allclose(full_raw[:, prefix_len:], suffix_raw, atol=1e-6)


def test_environment_emits_reset_at_ros_track_lost_entry_and_reacquisition():
    env = SVPNTTCInterceptEnv(load_config(), seed=4)
    env.reset()
    env.lost_count = int(env.cfg.loss.lost_steps) - 1
    env._detect = lambda: (None, None)
    env._observe()
    assert env.lost_count == 90
    assert env._last_recurrent_reset is True
    assert env._last_recurrent_reset_reason == "track_lost_entry"

    det = (500, 700, 40, 30)
    from guidance_rl.svpn_ttc import BoxMeasurement
    box = BoxMeasurement(env.t, 40.0, 30.0, 1.0, True, False)
    env._detect = lambda: (det, box)
    env._observe()
    assert env._last_recurrent_reset is True
    assert env._last_recurrent_reset_reason == "reacquired"


def test_v4_checkpoint_without_reset_contract_is_rejected():
    cfg = load_config()
    ckpt = {
        "feature_version": FEATURE_VERSION,
        "camera_frame": CAMERA_FRAME,
        "camera_signature": camera_signature(cfg).tolist(),
        "camera_to_body": R_C2B.tolist(),
        "feature_names": FEATURE_NAMES,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT,
        "yaw_delta_max_rad": YAW_DELTA_MAX_RAD,
    }
    with pytest.raises(ValueError, match="recurrent_reset_contract_version"):
        validate_checkpoint_contract(ckpt)


def test_schema6_rejects_episode_seed_misalignment_and_overlap():
    from guidance_rl.data_contract import assert_disjoint_episode_seeds
    cfg = load_config()
    data = _synthetic_dataset(cfg)
    checked = validate_dataset(data, cfg)
    other = dict(checked)
    other["episode_seeds"] = np.asarray([124, 125], dtype=np.int64)
    with pytest.raises(ValueError, match="seed overlap"):
        assert_disjoint_episode_seeds(checked, other)

    bad = _synthetic_dataset(cfg)
    bad["transition_episode_seed"][0] = 999
    with pytest.raises(ValueError, match="transition_episode_seed"):
        validate_dataset(bad, cfg)


def test_behavior_source_must_match_action_ownership():
    cfg = load_config()
    data = _synthetic_dataset(cfg)
    data["behavior_source"][0] = "state_machine_override"
    with pytest.raises(ValueError, match="Actor-owned frames"):
        validate_dataset(data, cfg)
