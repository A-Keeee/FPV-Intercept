"""Strict V5.2 demonstration dataset, action and recurrent-reset contracts.

V5.2 uses feature_version=5 (26-D order unchanged; corrected camera geometry),
action_contract_version=2 (NED acceleration + relative yaw reference), and
reset contract 2. Dataset schema 8 additionally stores and validates the
camera-to-body matrix so the V5.1 90-degree-rolled geometry cannot be mixed in.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import numpy as np

from .features import (FEATURE_VERSION, FEATURE_NAMES, OBS_DIM, ACT_DIM, OBS_INDEX,
                       ACTION_CONTRACT_VERSION, ACTION_CONTRACT)
from .geometry import R_C2B

DATASET_SCHEMA_VERSION = 8
RECURRENT_RESET_CONTRACT_VERSION = 2
CAMERA_FRAME = "roc_fpv_camera_optical"
ACTION_SOURCE_TEACHER = "svpn_ttc"
ACTION_SOURCE_OVERRIDE = "state_machine_override"

REQUIRED_ARRAYS = (
    "obs", "action", "behavior_action", "action_applied", "done",
    "episode_ends", "episode_id", "episode_modes", "episode_outcomes",
    "policy_action_mask", "transition_policy_mask", "recurrent_reset",
    "recurrent_reset_reason", "action_source", "student_action", "behavior_source",
    "episode_seeds", "transition_episode_seed", "feature_version",
    "feature_names", "dataset_schema_version", "recurrent_reset_contract_version",
    "camera_signature", "camera_frame", "camera_to_body",
    "action_contract_version", "action_contract",
    "yaw_delta_max_rad", "dataset_kind", "collection_mode", "seed",
    "state_machine_coast_steps", "state_machine_lost_steps",
)


def camera_signature(cfg) -> np.ndarray:
    return np.asarray([
        cfg.camera.width, cfg.camera.height, cfg.camera.fx,
        cfg.camera.fy, cfg.camera.cx, cfg.camera.cy,
    ], dtype=np.float64)


def _scalar(data, key):
    value = np.asarray(data[key])
    if value.size != 1:
        raise ValueError(f"Dataset metadata '{key}' must be scalar; got shape={value.shape}.")
    return value.reshape(()).item()


def validate_dataset(data, cfg, *, require_teacher_labels=True) -> dict:
    """Validate and return normalized V5.2 schema-8 arrays; older schemas are rejected."""
    keys = set(data.files if hasattr(data, "files") else data.keys())
    missing = [k for k in REQUIRED_ARRAYS if k not in keys]
    if missing:
        raise ValueError(
            "V5.2 dataset is missing required fields: " + ", ".join(missing) +
            ". Recollect using guidance_rl.train.collect_bc_data or collect_dagger_data.")

    feature_version = int(_scalar(data, "feature_version"))
    if feature_version != FEATURE_VERSION:
        raise ValueError(f"feature_version={feature_version}; expected {FEATURE_VERSION}.")
    schema = int(_scalar(data, "dataset_schema_version"))
    if schema != DATASET_SCHEMA_VERSION:
        raise ValueError(
            f"dataset_schema_version={schema}; expected {DATASET_SCHEMA_VERSION}. "
            "Migrate V4 schema-5 data or recollect using the V5 collector.")
    reset_contract = int(_scalar(data, "recurrent_reset_contract_version"))
    if reset_contract != RECURRENT_RESET_CONTRACT_VERSION:
        raise ValueError(
            f"recurrent_reset_contract_version={reset_contract}; "
            f"expected {RECURRENT_RESET_CONTRACT_VERSION}.")
    if str(_scalar(data, "camera_frame")) != CAMERA_FRAME:
        raise ValueError(f"camera_frame must be {CAMERA_FRAME}.")
    actual_camera_to_body = np.asarray(data["camera_to_body"], dtype=np.float64)
    if actual_camera_to_body.shape != (3, 3) or not np.allclose(
            actual_camera_to_body, R_C2B, rtol=0.0, atol=1e-9):
        raise ValueError(
            "camera_to_body must be the upright portrait optical-to-FRD matrix "
            "[[0,0,1],[1,0,0],[0,1,0]]; V5.1 data used a 90-degree-rolled matrix and "
            "must be recollected with the V5.2 simulator.")
    action_contract_version = int(_scalar(data, "action_contract_version"))
    if action_contract_version != ACTION_CONTRACT_VERSION:
        raise ValueError(
            f"action_contract_version={action_contract_version}; expected {ACTION_CONTRACT_VERSION}.")
    if str(_scalar(data, "action_contract")) != ACTION_CONTRACT:
        raise ValueError(f"action_contract must be {ACTION_CONTRACT}.")
    yaw_delta_max_rad = float(_scalar(data, "yaw_delta_max_rad"))
    if not np.isfinite(yaw_delta_max_rad) or abs(yaw_delta_max_rad - np.pi) > 1e-6:
        raise ValueError("yaw_delta_max_rad must equal pi for V5.2.")
    dataset_kind = str(_scalar(data, "dataset_kind"))
    if dataset_kind not in ("svpn_ttc_teacher", "dagger_aggregate"):
        raise ValueError(f"Unsupported dataset_kind={dataset_kind!r}.")
    # V5.2 datasets (schema 8, 20 Hz) did not store the policy rate; default
    # them to 20 Hz. V5.3 datasets from the 50 Hz collector carry
    # policy_rate_hz=50 and cannot be mixed with a V5.2 config (or vice versa).
    policy_rate_hz = (float(_scalar(data, "policy_rate_hz"))
                      if "policy_rate_hz" in keys else 20.0)
    expected_rate_hz = 1.0 / float(cfg.dynamics.dt)
    if abs(policy_rate_hz - expected_rate_hz) > 1e-3:
        raise ValueError(
            f"Dataset policy_rate_hz={policy_rate_hz:g} does not match config "
            f"policy rate {expected_rate_hz:g} Hz; recollect data for this timing contract.")
    if int(_scalar(data, "state_machine_coast_steps")) != int(cfg.loss.coast_steps):
        raise ValueError("Dataset coast threshold does not match the current V5 config.")
    if int(_scalar(data, "state_machine_lost_steps")) != int(cfg.loss.lost_steps):
        raise ValueError("Dataset lost threshold does not match the current V5 config.")
    expected_camera = camera_signature(cfg)
    actual_camera = np.asarray(data["camera_signature"], dtype=np.float64).reshape(-1)
    if actual_camera.shape != (6,) or not np.allclose(
            actual_camera, expected_camera, rtol=0.0, atol=1e-3):
        raise ValueError(
            f"camera_signature={actual_camera.tolist()} does not match "
            f"configured roc_fpv_camera={expected_camera.tolist()}.")
    names = list(np.asarray(data["feature_names"]).astype(str))
    if names != FEATURE_NAMES:
        raise ValueError("feature_names do not match the 26-D observation contract.")

    arrays = {
        "obs": np.asarray(data["obs"], dtype=np.float32),
        "action": np.asarray(data["action"], dtype=np.float32),
        "behavior_action": np.asarray(data["behavior_action"], dtype=np.float32),
        "action_applied": np.asarray(data["action_applied"], dtype=np.float32),
        "done": np.asarray(data["done"], dtype=np.float32).reshape(-1),
        "episode_ends": np.asarray(data["episode_ends"], dtype=np.int64).reshape(-1),
        "episode_id": np.asarray(data["episode_id"], dtype=np.int64).reshape(-1),
        "episode_modes": np.asarray(data["episode_modes"]).astype(str).reshape(-1),
        "episode_outcomes": np.asarray(data["episode_outcomes"]).astype(str).reshape(-1),
        "policy_action_mask": np.asarray(data["policy_action_mask"], dtype=np.float32).reshape(-1),
        "transition_policy_mask": np.asarray(data["transition_policy_mask"], dtype=np.float32).reshape(-1),
        "recurrent_reset": np.asarray(data["recurrent_reset"], dtype=np.float32).reshape(-1),
        "recurrent_reset_reason": np.asarray(data["recurrent_reset_reason"]).astype(str).reshape(-1),
        "action_source": np.asarray(data["action_source"]).astype(str).reshape(-1),
        "student_action": np.asarray(data["student_action"], dtype=np.float32),
        "behavior_source": np.asarray(data["behavior_source"]).astype(str).reshape(-1),
        "episode_seeds": np.asarray(data["episode_seeds"], dtype=np.int64).reshape(-1),
        "transition_episode_seed": np.asarray(data["transition_episode_seed"], dtype=np.int64).reshape(-1),
    }
    obs = arrays["obs"]
    n = len(obs)
    if obs.shape != (n, OBS_DIM):
        raise ValueError(f"obs must have shape [N,{OBS_DIM}], got {obs.shape}.")
    for key in ("action", "behavior_action", "action_applied", "student_action"):
        if arrays[key].shape != (n, ACT_DIM):
            raise ValueError(f"{key} must have shape [N,{ACT_DIM}], got {arrays[key].shape}.")
    for key in ("done", "episode_id", "policy_action_mask", "transition_policy_mask",
                "recurrent_reset", "recurrent_reset_reason", "action_source",
                "behavior_source", "transition_episode_seed"):
        if arrays[key].shape != (n,):
            raise ValueError(f"{key} must have shape [N], got {arrays[key].shape}.")
    ends = arrays["episode_ends"]
    if n == 0 or ends.size == 0 or int(ends[-1]) != n or np.any(np.diff(ends) <= 0):
        raise ValueError("episode_ends must be strictly increasing and end at N transitions.")
    episode_count = len(ends)
    if arrays["episode_seeds"].shape != (episode_count,):
        raise ValueError("episode_seeds must contain one seed per episode.")
    if len(np.unique(arrays["episode_seeds"])) != episode_count:
        raise ValueError("episode_seeds must be unique; training/validation/DAgger seed overlap is forbidden.")
    if arrays["episode_modes"].shape != (episode_count,) or arrays["episode_outcomes"].shape != (episode_count,):
        raise ValueError("episode_modes and episode_outcomes must contain one entry per episode.")

    for key, value in arrays.items():
        if value.dtype.kind in "f" and not np.isfinite(value).all():
            raise ValueError(f"Dataset field '{key}' contains NaN/Inf.")
    for key in ("action", "behavior_action", "action_applied", "student_action"):
        if np.any(np.abs(arrays[key]) > 1.0001):
            raise ValueError(f"{key} contains values outside normalized [-1,1] action range.")

    for key in ("done", "policy_action_mask", "transition_policy_mask", "recurrent_reset"):
        v = arrays[key]
        if np.any((v < -1e-6) | (v > 1.0 + 1e-6)) or np.any(np.abs(v - np.round(v)) > 1e-6):
            raise ValueError(f"{key} must contain binary 0/1 values.")

    expected_mask = (obs[:, OBS_INDEX["detection_valid"]] > 0.5).astype(np.float32)
    if not np.array_equal(arrays["policy_action_mask"], expected_mask):
        bad = int(np.flatnonzero(arrays["policy_action_mask"] != expected_mask)[0])
        raise ValueError(
            f"policy_action_mask disagrees with detection_valid at transition {bad}; "
            "do not infer action ownership from a different frame.")
    if not np.array_equal(arrays["transition_policy_mask"], arrays["policy_action_mask"]):
        raise ValueError("transition_policy_mask does not match the action's observation policy mask.")
    actor_owned = expected_mask > 0.5
    if actor_owned.any() and not np.allclose(
            arrays["action_applied"][actor_owned],
            arrays["behavior_action"][actor_owned], rtol=0.0, atol=1e-5):
        raise ValueError(
            "action_applied differs from behavior_action on Actor-owned frames; "
            "the collector may have shifted transition metadata by one observation.")

    expected_source = np.where(expected_mask > 0.5,
                               ACTION_SOURCE_TEACHER, ACTION_SOURCE_OVERRIDE)
    if not np.array_equal(arrays["action_source"], expected_source):
        bad = int(np.flatnonzero(arrays["action_source"] != expected_source)[0])
        raise ValueError(f"action_source disagrees with policy ownership at transition {bad}.")
    allowed_behavior_sources = {"teacher", "student", "state_machine_override"}
    unknown_behavior_sources = sorted(set(arrays["behavior_source"].tolist()) - allowed_behavior_sources)
    if unknown_behavior_sources:
        raise ValueError(f"Unknown behavior_source values: {unknown_behavior_sources}.")
    invalid_behavior = ~actor_owned
    if np.any(arrays["behavior_source"][invalid_behavior] != "state_machine_override"):
        raise ValueError("Non-Actor-owned frames must use behavior_source=state_machine_override.")
    if np.any(~np.isin(arrays["behavior_source"][actor_owned], ["teacher", "student"])):
        raise ValueError("Actor-owned frames must record teacher or student behavior source.")
    if require_teacher_labels and not np.isfinite(arrays["action"]).all():
        raise ValueError("Teacher labels contain non-finite values.")

    starts = np.concatenate(([0], ends[:-1]))
    expected_done = np.zeros(n, dtype=np.float32)
    expected_episode_id = np.empty(n, dtype=np.int64)
    for episode, (start, end) in enumerate(zip(starts, ends)):
        start, end = int(start), int(end)
        expected_done[end - 1] = 1.0
        expected_episode_id[start:end] = episode
        expected_seed = int(arrays["episode_seeds"][episode])
        if np.any(arrays["transition_episode_seed"][start:end] != expected_seed):
            raise ValueError(f"transition_episode_seed does not match episode_seeds for episode {episode}.")
        if arrays["recurrent_reset"][start] < 0.5:
            raise ValueError(f"Episode {episode} does not reset GRU before its first observation.")
        if np.any(arrays["done"][start:end - 1] > 0.5):
            raise ValueError(f"Episode {episode} has a done marker before its final transition.")
        if arrays["done"][end - 1] < 0.5:
            raise ValueError(f"Episode {episode} is missing its terminal done marker.")
        for idx in range(start, end):
            reason = arrays["recurrent_reset_reason"][idx]
            reset = arrays["recurrent_reset"][idx] > 0.5
            if reset and reason not in ("episode_start", "reacquired", "track_lost_entry"):
                raise ValueError(f"Invalid reset reason '{reason}' at transition {idx}.")
            if not reset and reason != "none":
                raise ValueError(f"Transition {idx} has reset reason '{reason}' but reset flag is false.")
    if not np.array_equal(arrays["done"], expected_done):
        raise ValueError("done markers must occur exactly on each episode's final transition.")
    if not np.array_equal(arrays["episode_id"], expected_episode_id):
        raise ValueError("episode_id must be contiguous and agree with episode_ends.")

    arrays["feature_version"] = feature_version
    arrays["dataset_schema_version"] = schema
    arrays["recurrent_reset_contract_version"] = reset_contract
    arrays["camera_signature"] = actual_camera
    arrays["camera_frame"] = CAMERA_FRAME
    arrays["camera_to_body"] = actual_camera_to_body
    arrays["feature_names"] = names
    arrays["dataset_kind"] = dataset_kind
    arrays["policy_rate_hz"] = policy_rate_hz
    arrays["collection_mode"] = str(_scalar(data, "collection_mode"))
    arrays["seed"] = int(_scalar(data, "seed"))
    return arrays


def dataset_sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def assert_disjoint_episode_seeds(train_data, validation_data, *, label="train/validation"):
    """Raise when two datasets reuse any episode seed."""
    train_seeds = set(map(int, np.asarray(train_data["episode_seeds"]).reshape(-1)))
    validation_seeds = set(map(int, np.asarray(validation_data["episode_seeds"]).reshape(-1)))
    overlap = sorted(train_seeds.intersection(validation_seeds))
    if overlap:
        preview = overlap[:10]
        raise ValueError(
            f"{label} seed overlap: {len(overlap)} duplicate episode seeds; "
            f"examples={preview}. Collect with independent seed ranges.")
    return train_seeds, validation_seeds
