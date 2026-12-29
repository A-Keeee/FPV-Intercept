"""V5.3.7 estimator auxiliary-data contract.

This file is deliberately separate from the schema-8 demonstration contract:
it records the deployable raw observations that a causal LOS-rate estimator
may consume, plus privileged labels for offline error measurement.  The
standard 26-D observation, action and dataset contracts are untouched.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


ESTIMATOR_AUX_VERSION = 1
OMEGA_SCALE = 2.0

# Raw deployable signals.  An estimator may consume these (together with the
# existing 26-D observation), but never the privileged label fields below.
INPUT_FIELDS = (
    "bbox_xywh",
    "bbox_valid",
    "bbox_truncated",
    "observation_time_s",
    "own_pos_ned",
    "own_vel_ned",
    "own_euler_rpy",
    "own_body_rates",
    "own_accel_ned",
)
LABEL_FIELDS = (
    "true_los_omega_ned",
    "true_target_pos_ned",
    "true_target_vel_ned",
)
ALIGNMENT_FIELDS = (
    "policy_action_mask",
    "episode_ends",
    "episode_seeds",
)
METADATA_FIELDS = (
    "estimator_aux_version",
    "dataset_sha256",
    "target_size_w_m",
    "target_size_h_m",
    "target_size_jitter",
    "pixel_noise_frac",
    "size_noise_frac",
    "pixel_noise_floor_px",
    "observation_rate_hz",
    "signal_names",
)
REQUIRED_FIELDS = set(INPUT_FIELDS) | set(LABEL_FIELDS) | set(ALIGNMENT_FIELDS) | set(METADATA_FIELDS)

# Exact names used by the model/training metadata.  Keep this list in sync
# with the aux fields; it is the only whitelist the estimator loaders accept.
ESTIMATOR_INPUT_SIGNALS = INPUT_FIELDS
FORBIDDEN_INPUT_SIGNALS = (
    "target_gps",
    "true_los_omega_ned",
    "true_target_pos_ned",
    "true_target_vel_ned",
    "episode_modes",
)


def euler_rates_to_body_rates(euler_rpy, euler_rates_rpy):
    """Convert ZYX Euler rates to body angular rates (p, q, r)."""
    rpy = np.asarray(euler_rpy, dtype=np.float64)
    rates = np.asarray(euler_rates_rpy, dtype=np.float64)
    if rpy.shape[-1] != 3 or rates.shape[-1] != 3:
        raise ValueError("Euler angles and rates must have trailing dimension 3")
    roll, pitch = rpy[..., 0], rpy[..., 1]
    droll, dpitch, dyaw = rates[..., 0], rates[..., 1], rates[..., 2]
    p = droll - dyaw * np.sin(pitch)
    q = dpitch * np.cos(roll) + dyaw * np.sin(roll) * np.cos(pitch)
    r = -dpitch * np.sin(roll) + dyaw * np.cos(roll) * np.cos(pitch)
    return np.stack([p, q, r], axis=-1)


def validate_estimator_aux(aux: dict, dataset: dict, *,
                           dataset_sha256: str | None = None) -> dict:
    """Validate an aux_estimator payload against its schema-8 dataset.

    The returned dictionary contains normalized numpy arrays.  The standard
    dataset contract is not modified; this validator is the only gate for the
    auxiliary file.
    """
    keys = set(aux.keys())
    missing = sorted(REQUIRED_FIELDS - keys)
    if missing:
        raise ValueError("Estimator auxiliary data is missing fields: " + ", ".join(missing))

    version = int(np.asarray(aux["estimator_aux_version"]).reshape(()).item())
    if version != ESTIMATOR_AUX_VERSION:
        raise ValueError(
            f"estimator_aux_version={version}; expected {ESTIMATOR_AUX_VERSION}")

    n = len(dataset["obs"])
    out = {}
    for key in INPUT_FIELDS:
        value = aux[key]
        if key in ("bbox_xywh",):
            arr = np.asarray(value, dtype=np.float32)
            if arr.shape != (n, 4):
                raise ValueError(f"{key} must have shape [N,4], got {arr.shape}")
        elif key in ("own_pos_ned", "own_vel_ned", "own_euler_rpy",
                     "own_body_rates", "own_accel_ned"):
            arr = np.asarray(value, dtype=np.float32)
            if arr.shape != (n, 3):
                raise ValueError(f"{key} must have shape [N,3], got {arr.shape}")
        else:
            arr = np.asarray(value, dtype=np.float32).reshape(-1)
            if arr.shape != (n,):
                raise ValueError(f"{key} must have shape [N], got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Estimator auxiliary field '{key}' contains NaN/Inf.")
        out[key] = arr

    out["policy_action_mask"] = np.asarray(
        aux["policy_action_mask"], dtype=np.float32).reshape(-1)
    if out["policy_action_mask"].shape != (n,):
        raise ValueError("policy_action_mask must have shape [N].")
    for key in ("bbox_valid", "bbox_truncated", "policy_action_mask"):
        arr = out[key]
        if np.any((arr < -1e-6) | (arr > 1.0 + 1e-6)) or np.any(np.abs(arr - np.round(arr)) > 1e-6):
            raise ValueError(f"{key} must contain binary 0/1 values.")

    if not np.array_equal(out["policy_action_mask"], dataset["policy_action_mask"]):
        raise ValueError("Estimator auxiliary policy_action_mask does not match the dataset.")
    if not np.array_equal(out["bbox_valid"], out["policy_action_mask"]):
        raise ValueError("Estimator auxiliary bbox_valid does not match policy_action_mask.")
    if not np.array_equal(np.asarray(aux["episode_ends"], dtype=np.int64),
                          dataset["episode_ends"]):
        raise ValueError("Estimator auxiliary episode_ends do not match the dataset.")
    if not np.array_equal(np.asarray(aux["episode_seeds"], dtype=np.int64),
                          dataset["episode_seeds"]):
        raise ValueError("Estimator auxiliary episode_seeds do not match the dataset.")

    ends = np.asarray(aux["episode_ends"], dtype=np.int64)
    if ends.size == 0 or int(ends[-1]) != n or np.any(np.diff(ends) <= 0):
        raise ValueError("Estimator auxiliary episode_ends must end at N and be increasing.")

    for key in LABEL_FIELDS:
        label = np.asarray(aux[key], dtype=np.float32)
        if label.shape != (n, 3):
            raise ValueError(f"{key} must have shape [N,3], got {label.shape}")
        if not np.isfinite(label).all():
            raise ValueError(f"Estimator auxiliary label '{key}' contains NaN/Inf.")
        out[key] = label

    hash_value = str(np.asarray(aux["dataset_sha256"]).reshape(()).item())
    if dataset_sha256 is not None and hash_value != str(dataset_sha256):
        raise ValueError("Estimator auxiliary labels do not match the standard dataset hash.")

    # Metadata used by range/noise models and reproducibility audits.
    for key in ("target_size_w_m", "target_size_h_m", "target_size_jitter",
                "pixel_noise_frac", "size_noise_frac", "pixel_noise_floor_px",
                "observation_rate_hz"):
        value = float(np.asarray(aux[key]).reshape(()).item())
        if not math.isfinite(value):
            raise ValueError(f"Estimator auxiliary metadata '{key}' is not finite.")
        out[key] = value

    signals = list(np.asarray(aux["signal_names"]).astype(str).reshape(-1))
    out["signal_names"] = signals
    forbidden = sorted(set(signals) & set(FORBIDDEN_INPUT_SIGNALS))
    if forbidden:
        raise ValueError(f"Estimator input signals include forbidden privileged fields: {forbidden}")
    if set(signals) != set(INPUT_FIELDS):
        raise ValueError(
            "Estimator signal_names must exactly match the v1 deployable input fields")

    out["estimator_aux_version"] = version
    out["dataset_sha256"] = hash_value
    return out


def load_estimator_aux(path: str | Path, dataset: dict, *,
                       dataset_path: str | Path | None = None,
                       dataset_sha256_value: str | None = None) -> dict:
    """Load and validate an aux_estimator.npz file against a dataset."""
    with np.load(path, allow_pickle=False) as raw:
        aux = {k: np.asarray(raw[k]) for k in raw.files}
    if dataset_sha256_value is None and dataset_path is not None:
        from .data_contract import dataset_sha256 as _dataset_sha256
        dataset_sha256_value = _dataset_sha256(dataset_path)
    return validate_estimator_aux(
        aux, dataset, dataset_sha256=dataset_sha256_value)


__all__ = [
    "ESTIMATOR_AUX_VERSION", "OMEGA_SCALE", "INPUT_FIELDS", "LABEL_FIELDS",
    "ALIGNMENT_FIELDS", "METADATA_FIELDS", "REQUIRED_FIELDS",
    "ESTIMATOR_INPUT_SIGNALS", "FORBIDDEN_INPUT_SIGNALS",
    "euler_rates_to_body_rates", "validate_estimator_aux", "load_estimator_aux",
]
