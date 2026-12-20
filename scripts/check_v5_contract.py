#!/usr/bin/env python3
"""Static guard for the V5.2 Python/C++ observation and action contracts."""
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from guidance_rl.features import (FEATURE_VERSION, OBS_DIM, ACT_DIM, FEATURE_NAMES,
                                  ACTION_CONTRACT_VERSION, ACTION_CONTRACT)
from guidance_rl.data_contract import DATASET_SCHEMA_VERSION, REQUIRED_ARRAYS
from guidance_rl.geometry import R_C2B

cpp = (ROOT / "src/uav_rl_guidance/src/rl_guidance_v6_node.cpp").read_text(encoding="utf-8")
rl_header = (ROOT / "src/uav_rl_guidance/include/uav_rl_guidance/svpn_ttc_controller.hpp").read_text(encoding="utf-8")
svpn_header = (ROOT / "src/uav_vision_svpn_ttc/include/uav_vision_svpn_ttc_accel/svpn_ttc_controller.hpp").read_text(encoding="utf-8")
checks = {
    "dataset schema=8": DATASET_SCHEMA_VERSION == 8,
    "action contract version=2": ACTION_CONTRACT_VERSION == 2,
    "action contract name": ACTION_CONTRACT == "ned_acceleration_plus_relative_yaw_reference",
    "camera_to_body in dataset contract": "camera_to_body" in REQUIRED_ARRAYS,
    "seed provenance": {"episode_seeds", "transition_episode_seed"}.issubset(REQUIRED_ARRAYS),
    "behavior audit fields": {"student_action", "behavior_source"}.issubset(REQUIRED_ARRAYS),
    "feature_version=5": 'std::string(feature_version.get()) != "5"' in cpp,
    "dataset_schema_version=8": 'std::string(dataset_schema_version.get()) != "8"' in cpp,
    "action_contract_version=2": 'std::string(action_contract_version.get()) != "2"' in cpp,
    "action contract metadata": ACTION_CONTRACT in cpp,
    "obs_dim=26": 'std::string(obs_dim.get()) != "26"' in cpp,
    "action_dim=4": "action_shape[1] != 4" in cpp,
    "absolute yaw_ref to PX4": "msg.yaw = static_cast<float>(last_published_yaw_ref_)" in cpp,
    "yawspeed disabled": "msg.yawspeed = nan" in cpp,
    "observation yaw snapshot": "job.reference_yaw = yaw_" in cpp and "result.reference_yaw +" in cpp,
    "20 Hz policy / 200 Hz control": 'declare_parameter<double>("policy_update_hz", 20.0)' in cpp,
    "fresh-detection policy default": 'declare_parameter<bool>("repeat_latest_observation", false)' in cpp,
    "Python camera geometry upright": (
        np.allclose(R_C2B, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    ),
    "C++ RL camera geometry upright": (
        "r << 0.0, 0.0, 1.0," in rl_header and
        "1.0, 0.0, 0.0," in rl_header and
        "0.0, 1.0, 0.0;" in rl_header and
        "r << 0.0, 0.0, 1.0,\n         0.0, 1.0, 0.0,\n        -1.0, 0.0, 0.0;" not in rl_header
    ),
    "C++ SVPN camera geometry upright": (
        "r << 0.0, 0.0, 1.0," in svpn_header and
        "1.0, 0.0, 0.0," in svpn_header and
        "0.0, 1.0, 0.0;" in svpn_header and
        "r << 0.0, 0.0, 1.0,\n         0.0, 1.0, 0.0,\n        -1.0, 0.0, 0.0;" not in svpn_header
    ),
}
fn_start = cpp.find("std::array<float, 26> buildObservation(bool valid)")
fn_end = cpp.find("Eigen::Vector3d brakingAcceleration()", fn_start)
if fn_start < 0 or fn_end < 0:
    checks["C++ buildObservation function"] = False
else:
    body = cpp[fn_start:fn_end]
    assigned = {int(x) for x in re.findall(r"\bo\[(\d+)\]\s*=", body)}
    checks["C++ assigns all feature indices 0..25"] = set(range(OBS_DIM)).issubset(assigned)

checks["Python feature/camera contract"] = (
    FEATURE_VERSION == 5 and OBS_DIM == 26 and ACT_DIM == 4 and len(FEATURE_NAMES) == 26
)
for label, ok in checks.items():
    print(f"{'PASS' if ok else 'FAIL'}: {label}")
if not all(checks.values()):
    raise SystemExit(1)
