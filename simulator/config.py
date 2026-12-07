"""Configuration loading and strict validation, shared by CLI and Python API."""
from copy import deepcopy
from pathlib import Path
import math

import numpy as np
import yaml

METHODS = ("png", "isb_nmpc", "scale_aware_isb_nmpc", "svpn_ttc")

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_config(path=DEFAULT_CONFIG, overrides=()):
    with open(DEFAULT_CONFIG, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    patch = {}
    if Path(path).resolve() != DEFAULT_CONFIG:
        with open(path, encoding="utf-8") as stream:
            patch = yaml.safe_load(stream)
        if not isinstance(patch, dict):
            raise ValueError("Configuration must be a mapping")
        # Pre-ISB files must replay the original method, even after the default changes.
        if "method" not in patch.get("controller", {}):
            config["controller"]["method"] = "png"
        # Existing saved vector-based experiments retain their original meaning.
        old_target = patch.get("target", {})
        if "translation_frame" not in old_target and any(key in old_target for key in ("velocity", "acceleration")):
            old_target["translation_frame"] = "world_vector"
    if "source" in patch:
        merge(config["source"], patch["source"])
    parsed_overrides = []
    for override in overrides:
        key, sep, raw = override.partition("=")
        if not sep:
            raise ValueError(f"Override must be section.key=value: {override}")
        value = yaml.safe_load(raw)
        parsed_overrides.append((key, value))
        if key.startswith("source."):
            set_value(config, key, value)
    if config["source"]["sync"]:
        from .ros_source import synchronize
        synchronize(config)
    if patch:
        merge(config, patch)
    for key, value in parsed_overrides:
        set_value(config, key, value)
    validate(config)
    return config


def merge(base, patch):
    if not isinstance(patch, dict):
        raise ValueError("Configuration must be a mapping")
    for key, value in patch.items():
        if key == "_ros":
            if not base["source"]["sync"]:
                base[key] = value
            continue
        if key not in base:
            raise ValueError(f"Unknown configuration key: {key}")
        if isinstance(base[key], dict):
            merge(base[key], value)
        else:
            base[key] = value


def set_value(config, key, value):
    parts = key.split(".")
    if len(parts) not in (2, 3) or parts[0] not in config or parts[1] not in config[parts[0]]:
        raise ValueError(f"Unknown configuration key: {key}")
    if len(parts) == 3:
        vector = config[parts[0]][parts[1]]
        if not isinstance(vector, list) or not parts[2].isdigit() or int(parts[2]) >= len(vector):
            raise ValueError(f"Unknown vector component: {key}")
        vector[int(parts[2])] = value
    else:
        config[parts[0]][parts[1]] = value


def get_value(config, key):
    parts = key.split(".")
    value = config[parts[0]][parts[1]]
    return value[int(parts[2])] if len(parts) == 3 else value


def modified(config, key, value):
    result = deepcopy(config)
    set_value(result, key, value)
    validate(result)
    return result


def effective_plant(config):
    model = config["plant"]["model"]
    if model == "auto":
        return "quadrotor" if config["controller"]["method"] != "png" else "first_order"
    return model


def validate(c):
    from .targets import MODES

    for section, values in c.items():
        if section in ("source", "_ros"):
            continue
        for key, value in values.items():
            if section == "scale_sensor" and key == "shape":
                continue
            if section == "scale_sensor" and key == "apply_to_baseline":
                if not isinstance(value, bool):
                    raise ValueError("scale_sensor.apply_to_baseline must be boolean")
                continue
            if section == "scale_aware" and key.endswith("_enabled"):
                if not isinstance(value, bool):
                    raise ValueError(f"{section}.{key} must be boolean")
                continue
            if key not in ("mode", "model", "method", "stop_on_hit", "attitude_from_accel",
                           "self_position", "self_velocity", "position", "velocity", "acceleration", "camera_offset_body", "translation_frame"):
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise ValueError(f"{section}.{key} must be numeric")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not math.isfinite(value):
                    raise ValueError(f"{section}.{key} must be finite")
    positive = {
        "simulation": ("dt", "control_period", "guidance_period", "duration", "hit_radius"),
        "observer": ("focal_length", "image_width", "image_height", "source_fps", "publish_rate", "detection_timeout", "near_clip", "far_clip"),
        "controller": ("speed_cmd", "max_elevation", "max_vertical_speed", "max_accel_xy",
                       "max_accel_z", "max_yaw_rate", "max_yaw_accel"),
        "plant": ("velocity_tau", "yaw_tau", "max_accel_xy", "max_accel_z"),
        "target": ("radius", "omega", "zigzag_period", "random_interval", "random_speed_limit"),
        "visualization": ("fps", "speed", "target_size"),
    }
    for section, names in positive.items():
        for name in names:
            if not isinstance(c[section][name], (int, float)) or c[section][name] <= 0:
                raise ValueError(f"{section}.{name} must be positive")
    for section, names in {
        "controller": ("kv", "kz", "d_gain", "los_threshold", "max_vertical_correction"),
        "target": ("amplitude", "vertical_amplitude", "zigzag_speed", "random_accel_std"),
    }.items():
        for name in names:
            if c[section][name] < 0:
                raise ValueError(f"{section}.{name} must be nonnegative")
    s = c["simulation"]
    if not isinstance(s["seed"], int) or isinstance(s["seed"], bool) or s["seed"] < 0:
        raise ValueError("simulation.seed must be a nonnegative integer")
    if not isinstance(s["stop_on_hit"], bool) or not isinstance(c["plant"]["attitude_from_accel"], bool):
        raise ValueError("stop_on_hit and attitude_from_accel must be booleans")
    for name in ("control_period", "guidance_period", "duration"):
        ratio = s[name] / s["dt"]
        if not math.isclose(ratio, round(ratio), abs_tol=1e-8) or ratio < 1:
            raise ValueError(f"simulation.{name} must be an integer multiple of dt")
    if s["dt"] > 0.05:
        raise ValueError("dt must be <= 0.05 s (original setpoint limiter bound)")
    for key in ("sync", "sync_camera_resolution"):
        if not isinstance(c["source"][key], bool):
            raise ValueError(f"source.{key} must be boolean")
    if c["observer"]["far_clip"] <= c["observer"]["near_clip"]:
        raise ValueError("far_clip must be greater than near_clip")
    for name in ("coast_thresh", "lost_thresh"):
        if not isinstance(c["observer"][name], int) or c["observer"][name] < 1:
            raise ValueError(f"observer.{name} must be a positive integer")
    if c["observer"]["coast_thresh"] >= c["observer"]["lost_thresh"]:
        raise ValueError("coast_thresh must be smaller than lost_thresh")
    for section, name in (("initial", "self_position"), ("initial", "self_velocity"),
                          ("target", "position"), ("target", "velocity"), ("target", "acceleration"),
                          ("observer", "camera_offset_body")):
        v = np.asarray(c[section][name], dtype=float)
        if v.shape != (3,) or not np.all(np.isfinite(v)):
            raise ValueError(f"{section}.{name} must contain 3 finite NED values")
    if c["target"]["mode"] not in MODES:
        raise ValueError(f"target.mode must be one of {MODES}")
    if c["target"]["translation_frame"] not in ("initial_los_perpendicular", "world_vector"):
        raise ValueError("target.translation_frame must be initial_los_perpendicular or world_vector")
    if c["observer"]["mode"] not in ("ideal", "fov"):
        raise ValueError("observer.mode must be ideal or fov")
    if c["controller"]["method"] not in METHODS:
        raise ValueError(f"controller.method must be one of {METHODS}")
    if c["plant"]["model"] not in ("auto", "ideal", "first_order", "quadrotor"):
        raise ValueError("plant.model must be auto, ideal, first_order or quadrotor")
    if (effective_plant(c) == "quadrotor") != (c["controller"]["method"] != "png"):
        raise ValueError("ISB-NMPC requires quadrotor; PNG requires first_order or ideal. Use plant.model=auto to switch.")
    m = c["isb_nmpc"]
    for key, value in m.items():
        if key.startswith("Q_") or key in ("min_thrust", "min_intercept_speed", "intercept_speed",
                "max_initial_intercept_speed", "los_speed_schedule_kh", "los_speed_schedule_kv", "image_bound_margin"):
            if value < 0:
                raise ValueError(f"isb_nmpc.{key} must be nonnegative")
        elif value <= 0 and key not in ("max_invalid_retries", "max_zero_control_retries"):
            raise ValueError(f"isb_nmpc.{key} must be positive")
    for key in ("max_invalid_retries", "max_zero_control_retries"):
        if not isinstance(m[key], int) or isinstance(m[key], bool) or m[key] < 0:
            raise ValueError(f"isb_nmpc.{key} must be a nonnegative integer")
    if not 0 < m["max_roll_angle_deg"] < 90 or m["max_thrust"] <= m["min_thrust"]:
        raise ValueError("Invalid ISB-NMPC roll or thrust limits")
    if m["min_intercept_speed"] > m["intercept_speed"]:
        raise ValueError("ISB-NMPC minimum speed exceeds maximum closing speed")
    if m["nominal_target_range"] < m["min_solver_range"] or m["min_solver_range"] < 0.1:
        raise ValueError("ISB-NMPC requires nominal_target_range >= min_solver_range >= 0.1")
    if c["controller"]["method"] != "png":
        ratio = m["control_period"] / s["dt"]
        if ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-8):
            raise ValueError("isb_nmpc.control_period must be an integer multiple of dt")
        radius = min(c["observer"]["image_width"], c["observer"]["image_height"])/2/c["observer"]["focal_length"]
        if m["image_bound_margin"] >= radius:
            raise ValueError("ISB-NMPC image_bound_margin leaves no usable camera view")
    if not 0 < c["controller"]["max_elevation"] < math.pi / 2:
        raise ValueError("max_elevation must be between 0 and pi/2")

    box = c["scale_sensor"]
    scale = c["scale_aware"]
    if box["shape"] not in ("cuboid", "billboard"):
        raise ValueError("scale_sensor.shape must be cuboid or billboard")
    for key in ("target_width", "target_height", "target_depth"):
        if box[key] <= 0:
            raise ValueError(f"scale_sensor.{key} must be positive")
    for key in ("noise_std_px", "pixel_quantization"):
        if box[key] < 0:
            raise ValueError(f"scale_sensor.{key} must be nonnegative")
    for key in ("drop_probability", "confidence"):
        if not 0 <= box[key] <= 1:
            raise ValueError(f"scale_sensor.{key} must be in [0,1]")
    for key, value in scale.items():
        if not key.endswith("_enabled") and value <= 0:
            raise ValueError(f"scale_aware.{key} must be positive")
    if scale["tau_fast"] <= scale["tau_slow"]:
        raise ValueError("tau_fast must be greater than tau_slow")
    if scale["alpha_min"] > 1 or scale["confidence_min"] > 1 or scale["max_visual_weight_gain"] < 1:
        raise ValueError("Invalid scale confidence, alpha or weight gain")
    if not isinstance(scale["warmup_frames"], int) or isinstance(scale["warmup_frames"], bool):
        raise ValueError("warmup_frames must be a positive integer")
    if not 0 < scale["max_bearing_angle_deg"] < 90:
        raise ValueError("max_bearing_angle_deg must be in (0,90)")
    if c["controller"]["method"] == "scale_aware_isb_nmpc" and not math.isclose(m["control_period"], .05):
        raise ValueError("Scale-Aware ISB-NMPC requires the generated 0.05 s control period")

# Fourth method: visual-only SVPN-TTC parameter checks.
    s4 = c["svpn_ttc"]
    for key in (
        "nominal_forward_speed_mps", "cruise_acceleration_mps2",
        "drag_coefficient_s_inv", "max_total_acceleration_mps2",
        "max_lateral_acceleration_mps2", "navigation_gain_base",
        "navigation_gain_min", "navigation_gain_max", "ttc_gain_horizon_s",
        "ttc_speed_horizon_s", "min_cruise_factor", "los_filter_tau_s",
        "los_max_gap", "scale_window_s", "scale_gamma_min",
        "scale_shape_rate_sigma", "scale_log_residual_sigma",
        "scale_max_age", "scale_reset_gap", "ttc_max_s",
        "fov_prediction_horizon_s", "fov_margin_deg", "fov_warn_deg",
        "visibility_gain", "visibility_time_constant_s", "attitude_gain"
    ):
        if s4[key] <= 0:
            raise ValueError(f"svpn_ttc.{key} must be positive")
    if not (0 < s4["navigation_gain_min"] <= s4["navigation_gain_base"] <= s4["navigation_gain_max"]):
        raise ValueError("SVPN navigation gains must satisfy 0 < N_min <= N_base <= N_max")
    if not 0 < s4["min_cruise_factor"] <= 1:
        raise ValueError("svpn_ttc.min_cruise_factor must be in (0,1]")
    if not 0 <= s4["fov_throttle_gain"] <= 1:
        raise ValueError("svpn_ttc.fov_throttle_gain must be in [0,1]")
    if not 0 <= s4["scale_confidence_min"] <= 1:
        raise ValueError("svpn_ttc.scale_confidence_min must be in [0,1]")
    if not 0 <= s4["truncated_confidence_scale"] <= 1:
        raise ValueError("svpn_ttc.truncated_confidence_scale must be in [0,1]")
    if s4["fov_hard_deg"] >= s4["fov_warn_deg"]:
        raise ValueError("svpn_ttc.fov_hard_deg must be smaller than fov_warn_deg")
    if not isinstance(s4["scale_min_samples"], int) or s4["scale_min_samples"] < 3:
        raise ValueError("svpn_ttc.scale_min_samples must be an integer >= 3")
    expected_speed = s4["cruise_acceleration_mps2"] / s4["drag_coefficient_s_inv"]
    if not math.isclose(s4["nominal_forward_speed_mps"], expected_speed, rel_tol=0.05):
        raise ValueError("nominal_forward_speed must approximately equal cruise_acceleration / drag_coefficient")
