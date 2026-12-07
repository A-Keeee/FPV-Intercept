"""Read the SAME files used by the installed ROS launch, without launching ROS.

Every ROS parameter has an explicit destination or is retained as provenance.
The original CSV path is never used as an output path by this simulator.
"""
from hashlib import sha256
from pathlib import Path
import math
import re
import xml.etree.ElementTree as ET

import yaml

CONTROL_KEYS = ("N_png", "kv", "kz", "speed_cmd", "d_gain", "k1_yaw", "k2_yaw", "k_ey",
                "max_vertical_correction", "max_vertical_speed", "max_accel_xy", "max_accel_z",
                "max_yaw_rate", "max_yaw_accel")
PARAMETER_MAP = {key: ("controller", key) for key in CONTROL_KEYS}
PARAMETER_MAP.update({key: ("observer", key) for key in
                      ("focal_length", "image_width", "image_height", "coast_thresh", "lost_thresh", "detection_timeout")})
PARAMETER_MAP["hit_radius"] = ("simulation", "hit_radius")
RECORDING_KEYS = ("record_csv", "csv_path")


def _period(text, timer):
    match = re.search(rf"{timer}\s*=\s*create_wall_timer\(\s*std::chrono::(microseconds|milliseconds)\((\d+)\)", text)
    if not match:
        raise ValueError(f"Cannot resolve {timer} from original C++ source")
    return int(match[2]) * (1e-6 if match[1] == "microseconds" else 1e-3)


def synchronize(config):
    root = Path(config["source"]["repository"]).expanduser().resolve()
    share = root / "install/uav_vision_png/share/uav_vision_png"
    if not (share / "launch/vision_png.launch.py").exists():
        share = root / "uav_vision_png"
    launch = share / "launch/vision_png.launch.py"
    launch_text = launch.read_text(encoding="utf-8")
    if "config/params.yaml" not in launch_text or "parameters=[LaunchConfiguration('params_file'), overrides]" not in launch_text:
        raise ValueError("Original launch changed; parameter resolution needs review before claiming parity")
    selected = config["source"]["params_file"]
    params_file = Path(selected).expanduser().resolve() if selected else share / "config/params.yaml"
    params = yaml.safe_load(params_file.read_text(encoding="utf-8"))["uav_vision_png"]["ros__parameters"]
    source = root / "uav_vision_png/src/vision_png_control.cpp"
    text = source.read_text(encoding="utf-8")
    declared = set(re.findall(r'this->declare_parameter\("([^"]+)"', text))
    if declared != set(params):
        raise ValueError(f"Expected complete launch YAML; missing={declared-set(params)}, extra={set(params)-declared}")
    covered = set(PARAMETER_MAP) | set(RECORDING_KEYS) | {"standby_altitude"}
    if covered != declared:
        raise ValueError(f"ROS parameter mapping needs review: {covered ^ declared}")
    for name, (section, key) in PARAMETER_MAP.items():
        if name in ("image_width", "image_height") and not config["source"]["sync_camera_resolution"]:
            continue
        config[section][key] = params[name]
    config["initial"]["self_position"][2] = params["standby_altitude"]
    config["simulation"]["dt"] = _period(text, "timer_control_")
    config["simulation"]["control_period"] = _period(text, "timer_control_")
    config["simulation"]["guidance_period"] = _period(text, "timer_png_")
    threshold = re.search(r'if \(std::abs\(diff_LOS_v\) > ([\d.]+) \|\| std::abs\(diff_LOS_z\) > ([\d.]+)\)', text)
    if not threshold or threshold[1] != threshold[2] or "std::max(-M_PI/4.0, std::min(M_PI/4.0, d_v_angle_v_))" not in text:
        raise ValueError("Original PNG threshold/elevation formula changed; port needs review")
    config["controller"]["los_threshold"] = float(threshold[1])
    config["controller"]["max_elevation"] = math.pi/4
    detector_path = root / "uav_ARD-MAV/config/params.yaml"
    detector = yaml.safe_load(detector_path.read_text(encoding="utf-8"))
    config["observer"]["publish_rate"] = detector["uav_ard_mav"]["ros__parameters"]["publish_rate"]
    model_root = Path.home() / "PX4-Autopilot/Tools/simulation/gz/models"
    sdf = model_root / "OakD-Lite/model.sdf"
    # SDF is only used to obtain source frame rate and drawing geometry.
    sensor = ET.parse(sdf).find(".//sensor[@name='IMX214']")
    config["observer"]["source_fps"] = float(sensor.findtext("update_rate"))
    for key, xml_key in (("near_clip", "near"), ("far_clip", "far")):
        config["observer"][key] = float(sensor.findtext(f"camera/clip/{xml_key}"))
    mount = ET.parse(model_root / "x500_depth/model.sdf").find(".//include[uri='model://OakD-Lite']/pose")
    pose = [float(x) for x in mount.text.split()]
    sensor_pose = [float(x) for x in sensor.findtext("pose").split()]
    offset_flu = [pose[i]+sensor_pose[i] for i in range(3)]
    config["observer"]["camera_offset_body"] = [offset_flu[0], -offset_flu[1], -offset_flu[2]]
    files = [launch, params_file, source, detector_path, sdf, model_root / "x500_depth/model.sdf",
             root / "uav_vision_png/include/uav_vision_png/setpoint_limiter.hpp"]
    config["_ros"] = {
        "parameters": params, "launch_file": str(launch.resolve()), "params_file": str(params_file.resolve()),
        "control_period": config["simulation"]["control_period"],
        "guidance_period": config["simulation"]["guidance_period"],
        "source_fps": config["observer"]["source_fps"], "publish_rate": config["observer"]["publish_rate"],
        "los_threshold": config["controller"]["los_threshold"],
        "max_elevation": config["controller"]["max_elevation"],
        "camera_offset_body": config["observer"]["camera_offset_body"].copy(),
        "near_clip": config["observer"]["near_clip"], "far_clip": config["observer"]["far_clip"],
        "files": {str(p.resolve()): sha256(p.read_bytes()).hexdigest() for p in files},
    }


def parameter_audit(config):
    ref = config.get("_ros")
    method = config["controller"].get("method", "png")
    if not ref:
        return {"identical": False, "controller_method": method,
                "reason": "No ROS source reference available", "differences": []}
    differences = []
    values = {}
    for name, (section, key) in PARAMETER_MAP.items():
        actual, expected = config[section][key], ref["parameters"][name]
        values[name] = {"launch": expected, "simulation": actual, "equal": actual == expected}
        if actual != expected:
            differences.append({"name": name, "launch": expected, "simulation": actual})
    for name, expected, actual in (
        ("standby_altitude", ref["parameters"]["standby_altitude"], config["initial"]["self_position"][2]),
        ("control_period", ref["control_period"], config["simulation"]["control_period"]),
        ("guidance_period", ref["guidance_period"], config["simulation"]["guidance_period"]),
        ("source_fps", ref["source_fps"], config["observer"]["source_fps"]),
        ("publish_rate", ref["publish_rate"], config["observer"]["publish_rate"]),
        ("los_threshold", ref["los_threshold"], config["controller"]["los_threshold"]),
        ("max_elevation", ref["max_elevation"], config["controller"]["max_elevation"]),
        ("camera_offset_body", ref["camera_offset_body"], config["observer"]["camera_offset_body"]),
        ("near_clip", ref["near_clip"], config["observer"]["near_clip"]),
        ("far_clip", ref["far_clip"], config["observer"]["far_clip"]),
    ):
        values[name] = {"launch": expected, "simulation": actual, "equal": actual == expected}
        if actual != expected:
            differences.append({"name": name, "launch": expected, "simulation": actual})
    if method != "png":
        values["controller_method"] = {"launch": "png", "simulation": method, "equal": False}
        differences.append({"name": "controller_method", "launch": "png", "simulation": method})
    return {"identical": not differences, "controller_method": method,
            "differences": differences, "values": values,
            "params_file": ref["params_file"], "launch_file": ref["launch_file"],
            "all_ros_parameters": ref["parameters"],
            "recording_only": {key: ref["parameters"][key] for key in RECORDING_KEYS},
            "note": "record_csv/csv_path retained as source metadata; simulator writes to its own output folder"}
