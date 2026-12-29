#!/usr/bin/env python3
"""Stage the unmodified mechanical export with local SITL sensor and actuator templates."""

import argparse
from copy import deepcopy
import math
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET


def add(parent, tag, value=None, **attrs):
    child = ET.SubElement(parent, tag, attrs)
    if value is not None:
        child.text = str(value)
    return child


def pose(parent, values, **attrs):
    return add(parent, "pose", " ".join(map(str, values)), **attrs)


def upright_cad(vector):
    # A half turn about +X keeps the lens facing forward and puts the nose up.
    x, y, z = vector
    return x, -y, -z


def urdf_pose(parent, origin, *, rotate_parent=False, rotate_child=False, **attrs):
    position = tuple(map(float, origin.get("xyz").split()))
    roll, pitch, yaw = map(float, origin.get("rpy").split())
    if rotate_parent:
        position = upright_cad(position)
        roll, pitch, yaw = roll + math.pi, -pitch, -yaw
    if rotate_child:
        roll += math.pi
    return pose(parent, (*position, math.remainder(roll, math.tau), pitch, yaw), **attrs)


def model_xyz(point, origin):
    """Apply the joint's fixed CAD transform at zero joint angle."""
    x, y, z = point
    roll, pitch, yaw = map(float, origin.get("rpy").split())
    y, z = y * math.cos(roll) - z * math.sin(roll), y * math.sin(roll) + z * math.cos(roll)
    x, z = x * math.cos(pitch) + z * math.sin(pitch), -x * math.sin(pitch) + z * math.cos(pitch)
    x, y = x * math.cos(yaw) - y * math.sin(yaw), x * math.sin(yaw) + y * math.cos(yaw)
    return tuple(coord + offset for coord, offset in zip((x, y, z), map(float, origin.get("xyz").split())))


def box_collision(link, name, center, size):
    collision = add(link, "collision", name=name)
    pose(collision, (*center, 0, 0, 0))
    add(add(add(collision, "geometry"), "box"), "size", " ".join(map(str, size)))


def plugin(model, filename, name):
    return add(model, "plugin", filename=filename, name=f"gz::sim::systems::{name}")


def write_xml(path, root):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def generate(source, px4_models, model_dir, airframe_dir, camera_update_rate=30):
    export = ET.parse(source / "urdf/roc_fpv_urdf.urdf").getroot()
    assembly = {item.attrib["name"]: item for item in export.findall("link")}
    joints = export.findall("joint")
    child_origins = {j.find("child").get("link"): j.find("origin") for j in joints}

    model_dir.mkdir(parents=True, exist_ok=False)
    mesh_dir = model_dir / "meshes"
    mesh_dir.mkdir()
    root = ET.Element("sdf", version="1.9")
    model = add(root, "model", name="roc_fpv")
    add(model, "self_collide", "false")
    links = {}
    # The gimbal frame follows CAD. The base and motor plugin frames use FLU.
    flu_links = set(assembly) - {"gamble_Link"}
    mass_total = 0.0
    mass_moments = [0.0, 0.0, 0.0]
    for name, original in assembly.items():
        link = links[name] = add(model, "link", name=name)
        if name in child_origins:
            urdf_pose(link, child_origins[name], rotate_parent=True,
                      rotate_child=name in flu_links, relative_to="base_link")
        original_inertial = original.find("inertial")
        inertial = add(link, "inertial")
        urdf_pose(inertial, original_inertial.find("origin"), rotate_parent=name in flu_links)
        mass = original_inertial.find("mass").get("value")
        add(inertial, "mass", mass)
        center = tuple(map(float, original_inertial.find("origin").get("xyz").split()))
        if name in child_origins:
            center = model_xyz(center, child_origins[name])
        mass_total += float(mass)
        for index, coordinate in enumerate(center):
            mass_moments[index] += float(mass) * coordinate
        tensor = add(inertial, "inertia")
        for component, value in original_inertial.find("inertia").attrib.items():
            add(tensor, component, value)

        original_visual = original.find("visual")
        mesh_name = Path(original_visual.find("geometry/mesh").get("filename")).name
        shutil.copyfile(source / "meshes" / mesh_name, mesh_dir / mesh_name)
        visual = add(link, "visual", name=f"{name}_visual")
        urdf_pose(visual, original_visual.find("origin"), rotate_parent=name in flu_links)
        add(add(add(visual, "geometry"), "mesh"), "uri", f"model://roc_fpv/meshes/{mesh_name}")

    # These boxes are symmetric about their axes. A half turn changes their centers only.
    body = links["base_link"]
    box_collision(body, "tail_body", (0, 0, 0.1105), (0.102, 0.086, 0.22))
    box_collision(body, "left_right_arms", (0, 0, 0.172), (0.038, 0.249, 0.125))
    box_collision(body, "front_back_arms", (0, 0, 0.172), (0.249, 0.038, 0.125))
    box_collision(body, "nose_body", (0, 0, 0.339), (0.102, 0.085, 0.164))
    box_collision(body, "nose_tip", (-0.002, 0, 0.436), (0.043, 0.039, 0.020))
    box_collision(links["gamble_Link"], "gimbal_housing", (0.021, -0.013, -0.023),
                  (0.062, 0.037, 0.064))
    for name in links:
        if name.startswith("propeller"):
            collision = add(links[name], "collision", name="propeller_disk")
            pose(collision, (0, 0, 0.00375, 0, 0, 0))
            cylinder = add(add(collision, "geometry"), "cylinder")
            add(cylinder, "radius", 0.089)
            add(cylinder, "length", 0.0075)

    for original in joints:
        is_continuous = original.get("type") == "continuous"
        joint = add(model, "joint", name=original.get("name"), type="revolute")
        add(joint, "parent", original.find("parent").get("link"))
        add(joint, "child", original.find("child").get("link"))
        axis = add(joint, "axis")
        add(axis, "xyz", original.find("axis").get("xyz"))
        limit = add(axis, "limit")
        if is_continuous:
            add(limit, "lower", "-inf")
            add(limit, "upper", "inf")
        else:
            for key, value in original.find("limit").attrib.items():
                add(limit, key, value)
            add(add(axis, "dynamics"), "damping", 0.010)

    center = upright_cad(moment / mass_total for moment in mass_moments)
    base_template = ET.parse(px4_models / "x500_base/model.sdf")
    for original_sensor in base_template.findall("model/link[@name='base_link']/sensor"):
        sensor = deepcopy(original_sensor)
        if sensor.get("type") == "imu":
            pose(sensor, (*center, 0, 0, 0))
        body.append(sensor)

    # The gimbal's CAD frame is rolled 180 degrees. This gives the installed
    # sensor a +90 degree roll in FLU and preserves its native sensor raster.
    sensor = add(links["gamble_Link"], "sensor", name="MV_CB016_10UC_S", type="camera")
    pose(sensor, (0.052, -0.013, -0.029, -math.pi / 2, 0, 0))
    add(sensor, "topic", "/roc_fpv/camera/image_raw")
    add(sensor, "always_on", "true")
    # Gazebo camera update rate. V5.2 uses 30 Hz; V5.3 SITL uses 60 Hz so the
    # sim camera matches ARD-MAV's 60 Hz result stream (no intrinsics change).
    add(sensor, "update_rate", camera_update_rate)
    camera = add(sensor, "camera")
    add(camera, "camera_info_topic", "/roc_fpv/camera/camera_info_raw")
    add(camera, "optical_frame_id", "roc_fpv_camera_raw_optical")
    # Convert the 6 mm lens focal length using the IMX273's 3.45 µm pixel pitch.
    focal_length_px = 6.0 / 0.00345
    add(camera, "horizontal_fov", 2 * math.atan(1440 / (2 * focal_length_px)))
    image = add(camera, "image")
    add(image, "width", 1440)
    add(image, "height", 1080)
    add(image, "format", "R8G8B8")
    intrinsics = add(add(camera, "lens"), "intrinsics")
    for name, value in dict(fx=focal_length_px, fy=focal_length_px, cx=719.5, cy=539.5, s=0).items():
        add(intrinsics, name, value)
    clipping = add(camera, "clip")
    add(clipping, "near", 0.1)
    add(clipping, "far", 100)

    gimbal = plugin(model, "gz-sim-joint-position-controller-system", "JointPositionController")
    # With the nose up, gravity loads the gimbal against its lower stop.
    # Use an effort servo with conservative torque and viscous damping.
    for name, value in dict(joint_name="gamble", p_gain=0.18, i_gain=1.2, d_gain=0.0,
                            i_min=-0.012, i_max=0.012, cmd_min=-0.020, cmd_max=0.020).items():
        add(gimbal, name, value)
    states = plugin(model, "gz-sim-joint-state-publisher-system", "JointStatePublisher")
    add(states, "topic", "/roc_fpv/joint_states")

    # Preserve the x500 actuator quadrants after the CAD lateral axis is flipped.
    # PX4 FRD reflects the lateral and vertical coordinates of the FLU model.
    motor_template = ET.parse(px4_models / "x500/model.sdf")
    motor_order = ("propeller2", "propeller3", "propeller1", "propeller4")
    rotor_parameters = []
    for index, name in enumerate(motor_order):
        motor = deepcopy(motor_template.findall("model/plugin")[index])
        motor.find("jointName").text = name
        motor.find("linkName").text = f"{name}_Link"
        model.append(motor)
        x, y, z = upright_cad(model_xyz((0.0, 0.0, 0.0), child_origins[f"{name}_Link"]))
        displacement = (x - center[0], center[1] - y, center[2] - z)
        for axis, offset in zip("XYZ", displacement):
            rotor_parameters.append(f"param set-default CA_ROTOR{index}_P{axis} {offset:.7f}")

    write_xml(model_dir / "model.sdf", root)
    config = ET.Element("model")
    add(config, "name", "roc_fpv")
    add(config, "version", "1.0")
    add(config, "sdf", "model.sdf", version="1.9")
    write_xml(model_dir / "model.config", config)

    airframe = airframe_dir / "4998_gz_roc_fpv"
    with airframe.open("x", encoding="utf-8") as output:
        output.write("#!/bin/sh\n# @name Gazebo roc_fpv (simulation)\n"
                     "PX4_SIM_MODEL=${PX4_SIM_MODEL:=roc_fpv}\n"
                     ". ${R}etc/init.d-posix/airframes/4001_gz_x500\n\n"
                     + "\n".join(rotor_parameters) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("urdf-dir", "px4-models", "model-dir", "airframe-dir"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument(
        "--camera-update-rate", type=int, default=30,
        help="Gazebo camera update rate in Hz (default 30, V5.2; V5.3 SITL uses 60)")
    args = parser.parse_args()
    if args.camera_update_rate <= 0:
        parser.error("--camera-update-rate must be positive")
    generate(args.urdf_dir, args.px4_models, args.model_dir, args.airframe_dir,
             args.camera_update_rate)


if __name__ == "__main__":
    main()
