#!/usr/bin/env python3
"""Measure the ROS camera stream and exercise the simulated gimbal on the ground."""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

import numpy as np
from PIL import Image as Png
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64


def stamp(message):
    header = message.header.stamp
    return header.sec * 1_000_000_000 + header.nanosec


def rgb_pixels(frame):
    if frame.encoding != "rgb8":
        raise RuntimeError(f"Expected RGB8, received {frame.encoding}")
    rows = np.frombuffer(frame.data, dtype=np.uint8).reshape(frame.height, frame.step)
    return rows[:, :frame.width * 3].reshape(frame.height, frame.width, 3)


def marker_centers(pixels):
    centers = []
    red, green, blue = pixels.transpose(2, 0, 1).astype(np.int16)
    for primary, other in ((red, green), (green, red)):
        rows, cols = np.where((primary > 80) & (primary > other + 50) & (primary > blue + 50))
        if len(rows) < 20:
            raise RuntimeError("Missing directional marker in the camera image")
        centers.append((float(cols.mean()), float(rows.mean())))
    return centers


class CameraCheck(Node):
    def __init__(self, camera_node, camera_executor):
        super().__init__("sitl_camera_check")
        self.frame = None
        self.raw_frame = None
        self.info = None
        self.joint = None
        self.measure = False
        self.images = []
        self.infos = []
        self.velocities = deque(maxlen=2000)
        self.camera_node = camera_node
        self.camera_executor = camera_executor
        self.command = self.create_publisher(Float64, "/roc_fpv/gimbal/command", 10)
        camera_node.create_subscription(Image, "/camera/image", self.image, qos_profile_sensor_data)
        camera_node.create_subscription(CameraInfo, "/camera/camera_info", self.camera_info, qos_profile_sensor_data)
        self.create_subscription(JointState, "/roc_fpv/joint_states", self.joint_state, qos_profile_sensor_data)

    def image(self, sample):
        self.frame = sample
        if self.measure:
            self.images.append((stamp(sample), time.monotonic()))

    def raw_image(self, sample):
        self.raw_frame = sample

    def camera_info(self, sample):
        self.info = sample
        if self.measure:
            self.infos.append(stamp(sample))

    def joint_state(self, sample):
        if "gamble" in sample.name:
            index = sample.name.index("gamble")
            self.joint = sample.position[index]
            self.velocities.append(abs(sample.velocity[index]))

    def poll(self, seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            rclpy.spin_once(self, timeout_sec=0)
            self.camera_executor.spin_once(timeout_sec=0.01)

    def move(self, degrees):
        radians = math.radians(degrees)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            self.command.publish(Float64(data=radians))
            self.poll(0.15)
            if self.joint is not None and abs(self.joint - radians) < 0.015:
                self.poll(0.25)
                if abs(self.joint - radians) < 0.015:
                    return math.degrees(self.joint)
        raise RuntimeError(f"Gimbal did not settle at {degrees} degrees (actual: {self.joint})")

    def sample_rate(self, seconds):
        self.measure = True
        self.poll(seconds)
        self.measure = False
        if len(self.images) < 2 or len(self.infos) < 2:
            raise RuntimeError("No camera stream")
        first, last = self.images[0], self.images[-1]
        info_times = set(self.infos)
        image_times = {item[0] for item in self.images}
        if any(a[0] >= b[0] for a, b in zip(self.images, self.images[1:])):
            raise RuntimeError("Image timestamps are not strictly increasing")
        common_range = [value for value in info_times if first[0] <= value <= last[0]]
        if not common_range or not (image_times & info_times):
            raise RuntimeError("Image and CameraInfo have no common timestamps")
        return {
            "images": len(self.images),
            "camera_info_messages": len(self.infos),
            "images_per_wall_second": (len(self.images) - 1) / (last[1] - first[1]),
            "images_per_sim_second": (len(self.images) - 1) * 1e9 / (last[0] - first[0]),
            "metadata_stamps_without_image": sum(value not in image_times for value in common_range),
            "image_stamps_without_metadata": sum(
                value not in info_times for value in image_times if min(info_times) <= value <= max(info_times)
            ),
        }

    def check_camera(self, output_dir):
        if (self.frame.width, self.frame.height, self.frame.encoding) != (1080, 1440, "rgb8"):
            raise RuntimeError("Unexpected image dimensions or encoding")
        if (self.info.width, self.info.height) != (1080, 1440) or self.frame.header.frame_id != self.info.header.frame_id:
            raise RuntimeError("CameraInfo dimensions or frame do not match the image")
        expected = [1739.13043, 0, 539.5, 0, 1739.13043, 719.5, 0, 0, 1]
        if not np.allclose(self.info.k, expected, atol=1e-4) or any(self.info.d):
            raise RuntimeError("CameraInfo differs from the theoretical camera calibration")
        raw_sub = self.camera_node.create_subscription(
            Image, "/roc_fpv/camera/image_raw", self.raw_image, qos_profile_sensor_data)
        try:
            self.poll(1.0)
        finally:
            self.camera_node.destroy_subscription(raw_sub)
        if self.raw_frame is None or (self.raw_frame.width, self.raw_frame.height) != (1440, 1080):
            raise RuntimeError("Expected a 1440x1080 raw frame")
        raw = rgb_pixels(self.raw_frame)
        pixels = rgb_pixels(self.frame)
        Png.fromarray(raw).save(output_dir / "camera_raw.png")
        Png.fromarray(pixels).save(output_dir / "camera_rotation.png")
        raw_centers = marker_centers(raw)
        centers = marker_centers(pixels)
        predicted = [(raw.shape[0] - 1 - y, x) for x, y in raw_centers]
        if not np.allclose(predicted, centers, atol=2.0):
            raise RuntimeError(f"Output marker positions differ from the clockwise pixel transform: {centers}")
        if not (centers[0][0] < 530 < centers[1][0] and max(y for _, y in centers) < 690):
            raise RuntimeError(f"Portrait markers do not match the upright scene: {centers}")
        return raw_centers, centers


def marker_service(model_path):
    pose = subprocess.check_output(["gz", "model", "-m", "roc_fpv_1", "-p"], text=True, timeout=6)
    parts = re.findall(r"\[(-?[\d.]+) (-?[\d.]+) (-?[\d.]+)\]", pose)
    if len(parts) < 2:
        raise RuntimeError(f"Unable to read roc_fpv model pose: {pose}")
    x, y, z = map(float, parts[-2])
    roll, pitch, yaw = map(float, parts[-1])
    if max(abs(roll), abs(pitch)) > 0.05:
        raise RuntimeError("Directional markers require an upright model on the ground")
    model = ['<sdf version="1.9"><model name="roc_fpv_camera_check"><static>true</static>']
    model.append(f"<pose>{x} {y} {z} 0 0 {yaw}</pose>")
    for name, left, color in (("red", 0.40, "1 0 0 1"), ("green", -0.40, "0 1 0 1")):
        model.append(f'<link name="{name}"><pose>2 {left} 0.712 0 0 0</pose>'
                     f'<visual name="marker"><geometry><sphere><radius>0.09</radius></sphere></geometry>'
                     f'<material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>'
                     '</visual></link>')
    model.append("</model></sdf>")
    model_path.write_text("".join(model), encoding="utf-8")
    response = subprocess.check_output([
        "gz", "service", "-s", "/world/grass_world/create", "--reqtype", "gz.msgs.EntityFactory",
        "--reptype", "gz.msgs.Boolean", "--timeout", "5000",
        "--req", f'sdf_filename: "{model_path.resolve()}", allow_renaming: false',
    ], text=True, timeout=7)
    if "data: true" not in response:
        raise RuntimeError(f"Failed to spawn direction markers: {response}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    if os.environ.get("ROS_DOMAIN_ID") != "42" or not os.environ.get("GZ_PARTITION", "").startswith("fpv-quad-sim-"):
        raise SystemExit("Source the local SITL session environment first.")
    rclpy.init()
    camera_context = Context()
    rclpy.init(context=camera_context, domain_id=0)
    camera_node = Node("sitl_camera_stream_check", context=camera_context)
    camera_executor = SingleThreadedExecutor(context=camera_context)
    camera_executor.add_node(camera_node)
    node = CameraCheck(camera_node, camera_executor)
    try:
        node.poll(2)
        angles = {angle: node.move(angle) for angle in (0, 30, 60)}
        angles["return_to_zero"] = node.move(0)
        speed = max(node.velocities)
        marker_service(args.output_dir / "camera_markers.sdf")
        try:
            result = node.sample_rate(10)
            result["gimbal_angles_deg"] = angles
            result["gimbal_peak_rad_s"] = speed
            result["raw_marker_centers_xy"], result["marker_centers_xy"] = node.check_camera(args.output_dir)
        finally:
            subprocess.run([
                "gz", "service", "-s", "/world/grass_world/remove", "--reqtype", "gz.msgs.Entity",
                "--reptype", "gz.msgs.Boolean", "--timeout", "5000",
                "--req", 'name: "roc_fpv_camera_check", type: MODEL',
            ], check=True, timeout=7)
        report = json.dumps(result, indent=2)
        (args.output_dir / "camera.json").write_text(report + "\n", encoding="utf-8")
        print(report)
        if speed > 4.36332 + 0.02:
            raise RuntimeError(f"Measured gimbal velocity exceeded 4.36332 rad/s: {speed}")
    finally:
        camera_executor.shutdown()
        camera_node.destroy_node()
        camera_context.try_shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
