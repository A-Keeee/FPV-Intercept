#!/usr/bin/env python3
"""Exercise fixed position commands on PX4 SITL instance 1 and record its response."""

import argparse
import csv
import math
import os
from pathlib import Path
import statistics
import time

import rclpy
from px4_msgs.msg import (
    OffboardControlMode, TrajectorySetpoint, VehicleAttitude, VehicleCommand,
    VehicleCommandAck, VehicleLandDetected, VehicleLocalPosition, VehicleStatus,
)
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


class FlightCheck(Node):
    def __init__(self, real_time_factor):
        super().__init__("sitl_fixed_position_check")
        self.mode = self.create_publisher(OffboardControlMode, "/px4_1/fmu/in/offboard_control_mode", 10)
        self.setpoint = self.create_publisher(TrajectorySetpoint, "/px4_1/fmu/in/trajectory_setpoint", 10)
        self.command = self.create_publisher(VehicleCommand, "/px4_1/fmu/in/vehicle_command", 10)
        self.data = {}
        messages = (
            ("vehicle_local_position", VehicleLocalPosition),
            ("vehicle_status_v1", VehicleStatus),
            ("vehicle_land_detected", VehicleLandDetected),
            ("vehicle_attitude", VehicleAttitude),
            ("vehicle_command_ack", VehicleCommandAck),
        )
        for name, msg in messages:
            self.create_subscription(msg, f"/px4_1/fmu/out/{name}",
                                     lambda sample, key=name: self.receive(key, sample),
                                     qos_profile_sensor_data)
        self.started = time.monotonic()
        self.real_time_factor = real_time_factor
        self.rows = []

    def receive(self, key, sample):
        self.data[key] = sample
        if key == "vehicle_command_ack":
            print(f"PX4 command {sample.command} acknowledged with result {sample.result}", flush=True)

    def timestamp(self):
        return self.get_clock().now().nanoseconds // 1000

    def send_command(self, command, param1=0.0, param2=0.0):
        self.command.publish(VehicleCommand(
            timestamp=self.timestamp(), command=command, param1=param1, param2=param2,
            target_system=2, target_component=1, source_system=255, source_component=190,
            from_external=True,
        ))

    def spin_until(self, condition, timeout, failure):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() >= deadline:
                raise RuntimeError(failure)
            rclpy.spin_once(self, timeout_sec=0.1)

    def stream(self, phase, xyz, duration, stop_when=None):
        if not self.rows or self.rows[-1][0] != phase:
            print(phase, flush=True)
        until = time.monotonic() + duration / self.real_time_factor
        while time.monotonic() < until:
            if xyz is not None:
                now = self.timestamp()
                self.mode.publish(OffboardControlMode(timestamp=now, position=True))
                self.setpoint.publish(TrajectorySetpoint(
                    timestamp=now, position=list(xyz), velocity=[math.nan] * 3,
                    acceleration=[math.nan] * 3, jerk=[math.nan] * 3,
                    yaw=self.yaw, yawspeed=math.nan,
                ))
            tick = time.monotonic() + 0.05
            while time.monotonic() < tick:
                rclpy.spin_once(self, timeout_sec=max(0, tick - time.monotonic()))
            position = self.data["vehicle_local_position"]
            _, qx, qy, _ = self.data["vehicle_attitude"].q
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2 * (qx*qx + qy*qy)))))
            self.rows.append((phase, time.monotonic() - self.started, position.x,
                              position.y, position.z, tilt))
            if stop_when is not None and stop_when():
                return True
        return False

    def run(self):
        self.spin_until(lambda: all(key in self.data for key in (
            "vehicle_local_position", "vehicle_status_v1", "vehicle_land_detected", "vehicle_attitude")),
            20, "PX4 telemetry unavailable")
        self.spin_until(lambda: self.data["vehicle_local_position"].xy_valid
                        and self.data["vehicle_local_position"].z_valid,
                        40, "PX4 did not report local position and readiness")
        if not self.data["vehicle_land_detected"].landed:
            raise RuntimeError("PX4 SITL must start on the ground")
        position = self.data["vehicle_local_position"]
        x, y, z = position.x, position.y, position.z
        self.yaw = position.heading
        goal = (x, y, z - 1.0)
        try:
            self.stream("warmup", goal, 2)
            self.send_command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            offboard = self.stream("offboard", goal, 4, lambda: self.data["vehicle_status_v1"].nav_state
                                   == VehicleStatus.NAVIGATION_STATE_OFFBOARD)
            if not offboard:
                raise RuntimeError("PX4 did not enter Offboard")
            self.send_command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            armed = self.stream("arm", goal, 8, lambda: self.data["vehicle_status_v1"].arming_state
                                == VehicleStatus.ARMING_STATE_ARMED)
            if not armed:
                raise RuntimeError("PX4 refused to arm")
            self.stream("takeoff", goal, 8)
            self.stream("hover", goal, 10)
            # Small setpoint increments enforce a 0.25 m/s reference.
            for step in range(1, 21):
                self.stream("translate", (x + step * 0.05, y, goal[2]), 0.2)
            self.stream("translated_hold", (x + 1.0, y, goal[2]), 5)
            settled = [row for row in self.rows if row[0] == "translated_hold"][-20:]
            hover = [row for row in self.rows if row[0] == "hover"]
            altitude_error = statistics.mean(abs(row[4] - goal[2]) for row in hover)
            travel = statistics.mean(row[2] for row in settled) - x
            print(f"Hover mean absolute height error: {altitude_error:.3f} m", flush=True)
            print(f"Settled horizontal travel: {travel:.3f} m", flush=True)
            print(f"Hover mean tilt: {statistics.mean(row[5] for row in hover):.2f} deg", flush=True)
            if altitude_error > 0.25 or abs(travel - 1.0) > 0.25:
                raise RuntimeError("Hover or horizontal travel exceeded tolerance")
        finally:
            status = self.data["vehicle_status_v1"]
            if status.arming_state == VehicleStatus.ARMING_STATE_ARMED:
                self.send_command(VehicleCommand.VEHICLE_CMD_NAV_LAND)
                landed = self.stream("land", None, 25,
                                     lambda: self.data["vehicle_land_detected"].landed
                                     and self.data["vehicle_status_v1"].arming_state
                                     != VehicleStatus.ARMING_STATE_ARMED)
                if not landed:
                    raise RuntimeError("Landing and disarming did not finish in time")
                print("Landed and disarmed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--real-time-factor", type=float, default=1.0,
                        help="Gazebo rate used to turn the phase durations into wall time")
    args = parser.parse_args()
    if not 0 < args.real_time_factor <= 1:
        parser.error("--real-time-factor must be in (0, 1]")
    if os.environ.get("ROS_DOMAIN_ID") != "42" or not os.environ.get("GZ_PARTITION", "").startswith("fpv-quad-sim-"):
        raise SystemExit("Source the local SITL session environment first.")
    rclpy.init()
    node = FlightCheck(args.real_time_factor)
    try:
        node.run()
    finally:
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("phase", "elapsed_s", "north_m", "east_m", "down_m", "tilt_deg"))
            writer.writerows(node.rows)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
