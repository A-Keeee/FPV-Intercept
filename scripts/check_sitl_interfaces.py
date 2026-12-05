#!/usr/bin/env python3
"""Record the live ROS 2 PX4 endpoints and compare them with an x500 baseline."""

import argparse
import json
from pathlib import Path
import time

import rclpy
from rclpy.context import Context
from rclpy.node import Node


def describe_endpoint(endpoint):
    qos = endpoint.qos_profile
    return {
        "type": endpoint.topic_type,
        "qos": {
            "reliability": qos.reliability.name,
            "durability": qos.durability.name,
            "liveliness": qos.liveliness.name,
            "history": qos.history.name,
            "depth": qos.depth,
            "deadline_ns": qos.deadline.nanoseconds,
            "lifespan_ns": qos.lifespan.nanoseconds,
            "lease_ns": qos.liveliness_lease_duration.nanoseconds,
        },
    }


def snapshot(node, camera_node):
    topics = dict(node.get_topic_names_and_types())
    result = {}
    for name in sorted(topics):
        if name.startswith(("/px4_1/fmu/in/", "/px4_2/fmu/in/")):
            endpoints = node.get_subscriptions_info_by_topic(name)
        elif name.startswith(("/px4_1/fmu/out/", "/px4_2/fmu/out/")):
            endpoints = node.get_publishers_info_by_topic(name)
        else:
            continue
        if endpoints:
            result[name] = sorted(map(describe_endpoint, endpoints), key=json.dumps)
    camera_publishers = camera_node.get_publishers_info_by_topic("/camera/image")
    if camera_publishers:
        result["/camera/image"] = sorted(map(describe_endpoint, camera_publishers), key=json.dumps)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    rclpy.init()
    camera_context = Context()
    rclpy.init(context=camera_context, domain_id=0)
    node = Node("sitl_interface_audit")
    camera_node = Node("sitl_camera_interface_audit", context=camera_context)
    inputs = [f"/px4_{instance}/fmu/in/" for instance in (1, 2)]
    outputs = [f"/px4_{instance}/fmu/out/" for instance in (1, 2)]
    wait_until = time.monotonic() + 30
    try:
        while True:
            rclpy.spin_once(node, timeout_sec=0.25)
            current = snapshot(node, camera_node)
            counts = [sum(topic.startswith(path) for topic in current) for path in inputs]
            publisher_counts = [sum(topic.startswith(path) for topic in current) for path in outputs]
            if min(counts) >= 27 and min(publisher_counts) >= 25 and "/camera/image" in current:
                break
            if time.monotonic() >= wait_until:
                raise SystemExit(
                    f"Timed out discovering endpoints. Input counts: {counts}, output counts: {publisher_counts}"
                )
        args.output.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        print(f"PX4 input endpoints per instance: {counts}. Snapshot: {args.output}")
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            differences = [key for key in sorted(baseline.keys() | current.keys())
                           if baseline.get(key) != current.get(key)]
            if differences:
                raise SystemExit(f"Endpoint differences: {', '.join(differences)}")
            print(f"All {len(current)} recorded topics match the baseline.")
    finally:
        camera_node.destroy_node()
        camera_context.try_shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
