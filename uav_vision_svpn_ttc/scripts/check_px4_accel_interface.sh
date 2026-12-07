#!/usr/bin/env bash
set -euo pipefail

PX4_MSGS_ROOT="${1:-$(pwd)/px4_msgs}"
OCM="${PX4_MSGS_ROOT}/msg/OffboardControlMode.msg"
TS="${PX4_MSGS_ROOT}/msg/TrajectorySetpoint.msg"

for file in "$OCM" "$TS"; do
  if [[ ! -f "$file" ]]; then
    echo "[FAIL] Missing PX4 message file: $file" >&2
    echo "Pass the px4_msgs source directory as argument 1." >&2
    exit 2
  fi
done

if ! grep -Eq '^bool[[:space:]]+acceleration([[:space:]]|$)' "$OCM"; then
  echo "[FAIL] OffboardControlMode.msg has no bool acceleration field" >&2
  exit 1
fi
if ! grep -Eq '^(float32|float64)\[3\][[:space:]]+acceleration([[:space:]]|$)' "$TS"; then
  echo "[FAIL] TrajectorySetpoint.msg has no 3-axis acceleration field" >&2
  exit 1
fi

echo "[OK] px4_msgs exposes OffboardControlMode.acceleration and TrajectorySetpoint.acceleration"
echo "[INFO] Ensure this px4_msgs revision matches the running PX4 firmware revision."
