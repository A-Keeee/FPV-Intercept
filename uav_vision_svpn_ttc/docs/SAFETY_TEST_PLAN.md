# SVPN-TTC Direct Acceleration SITL Acceptance Plan

## Preflight interface checks

- Confirm exactly one node publishes `/px4_1/fmu/in/trajectory_setpoint`.
- Confirm PX4 and `px4_msgs` versions match and the messages contain `OffboardControlMode.acceleration` and `TrajectorySetpoint.acceleration`.
- Confirm `/px4_1/fmu/out/vehicle_odometry` and `/px4_1/fmu/out/vehicle_local_position` are live.
- Confirm `/camera_detect_result` timestamp advances and the image frame/intrinsics match the camera configuration.

## Acceleration-mode checks

During INTERCEPT:

- `OffboardControlMode.acceleration == true`.
- `position == false`, `velocity == false`.
- `TrajectorySetpoint.position` and `.velocity` are all NaN.
- `TrajectorySetpoint.acceleration` is finite and in NED order.
- Norm/XY/Z limits and jerk limiter are respected.
- The 25 original diagnostic fields on `/svpn_ttc_data` remain in their documented order; indices 25–27 contain the final acceleration sent to PX4.

## State-machine checks

1. TAKE_OFF: position setpoint mode remains active and altitude reaches standby altitude.
2. SEARCHING: acceleration mode active with bounded braking/zero-acceleration behavior.
3. INTERCEPT: TTC, navigation gain, FOV risk, and acceleration change consistently with the detection stream.
4. COAST: stale target guidance is not held indefinitely.
5. TRACK_LOST: acceleration braking and bounded yaw search are active.
6. REACQUIRED: observer state resets and new target observations initialize guidance again.
7. DONE: bounded acceleration braking is active.

## Flight safety

Perform these checks in SITL before bench testing. Before a real flight, independently verify PX4 failsafes, manual takeover, geofence, acceleration/tilt/thrust limits, and the aircraft's ability to track the acceleration setpoint. This package has not been flight-tested on the user's aircraft.
