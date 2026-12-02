"""Fourth-algorithm simulation engine: SVPN-TTC.

This branch reuses the repository's quadrotor attitude/thrust integrator and
box sensor.  The guidance law itself never receives target truth or own
velocity.  Linear translational drag is added only in this branch to represent
the steady forward-flight operating point used by its nominal-speed model.
"""
from copy import deepcopy
import math

import numpy as np

from .engine import TRACE_COLUMNS, finish_result, segment_event
from .geometry import R_C2B, los_angles, observe, rotation
from .quadrotor import (
    BodyRateCommand, FRD_TO_FLU, GRAVITY, NED_TO_ENU, QuadrotorState,
    advance_quadrotor, matrix_quaternion, quaternion_matrix, unit_quaternion
)
from .scale_sensor import BoxSensor
from .svpn_ttc import SVPNTTCController
from .targets import Target


SVPN_COLUMNS = [
    "thrust_mps2", "bodyrate_x_radps", "bodyrate_y_radps", "bodyrate_z_radps",
    "los_rate_x_radps", "los_rate_y_radps", "los_rate_z_radps",
    "optical_ttc_s", "optical_ttc_valid", "optical_ttc_confidence",
    "gamma_w_s_inv", "gamma_h_s_inv", "navigation_gain",
    "nominal_closing_speed_mps", "pn_accel_mps2", "visibility_accel_mps2",
    "cruise_factor", "fov_margin_x_deg", "fov_margin_y_deg", "fov_risk",
    "fov_infeasible", "bbox_width_px", "bbox_height_px", "bbox_valid",
    "bbox_truncated", "bbox_full_visible", "guidance_accel_mps2"
]


def _unit(x):
    x = np.asarray(x, dtype=float)
    return x / max(float(np.linalg.norm(x)), 1e-12)


def _camera_ray_from_box(measurement, observer):
    cx = float(observer["image_width"]) * 0.5
    cy = float(observer["image_height"]) * 0.5
    fx = float(observer["focal_length"])
    fy = float(observer.get("focal_length_y", fx))
    ray = np.array([
        (float(measurement.u) - cx) / fx,
        (float(measurement.v) - cy) / fy,
        1.0
    ], dtype=float)
    return _unit(ray)


def acceleration_to_bodyrate_command(state, acceleration_ned, yaw_reference, limits):
    """Convert desired NED acceleration to thrust + FRD body-rate setpoint.

    This is a geometric attitude inner-loop interface.  It uses the current
    own attitude only; it does not estimate target range or target velocity.
    """
    force_enu = NED_TO_ENU @ np.asarray(acceleration_ned, dtype=float) + np.array([0.0, 0.0, GRAVITY])
    thrust = float(np.linalg.norm(force_enu))
    if thrust < 1e-8:
        force_enu = np.array([0.0, 0.0, GRAVITY])
        thrust = GRAVITY
    z_des = force_enu / thrust

    heading_enu = NED_TO_ENU @ np.array([
        math.cos(yaw_reference), math.sin(yaw_reference), 0.0
    ])
    y_des = np.cross(z_des, heading_enu)
    if np.linalg.norm(y_des) < 1e-8:
        current = quaternion_matrix(state.quaternion)
        y_des = current[:, 1].copy()
    y_des = _unit(y_des)
    x_des = _unit(np.cross(y_des, z_des))
    y_des = _unit(np.cross(z_des, x_des))
    R_des = np.column_stack((x_des, y_des, z_des))

    R_now = quaternion_matrix(state.quaternion)
    error = 0.5 * (R_now.T @ R_des - R_des.T @ R_now)
    e = np.array([error[2, 1], error[0, 2], error[1, 0]], dtype=float)
    rates_flu = float(limits["attitude_gain"]) * e
    bounds = np.array([
        limits["max_bodyrate_x"], limits["max_bodyrate_y"], limits["max_bodyrate_z"]
    ], dtype=float)
    rates_flu = np.clip(rates_flu, -bounds, bounds)
    rates_frd = FRD_TO_FLU @ rates_flu
    thrust = float(np.clip(thrust, limits["min_thrust"], limits["max_thrust"]))
    return BodyRateCommand(thrust, rates_frd)


def advance_svpn_quadrotor(state, command, dt, drag_coefficient):
    """Advance the existing thrust/body-rate model with linear airframe drag.

    Drag is a plant term, not a feedback input to SVPN-TTC.  The guidance
    controller never reads state.velocity.
    """
    old_velocity = state.velocity.copy()
    advance_quadrotor(state, command, dt)
    raw_velocity = state.velocity.copy()
    decay = math.exp(-float(drag_coefficient) * dt)
    state.velocity = raw_velocity * decay
    # Midpoint correction for the displacement lost to drag over this short dt.
    state.position += 0.5 * (state.velocity - raw_velocity) * dt
    state.sync_attitude()
    return (state.velocity - old_velocity) / dt


def iter_svpn_simulation(config):
    c = deepcopy(config)
    c["plant"]["model"] = "quadrotor"
    sim, obs_c, limits = c["simulation"], c["observer"], c["isb_nmpc"]
    svpn = c["svpn_ttc"]
    initial = c["initial"]
    target = Target(c["target"], sim["duration"], sim["seed"], initial["self_position"])
    state = QuadrotorState(
        np.array(initial["self_position"], dtype=float),
        np.array(initial["self_velocity"], dtype=float),
        initial["self_yaw"]
    )
    sensor = BoxSensor(obs_c, c["scale_sensor"], sim["seed"])
    controller = SVPNTTCController(c)

    dt = sim["dt"]
    guidance_stride = round(sim["guidance_period"] / dt)
    steps = round(sim["duration"] / dt)
    columns = TRACE_COLUMNS + SVPN_COLUMNS
    rows = []
    command = acceleration_to_bodyrate_command(state, np.zeros(3), state.yaw, {
        **limits, "attitude_gain": svpn["attitude_gain"]
    })
    acceleration = np.zeros(3)
    guidance_acceleration = np.zeros(3)
    output = None
    measurement = None
    box_geometry = None
    fresh = False
    frame_index = -1
    lost_frames = 0
    mode = "SEARCHING"
    phase = 0
    hit_time = None
    minimum = float(np.linalg.norm(target.state(0.0)[0] - state.position))
    previous_phase = 0
    failure = None

    command_limits = dict(limits)
    command_limits["attitude_gain"] = svpn["attitude_gain"]

    def record(t):
        tp, tv, _ = target.state(t)
        ob = observe(state.position, tp, state.attitude, obs_c)
        forward = rotation(*state.attitude)[:, 0]
        bearing_error = math.degrees(math.acos(float(np.clip(forward @ ob.los_ned, -1.0, 1.0))))
        m = measurement
        g = box_geometry
        if output is None:
            extra = [
                command.thrust, *command.rates_frd, 0.0, 0.0, 0.0,
                np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                np.nan, np.nan, 0.0, 0, 0.0, 0.0, 0, 0,
                int(bool(g and g.full_visible)), float(np.linalg.norm(guidance_acceleration))
            ]
        else:
            extra = [
                command.thrust, *command.rates_frd,
                *output.los_angular_velocity_ned,
                output.optical_ttc_s if (output.ttc_valid and m is not None and m.valid) else np.nan,
                int(output.ttc_valid and m is not None and m.valid), output.ttc_confidence,
                output.gamma_w_s_inv, output.gamma_h_s_inv,
                output.navigation_gain, output.nominal_closing_speed_mps,
                float(np.linalg.norm(output.pn_acceleration_ned)),
                float(np.linalg.norm(output.visibility_acceleration_ned)),
                output.cruise_factor,
                math.degrees(output.fov_margin_x_rad) if np.isfinite(output.fov_margin_x_rad) else np.nan,
                math.degrees(output.fov_margin_y_rad) if np.isfinite(output.fov_margin_y_rad) else np.nan,
                output.fov_risk, int(output.fov_infeasible),
                float(m.width) if m is not None else 0.0,
                float(m.height) if m is not None else 0.0,
                int(bool(m and m.valid)), int(bool(m and m.truncated)),
                int(bool(g and g.full_visible)),
                float(np.linalg.norm(guidance_acceleration))
            ]
        base = [
            t, *state.position, *tp, *state.velocity, *tv,
            *([np.nan] * 6), *acceleration,
            float(np.linalg.norm(tp - state.position)), ob.ex, ob.ey,
            int(ob.in_fov), int(ob.valid), *los_angles(ob.los_ned),
            np.nan, np.nan, state.roll, state.pitch, state.yaw,
            state.yaw_rate, np.nan, bearing_error, phase, lost_frames
        ]
        rows.append(base + extra)
        return columns, rows[-1]

    for k in range(steps + 1):
        t = k * dt
        tp = target.state(t)[0]
        current_distance = float(np.linalg.norm(tp - state.position))
        if current_distance <= sim["hit_radius"] and hit_time is None:
            hit_time = t
        if hit_time is not None and sim["stop_on_hit"]:
            phase = 5
            yield record(t)
            break

        # Camera source clock.  The detector sees only the projected box.
        source_index = int(math.floor(t * obs_c["source_fps"] + 1e-10))
        if source_index > frame_index:
            frame_index = source_index
            measurement, box_geometry = sensor.sample(
                state.position, tp, state.attitude, t, frame_index
            )
            fresh = True
            if measurement.valid:
                lost_frames = 0
                mode = "INTERCEPT"
            else:
                lost_frames += 1

        if k % guidance_stride == 0 and fresh:
            fresh = False
            if measurement is not None and measurement.valid:
                ray = _camera_ray_from_box(measurement, obs_c)
                output = controller.update(ray, measurement, state.attitude, t)
                guidance_acceleration = output.acceleration_ned.copy()
                yaw_reference = math.atan2(output.los_ned[1], output.los_ned[0])
                command = acceleration_to_bodyrate_command(
                    state, guidance_acceleration, yaw_reference, command_limits
                )
                phase = 1
            elif lost_frames >= obs_c["coast_thresh"]:
                # Attitude/hover recovery does not use target truth or range.
                guidance_acceleration = np.zeros(3)
                command = acceleration_to_bodyrate_command(
                    state, np.zeros(3), state.yaw, command_limits
                )
                phase = 3
            else:
                phase = 2

        if hit_time is not None:
            phase = 5
        elif mode == "SEARCHING":
            phase = 0
        elif lost_frames >= obs_c["lost_thresh"]:
            mode = "TRACK_LOST"
            phase = 4
        elif lost_frames >= obs_c["coast_thresh"]:
            phase = 3
        elif measurement is not None and measurement.valid:
            phase = 1
        elif previous_phase == 1:
            phase = 2
        previous_phase = phase

        yield record(t)
        if k == steps:
            break

        old_state = deepcopy(state)
        r0 = tp - state.position
        acceleration = advance_svpn_quadrotor(
            state, command, dt, svpn["drag_coefficient_s_inv"]
        )
        if not np.all(np.isfinite(np.r_[state.position, state.velocity, state.quaternion])):
            failure = "non-finite SVPN-TTC plant state"
            break
        tp1 = target.state(t + dt)[0]
        segment_min, entry = segment_event(r0, tp1 - state.position, sim["hit_radius"])
        if entry is not None and hit_time is None:
            hit_time = t + entry * dt
            if sim["stop_on_hit"]:
                state.position = old_state.position + entry * (state.position - old_state.position)
                state.velocity = old_state.velocity + entry * (state.velocity - old_state.velocity)
                q1 = state.quaternion
                if old_state.quaternion @ q1 < 0:
                    q1 = -q1
                state.quaternion = unit_quaternion((1-entry)*old_state.quaternion + entry*q1)
                state.sync_attitude()
                minimum = min(minimum, sim["hit_radius"])
                phase = 5
                yield record(hit_time)
                break
        minimum = min(minimum, segment_min)

    result = finish_result(c, target, columns, rows, hit_time, minimum, failure)
    data = result.data
    if len(data):
        def mean_col(name):
            return float(np.nanmean(result.column(name))) if np.any(np.isfinite(result.column(name))) else None
        valid_box = result.column("bbox_valid") > 0
        full = result.column("bbox_full_visible") > 0
        truncated = result.column("bbox_truncated") > 0
        ttc_valid = result.column("optical_ttc_valid") > 0
        margins = np.r_[result.column("fov_margin_x_deg"), result.column("fov_margin_y_deg")]
        margins = margins[np.isfinite(margins)]
        result.summary.update({
            "controller_method": "svpn_ttc",
            "official_commit": None,
            "expected_max_closing_speed_mps": None,
            "target_information": "bearing_and_pixel_box",
            "range_used_by_controller": False,
            "target_velocity_used_by_controller": False,
            "target_physical_size_used_by_controller": False,
            "own_velocity_used_by_guidance": False,
            "nominal_forward_speed_mps": svpn["nominal_forward_speed_mps"],
            "plant_model": "quadrotor_with_linear_drag",
            "optical_ttc_valid_fraction": float(np.mean(ttc_valid)),
            "optical_ttc_valid_samples": int(np.count_nonzero(ttc_valid)),
            "bbox_valid_fraction": float(np.mean(valid_box)),
            "bbox_truncated_fraction": float(np.mean(truncated)),
            "full_box_visible_fraction_when_detected": (
                float(np.mean(full[valid_box])) if np.any(valid_box) else None
            ),
            "mean_navigation_gain": mean_col("navigation_gain"),
            "mean_fov_risk": mean_col("fov_risk"),
            "minimum_predicted_box_margin_deg": float(np.min(margins)) if len(margins) else None,
            "fov_infeasible_samples": int(np.count_nonzero(result.column("fov_infeasible"))),
            "peak_pn_acceleration_mps2": float(np.nanmax(result.column("pn_accel_mps2"))),
            "peak_visibility_acceleration_mps2": float(np.nanmax(result.column("visibility_accel_mps2"))),
            "guidance_model": "3D spherical PN with TTC-scheduled N and box-aware FOV barrier",
            "ttc_definition": "inverse logarithmic apparent-box-scale expansion rate",
            "failure_reason": failure
        })
    return result
