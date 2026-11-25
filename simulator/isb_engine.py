"""ISB-NMPC branch of the existing multi-rate visual simulation.

Truth is confined to the target generator, camera and result evaluator. The
native controller only sees own state and the last valid observed bearing.
"""
from copy import deepcopy
import math

import numpy as np

from .engine import TRACE_COLUMNS, finish_result, segment_event
from .geometry import R_C2B, los_angles, observe, rotation
from .isb_nmpc import ISBNMPC
from .quadrotor import (BodyRateCommand, GRAVITY, QuadrotorState,
                        advance_quadrotor, recovery_command, unit_quaternion)
from .targets import Target

ISB_COLUMNS = ["thrust_mps2", "bodyrate_x_radps", "bodyrate_y_radps", "bodyrate_z_radps",
               "solver_status", "solver_feedback_status", "solver_preparation_ok", "solver_kkt",
               "solver_solve_ms", "scheduled_closing_speed_mps", "optimized_closing_speed_mps"]


def iter_isb_simulation(config):
    c = deepcopy(config)
    c["plant"]["model"] = "quadrotor"
    sim, obs_c, limits = c["simulation"], c["observer"], c["isb_nmpc"]
    initial = c["initial"]
    target = Target(c["target"], sim["duration"], sim["seed"], initial["self_position"])
    state = QuadrotorState(np.array(initial["self_position"], dtype=float),
                           np.array(initial["self_velocity"], dtype=float), initial["self_yaw"])
    scale_mode = c["controller"]["method"] == "scale_aware_isb_nmpc"
    if scale_mode:
        from .scale_nmpc import ScaleAwareISBNMPC
        from .scale_sensor import BoxSensor
        from .scale_metrics import SCALE_COLUMNS, scale_row, evaluate_boxes
        solver = ScaleAwareISBNMPC(c)
        box_sensor = BoxSensor(obs_c, c["scale_sensor"], sim["seed"])
    else:
        solver = ISBNMPC(c)
    use_box_sensor = scale_mode or c['scale_sensor']['apply_to_baseline']
    if use_box_sensor and not scale_mode:
        from .scale_sensor import BoxSensor
        box_sensor = BoxSensor(obs_c, c['scale_sensor'], sim['seed'])
    measurement = box_geometry = source_measurement = source_box_geometry = None
    dt = sim["dt"]
    guidance_stride = round(sim["guidance_period"]/dt)
    solve_stride = round(limits["control_period"]/dt)
    recovery_stride = round(sim["control_period"]/dt)
    steps = round(sim["duration"]/dt)
    columns = TRACE_COLUMNS + ISB_COLUMNS + (SCALE_COLUMNS if scale_mode else [])
    rows = []
    command = BodyRateCommand(GRAVITY, np.zeros(3))
    acceleration = np.zeros(3)
    hit_time = None
    minimum = float(np.linalg.norm(target.state(0)[0]-state.position))
    frame_index = message_index = 0
    frame_stamp = last_stamp = -1
    frame = None
    lost_frames = 0
    fresh = sensor_valid = False
    last_message_time = 0.
    mode = "SEARCHING"
    phase = last_phase = 0
    bearing_world = None
    pending_reset = False
    coast_velocity = state.velocity.copy()
    coast_yaw = 0.
    failure = None

    def record(t):
        tp, tv, _ = target.state(t)
        ob = observe(state.position, tp, state.attitude, obs_c)
        forward = rotation(*state.attitude)[:, 0]
        bearing = math.degrees(math.acos(float(np.clip(forward @ ob.los_ned, -1., 1.))))
        # Velocity-setpoint/PNG-angle fields have no physical meaning in this
        # command mode. Leave them empty on export, never reinterpret thrust.
        rows.append([t, *state.position, *tp, *state.velocity, *tv,
                     *([np.nan]*6), *acceleration, np.linalg.norm(tp-state.position), ob.ex, ob.ey,
                     int(ob.in_fov), int(ob.valid), *los_angles(ob.los_ned), np.nan, np.nan,
                     state.roll, state.pitch, state.yaw, state.yaw_rate, np.nan,
                     bearing, phase, lost_frames,
                     command.thrust, *command.rates_frd, solver.status, *solver.diagnostics[:3],
                     solver.solve_ms, solver.diagnostics[3],
                     solver.prediction[1, 15] if solver.status == 0 else solver.initial_state[15]])
        if scale_mode:
            rows[-1].extend(scale_row(solver, measurement, box_geometry))
        return columns, rows[-1]

    try:
        for k in range(steps+1):
            t = k*dt
            tp = target.state(t)[0]
            if minimum <= sim["hit_radius"] and hit_time is None:
                hit_time = t
            if hit_time is not None and sim["stop_on_hit"]:
                phase = 5
                yield record(t)
                break
            while frame_index/obs_c["source_fps"] <= t+1e-12:
                frame = observe(state.position, tp, state.attitude, obs_c)
                if use_box_sensor:
                    source_measurement, source_box_geometry = box_sensor.sample(state.position, tp, state.attitude, t, frame_index)
                    if not scale_mode or not solver.legacy or c['scale_sensor']['apply_to_baseline']:
                        frame.valid = frame.valid and source_measurement.valid
                frame_stamp = frame_index
                frame_index += 1
            while message_index/obs_c["publish_rate"] <= t+1e-12:
                message_time = message_index/obs_c["publish_rate"]
                message_index += 1
                if 0 <= obs_c["stream_stop_at"] <= message_time:
                    continue
                if scale_mode:
                    measurement, box_geometry = source_measurement, source_box_geometry
                    solver.observe(measurement)
                valid = frame.valid
                fresh = fresh or frame_stamp != last_stamp or valid != sensor_valid
                last_stamp = frame_stamp
                if not valid:
                    lost_frames += 1
                else:
                    lost_frames = 0
                    if not sensor_valid:
                        bearing_world = None
                        pending_reset = True
                    if mode in ("SEARCHING", "TRACK_LOST"):
                        mode = "INTERCEPT"
                sensor_valid = valid
                last_message_time = message_time
            if k % guidance_stride == 0 and mode == "INTERCEPT" and sensor_valid and fresh:
                bearing_world = rotation(*state.attitude) @ R_C2B @ frame.camera_ray
                bearing_world /= np.linalg.norm(bearing_world)
                fresh = False
            if mode == "INTERCEPT" and t-last_message_time > obs_c["detection_timeout"]:
                sensor_valid = fresh = False
                bearing_world = None
                mode = "TRACK_LOST"
            if hit_time is not None:
                phase = 5
            elif mode == "INTERCEPT" and sensor_valid and bearing_world is not None:
                phase = 1
            elif mode == "SEARCHING":
                phase = 0
            else:
                phase = 2
                if lost_frames >= obs_c["coast_thresh"]:
                    phase = 3
                if lost_frames >= obs_c["lost_thresh"] or mode == "TRACK_LOST":
                    mode = "TRACK_LOST"
                    phase = 4
            if phase != 1 and last_phase == 1:
                coast_velocity = state.velocity.copy()
                coast_yaw = state.yaw_rate
            if phase == 1:
                coast_velocity = state.velocity.copy()
                coast_yaw = state.yaw_rate
                if k % solve_stride == 0:
                    if pending_reset:
                        solver.activate() if scale_mode else solver.reset()
                        pending_reset = False
                    ray = R_C2B.T @ rotation(*state.attitude).T @ bearing_world
                    command = solver.solve(state, ray, t) if scale_mode else solver.solve(state, ray)
                    if solver.status == 3:
                        failure = ("Scale-Aware ISB-NMPC" if scale_mode else "ISB-NMPC")+" solver recovery exhausted"
                        phase = 6
            elif k % recovery_stride == 0:
                velocity = coast_velocity if phase == 2 else np.zeros(3)
                yaw = coast_yaw if phase in (2, 3) else 0.
                if phase == 4:
                    yaw = coast_yaw if abs(coast_yaw) > .01 else .2
                command = recovery_command(state, velocity, yaw, c["plant"], limits)
            last_phase = phase
            yield record(t)
            if k == steps or failure:
                break
            old_state = deepcopy(state)
            r0 = tp-state.position
            acceleration = advance_quadrotor(state, command, dt)
            if not np.all(np.isfinite(np.r_[state.position, state.velocity, state.quaternion])):
                raise FloatingPointError("Non-finite quadrotor state")
            tp1 = target.state(t+dt)[0]
            seg_min, entry = segment_event(r0, tp1-state.position, sim["hit_radius"])
            if entry is not None and hit_time is None:
                hit_time = t+entry*dt
                if sim["stop_on_hit"]:
                    state.position = old_state.position+entry*(state.position-old_state.position)
                    state.velocity = old_state.velocity+entry*(state.velocity-old_state.velocity)
                    q1 = state.quaternion
                    if old_state.quaternion @ q1 < 0:
                        q1 = -q1
                    state.quaternion = unit_quaternion((1-entry)*old_state.quaternion+entry*q1)
                    state.sync_attitude()
                    minimum = min(minimum, sim["hit_radius"])
                    phase = 5
                    yield record(hit_time)
                    break
            minimum = min(minimum, seg_min)
    finally:
        solver.close()
    result = finish_result(c, target, columns, rows, hit_time, minimum, failure)
    result.summary["solver_recovery_ticks"] = int(np.count_nonzero(result.column("solver_status") > 0))
    result.summary["nominal_target_range_m"] = limits["nominal_target_range"]
    if scale_mode:
        from .scale_estimation import REASONS
        result.summary.update(evaluate_boxes(result))
        result.summary['scale_reason_codes'] = REASONS
        result.summary['generated_acado_commit'] = 'b8e586639fc714bf3263152637da3b0efce23a32'
        result.summary['scale_features'] = {key: c['scale_aware'][key] for key in ('ttc_enabled','box_fov_enabled','dynamic_cost_enabled')}
        result.summary['solver_backend'] = 'original_isb' if solver.legacy else 'scale_aware_generated'
        result.extra_csv['scale_horizon.csv'] = (["solve_time_s","node","prediction_time_s","half_u","half_v", 
            "cost_radius_u","cost_radius_v","weight_gain_u","weight_gain_v","predicted_center_u",
            "predicted_center_v","slack_u","slack_v","impossible","desired_speed_mps","solver_status"],solver.horizon_records)
    return result
