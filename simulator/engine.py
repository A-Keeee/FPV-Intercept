"""Multi-rate closed loop, continuous-segment success evaluation and export."""
from copy import deepcopy
from dataclasses import dataclass, field
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from .config import effective_plant, validate
from .controller import SetpointLimiter, VisualPNG
from .geometry import Observation, R_C2B, observe, los_angles, rotation, wrap
from .plant import State, advance
from .ros_source import parameter_audit
from .targets import Target


TRACE_COLUMNS = ["time_s", "self_x", "self_y", "self_z", "target_x", "target_y", "target_z",
               "vx", "vy", "vz", "target_vx", "target_vy", "target_vz", "cmd_x", "cmd_y", "cmd_z",
               "raw_x", "raw_y", "raw_z", "ax", "ay", "az", "distance_m", "ex_px", "ey_px",
               "in_fov", "observation_valid", "los_elevation", "los_azimuth", "cmd_elevation", "cmd_azimuth",
               "roll", "pitch", "yaw", "yaw_rate", "yaw_cmd", "bearing_error_deg", "phase", "lost_frames"]


@dataclass
class Result:
    config: dict
    columns: list
    data: np.ndarray
    summary: dict
    extra_csv: dict = field(default_factory=dict)

    def column(self, name):
        return self.data[:, self.columns.index(name)]

    def vector(self, prefix):
        return np.column_stack([self.column(prefix + axis) for axis in ("x", "y", "z")])

    def save(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "trace.csv", "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.columns)
            writer.writerows(("" if not np.isfinite(x) else x for x in row) for row in self.data)
        with open(path / "summary.json", "w", encoding="utf-8") as stream:
            json.dump(self.summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        for filename, (names, rows) in self.extra_csv.items():
            with open(path / filename, "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(names)
                writer.writerows(("" if not np.isfinite(x) else x for x in row) for row in rows)
        snapshot = deepcopy(self.config)
        snapshot["source"]["sync"] = False  # saved experiment replays its own exact snapshot
        with open(path / "config.yaml", "w", encoding="utf-8") as stream:
            yaml.safe_dump(snapshot, stream, sort_keys=False, allow_unicode=True)
        with open(path / "parameter_audit.json", "w", encoding="utf-8") as stream:
            json.dump(parameter_audit(self.config), stream, ensure_ascii=False, indent=2)


def segment_event(r0, r1, radius):
    """Closest distance and first sphere-entry fraction for a LINEAR segment.
    Sub-step interpolation avoids missing crossings between logged samples.
    """
    dr = r1-r0
    aa = float(dr @ dr)
    closest = float(np.clip(-r0 @ dr / aa, 0., 1.)) if aa > 1e-24 else 0.
    minimum = float(np.linalg.norm(r0 + closest*dr))
    if np.linalg.norm(r0) <= radius:
        return minimum, 0.
    if aa > 1e-24:
        bb = 2*float(r0 @ dr)
        cc = float(r0 @ r0) - radius**2
        disc = bb*bb - 4*aa*cc
        if disc >= 0:
            entry = (-bb-math.sqrt(disc)) / (2*aa)
            if 0. <= entry <= 1.:
                return minimum, float(entry)
    return minimum, None


def iter_simulation(config):
    """Incremental engine shared by live GUI and batch. Yield (column names, row).

    Message/image events run on their own clocks. Their callbacks are dispatched
    on the next integration tick (at most dt later), just as a discrete executor.
    """
    validate(config)
    if config["controller"]["method"] == "svpn_ttc":
        from .svpn_engine import iter_svpn_simulation
        return (yield from iter_svpn_simulation(config))
    if config["controller"]["method"] != "png":
        from .isb_engine import iter_isb_simulation
        return (yield from iter_isb_simulation(config))
    c = deepcopy(config)
    c["plant"]["model"] = effective_plant(c)
    sim, obs_c, control = c["simulation"], c["observer"], c["controller"]
    initial = c["initial"]
    target = Target(c["target"], sim["duration"], sim["seed"], initial["self_position"])
    state = State(np.array(initial["self_position"], dtype=float),
                  np.array(initial["self_velocity"], dtype=float), initial["self_yaw"])
    png = VisualPNG(control)
    limiter = SetpointLimiter(control, state.velocity)
    dt = sim["dt"]
    stride = round(sim["guidance_period"]/dt)
    control_stride = round(sim["control_period"]/dt)
    steps = round(sim["duration"]/dt)
    hit_time = None
    minimum = float(np.linalg.norm(target.state(0)[0]-state.position))
    frame_index = message_index = 0
    frame = None
    frame_stamp = last_stamp = -1
    lost_frames = 0
    fresh = False
    last_message_time = 0.
    mode = "SEARCHING"
    sensor_valid = False
    phase = 0  # 0 waiting, 1 tracking, 2 coasting, 3 braking, 4 searching, 5 done
    acceleration = np.zeros(3)
    rows = []
    columns = TRACE_COLUMNS.copy()

    def record(t, raw):
        tp, tv, _ = target.state(t)
        ob = observe(state.position, tp, state.attitude, obs_c)
        # Total angle from optical axis to true target bearing, valid at all directions.
        forward = rotation(*state.attitude)[:, 0]
        bearing = math.degrees(math.acos(float(np.clip(forward @ ob.los_ned, -1, 1))))
        rows.append([t, *state.position, *tp, *state.velocity, *tv, *limiter.velocity.astype(np.float32),
                     *raw, *acceleration, np.linalg.norm(tp-state.position), ob.ex, ob.ey,
                     int(ob.in_fov), int(ob.valid), *los_angles(ob.los_ned), *png.angles,
                     state.roll, state.pitch, state.yaw, state.yaw_rate, float(np.float32(limiter.yaw_rate)),
                     bearing, phase, lost_frames])
        return columns, rows[-1]

    for k in range(steps+1):
        t = k*dt
        tp = target.state(t)[0]
        if minimum <= sim["hit_radius"] and hit_time is None:
            hit_time = t
        if hit_time is not None:
            mode = "DONE"
            phase = 5
            if sim["stop_on_hit"]:
                yield record(t, np.zeros(3))
                break
        # First update image geometry, then publish repeated stamped results.
        while frame_index / obs_c["source_fps"] <= t + 1e-12:
            frame = observe(state.position, tp, state.attitude, obs_c)
            frame_stamp = frame_index
            frame_index += 1
        while message_index / obs_c["publish_rate"] <= t + 1e-12:
            message_time = message_index / obs_c["publish_rate"]
            message_index += 1
            if 0 <= obs_c["stream_stop_at"] <= message_time:
                continue
            valid = frame.valid
            fresh = fresh or frame_stamp != last_stamp or valid != sensor_valid
            last_stamp = frame_stamp
            if not valid:
                lost_frames += 1
            else:
                lost_frames = 0
                if not sensor_valid:
                    png.initialized = False
                if mode in ("SEARCHING", "TRACK_LOST"):
                    if mode == "TRACK_LOST":
                        png.initialized = False
                    mode = "INTERCEPT"
            sensor_valid = valid
            last_message_time = message_time
        if k % stride == 0 and mode == "INTERCEPT" and sensor_valid and fresh:
            # Match C++: cached image pixels + CURRENT own attitude. Repeated
            # source stamps cannot invent LOS updates just because attitude moves.
            los = rotation(*state.attitude) @ R_C2B @ frame.camera_ray
            png.update(Observation(los, frame.ex, frame.ey, frame.in_fov, True, frame.camera_ray))
            fresh = False
        if mode == "INTERCEPT" and t-last_message_time > obs_c["detection_timeout"]:
            sensor_valid = fresh = False
            png.initialized = False
            mode = "TRACK_LOST"
        if hit_time is not None:
            raw, yaw_raw = np.zeros(3), 0.
            phase = 5
        elif mode == "INTERCEPT" and sensor_valid and png.initialized:
            raw, yaw_raw = png.command(state.velocity)
            phase = 1
        elif mode == "SEARCHING":
            raw, yaw_raw = np.zeros(3), 0.
            phase = 0
        else:
            raw = limiter.velocity.astype(np.float32).astype(float)
            yaw_raw = float(np.float32(limiter.yaw_rate))
            phase = 2
            if lost_frames >= obs_c["coast_thresh"]:
                raw = np.zeros(3)
                phase = 3
            if lost_frames >= obs_c["lost_thresh"] or mode == "TRACK_LOST":
                mode = "TRACK_LOST"
                raw = np.zeros(3)
                yaw_raw = png.yaw_rate if abs(png.yaw_rate) > 0.01 else 0.2
                phase = 4
        if k < steps and k % control_stride == 0:
            limiter.update(raw, yaw_raw, sim["control_period"])
        yield record(t, raw)
        if k == steps:
            break
        old_state = deepcopy(state)
        r0 = tp-state.position
        acceleration = advance(state, limiter.velocity.astype(np.float32).astype(float),
                               float(np.float32(limiter.yaw_rate)), dt, c["plant"])
        tp1 = target.state(t+dt)[0]
        seg_min, entry = segment_event(r0, tp1-state.position, sim["hit_radius"])
        if entry is not None and hit_time is None:
            hit_time = t+entry*dt
            if sim["stop_on_hit"]:
                # Terminate on the interpolated entry event, keeping all logs consistent.
                state.position = old_state.position + entry*(state.position-old_state.position)
                state.velocity = old_state.velocity + entry*(state.velocity-old_state.velocity)
                state.yaw = wrap(old_state.yaw + entry*wrap(state.yaw-old_state.yaw))
                state.yaw_rate = old_state.yaw_rate + entry*(state.yaw_rate-old_state.yaw_rate)
                state.roll = old_state.roll + entry*(state.roll-old_state.roll)
                state.pitch = old_state.pitch + entry*(state.pitch-old_state.pitch)
                minimum = min(minimum, sim["hit_radius"])
                phase = 5
                yield record(hit_time, raw)
                break
        minimum = min(minimum, seg_min)

    return finish_result(c, target, columns, rows, hit_time, minimum)


def finish_result(c, target, columns, rows, hit_time, minimum, failure=None):
    sim, obs_c = c["simulation"], c["observer"]
    result = Result(c, columns, np.array(rows, dtype=float), {})
    duration = result.column("time_s")[-1]
    # Left-hold, time-weighted statistics: truncated final intervals are weighted correctly.
    weights = np.diff(result.column("time_s"), append=duration)
    def mean(values):
        return float(np.sum(values*weights)/duration) if duration else float(values[0])
    v = result.vector("v")
    cmd = result.vector("cmd_")
    acc = result.vector("a")
    in_fov = result.column("in_fov")
    visible_time = float(np.sum(weights*in_fov))
    pixel_sq = result.column("ex_px")**2 + result.column("ey_px")**2
    result.summary = {
        "target_mode": c["target"]["mode"], "seed": sim["seed"],
        "controller_method": c["controller"]["method"],
        "official_commit": "77d0d8f70cfd1f167f607c6fbbb4ef08e725b534" if c["controller"]["method"] != "png" else None,
        "target_information": "bearing_and_pixel_box" if c["controller"]["method"] == "scale_aware_isb_nmpc" else "bearing_only", "failure_reason": failure,
        "expected_max_closing_speed_mps": c["isb_nmpc"]["intercept_speed"] if c["controller"]["method"] != "png" else None,
        "target_initial_velocity_mps": target.state(0.)[1].tolist(),
        "target_initial_acceleration_mps2": target.state(0.)[2].tolist(),
        "target_transverse_direction_ned": target.transverse_direction.tolist() if target.transverse_direction is not None else None,
        "launch_parameters_identical": parameter_audit(c)["identical"],
        "control_hz": 1/(c["isb_nmpc"]["control_period"] if c["controller"]["method"] != "png" else sim["control_period"]), "guidance_hz": 1/sim["guidance_period"],
        "observer_mode": obs_c["mode"], "plant_model": c["plant"]["model"],
        "hit": hit_time is not None, "hit_time_s": hit_time,
        "duration_s": float(duration), "minimum_distance_m": minimum,
        "final_distance_m": float(result.column("distance_m")[-1]),
        "fov_time_fraction": mean(in_fov),
        "bearing_rms_deg": math.sqrt(mean(result.column("bearing_error_deg")**2)),
        "pixel_rms_in_fov_px": math.sqrt(float(np.sum(pixel_sq*weights*in_fov))/visible_time) if visible_time else None,
        "velocity_tracking_rms_mps": math.sqrt(mean(np.sum((cmd-v)**2, axis=1))) if c["controller"]["method"] == "png" else None,
        "peak_speed_mps": float(np.max(np.linalg.norm(v, axis=1))),
        "peak_accel_xy_mps2": float(np.max(np.linalg.norm(acc[:, :2], axis=1))),
        "peak_accel_z_mps2": float(np.max(np.abs(acc[:, 2]))),
        "peak_tilt_deg": float(np.degrees(np.max(np.arccos(np.clip(
            np.cos(result.column("roll"))*np.cos(result.column("pitch")), -1., 1.))))),
        "path_length_m": float(np.sum(np.linalg.norm(np.diff(result.vector("self_"), axis=0), axis=1))),
        "acceleration_energy_m2ps3": float(np.sum(np.sum(acc**2, axis=1)*weights)),
    }
    return result


def simulate(config):
    engine = iter_simulation(config)
    while True:
        try:
            next(engine)
        except StopIteration as done:
            return done.value
