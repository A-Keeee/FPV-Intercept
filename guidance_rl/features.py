"""V5.2 26-D observation and NED-acceleration + relative-yaw-reference action contract.

FEATURE_VERSION=5 keeps the V4 26-D feature order but fixes the camera-to-body
geometry contract (upright portrait optical frame -> body FRD). The action
contract is versioned separately because output[3] represents a desired yaw
reference offset in rad relative to the observation-time aircraft yaw, not a
yaw rate in rad/s.
"""
from __future__ import annotations

import math
import numpy as np

# V5.1 and earlier used an incorrect 90-degree-rolled camera-to-body matrix and
# old yaw-rate action labels. Bump the feature/geometry contract so stale data
# and checkpoints cannot be loaded by V5.2.
FEATURE_VERSION = 5
OBS_DIM = 26
ACT_DIM = 4
ACTION_CONTRACT_VERSION = 2
ACTION_CONTRACT = "ned_acceleration_plus_relative_yaw_reference"
YAW_DELTA_MAX_RAD = math.pi
FEATURE_NAMES = [
    "bbox_cx_norm",                 # 0
    "bbox_cy_norm",                 # 1
    "log_bbox_area_norm",           # 2 = logw + logh
    "log_bbox_aspect_norm",         # 3 = logw - logh
    "ttc_norm",                     # 4
    "ttc_valid",                    # 5
    "ttc_confidence",               # 6
    "fov_margin_x_norm",            # 7
    "fov_margin_y_norm",            # 8
    "fov_risk",                     # 9
    "detection_valid",              # 10
    "detection_age_norm",           # 11
    "los_n",                        # 12
    "los_e",                        # 13
    "los_d",                        # 14
    "los_omega_n_norm",             # 15
    "los_omega_e_norm",             # 16
    "los_omega_d_norm",             # 17
    "velocity_n_norm",              # 18
    "velocity_e_norm",              # 19
    "velocity_d_norm",              # 20
    "sin_yaw_error",                # 21
    "cos_yaw_error",                # 22
    "previous_accel_n_norm",        # 23
    "previous_accel_e_norm",        # 24
    "previous_accel_d_norm",        # 25
]
OBS_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _clip(x, lo=-2.0, hi=2.0):
    return float(np.clip(x, lo, hi))


def wrap_angle(angle: float) -> float:
    return float((float(angle) + math.pi) % (2.0 * math.pi) - math.pi)


class FeatureBuilder:
    """Stateful feature builder matching the V4 C++ deployment feature order."""

    def __init__(self, camera, ttc_max_s=30.0, age_max_s=2.0,
                 accel_xy_max=4.5, accel_z_max=2.0, yaw_delta_max_rad=YAW_DELTA_MAX_RAD):
        self.camera = camera
        self.ttc_max_s = float(ttc_max_s)
        self.age_max_s = float(age_max_s)
        self.accel_xy_max = float(accel_xy_max)
        self.accel_z_max = float(accel_z_max)
        self.yaw_delta_max_rad = float(yaw_delta_max_rad)
        if min(self.ttc_max_s, self.age_max_s, self.accel_xy_max,
               self.accel_z_max, self.yaw_delta_max_rad) <= 0:
            raise ValueError("Feature scales must be positive")
        self.reset()

    def reset(self):
        self.age = 0.0
        self.cx_norm = 0.0
        self.cy_norm = 0.0
        self.logw = 0.0
        self.logh = 0.0
        self.last_los = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.last_omega = np.zeros(3, dtype=np.float64)
        self.last_ttc = self.ttc_max_s
        self.last_ttc_valid = 0.0
        self.last_ttc_conf = 0.0
        self.last_mx = -2.0
        self.last_my = -2.0
        self.last_fov_risk = 1.0
        self.previous_action = np.zeros(ACT_DIM, dtype=np.float32)

    def set_previous_action(self, action):
        a = np.asarray(action, dtype=np.float32).reshape(ACT_DIM)
        self.previous_action = np.clip(a, -1.0, 1.0)

    def build(self, det, output, velocity, roll, pitch, yaw, dt, previous_action=None):
        del roll, pitch  # Deliberately excluded: LOS is already transformed into NED.
        c = self.camera
        valid = det is not None
        if valid:
            x, y, w, h = det
            w, h = max(float(w), 1.0), max(float(h), 1.0)
            u, v = float(x) + w / 2.0, float(y) + h / 2.0
            self.cx_norm = float(np.clip((u - c.cx) / (c.width / 2.0), -2.0, 2.0))
            self.cy_norm = float(np.clip((v - c.cy) / (c.height / 2.0), -2.0, 2.0))
            self.logw = (math.log(w) - math.log(20.0)) / 2.0
            self.logh = (math.log(h) - math.log(20.0)) / 2.0
            self.age = 0.0
        else:
            self.age += max(float(dt), 0.0)

        # The observer output is the latest valid/stale estimate. During a short
        # detection gap the last geometry remains as context; validity and age
        # explicitly tell the Actor that it is stale.
        if output is not None:
            los = np.asarray(output.los_ned, dtype=np.float64).reshape(3)
            los_norm = float(np.linalg.norm(los))
            if np.isfinite(los).all() and los_norm > 1e-8:
                self.last_los = los / los_norm
            omega = np.asarray(output.los_angular_velocity_ned, dtype=np.float64).reshape(3)
            if np.isfinite(omega).all():
                self.last_omega = omega.copy()
            self.last_ttc_valid = float(bool(output.ttc_valid)) if valid else 0.0
            self.last_ttc = float(output.optical_ttc_s) if output.ttc_valid else self.ttc_max_s
            self.last_ttc_conf = float(output.ttc_confidence) if valid else 0.0
            alpha_x = math.atan2(c.width * 0.5, c.fx)
            alpha_y = math.atan2(c.height * 0.5, c.fy)
            self.last_mx = float(np.clip(output.fov_margin_x_rad / max(alpha_x, 1e-6), -2, 2))
            self.last_my = float(np.clip(output.fov_margin_y_rad / max(alpha_y, 1e-6), -2, 2))
            self.last_fov_risk = float(output.fov_risk) if valid else 1.0

        if self.age > 0.25:
            self.last_ttc_valid = 0.0
            self.last_ttc_conf *= 0.8
        if previous_action is not None:
            self.set_previous_action(previous_action)

        vel = np.asarray(velocity, dtype=np.float64).reshape(3)
        if not np.isfinite(vel).all():
            raise ValueError("velocity must be finite")
        # NED LOS gives an absolute world bearing. The relative yaw error is
        # retained explicitly and is also the semantic target for Actor output[3].
        yaw_ref = math.atan2(float(self.last_los[1]), float(self.last_los[0]))
        yaw_error = wrap_angle(yaw_ref - float(yaw))
        pa = self.previous_action
        obs = np.asarray([
            self.cx_norm,
            self.cy_norm,
            _clip(self.logw + self.logh),
            _clip(self.logw - self.logh),
            float(np.clip(self.last_ttc / self.ttc_max_s, 0.0, 1.0)),
            self.last_ttc_valid,
            float(np.clip(self.last_ttc_conf, 0.0, 1.0)),
            self.last_mx,
            self.last_my,
            float(np.clip(self.last_fov_risk, 0.0, 1.0)),
            1.0 if valid else 0.0,
            float(np.clip(self.age / self.age_max_s, 0.0, 1.0)),
            *[_clip(v) for v in self.last_los],
            *[_clip(v / 2.0) for v in self.last_omega],
            *[_clip(v / 8.0) for v in vel],
            math.sin(yaw_error),
            math.cos(yaw_error),
            _clip(pa[0]), _clip(pa[1]), _clip(pa[2]),
        ], dtype=np.float32)
        if obs.shape != (OBS_DIM,) or not np.isfinite(obs).all():
            raise RuntimeError(f"invalid V4 feature vector: shape={obs.shape}, finite={np.isfinite(obs).all()}")
        return obs


def encode_teacher_action(acceleration_ned, yaw_delta_rad, accel_xy_max=4.5,
                          accel_z_max=2.0, yaw_delta_max_rad=YAW_DELTA_MAX_RAD,
                          total_accel_max=6.0):
    """Encode NED acceleration and relative yaw-reference offset.

    yaw_delta_rad = wrap(yaw_ref - current_yaw), in [-pi, pi].
    """
    a = np.asarray(acceleration_ned, dtype=np.float64).reshape(3).copy()
    a[2] = np.clip(a[2], -accel_z_max, accel_z_max)
    nxy = float(np.linalg.norm(a[:2]))
    if nxy > accel_xy_max:
        a[:2] *= accel_xy_max / nxy
    nt = float(np.linalg.norm(a))
    if nt > total_accel_max:
        a *= total_accel_max / nt
    delta = wrap_angle(yaw_delta_rad)
    return np.clip(np.array([a[0] / accel_xy_max, a[1] / accel_xy_max,
                             a[2] / accel_z_max, delta / yaw_delta_max_rad],
                            dtype=np.float32), -1.0, 1.0)


def decode_action(action, accel_xy_max=4.5, accel_z_max=2.0,
                  yaw_delta_max_rad=YAW_DELTA_MAX_RAD):
    """Decode to NED acceleration and relative yaw-reference offset in radians."""
    a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
    return np.array([a[0] * accel_xy_max, a[1] * accel_xy_max,
                     a[2] * accel_z_max]), wrap_angle(float(a[3] * yaw_delta_max_rad))


def action_to_yaw_reference(action, current_yaw, yaw_delta_max_rad=YAW_DELTA_MAX_RAD):
    """Convert normalized Actor yaw-offset output to absolute NED yaw reference."""
    a = np.asarray(action, dtype=np.float64).reshape(ACT_DIM)
    return wrap_angle(float(current_yaw) + float(np.clip(a[3], -1.0, 1.0) * yaw_delta_max_rad))
