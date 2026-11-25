"""Port of vision_png_control.cpp png_calculate/handle_intercept and limiter.

Controller consumes bearing, pixel errors and SELF velocity only. Target truth,
target velocity, range and target acceleration never enter this module.
"""
import math
import numpy as np

from .geometry import los_angles, wrap


class VisualPNG:
    def __init__(self, c):
        self.c = c
        self.initialized = False
        self.last_los = np.zeros(2)
        self.angles = np.zeros(2)
        self.ex = self.ey = self.last_ex = self.yaw_rate = 0.

    def update(self, observation):
        c = self.c
        los = los_angles(observation.los_ned)
        self.ex, self.ey = observation.ex, observation.ey
        if not self.initialized:
            self.last_los = los.copy()
            self.angles = los.copy()
            self.initialized = True
            self.last_ex = self.ex
            self.yaw_rate = float(np.clip(c["k1_yaw"]*self.ex, -c["max_yaw_rate"], c["max_yaw_rate"]))
            return
        delta = np.array([wrap(a) for a in los-self.last_los])
        if np.any(np.abs(delta) > c["los_threshold"]):
            self.angles += np.array([c["kv"], c["kz"]]) * delta
            self.angles[0] = np.clip(self.angles[0], -c["max_elevation"], c["max_elevation"])
            self.last_los = los.copy()
        # Deliberately preserve C++ per-frame difference (no /dt).
        self.yaw_rate = float(np.clip(c["k1_yaw"]*self.ex + c["k2_yaw"]*(self.ex-self.last_ex),
                                      -c["max_yaw_rate"], c["max_yaw_rate"]))
        self.last_ex = self.ex

    def command(self, self_velocity):
        c = self.c
        measured = np.asarray(self_velocity, dtype=np.float32).astype(float)
        speed = np.clip(np.linalg.norm(measured) + c["d_gain"], 0., c["speed_cmd"])
        elevation, azimuth = self.angles
        v = speed * np.array([math.cos(elevation)*math.sin(azimuth),
                              math.cos(elevation)*math.cos(azimuth), math.sin(elevation)])
        # Match C++ float raw commands and the float ROS message boundary.
        v = v.astype(np.float32)
        correction = np.clip(np.float32(c["k_ey"]*self.ey),
                             np.float32(-c["max_vertical_correction"]), np.float32(c["max_vertical_correction"]))
        v[2] = np.float32(v[2]+correction)
        return v.astype(float), float(np.float32(self.yaw_rate))


class SetpointLimiter:
    def __init__(self, c, velocity, yaw_rate=0.):
        self.c = c
        self.velocity = np.array(velocity, dtype=float).copy()
        if not np.all(np.isfinite(self.velocity)):
            self.velocity[:] = 0.
        self.yaw_rate = yaw_rate if math.isfinite(yaw_rate) else 0.

    def update(self, target, yaw_target, dt):
        c = self.c
        target = np.asarray(target, dtype=float).copy()
        if not np.all(np.isfinite(target)):
            target[:] = 0.
        if not math.isfinite(yaw_target):
            yaw_target = 0.
        target[2] = np.clip(target[2], -c["max_vertical_speed"], c["max_vertical_speed"])
        norm = np.linalg.norm(target)
        if norm > c["speed_cmd"]:
            target *= c["speed_cmd"] / norm
        yaw_target = np.clip(yaw_target, -c["max_yaw_rate"], c["max_yaw_rate"])
        dt = np.clip(dt, 0., 0.05) if math.isfinite(dt) else 0.
        delta = target - self.velocity
        fraction = 1.
        xy = np.linalg.norm(delta[:2])
        if xy > 0:
            fraction = min(fraction, c["max_accel_xy"]*dt / xy)
        if abs(delta[2]) > 0:
            fraction = min(fraction, c["max_accel_z"]*dt / abs(delta[2]))
        self.velocity += fraction * delta
        self.yaw_rate += float(np.clip(yaw_target-self.yaw_rate, -c["max_yaw_accel"]*dt,
                                       c["max_yaw_accel"]*dt))
        return self.velocity.copy(), self.yaw_rate
