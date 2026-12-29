"""A minimal causal target-state estimator for the V5.3.5 bridge study.

This is a diagnostic baseline, not a production filter.  It consumes only
information already available to the deployed system: the delivered bbox and
camera geometry, plus own position.  It uses a constant-velocity Kalman filter
for target absolute position and velocity; the target's unknown acceleration
is represented by process noise.  The filter is used to test how much of the
true-state reference gap a causal estimator can recover.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..geometry import R_C2B, euler_to_r_b2n


@dataclass
class Measurement:
    target_position_ned: np.ndarray
    covariance: np.ndarray
    range_m: float
    truncated: bool


def target_position_measurement(env) -> Measurement | None:
    """Estimate target absolute position from the delivered bbox."""
    det = getattr(env, "last_det", None)
    if det is None:
        return None
    left, top, bw, bh = det
    if not (bw > 0.0 and bh > 0.0):
        return None
    cam = env.camera
    cc = env.cfg.camera
    u = float(left) + 0.5 * float(bw)
    v = float(top) + 0.5 * float(bh)
    depth_w = float(cam.fx) * float(cc.target_size_w) / max(float(bw), 1.0)
    depth_h = float(cam.fy) * float(cc.target_size_h) / max(float(bh), 1.0)
    # Use the height estimate as well as width: target size jitter/noise is
    # independent on the two axes.  Reject implausible low depths.
    depth = 0.5 * (depth_w + depth_h)
    if not math.isfinite(depth) or depth <= 0.05:
        return None
    p_cam = np.array([
        (u - float(cam.cx)) / float(cam.fx) * depth,
        (v - float(cam.cy)) / float(cam.fy) * depth,
        depth,
    ], dtype=np.float64)
    r_b2n = euler_to_r_b2n(env.dynamics.roll, env.dynamics.pitch, env.dynamics.yaw)
    p_ned = r_b2n @ (R_C2B @ p_cam)
    target_abs = np.asarray(env.dynamics.pos, dtype=np.float64) + p_ned
    rng = float(np.linalg.norm(p_ned))
    if not math.isfinite(rng) or rng < 1e-6:
        return None
    los = p_ned / rng
    truncated = bool(getattr(getattr(env, "last_box", None), "truncated", False))
    # Bbox size jitter is 25% (uniform) plus 10% Gaussian size noise; the
    # forward-depth uncertainty is therefore appreciable.  Pixel-angle noise
    # gives a much smaller transverse uncertainty.  Truncation inflates both.
    scale = 1.8 if truncated else 1.0
    sigma_range = scale * max(0.06, 0.18 * depth)
    sigma_transverse = scale * max(0.015, 0.015 * depth)
    cov = (sigma_transverse ** 2) * (np.eye(3) - np.outer(los, los))
    cov += (sigma_range ** 2) * np.outer(los, los)
    return Measurement(target_abs, cov, rng, truncated)


class TargetStateKalman:
    """Constant-velocity EKF on target absolute NED position/velocity."""

    def __init__(self, *, accel_sigma_mps2: float = 2.0,
                 initial_pos_sigma_m: float = 12.0,
                 initial_vel_sigma_mps: float = 6.0):
        self.accel_sigma = float(accel_sigma_mps2)
        self.initial_pos_sigma = float(initial_pos_sigma_m)
        self.initial_vel_sigma = float(initial_vel_sigma_mps)
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.initialized = False

    def _dt(self, dt: float) -> float:
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be positive and finite; got {dt!r}")
        return dt

    def initialize(self, measurement: Measurement):
        self.x = np.concatenate([
            np.asarray(measurement.target_position_ned, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        ])
        self.P = np.zeros((6, 6), dtype=np.float64)
        self.P[:3, :3] = (self.initial_pos_sigma ** 2) * np.eye(3)
        self.P[3:, 3:] = (self.initial_vel_sigma ** 2) * np.eye(3)
        self.initialized = True

    def predict(self, dt: float):
        if not self.initialized:
            return
        dt = self._dt(dt)
        F = np.eye(6, dtype=np.float64)
        F[:3, 3:] = dt * np.eye(3)
        q = self.accel_sigma ** 2
        Q = np.zeros((6, 6), dtype=np.float64)
        Q[:3, :3] = q * (dt ** 4 / 4.0) * np.eye(3)
        Q[:3, 3:] = q * (dt ** 3 / 2.0) * np.eye(3)
        Q[3:, :3] = q * (dt ** 3 / 2.0) * np.eye(3)
        Q[3:, 3:] = q * (dt ** 2) * np.eye(3)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, measurement: Measurement):
        if not self.initialized:
            self.initialize(measurement)
            return
        H = np.zeros((3, 6), dtype=np.float64)
        H[:, :3] = np.eye(3)
        z = np.asarray(measurement.target_position_ned, dtype=np.float64)
        R = np.asarray(measurement.covariance, dtype=np.float64)
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float64)
        # Joseph form keeps the covariance symmetric/positive in the presence
        # of large bbox-range outliers.
        self.P = (I - K @ H) @ self.P @ (I - K @ H).T + K @ R @ K.T

    @property
    def target_position_ned(self) -> np.ndarray:
        return self.x[:3]

    @property
    def target_velocity_ned(self) -> np.ndarray:
        return self.x[3:]


__all__ = ["Measurement", "TargetStateKalman", "target_position_measurement"]
