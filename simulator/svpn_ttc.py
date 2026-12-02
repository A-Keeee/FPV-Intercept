"""Fourth controller: spherical visual PN with optical-TTC adaptation.

The guidance interface consumes only:
  * monocular camera bearing reconstructed from the detected box centre,
  * detected box width/height/confidence/truncation and timestamp,
  * the interceptor's own attitude.

No target range, target position, target velocity, physical target size, or own
velocity is read by this module.  The simulator may use those quantities in
its plant, sensor projection, and offline evaluator only.
"""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

# Camera (right, down, forward) -> body FRD (forward, right, down).
R_C2B = np.array([[0.0, 0.0, 1.0],
                  [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0]], dtype=float)


def _unit(x, eps=1e-12):
    x = np.asarray(x, dtype=float)
    n = float(np.linalg.norm(x))
    if not np.isfinite(n) or n < eps:
        raise ValueError("Cannot normalize a zero or non-finite vector")
    return x / n


def _wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rotation(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr]
    ], dtype=float)


def _attitude_matrix(attitude):
    a = np.asarray(attitude, dtype=float)
    if a.shape == (3, 3):
        return a
    if a.shape != (3,):
        raise ValueError("own_attitude must be (roll,pitch,yaw) or a 3x3 rotation")
    return rotation(*a)


def _field(obj, name, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class TTCEstimate:
    gamma_w: float = 0.0
    gamma_h: float = 0.0
    gamma: float = 0.0
    ttc_s: float = math.inf
    confidence: float = 0.0
    valid: bool = False
    sample_count: int = 0
    residual: float = math.inf


@dataclass
class FOVEstimate:
    margin_x_rad: float = -math.inf
    margin_y_rad: float = -math.inf
    predicted_margin_rad: float = -math.inf
    risk: float = 1.0
    theta_x_rad: float = 0.0
    theta_y_rad: float = 0.0
    theta_dot_x_radps: float = 0.0
    theta_dot_y_radps: float = 0.0
    half_width_rad: float = 0.0
    half_height_rad: float = 0.0
    infeasible: bool = True


@dataclass
class GuidanceOutput:
    acceleration_ned: np.ndarray
    los_ned: np.ndarray
    los_angular_velocity_ned: np.ndarray
    nominal_closing_speed_mps: float
    navigation_gain: float
    optical_ttc_s: float
    ttc_valid: bool
    ttc_confidence: float
    gamma_w_s_inv: float
    gamma_h_s_inv: float
    pn_acceleration_ned: np.ndarray
    visibility_acceleration_ned: np.ndarray
    cruise_factor: float
    fov_margin_x_rad: float
    fov_margin_y_rad: float
    fov_risk: float
    fov_infeasible: bool
    bbox_width_px: float
    bbox_height_px: float
    bbox_valid: bool
    bbox_truncated: bool


class SphericalBearingObserver:
    """Geodesic finite-difference observer on S^2 with a first-order LPF.

    For two consecutive unit bearings n[k-1], n[k], the minimal rotation vector
    is axis*angle.  Its axis is parallel to n[k-1] x n[k].  The returned vector
    is the LOS angular velocity omega_L satisfying n_dot = omega_L x n.
    """

    def __init__(self, filter_tau=0.08, max_gap=0.30):
        self.filter_tau = float(filter_tau)
        self.max_gap = float(max_gap)
        self.reset()

    def reset(self):
        self.previous_n = None
        self.previous_time = None
        self.omega = np.zeros(3, dtype=float)

    def update(self, n, timestamp):
        n = _unit(n)
        t = float(timestamp)
        if self.previous_n is None or self.previous_time is None:
            self.previous_n = n.copy()
            self.previous_time = t
            self.omega[:] = 0.0
            return self.omega.copy()

        dt = t - self.previous_time
        if dt <= 1e-6 or dt > self.max_gap:
            self.previous_n = n.copy()
            self.previous_time = t
            self.omega[:] = 0.0
            return self.omega.copy()

        cross = np.cross(self.previous_n, n)
        sine = float(np.linalg.norm(cross))
        cosine = float(np.clip(self.previous_n @ n, -1.0, 1.0))
        angle = math.atan2(sine, cosine)
        if sine > 1e-9:
            omega_measured = cross * (angle / (sine * dt))
        else:
            omega_measured = cross / dt

        alpha = dt / (self.filter_tau + dt)
        self.omega = (1.0 - alpha) * self.omega + alpha * omega_measured
        # Remove any numerical component parallel to the current LOS.
        self.omega -= n * float(self.omega @ n)
        self.previous_n = n.copy()
        self.previous_time = t
        return self.omega.copy()


class OpticalTTCObserver:
    """Robust log-box-scale rate estimator; never receives physical target size.

    gamma_w = d/dt ln(w/fx), gamma_h = d/dt ln(h/fy).
    Under a rigid, constant-orientation target and a pinhole model these
    approximate -Z_dot/Z.  TTC=1/gamma is only emitted for positive expansion
    with sufficient fit and shape-consistency confidence.
    """

    def __init__(self, observer_config, parameters):
        self.fx = float(observer_config["focal_length"])
        self.fy = float(observer_config.get("focal_length_y", self.fx))
        self.c = parameters
        self.samples = deque()
        self.last_time = None
        self.estimate = TTCEstimate()

    @staticmethod
    def _theil_sen_slope(t, y):
        slopes = []
        for i in range(len(t)-1):
            dt = t[i+1:] - t[i]
            dy = y[i+1:] - y[i]
            good = np.abs(dt) > 1e-6
            slopes.extend((dy[good] / dt[good]).tolist())
        return float(np.median(slopes)) if slopes else 0.0

    def reset(self):
        self.samples.clear()
        self.last_time = None
        self.estimate = TTCEstimate()

    def update(self, measurement, query_time=None):
        valid = bool(_field(measurement, "valid", False))
        t = float(_field(measurement, "timestamp", 0.0))
        now = t if query_time is None else float(query_time)
        width = float(_field(measurement, "width", 0.0))
        height = float(_field(measurement, "height", 0.0))
        confidence = float(_field(measurement, "confidence", 0.0))
        truncated = bool(_field(measurement, "truncated", False))

        if self.last_time is not None and (t - self.last_time) > self.c["scale_reset_gap"]:
            self.samples.clear()
        self.last_time = t

        if not valid or width <= 1.0 or height <= 1.0:
            self.estimate = TTCEstimate(sample_count=len(self.samples))
            return self.estimate

        log_w = math.log(width / self.fx)
        log_h = math.log(height / self.fy)
        self.samples.append((t, log_w, log_h))
        while self.samples and (t - self.samples[0][0]) > self.c["scale_window_s"]:
            self.samples.popleft()

        count = len(self.samples)
        if count < self.c["scale_min_samples"]:
            self.estimate = TTCEstimate(sample_count=count)
            return self.estimate

        data = np.asarray(self.samples, dtype=float)
        ts = data[:, 0]
        gw = self._theil_sen_slope(ts, data[:, 1])
        gh = self._theil_sen_slope(ts, data[:, 2])
        gamma = 0.5 * (gw + gh)

        # Median absolute fit residual, robust to occasional box jitter.
        tw = float(np.median(data[:, 1] - gw * ts))
        th = float(np.median(data[:, 2] - gh * ts))
        rw = float(np.median(np.abs(data[:, 1] - (tw + gw * ts))))
        rh = float(np.median(np.abs(data[:, 2] - (th + gh * ts))))
        residual = 0.5 * (rw + rh)
        fit_quality = math.exp(-residual / max(self.c["scale_log_residual_sigma"], 1e-6))
        shape_quality = math.exp(-abs(gw - gh) / self.c["scale_shape_rate_sigma"])
        conf = float(np.clip(confidence, 0.0, 1.0)) * fit_quality * shape_quality
        if truncated:
            conf *= self.c["truncated_confidence_scale"]

        fresh = (now - float(data[-1, 0])) <= self.c["scale_max_age"]
        valid_ttc = bool(
            fresh and gamma > self.c["scale_gamma_min"]
            and conf >= self.c["scale_confidence_min"]
        )
        ttc = min(1.0 / gamma, self.c["ttc_max_s"]) if valid_ttc else math.inf
        self.estimate = TTCEstimate(
            gamma_w=gw, gamma_h=gh, gamma=gamma, ttc_s=ttc,
            confidence=float(np.clip(conf, 0.0, 1.0)), valid=valid_ttc,
            sample_count=count, residual=residual
        )
        return self.estimate


class BoxFOVPredictor:
    """Predict whether the complete measured box remains inside the camera FOV."""

    def __init__(self, observer_config, parameters):
        self.width = float(observer_config["image_width"])
        self.height = float(observer_config["image_height"])
        self.fx = float(observer_config["focal_length"])
        self.fy = float(observer_config.get("focal_length_y", self.fx))
        self.alpha_x = math.atan2(self.width * 0.5, self.fx)
        self.alpha_y = math.atan2(self.height * 0.5, self.fy)
        self.c = parameters
        self.previous_theta = None
        self.previous_time = None

    def reset(self):
        self.previous_theta = None
        self.previous_time = None

    def update(self, camera_ray, measurement, scale):
        ray = _unit(camera_ray)
        t = float(_field(measurement, "timestamp", 0.0))
        valid = bool(_field(measurement, "valid", False))
        if not valid or ray[2] <= 1e-8:
            self.previous_theta = None
            self.previous_time = None
            return FOVEstimate()

        theta = np.array([math.atan2(ray[0], ray[2]),
                          math.atan2(ray[1], ray[2])], dtype=float)
        theta_dot = np.zeros(2)
        if self.previous_theta is not None and self.previous_time is not None:
            dt = t - self.previous_time
            if 1e-6 < dt <= self.c["los_max_gap"]:
                theta_dot = np.array([
                    _wrap(theta[0] - self.previous_theta[0]),
                    _wrap(theta[1] - self.previous_theta[1])
                ]) / dt
        self.previous_theta = theta.copy()
        self.previous_time = t

        width = float(_field(measurement, "width", 0.0))
        height = float(_field(measurement, "height", 0.0))
        beta_x = math.atan2(max(width, 0.0), 2.0*self.fx)
        beta_y = math.atan2(max(height, 0.0), 2.0*self.fy)
        if scale.confidence >= self.c["scale_confidence_min"]:
            gw = max(0.0, float(scale.gamma_w))
            gh = max(0.0, float(scale.gamma_h))
        else:
            # Do not extrapolate box growth from a scale trend that failed
            # the shape/fit confidence gate.
            gw = gh = 0.0
        horizon = self.c["fov_prediction_horizon_s"]
        beta_x_pred = math.atan(math.tan(beta_x) * math.exp(min(20.0, gw*horizon)))
        beta_y_pred = math.atan(math.tan(beta_y) * math.exp(min(20.0, gh*horizon)))
        theta_x_pred = theta[0] + theta_dot[0]*horizon
        theta_y_pred = theta[1] + theta_dot[1]*horizon
        margin = math.radians(self.c["fov_margin_deg"])
        mx = self.alpha_x - abs(theta_x_pred) - beta_x_pred - margin
        my = self.alpha_y - abs(theta_y_pred) - beta_y_pred - margin
        minimum = min(mx, my)
        warn = math.radians(self.c["fov_warn_deg"])
        hard = math.radians(self.c["fov_hard_deg"])
        risk = float(np.clip((warn - minimum) / max(warn-hard, 1e-6), 0.0, 1.0))
        truncated = bool(_field(measurement, "truncated", False))
        if truncated:
            # A clipped detector box is direct evidence that full-box visibility
            # has already been lost; treat it as maximum visibility risk.
            risk = 1.0
            minimum = min(minimum, -1e-6)
        # If the centre is near the optical axis but the predicted box is too
        # large, steering cannot restore full-box visibility: report infeasible.
        centred = abs(theta_x_pred) < math.radians(3.0) and abs(theta_y_pred) < math.radians(3.0)
        infeasible = bool(minimum < 0.0 and centred)
        return FOVEstimate(
            margin_x_rad=mx, margin_y_rad=my, predicted_margin_rad=minimum,
            risk=risk, theta_x_rad=float(theta[0]), theta_y_rad=float(theta[1]),
            theta_dot_x_radps=float(theta_dot[0]), theta_dot_y_radps=float(theta_dot[1]),
            half_width_rad=beta_x, half_height_rad=beta_y, infeasible=infeasible
        )


class SVPNTTCController:
    """Spherical visual PN + TTC gain scheduling + box-aware visibility barrier.

    Nominal closing speed is based on a configured cruise-speed model and the
    measured body-forward direction.  It is not a measured target closing speed.
    This is valid under the stated forward-flight / slow-target assumption.
    """

    def __init__(self, config):
        self.observer_config = config["observer"]
        self.c = config["svpn_ttc"]
        self.bearing_observer = SphericalBearingObserver(
            self.c["los_filter_tau_s"], self.c["los_max_gap"])
        self.ttc_observer = OpticalTTCObserver(self.observer_config, self.c)
        self.fov_predictor = BoxFOVPredictor(self.observer_config, self.c)
        self.last_output = None

    def reset(self):
        self.bearing_observer.reset()
        self.ttc_observer.reset()
        self.fov_predictor.reset()
        self.last_output = None

    def update(self, camera_ray, box_measurement, own_attitude, timestamp):
        """Update from a camera ray, pixel box, and own attitude only."""
        ray = _unit(camera_ray)
        R_wb = _attitude_matrix(own_attitude)
        los = _unit(R_wb @ R_C2B @ ray)
        omega_los = self.bearing_observer.update(los, timestamp)
        scale = self.ttc_observer.update(box_measurement, timestamp)
        fov = self.fov_predictor.update(ray, box_measurement, scale)

        forward = _unit(R_wb[:, 0])
        cosine = float(np.clip(forward @ los, -1.0, 1.0))
        v_nom = float(self.c["nominal_forward_speed_mps"])
        v_closing_nom = v_nom * max(0.0, cosine)

        if scale.valid:
            tau = scale.ttc_s
            N = self.c["navigation_gain_min"] + (
                self.c["navigation_gain_max"] - self.c["navigation_gain_min"]
            ) * tau / (tau + self.c["ttc_gain_horizon_s"])
            cruise_factor = float(np.clip(
                tau / self.c["ttc_speed_horizon_s"],
                self.c["min_cruise_factor"], 1.0))
        else:
            tau = math.inf
            N = self.c["navigation_gain_base"]
            cruise_factor = 1.0

        # 3-D vector PNG: a_N = N * Vc * (omega_LOS x v_hat).
        a_pn = N * v_closing_nom * np.cross(omega_los, forward)
        a_pn -= forward * float(a_pn @ forward)

        # Visibility correction acts only when the predicted full-box margin
        # becomes small.  P_f*n is the tangent-plane direction toward the LOS.
        los_tangent = los - cosine * forward
        a_vis = (self.c["visibility_gain"] * v_nom
                 / self.c["visibility_time_constant_s"]
                 * fov.risk * los_tangent)

        throttle = max(
            self.c["min_cruise_factor"],
            cruise_factor * (1.0 - self.c["fov_throttle_gain"] * fov.risk)
        )
        a_forward = self.c["cruise_acceleration_mps2"] * throttle * forward
        acceleration = a_forward + a_pn + a_vis

        # Enforce total and lateral acceleration limits without introducing a
        # fictitious target-range term.
        longitudinal = float(acceleration @ forward)
        lateral = acceleration - longitudinal * forward
        lateral_norm = float(np.linalg.norm(lateral))
        lateral_limit = self.c["max_lateral_acceleration_mps2"]
        if lateral_norm > lateral_limit:
            lateral *= lateral_limit / lateral_norm
        acceleration = longitudinal * forward + lateral
        total_norm = float(np.linalg.norm(acceleration))
        total_limit = self.c["max_total_acceleration_mps2"]
        if total_norm > total_limit:
            acceleration *= total_limit / total_norm

        self.last_output = GuidanceOutput(
            acceleration_ned=acceleration.copy(), los_ned=los.copy(),
            los_angular_velocity_ned=omega_los.copy(),
            nominal_closing_speed_mps=v_closing_nom,
            navigation_gain=float(N), optical_ttc_s=float(tau),
            ttc_valid=bool(scale.valid), ttc_confidence=float(scale.confidence),
            gamma_w_s_inv=float(scale.gamma_w), gamma_h_s_inv=float(scale.gamma_h),
            pn_acceleration_ned=a_pn.copy(), visibility_acceleration_ned=a_vis.copy(),
            cruise_factor=float(throttle), fov_margin_x_rad=float(fov.margin_x_rad),
            fov_margin_y_rad=float(fov.margin_y_rad), fov_risk=float(fov.risk),
            fov_infeasible=bool(fov.infeasible),
            bbox_width_px=float(_field(box_measurement, "width", 0.0)),
            bbox_height_px=float(_field(box_measurement, "height", 0.0)),
            bbox_valid=bool(_field(box_measurement, "valid", False)),
            bbox_truncated=bool(_field(box_measurement, "truncated", False))
        )
        return self.last_output
