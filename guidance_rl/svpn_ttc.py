"""Python reference implementation of the supplied SVPN-TTC controller.

The formulas and defaults mirror src/uav_vision_svpn_ttc/include/.../
svpn_ttc_controller.hpp. It is used as a BC teacher and to construct
actor observations; the ROS deployment node uses the original C++ observer.
"""
from collections import deque
from dataclasses import dataclass
import math
import numpy as np

from .geometry import unit, wrap_angle, R_C2B

@dataclass
class CameraModel:
    # roc_fpv_camera output after clockwise 90-degree rotation.
    fx: float = 1739.13043
    fy: float = 1739.13043
    cx: float = 539.5
    cy: float = 719.5
    width: float = 1080.0
    height: float = 1440.0

@dataclass
class TTCConfig:
    nominal_forward_speed_mps: float = 3.0
    cruise_acceleration_mps2: float = 1.5
    drag_coefficient_s_inv: float = 0.5
    max_total_acceleration_mps2: float = 6.0
    max_lateral_acceleration_mps2: float = 4.5
    # HG80 high-gain defaults mirror the deployment SVPN-TTC node (2026-12-21).
    # Configs (e.g. configs/svpn_ttc_v5_2.yaml) explicitly override these values.
    navigation_gain_base: float = 8.0
    navigation_gain_min: float = 6.0
    navigation_gain_max: float = 10.0
    ttc_gain_horizon_s: float = 1.5
    ttc_speed_horizon_s: float = 2.0
    min_cruise_factor: float = 0.55
    los_filter_tau_s: float = 0.08
    los_max_gap: float = 0.30
    scale_window_s: float = 0.50
    scale_min_samples: int = 5
    scale_gamma_min: float = 0.02
    scale_confidence_min: float = 0.35
    scale_shape_rate_sigma: float = 0.50
    scale_log_residual_sigma: float = 0.025
    scale_max_age: float = 0.25
    scale_reset_gap: float = 0.50
    truncated_confidence_scale: float = 0.65
    ttc_max_s: float = 30.0
    fov_prediction_horizon_s: float = 0.35
    fov_margin_deg: float = 2.0
    fov_warn_deg: float = 10.0
    fov_hard_deg: float = -2.0
    visibility_gain: float = 1.0
    visibility_time_constant_s: float = 1.0
    fov_throttle_gain: float = 0.40

@dataclass
class BoxMeasurement:
    timestamp: float
    width: float
    height: float
    confidence: float = 1.0
    valid: bool = True
    truncated: bool = False

@dataclass
class GuidanceOutput:
    acceleration_ned: np.ndarray
    los_ned: np.ndarray
    los_angular_velocity_ned: np.ndarray
    yaw_ref: float
    optical_ttc_s: float = math.inf
    ttc_valid: bool = False
    ttc_confidence: float = 0.0
    gamma_w_s_inv: float = 0.0
    gamma_h_s_inv: float = 0.0
    fov_margin_x_rad: float = -math.inf
    fov_margin_y_rad: float = -math.inf
    fov_risk: float = 1.0
    fov_infeasible: bool = True
    bbox_width_px: float = 0.0
    bbox_height_px: float = 0.0
    bbox_valid: bool = False
    bbox_truncated: bool = False
    navigation_gain: float = 0.0

class SphericalBearingObserver:
    def __init__(self, tau=0.08, max_gap=0.30):
        self.tau, self.max_gap = tau, max_gap
        self.reset()
    def reset(self):
        self.prev = None
        self.prev_t = None
        self.omega = np.zeros(3, dtype=np.float64)
    def update(self, bearing, timestamp):
        n = unit(bearing)
        if self.prev is None:
            self.prev, self.prev_t = n, float(timestamp)
            self.omega[:] = 0.0
            return self.omega.copy()
        dt = float(timestamp) - self.prev_t
        if not math.isfinite(dt) or dt <= 1e-6 or dt > self.max_gap:
            self.prev, self.prev_t = n, float(timestamp)
            self.omega[:] = 0.0
            return self.omega.copy()
        cross = np.cross(self.prev, n)
        sine = float(np.linalg.norm(cross))
        cosine = float(np.clip(np.dot(self.prev, n), -1.0, 1.0))
        angle = math.atan2(sine, cosine)
        measured = cross * (angle/(sine*dt)) if sine > 1e-9 else cross/dt
        alpha = dt/(self.tau+dt)
        self.omega = (1.0-alpha)*self.omega + alpha*measured
        self.omega -= n * float(np.dot(n, self.omega))
        self.prev, self.prev_t = n, float(timestamp)
        return self.omega.copy()

class OpticalTTCObserver:
    def __init__(self, camera, cfg):
        self.camera, self.cfg = camera, cfg
        self.reset()
    def reset(self):
        self.samples = deque()
        self.last_time = None
        self.estimate = dict(gw=0.0, gh=0.0, gamma=0.0, ttc=math.inf,
                             confidence=0.0, valid=False, count=0, residual=math.inf)
    @staticmethod
    def _median(values):
        return float(np.median(np.asarray(values, dtype=np.float64))) if values else 0.0
    @classmethod
    def _theil_sen(cls, ts, ys):
        slopes = []
        for i in range(len(ts)-1):
            for j in range(i+1, len(ts)):
                dt = ts[j]-ts[i]
                if abs(dt) > 1e-6:
                    slopes.append((ys[j]-ys[i])/dt)
        return cls._median(slopes)
    def update(self, box, query_time):
        c = self.cfg
        t = float(box.timestamp)
        if self.last_time is not None and (t <= self.last_time or t-self.last_time > c.scale_reset_gap):
            self.samples.clear()
        self.last_time = t
        if not box.valid or box.width <= 1.0 or box.height <= 1.0 or not math.isfinite(t):
            self.estimate = dict(gw=0.0, gh=0.0, gamma=0.0, ttc=math.inf,
                                 confidence=0.0, valid=False, count=len(self.samples), residual=math.inf)
            return self.estimate.copy()
        self.samples.append((t, math.log(box.width/self.camera.fx), math.log(box.height/self.camera.fy)))
        while self.samples and t-self.samples[0][0] > c.scale_window_s:
            self.samples.popleft()
        count = len(self.samples)
        if count < c.scale_min_samples:
            self.estimate = dict(gw=0.0, gh=0.0, gamma=0.0, ttc=math.inf,
                                 confidence=0.0, valid=False, count=count, residual=math.inf)
            return self.estimate.copy()
        ts = [s[0] for s in self.samples]
        yw = [s[1] for s in self.samples]
        yh = [s[2] for s in self.samples]
        gw, gh = self._theil_sen(ts, yw), self._theil_sen(ts, yh)
        gamma = 0.5*(gw+gh)
        bw = self._median([y-gw*t0 for t0,y in zip(ts,yw)])
        bh = self._median([y-gh*t0 for t0,y in zip(ts,yh)])
        rw = [abs(y-(bw+gw*t0)) for t0,y in zip(ts,yw)]
        rh = [abs(y-(bh+gh*t0)) for t0,y in zip(ts,yh)]
        residual = 0.5*(self._median(rw)+self._median(rh))
        fit_q = math.exp(-residual/max(c.scale_log_residual_sigma,1e-6))
        shape_q = math.exp(-abs(gw-gh)/c.scale_shape_rate_sigma)
        confidence = float(np.clip(box.confidence,0,1))*fit_q*shape_q
        if box.truncated:
            confidence *= c.truncated_confidence_scale
        fresh = (float(query_time)-self.samples[-1][0]) <= c.scale_max_age
        valid = fresh and gamma > c.scale_gamma_min and confidence >= c.scale_confidence_min
        self.estimate = dict(gw=gw, gh=gh, gamma=gamma,
                             ttc=min(1.0/gamma,c.ttc_max_s) if valid else math.inf,
                             confidence=float(np.clip(confidence,0,1)),
                             valid=bool(valid), count=count, residual=residual)
        return self.estimate.copy()

class BoxFOVPredictor:
    def __init__(self, camera, cfg):
        self.camera, self.cfg = camera, cfg
        self.alpha_x = math.atan2(camera.width*0.5, camera.fx)
        self.alpha_y = math.atan2(camera.height*0.5, camera.fy)
        self.reset()
    def reset(self):
        self.prev_theta = None
        self.prev_t = None
    def update(self, ray, box, scale):
        c = self.cfg
        ray = unit(ray)
        if not box.valid or ray[2] <= 1e-8:
            self.reset()
            return dict(mx=-math.inf,my=-math.inf,risk=1.0,infeasible=True,
                        theta_x=0.0,theta_y=0.0,theta_dot_x=0.0,theta_dot_y=0.0)
        theta = np.array([math.atan2(ray[0],ray[2]), math.atan2(ray[1],ray[2])])
        theta_dot = np.zeros(2)
        if self.prev_theta is not None:
            dt = box.timestamp-self.prev_t
            if 1e-6 < dt <= c.los_max_gap:
                theta_dot[0] = wrap_angle(theta[0]-self.prev_theta[0])/dt
                theta_dot[1] = wrap_angle(theta[1]-self.prev_theta[1])/dt
        self.prev_theta, self.prev_t = theta, box.timestamp
        beta_x = math.atan2(max(box.width,0.0),2.0*self.camera.fx)
        beta_y = math.atan2(max(box.height,0.0),2.0*self.camera.fy)
        gw = max(0.0,scale["gw"]) if scale["confidence"] >= c.scale_confidence_min else 0.0
        gh = max(0.0,scale["gh"]) if scale["confidence"] >= c.scale_confidence_min else 0.0
        horizon = c.fov_prediction_horizon_s
        beta_x_pred = math.atan(math.tan(beta_x)*math.exp(min(20.0,gw*horizon)))
        beta_y_pred = math.atan(math.tan(beta_y)*math.exp(min(20.0,gh*horizon)))
        theta_x_pred = theta[0]+theta_dot[0]*horizon
        theta_y_pred = theta[1]+theta_dot[1]*horizon
        margin = math.radians(c.fov_margin_deg)
        mx = self.alpha_x-abs(theta_x_pred)-beta_x_pred-margin
        my = self.alpha_y-abs(theta_y_pred)-beta_y_pred-margin
        minimum = min(mx,my)
        warn, hard = math.radians(c.fov_warn_deg), math.radians(c.fov_hard_deg)
        risk = float(np.clip((warn-minimum)/max(warn-hard,1e-6),0,1))
        if box.truncated:
            risk = 1.0
            minimum = min(minimum,-1e-6)
        centred = abs(theta_x_pred)<math.radians(3) and abs(theta_y_pred)<math.radians(3)
        return dict(mx=mx,my=my,risk=risk,infeasible=bool(minimum<0 and centred),
                    theta_x=theta[0],theta_y=theta[1],
                    theta_dot_x=theta_dot[0],theta_dot_y=theta_dot[1])

class SVPNTTCController:
    def __init__(self, camera=None, cfg=None):
        self.camera = camera or CameraModel()
        self.cfg = cfg or TTCConfig()
        c = self.cfg
        steady_speed = c.cruise_acceleration_mps2/c.drag_coefficient_s_inv
        if abs(c.nominal_forward_speed_mps-steady_speed) > 0.05*c.nominal_forward_speed_mps:
            raise ValueError("nominal_forward_speed must approximately equal cruise_acceleration / drag_coefficient")
        self.bearing = SphericalBearingObserver(c.los_filter_tau_s,c.los_max_gap)
        self.ttc = OpticalTTCObserver(self.camera,c)
        self.fov = BoxFOVPredictor(self.camera,c)
    def reset(self):
        self.bearing.reset(); self.ttc.reset(); self.fov.reset()
    def update(self, camera_ray, box, body_to_ned, timestamp):
        c = self.cfg
        ray = unit(camera_ray)
        los = unit(np.asarray(body_to_ned,dtype=np.float64) @ R_C2B @ ray)
        omega = self.bearing.update(los,timestamp)
        scale = self.ttc.update(box,timestamp)
        fov = self.fov.update(ray,box,scale)
        forward = unit(np.asarray(body_to_ned)[:,0])
        cosine = float(np.clip(np.dot(forward,los),-1.0,1.0))
        v_nom = c.nominal_forward_speed_mps
        v_closing_nom = v_nom*max(0.0,cosine)
        n_gain = c.navigation_gain_base
        tau = math.inf
        cruise_factor = 1.0
        if scale["valid"]:
            tau = scale["ttc"]
            n_gain = c.navigation_gain_min + (c.navigation_gain_max-c.navigation_gain_min)*tau/(tau+c.ttc_gain_horizon_s)
            cruise_factor = float(np.clip(tau/c.ttc_speed_horizon_s,c.min_cruise_factor,1.0))
        a_pn = n_gain*v_closing_nom*np.cross(omega,forward)
        a_pn -= forward*float(np.dot(forward,a_pn))
        los_tangent = los-cosine*forward
        a_vis = c.visibility_gain*v_nom/c.visibility_time_constant_s*fov["risk"]*los_tangent
        throttle = max(c.min_cruise_factor,cruise_factor*(1.0-c.fov_throttle_gain*fov["risk"]))
        a_forward = c.cruise_acceleration_mps2*throttle*forward
        acceleration = a_forward+a_pn+a_vis
        longitudinal = float(np.dot(acceleration,forward))
        lateral = acceleration-longitudinal*forward
        lateral_norm = float(np.linalg.norm(lateral))
        if lateral_norm>c.max_lateral_acceleration_mps2:
            lateral *= c.max_lateral_acceleration_mps2/lateral_norm
        acceleration = longitudinal*forward+lateral
        total_norm = float(np.linalg.norm(acceleration))
        if total_norm>c.max_total_acceleration_mps2:
            acceleration *= c.max_total_acceleration_mps2/total_norm
        horizontal_los = math.hypot(los[0],los[1])
        yaw_ref = math.atan2(los[1], los[0]) if horizontal_los > 1e-6 else 0.0
        return GuidanceOutput(
            acceleration_ned=acceleration, los_ned=los, los_angular_velocity_ned=omega,
            yaw_ref=wrap_angle(yaw_ref), optical_ttc_s=scale["ttc"], ttc_valid=scale["valid"],
            ttc_confidence=scale["confidence"], gamma_w_s_inv=scale["gw"],
            gamma_h_s_inv=scale["gh"], fov_margin_x_rad=fov["mx"],
            fov_margin_y_rad=fov["my"], fov_risk=fov["risk"],
            fov_infeasible=fov["infeasible"], bbox_width_px=box.width,
            bbox_height_px=box.height, bbox_valid=box.valid,
            bbox_truncated=box.truncated, navigation_gain=n_gain)
