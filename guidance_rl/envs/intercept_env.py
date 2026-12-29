"""V5 NED acceleration intercept environment (20 Hz V5.2 / 50 Hz V5.3).

The Actor sees only the 26-D camera/SVPN-TTC/ego feature vector. The Critic
additionally receives a 9-D privileged simulation state. This environment is
purpose-built to match the ROS state-machine action overrides and action scales.

V5.3 adds:
* configurable policy period (`dynamics.dt=0.02` => 50 Hz; V5.2 stays 0.05);
* a bounded PPO-owned loss-recovery window (`loss.policy_recovery_steps`);
* PUFO-inspired reward v5.0 terms, all opt-in via `env.reward` keys so V5.2
  configs remain bit-for-bit reward-compatible.
"""
import math
import numpy as np

from ..config import load_config
from ..geometry import (euler_to_r_b2n, project_to_pixel, camera_ray_from_pixel,
                        segment_min_distance)
from ..svpn_ttc import CameraModel, TTCConfig, BoxMeasurement, SVPNTTCController
from ..features import (FeatureBuilder, encode_teacher_action, decode_action,
                        wrap_angle, OBS_DIM, ACT_DIM, OBS_INDEX)
from .dynamics import AccelerationDynamics, AccelerationLimiter
from .target_motion import TargetMotion
from .impairment import DetectionImpairment

PRIV_DIM = 9


def fov_risk_penalty(observation, weight):
    """Quadratic penalty on the named FOV-risk feature (not detection age)."""
    obs = np.asarray(observation, dtype=np.float32).reshape(OBS_DIM)
    risk = float(np.clip(obs[OBS_INDEX["fov_risk"]], 0.0, 1.0))
    return -float(weight) * risk * risk


class SVPNTTCInterceptEnv:
    """One episode of the SVPN-TTC teacher / RL guidance task."""
    def __init__(self, cfg=None, mode="mixed", seed=None):
        self.cfg = cfg or load_config()
        self.mode = mode
        self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.dt = float(c.dynamics.dt)  # policy / camera update period (20 Hz V5.2, 50 Hz V5.3)
        self.inner_dt = float(c.dynamics.control_dt)  # PX4 acceleration limiter period (200 Hz)
        self.substeps = int(round(self.dt / self.inner_dt))
        self.hit_radius = float(c.env.hit_radius)
        self.max_steps = int(c.env.episode_max_steps)
        self.camera = CameraModel(c.camera.fx, c.camera.fy, c.camera.cx, c.camera.cy,
                                  c.camera.width, c.camera.height)
        teacher_fields = {k: getattr(c.svpn_ttc, k) for k in TTCConfig.__dataclass_fields__}
        self.ttc_cfg = TTCConfig(**teacher_fields)
        feature_fields = dict(teacher_fields)
        for k in TTCConfig.__dataclass_fields__:
            if hasattr(c.feature_ttc, k):
                feature_fields[k] = getattr(c.feature_ttc, k)
        self.feature_ttc_cfg = TTCConfig(**feature_fields)
        self.controller = SVPNTTCController(self.camera, self.ttc_cfg)
        self.feature_controller = SVPNTTCController(self.camera, self.feature_ttc_cfg)
        self.features = FeatureBuilder(
            self.camera, self.feature_ttc_cfg.ttc_max_s, c.features.age_max_s,
            c.action.accel_xy_max, c.action.accel_z_max, c.action.yaw_delta_max_rad)
        self.dynamics = AccelerationDynamics(c.dynamics)
        self.limiter = AccelerationLimiter(c.safety)
        self.action_cfg = c.action
        # Opt-in SITL perception model.  Absent/disabled => clean baseline.
        self.impairment = DetectionImpairment(getattr(c.env, "impairment", None))
        # Opt-in teacher-label low-pass filter (V5.3.1).  Used to test the
        # hypothesis that the z-channel label noise is a main jitter source.
        # Absent section or zero taus => teacher actions are bit-for-bit
        # unchanged.  When enabled it filters both the teacher rollout command
        # and the stored label, so data provenance records the setting.
        self.teacher_filter = getattr(c.env, "teacher_filter", None)
        self._teacher_acc_filtered = None
        self._teacher_yaw_filtered = None
        # Deferred recovery-bonus accounting (V5.3.1).  V5.3 paid immediately
        # on any reacquire; the new payout modes require the Actor window,
        # sustained visibility, or a terminal hit before paying.
        self._reacquire_pending_bonus = 0.0
        self._reacquire_visible_streak = 0
        self.recovery_steps = int(getattr(c.loss, "policy_recovery_steps", 0))
        self.observation_space_shape = (OBS_DIM,)
        self.action_space_shape = (ACT_DIM,)

    # ------------------------------------------------------------------
    # V5.2-PPO reward helpers. All new terms are opt-in through
    # `env.reward` keys; when the keys are absent the reward is bit-for-bit
    # identical to the delivered V5.2 baseline.
    # ------------------------------------------------------------------
    def set_hit_radius(self, hit_radius):
        """Update the terminal hit radius (used by PPO curriculum stages)."""
        radius = float(hit_radius)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"hit_radius must be positive and finite; got {hit_radius!r}")
        self.hit_radius = radius
        return self.hit_radius

    def _terminal_close_potential(self, distance):
        """Close-range PBRS potential, normalized to the terminal band.

        Phi(d) = w * clip((band - d) / (band - hit_radius), 0, 1) ** power.
        The potential is zero outside the terminal band, equals w at the hit
        radius and increases monotonically as the interceptor closes inside
        the band. With
        `r_t = gamma * Phi(s_{t+1}) - Phi(s_t)` the telescoping return rewards
        closing distance inside the band while remaining policy-invariant to
        loitering (no reward for staying put).
        """
        rw = self.cfg.env.reward
        weight = float(getattr(rw, "w_close_terminal", 0.0))
        if weight <= 0.0:
            return 0.0
        band = float(getattr(rw, "terminal_band_m", 1.5))
        power = float(getattr(rw, "terminal_close_power", 1.0))
        denom = max(band - float(self.hit_radius), 1e-6)
        progress = float(np.clip((band - float(distance)) / denom, 0.0, 1.0))
        return weight * (progress ** power)

    @staticmethod
    def _distance_gate(distance, gate_min, gate_max):
        """Return 1 outside the guarded band and fade to 0 inside it.

        Used for signals that saturate when the target bbox becomes larger
        than the image (e.g. FOV risk and bbox truncation at d < ~1.4 m).
        When gate_max <= gate_min the gate is disabled (returns 1.0).
        """
        lo, hi = float(gate_min), float(gate_max)
        if hi <= lo:
            return 1.0
        return float(np.clip((float(distance) - lo) / (hi - lo), 0.0, 1.0))

    # ------------------------------------------------------------------
    # V5.3 recovery / reward-v5.0 helpers.  These use simulator truth only
    # for reward shaping (like CPA); they never enter the 26-D Actor input.
    # ------------------------------------------------------------------
    def _actor_controls(self, valid, lost_count):
        """Whether the Actor owns this observation (visible or recovery window)."""
        if valid:
            return True
        return bool(self.recovery_steps > 0 and 0 < int(lost_count) <= self.recovery_steps)

    def _reward_geometry(self, rel):
        """True visibility, body-frame LOS error, approach/lateral velocity."""
        c = self.cfg
        rel = np.asarray(rel, dtype=np.float64).reshape(3)
        dist = float(np.linalg.norm(rel))
        if dist <= 1e-9:
            return {
                "dist": 0.0, "m_true": 1.0, "los_error_norm": 0.0,
                "v_app": 0.0, "v_lat_sq": 0.0,
            }
        r_hat = rel / dist
        roll, pitch, yaw = self.dynamics.roll, self.dynamics.pitch, self.dynamics.yaw
        r_b2n = euler_to_r_b2n(roll, pitch, yaw)
        r_b = r_b2n.T @ r_hat
        ang = float(math.atan2(math.hypot(float(r_b[1]), float(r_b[2])), float(r_b[0])))
        alpha_x = math.atan2(float(c.camera.width) * 0.5, float(c.camera.fx))
        los_error_norm = float(np.clip(ang / max(alpha_x, 1e-6), 0.0, 2.0))
        proj = project_to_pixel(
            rel, roll, pitch, yaw, c.camera.fx, c.camera.fy,
            c.camera.cx, c.camera.cy)
        if proj is None:
            m_true = 0.0
        else:
            u, v, _depth, _ = proj
            m_true = float(
                0.0 <= u < float(c.camera.width) and
                0.0 <= v < float(c.camera.height))
        relv = np.asarray(self.target_vel - self.dynamics.vel, dtype=np.float64)
        # Approach speed: positive when the interceptor closes along the LOS.
        # (relv = v_target - v_interceptor, so closing = -(relv . r_hat).)
        v_app = float(-(relv @ r_hat))
        v_lat_sq = max(0.0, float(relv @ relv) - v_app * v_app)
        return {
            "dist": dist,
            "m_true": m_true,
            "los_error_norm": los_error_norm,
            "v_app": v_app,
            "v_lat_sq": v_lat_sq,
        }

    def _hit_safety_quality(self, action_applied):
        """PUFO-style terminal safe-maneuver quality in [0, 1]."""
        rw = self.cfg.env.reward
        roll_scale = max(float(getattr(rw, "hit_safety_roll_scale", 0.4)), 1e-6)
        rate_scale = max(float(getattr(rw, "hit_safety_rate_scale", 0.8)), 1e-6)
        act_scale = max(float(getattr(rw, "hit_safety_action_scale", 1.0)), 1e-6)
        tilt = 0.5 * (abs(float(self.dynamics.roll)) + abs(float(self.dynamics.pitch)))
        rate = abs(float(self.dynamics.yaw_rate))
        act = float(np.linalg.norm(np.asarray(action_applied, dtype=np.float64)))
        q = math.exp(-(tilt / roll_scale) ** 2 - (rate / rate_scale) ** 2
                     - (act / act_scale) ** 2)
        return float(np.clip(q, 0.0, 1.0))

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        yaw0 = float(self.rng.uniform(-math.pi, math.pi))
        self.dynamics.reset(np.array([0.0, 0.0, c.env.standby_alt], dtype=np.float64), yaw0)
        mode = self.mode
        if mode == "mixed":
            mode = str(self.rng.choice(c.target.modes, p=c.target.mode_probs))
        self.episode_mode = mode
        r0 = float(self.rng.uniform(*c.env.spawn_range))
        az = yaw0 + float(self.rng.uniform(-c.env.spawn_az_jitter, c.env.spawn_az_jitter))
        if hasattr(c.target, "spawn_alt_offset_range"):
            # V5.2 SITL-calibrated elevation distribution: sample the target
            # altitude relative to the interceptor (NED, positive = above) and
            # cap the offset by the configured elevation angle so the target
            # starts inside the vertical FOV. The historical absolute altitude
            # sampling is retained as a fallback for older configs.
            low, high = [float(v) for v in c.target.spawn_alt_offset_range]
            max_offset = r0 * math.tan(math.radians(float(c.target.spawn_max_elevation_deg)))
            low = max(low, -max_offset)
            high = min(high, max_offset)
            if low > high:
                low = high = 0.0
            offset_above = float(self.rng.uniform(low, high))
            alt = float(self.dynamics.pos[2]) - offset_above
        else:
            alt = float(c.target.alt + self.rng.uniform(-c.target.alt_jitter, c.target.alt_jitter))
        center = self.dynamics.pos + np.array([r0 * math.cos(az), r0 * math.sin(az), 0.0])
        center[2] = alt
        self.target = TargetMotion(mode, c.target, self.rng)
        self.target_pos = self.target.reset(center)
        self.target_vel = np.zeros(3, dtype=np.float64)

        self.controller.reset()
        self.feature_controller.reset()
        self.features.reset()
        self.impairment.reset(self.rng)
        self._teacher_acc_filtered = None
        self._teacher_yaw_filtered = None
        self._reacquire_pending_bonus = 0.0
        self._reacquire_visible_streak = 0
        self.limiter.reset(yaw_ref=self.dynamics.yaw)
        self.t = 0.0
        self.steps = 0
        self.lost_count = 0
        self.min_dist = float(np.linalg.norm(self.target_pos - self.dynamics.pos))
        self.prev_dist = self.min_dist
        self.prev_cpa_potential = self._cpa_potential()
        self.prev_terminal_close_potential = self._terminal_close_potential(self.prev_dist)
        self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)
        self.prev_ttc = None
        self.last_output = None
        self.last_feature_output = None
        self.last_box = None
        self.last_det = None
        geom0 = self._reward_geometry(self.target_pos - self.dynamics.pos)
        self.prev_los_error_norm = geom0["los_error_norm"]
        self.prev_m_true = geom0["m_true"]
        obs, teacher, det, _ = self._observe(initial=True)
        info = self._info(
            teacher, det, recurrent_reset=True,
            recurrent_reset_reason="episode_start")
        return obs, info

    def _detect_raw(self):
        """Project the ground-truth target and apply the camera noise/miss model.

        Returns ``(det, truncated)``; ``det`` is ``(left, top, bw, bh)`` or
        ``None``.  This is the raw detector output before any SITL-domain
        latency/burst impairment is applied by ``self.impairment``.
        """
        c = self.cfg
        imp = self.impairment
        rel = self.target_pos - self.dynamics.pos
        p = project_to_pixel(rel, self.dynamics.roll, self.dynamics.pitch, self.dynamics.yaw,
                             self.camera.fx, self.camera.fy, self.camera.cx, self.camera.cy)
        if p is None:
            return None, False
        u, v, _rng, depth = p
        tw = float(c.camera.target_size_w) * (
            1.0 + float(self.rng.uniform(-c.camera.target_size_jitter, c.camera.target_size_jitter)))
        th = float(c.camera.target_size_h) * (
            1.0 + float(self.rng.uniform(-c.camera.target_size_jitter, c.camera.target_size_jitter)))
        w = max(1.0, self.camera.fx * tw / max(depth, 0.1))
        h = max(1.0, self.camera.fy * th / max(depth, 0.1))
        # SITL shows a nearly range-independent pixel jitter floor at long range
        # (bbox centre MAD ~6-14 px even for ~50 px boxes).  With the default
        # floor 0 this is exactly the baseline `max(1.0, frac * w)`.
        sigma = max(1.0, float(c.camera.pixel_noise_frac) * w * imp.pixel_noise_scale,
                    imp.pixel_noise_floor_px)
        if imp.uses_ar1:
            du, dv = imp.sample_pixel_noise(sigma)
        else:
            # Keep the exact baseline RNG draw order when AR(1) is disabled.
            du = float(self.rng.normal(0, sigma))
            dv = float(self.rng.normal(0, sigma))
        bias_u, bias_v = imp.pixel_bias(self.camera.fx, self.camera.fy)
        u_n = u + du + bias_u
        v_n = v + dv + bias_v
        size_noise = float(c.camera.size_noise_frac) * imp.size_noise_scale
        size_scale_w = max(0.3, 1.0 + float(self.rng.normal(0, size_noise)))
        size_scale_h = max(0.3, 1.0 + float(self.rng.normal(0, size_noise)))
        w_n = max(1.0, w * size_scale_w)
        h_n = max(1.0, h * size_scale_h)
        x0 = int(round(u_n - w_n / 2.0))
        y0 = int(round(v_n - h_n / 2.0))
        x1 = int(round(u_n + w_n / 2.0))
        y1 = int(round(v_n + h_n / 2.0))
        if x1 <= 0 or y1 <= 0 or x0 >= self.camera.width or y0 >= self.camera.height:
            return None, False
        left = max(0, x0)
        top = max(0, y0)
        right = min(int(self.camera.width), x1)
        bottom = min(int(self.camera.height), y1)
        bw, bh = right - left, bottom - top
        if bw < 2 or bh < 2:
            return None, False
        p_miss = imp.miss_scale * (
            float(c.camera.miss_base) + float(c.camera.miss_small_scale) *
            math.exp(-bw / max(float(c.camera.miss_small_px), 1e-6)))
        if self.rng.random() < min(1.0, max(0.0, p_miss)):
            return None, False
        det = (left, top, bw, bh)
        truncated = (left == 0 or top == 0 or right >= self.camera.width or bottom >= self.camera.height)
        return det, bool(truncated)

    def _detect(self):
        """Return the detection delivered to the policy after SITL impairments."""
        raw_det, raw_truncated = self._detect_raw()
        dist = float(np.linalg.norm(self.target_pos - self.dynamics.pos))
        det, truncated = self.impairment.apply(
            raw_det, raw_truncated, self.t, dist)
        if det is None:
            return None, None
        left, top, bw, bh = det
        # Delivered measurements are stamped at observation time; the observer
        # treats them exactly like the ROS node treats a delayed detection.
        box = BoxMeasurement(self.t, float(bw), float(bh), 1.0, True, bool(truncated))
        return det, box

    def _observe(self, initial=False):
        was_lost = self.lost_count > 0
        det, box = self._detect()
        reacquired = bool(det is not None and was_lost)
        reset_reason = "none"
        if reacquired:
            reset_reason = "reacquired"
            # Match the ROS node: reset the recurrent state and visual observer
            # history on re-acquisition, not at every short invalid frame.
            self.controller.reset()
            self.feature_controller.reset()
            self.features.reset()
            self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)
            self.prev_ttc = None

        if det is not None:
            u = det[0] + det[2] * 0.5
            v = det[1] + det[3] * 0.5
            ray = camera_ray_from_pixel(u, v, self.camera.fx, self.camera.fy,
                                        self.camera.cx, self.camera.cy)
            r_b2n = euler_to_r_b2n(self.dynamics.roll, self.dynamics.pitch, self.dynamics.yaw)
            self.last_output = self.controller.update(ray, box, r_b2n, self.t)
            self.last_feature_output = self.feature_controller.update(ray, box, r_b2n, self.t)
            self.last_box = box
            self.last_det = det
            self.lost_count = 0
        else:
            self.lost_count += 1
            # Match uav_rl_guidance: reset the deployed GRU when INTERCEPT
            # enters TRACK_LOST (lost_thresh=90), then reset again on reacquisition.
            if self.lost_count == int(self.cfg.loss.lost_steps):
                reset_reason = "track_lost_entry"

        self._last_recurrent_reset = reset_reason != "none"
        self._last_recurrent_reset_reason = reset_reason
        self._obs_valid = det is not None
        obs = self.features.build(
            det, self.last_feature_output, self.dynamics.vel,
            self.dynamics.roll, self.dynamics.pitch, self.dynamics.yaw,
            self.dt, self.prev_action)
        teacher = self._teacher_action(det)
        return obs, teacher, det, reacquired

    def _teacher_action(self, det):
        c = self.cfg
        if det is not None and self.last_output is not None:
            acc = np.asarray(self.last_output.acceleration_ned, dtype=np.float64)
            yaw_ref = float(self.last_output.yaw_ref)
            if (self.teacher_filter is not None
                    and bool(getattr(self.teacher_filter, "enabled", False))):
                acc, yaw_delta = self._filter_teacher_action(acc, yaw_ref)
            else:
                yaw_delta = wrap_angle(yaw_ref - self.dynamics.yaw)
            return encode_teacher_action(
                acc, yaw_delta,
                c.action.accel_xy_max, c.action.accel_z_max, c.action.yaw_delta_max_rad)
        # Blind frames have no teacher output; never carry a stale filter state
        # across a loss/reacquisition boundary.
        self._teacher_acc_filtered = None
        self._teacher_yaw_filtered = None
        acc = (np.zeros(3, dtype=np.float64) if self.lost_count < c.loss.coast_steps
               else -float(c.loss.brake_gain) * self.dynamics.vel)
        return encode_teacher_action(
            acc, 0.0, c.action.accel_xy_max, c.action.accel_z_max,
            c.action.yaw_delta_max_rad)

    def _filter_teacher_action(self, acc, yaw_ref):
        """First-order low-pass on the teacher acceleration/yaw-reference label."""
        tf = self.teacher_filter
        dt = max(float(self.dt), 0.0)
        if self._teacher_acc_filtered is None:
            self._teacher_acc_filtered = np.asarray(acc, dtype=np.float64).copy()
        prev = self._teacher_acc_filtered
        out = np.empty(3, dtype=np.float64)
        for axis, tau_name in ((0, "accel_xy_tau_s"), (1, "accel_xy_tau_s"),
                               (2, "accel_z_tau_s")):
            tau = float(getattr(tf, tau_name, 0.0))
            alpha = 1.0 if tau <= 0.0 else 1.0 - math.exp(-dt / max(tau, 1e-9))
            out[axis] = prev[axis] + alpha * (float(acc[axis]) - prev[axis])
        self._teacher_acc_filtered = out
        if self._teacher_yaw_filtered is None:
            self._teacher_yaw_filtered = float(yaw_ref)
        tau_yaw = float(getattr(tf, "yaw_tau_s", 0.0))
        alpha_yaw = 1.0 if tau_yaw <= 0.0 else 1.0 - math.exp(-dt / max(tau_yaw, 1e-9))
        yaw_prev = self._teacher_yaw_filtered
        self._teacher_yaw_filtered = yaw_prev + alpha_yaw * wrap_angle(float(yaw_ref) - yaw_prev)
        return out, wrap_angle(self._teacher_yaw_filtered - self.dynamics.yaw)

    def _cpa_potential(self):
        """Negative predicted closest-approach distance (privileged reward only).

        This uses simulator relative position/velocity only for reward shaping;
        neither the 26-D Actor observation nor the ROS deployment path receives it.
        """
        c = self.cfg.env.reward
        rel = np.asarray(self.target_pos - self.dynamics.pos, dtype=np.float64)
        relv = np.asarray(self.target_vel - self.dynamics.vel, dtype=np.float64)
        vv = float(relv @ relv)
        if vv <= 1e-8:
            t_cpa = 0.0
        else:
            t_cpa = float(np.clip(-(rel @ relv) / vv, 0.0, float(c.cpa_horizon_s)))
        d_cpa = float(np.linalg.norm(rel + t_cpa * relv))
        d_cpa = min(d_cpa, float(c.cpa_clip_m))
        return -d_cpa / max(float(c.cpa_scale_m), 1e-6)

    def _privileged(self):
        rel = self.target_pos - self.dynamics.pos
        relv = self.target_vel - self.dynamics.vel
        return np.concatenate([rel / 30.0, relv / 10.0, self.target_vel / 5.0]).astype(np.float32)

    def _info(self, teacher, det, recurrent_reset=False,
              recurrent_reset_reason="none"):
        valid = det is not None
        actor_controls = self._actor_controls(valid, self.lost_count)
        geom = self._reward_geometry(self.target_pos - self.dynamics.pos)
        out = self.last_feature_output
        return {
            "teacher_action": np.asarray(teacher, dtype=np.float32),
            "priv_obs": self._privileged(),
            "dist": float(np.linalg.norm(self.target_pos - self.dynamics.pos)),
            "valid": bool(valid),
            "true_visible": bool(geom["m_true"] > 0.5),
            "true_los_error_norm": float(geom["los_error_norm"]),
            "ttc_valid": bool(valid and out is not None and out.ttc_valid),
            "ttc_s": float(out.optical_ttc_s) if valid and out is not None and out.ttc_valid else float("inf"),
            "ttc_confidence": float(out.ttc_confidence) if valid and out is not None else 0.0,
            "fov_margin_x": float(out.fov_margin_x_rad) if valid and out is not None else -float("inf"),
            "fov_margin_y": float(out.fov_margin_y_rad) if valid and out is not None else -float("inf"),
            "fov_risk": float(out.fov_risk) if valid and out is not None else 1.0,
            "bbox_truncated": bool(valid and self.last_box is not None and self.last_box.truncated),
            "lost_count": int(self.lost_count),
            "policy_action_mask": float(actor_controls),
            "teacher_action_mask": float(valid),
            "action_source": (
                "svpn_ttc" if valid
                else ("policy_recovery" if actor_controls else "state_machine_override")),
            "recurrent_reset": bool(recurrent_reset),
            "recurrent_reset_reason": str(recurrent_reset_reason),
            "impairment_active": bool(self.impairment.active),
            "impairment_latency_frames": int(self.impairment.latency_frames),
            "episode_mode": str(self.episode_mode),
            "episode_speed_scale": float(getattr(self.target, "speed_scale", 1.0)),
            "teacher_filter_active": bool(
                self.teacher_filter is not None
                and bool(getattr(self.teacher_filter, "enabled", False))),
            "recovery_envelope": {
                "z_limit_mps2": getattr(self.cfg.loss,
                                        "recovery_accel_z_limit_mps2", None),
                "xy_limit_mps2": getattr(self.cfg.loss,
                                         "recovery_accel_xy_limit_mps2", None),
            },
            "reacquire_pending_bonus": float(self._reacquire_pending_bonus),
            "reacquire_visible_streak": int(self._reacquire_visible_streak),
        }

    def step(self, action):
        c = self.cfg
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(ACT_DIM), -1.0, 1.0)
        # V5.2: Actor only owns valid observations. V5.3: Actor also owns the
        # bounded loss-recovery window so PPO can learn to reacquire the target.
        policy_mask = float(self._actor_controls(self.lost_count == 0, self.lost_count))
        prev_action_before = self.prev_action.copy()

        # Match the deployment state machine: actor outputs are ignored while
        # target visibility is lost; PPO masks these transitions from actor loss.
        acc_cmd, yaw_delta_cmd = decode_action(
            action, c.action.accel_xy_max, c.action.accel_z_max, c.action.yaw_delta_max_rad)
        yaw_ref_cmd = wrap_angle(self.dynamics.yaw + yaw_delta_cmd)
        # Blind recovery safety envelope (V5.3).  While the Actor owns frames
        # without a valid detection, it may still point the camera and make a
        # bounded horizontal search, but cannot command large vertical/dive
        # accelerations based on stale observations.  V5.2 has no recovery and
        # no such keys, so its behaviour is untouched.
        action_effective = action.copy()
        if policy_mask > 0.5 and self.lost_count > 0:
            zlim = getattr(c.loss, "recovery_accel_z_limit_mps2", None)
            xylim = getattr(c.loss, "recovery_accel_xy_limit_mps2", None)
            if zlim is not None:
                zlim = float(zlim)
                acc_cmd[2] = float(np.clip(acc_cmd[2], -zlim, zlim))
            if xylim is not None:
                xylim = float(xylim)
                nxy = float(np.linalg.norm(acc_cmd[:2]))
                if nxy > xylim and nxy > 1e-12:
                    acc_cmd[:2] *= xylim / nxy
            action_effective = encode_teacher_action(
                acc_cmd, wrap_angle(yaw_ref_cmd - self.dynamics.yaw),
                c.action.accel_xy_max, c.action.accel_z_max,
                c.action.yaw_delta_max_rad)

        # The ROS node runs its acceleration/jerk limiter and PX4 setpoint loop
        # at 200 Hz while the policy updates at 20 Hz. Hold the actor command
        # for ten inner ticks and update the limiter/plant/target at 5 ms.
        hit = False
        step_min = float("inf")
        for _inner in range(self.substeps):
            if policy_mask > 0.5:
                desired_acc = acc_cmd
                desired_yaw_ref = yaw_ref_cmd
                action_applied = action_effective.copy()
            elif self.lost_count < c.loss.coast_steps:
                desired_acc = np.zeros(3, dtype=np.float64)
                desired_yaw_ref = self.dynamics.yaw
                action_applied = np.zeros(ACT_DIM, dtype=np.float32)
            else:
                desired_acc = -float(c.loss.brake_gain) * self.dynamics.vel
                search_rate = (float(c.loss.search_yaw_rate)
                               if self.lost_count >= c.loss.lost_steps else 0.0)
                desired_yaw_ref = wrap_angle(self.dynamics.yaw + search_rate * self.dt)
                action_applied = encode_teacher_action(
                    desired_acc, wrap_angle(desired_yaw_ref - self.dynamics.yaw),
                    c.action.accel_xy_max, c.action.accel_z_max,
                    c.action.yaw_delta_max_rad)

            limited_acc, limited_yaw_ref = self.limiter.update(
                desired_acc, desired_yaw_ref, self.inner_dt)
            p0, p1 = self.dynamics.step(limited_acc, limited_yaw_ref, self.inner_dt)
            t0 = self.target_pos.copy()
            self.t += self.inner_dt
            self.target_pos, self.target_vel = self.target.step(self.inner_dt, p1)
            step_min = min(
                step_min,
                segment_min_distance(p0, p1, t0, self.target_pos))
            if step_min < self.hit_radius:
                hit = True
                break

        rel = self.target_pos - self.dynamics.pos
        dist = float(np.linalg.norm(rel))
        self.min_dist = min(self.min_dist, step_min, dist)

        # The previous applied action is part of the next observation. _observe()
        # clears it on reacquisition to mirror resetPolicyState() in C++.
        self.prev_action = action_applied.copy()
        lost_before_observe = self.lost_count
        was_obs_valid = bool(getattr(self, "_obs_valid", False))
        obs, teacher, det, reacquired = self._observe()
        recurrent_reset = bool(self._last_recurrent_reset)
        recurrent_reset_reason = self._last_recurrent_reset_reason
        out = self.last_feature_output
        rw = c.env.reward
        # Preserve V5.2 per-second shaping semantics when the policy period
        # changes (V5.3: dt=0.02 => 50 Hz). At dt=0.05 these factors are 1.0,
        # so V5.2 rewards remain bit-for-bit unchanged. New V5.3 reward terms
        # are specified directly at 50 Hz and are not rescaled.
        step_scale = float(self.dt) / 0.05
        smooth_scale = 0.05 / max(float(self.dt), 1e-9)
        components = {}
        distance_scale = max(float(rw.distance_scale_m), 1e-6)
        components["distance_progress"] = float(rw.w_close * (self.prev_dist - dist) / distance_scale)
        # Optional close-range PBRS: stronger gradient for the final band
        # (needed to compress the 0.8 m baseline termination down to ~0.5 m).
        if float(getattr(rw, "w_close_terminal", 0.0)) > 0.0:
            terminal_close = self._terminal_close_potential(dist)
            components["terminal_close_progress"] = float(
                rw.potential_gamma * terminal_close - self.prev_terminal_close_potential)
            self.prev_terminal_close_potential = terminal_close
        cpa_potential = self._cpa_potential()
        components["cpa_progress"] = float(
            rw.w_cpa * (rw.potential_gamma * cpa_potential - self.prev_cpa_potential))
        self.prev_cpa_potential = cpa_potential
        components["time_penalty"] = -float(rw.time_penalty * step_scale)
        action_delta = action_applied - prev_action_before
        components["action_smoothness"] = -float(
            rw.w_smooth * smooth_scale * np.sum(action_delta ** 2))
        # Optional per-axis extra smoothing (V5.3.1).  The teacher label jitter
        # is dominated by the z channel, so a single isotropic penalty lets the
        # z channel dominate the cost while the xy/yaw channels still oscillate.
        w_smooth_z = float(getattr(rw, "w_smooth_z", 0.0))
        if w_smooth_z > 0.0:
            components["action_smoothness_z"] = -float(
                w_smooth_z * smooth_scale * float(action_delta[2]) ** 2)
        w_smooth_xy = float(getattr(rw, "w_smooth_xy", 0.0))
        if w_smooth_xy > 0.0:
            components["action_smoothness_xy"] = -float(
                w_smooth_xy * smooth_scale *
                (float(action_delta[0]) ** 2 + float(action_delta[1]) ** 2))

        # ---- V5.3 reward v5.0 (PUFO-inspired, all opt-in) ----------------
        # Terms are only added when their weight is non-zero, so V5.2 configs
        # keep exactly the same reward components and values as before.
        geom = self._reward_geometry(rel)
        m_true = geom["m_true"]
        e_norm = geom["los_error_norm"]
        w_visible = float(getattr(rw, "w_visible", 0.0))
        if w_visible > 0.0:
            components["visibility"] = float(w_visible * (2.0 * m_true - 1.0))
        w_los_error = float(getattr(rw, "w_los_error", 0.0))
        w_los_improve = float(getattr(rw, "w_los_improve", 0.0))
        if w_los_error > 0.0 or w_los_improve > 0.0:
            components["los_alignment"] = -float(w_los_error * e_norm)
            components["los_improve"] = float(
                w_los_improve * (self.prev_los_error_norm - e_norm))
        w_app = float(getattr(rw, "w_approach_speed", 0.0))
        w_lat = float(getattr(rw, "w_lateral_speed", 0.0))
        app_scale = max(float(getattr(rw, "approach_speed_scale_mps", 10.0)), 1e-6)
        lat_scale = max(float(getattr(rw, "lateral_speed_scale_mps", 5.0)), 1e-6)
        if w_app > 0.0 or w_lat > 0.0:
            if m_true > 0.5:
                components["approach_speed"] = float(
                    w_app * float(np.clip(geom["v_app"] / app_scale, -2.0, 2.0)))
                components["lateral_speed"] = -float(
                    w_lat * geom["v_lat_sq"] / (lat_scale * lat_scale))
            else:
                components["approach_speed"] = 0.0
                components["lateral_speed"] = 0.0
        w_roll_soft = float(getattr(rw, "w_roll_soft", 0.0))
        w_pitch_soft = float(getattr(rw, "w_pitch_soft", 0.0))
        w_body_rate = float(getattr(rw, "w_body_rate", 0.0))
        w_roll_rate = float(getattr(rw, "w_roll_rate", 0.0))
        w_pitch_rate = float(getattr(rw, "w_pitch_rate", 0.0))
        if (w_roll_soft > 0.0 or w_pitch_soft > 0.0 or w_body_rate > 0.0
                or w_roll_rate > 0.0 or w_pitch_rate > 0.0):
            tilt_max = max(float(self.dynamics.tilt_max), 1e-6)
            roll_soft = float(getattr(rw, "roll_soft_rad", 0.35))
            pitch_soft = float(getattr(rw, "pitch_soft_rad", 0.35))
            roll_ex = max(0.0, abs(float(self.dynamics.roll)) - roll_soft) / max(
                tilt_max - roll_soft, 1e-6)
            pitch_ex = max(0.0, abs(float(self.dynamics.pitch)) - pitch_soft) / max(
                tilt_max - pitch_soft, 1e-6)
            components["roll_pitch_soft"] = -float(
                w_roll_soft * roll_ex * roll_ex + w_pitch_soft * pitch_ex * pitch_ex)
            rate_scale = max(float(getattr(rw, "body_rate_scale_rad_s", 0.8)), 1e-6)
            components["body_rate"] = -float(
                w_body_rate * (float(self.dynamics.yaw_rate) / rate_scale) ** 2)
            att_scale = max(float(getattr(
                rw, "attitude_rate_scale_rad_s",
                getattr(rw, "body_rate_scale_rad_s", 0.8))), 1e-6)
            if w_roll_rate > 0.0:
                components["roll_rate"] = -float(
                    w_roll_rate * (float(self.dynamics.roll_rate) / att_scale) ** 2)
            if w_pitch_rate > 0.0:
                components["pitch_rate"] = -float(
                    w_pitch_rate * (float(self.dynamics.pitch_rate) / att_scale) ** 2)
        w_reacquire = float(getattr(rw, "w_reacquire_bonus", 0.0))
        reacquire_min = int(getattr(rw, "reacquire_min_lost_steps", 0))
        payout_mode = str(getattr(rw, "reacquire_payout", "immediate"))
        requires_actor_window = bool(getattr(
            rw, "reacquire_requires_actor_window", False))
        sustained_steps = max(1, int(getattr(
            rw, "reacquire_sustained_steps", 0)))

        def _pay_reacquire(amount):
            components["reacquire_bonus"] = (
                float(components.get("reacquire_bonus", 0.0)) + float(amount))

        # 1) Settle a bonus deferred by an earlier reacquisition.  A subsequent
        #    loss cancels it: transient "back in view" frames no longer pay.
        if self._reacquire_pending_bonus > 0.0:
            if det is None:
                self._reacquire_pending_bonus = 0.0
                self._reacquire_visible_streak = 0
            elif hit:
                _pay_reacquire(self._reacquire_pending_bonus)
                self._reacquire_pending_bonus = 0.0
                self._reacquire_visible_streak = 0
            elif payout_mode == "sustained":
                self._reacquire_visible_streak += 1
                if self._reacquire_visible_streak >= sustained_steps:
                    _pay_reacquire(self._reacquire_pending_bonus)
                    self._reacquire_pending_bonus = 0.0
                    self._reacquire_visible_streak = 0
            elif payout_mode == "hit":
                # Keep the credit until the episode resolves; it is paid only
                # if the target is actually hit before the next loss.
                pass

        # 2) New reacquisition event.
        if (reacquired and lost_before_observe >= max(1, reacquire_min)
                and w_reacquire > 0.0):
            in_actor_window = (
                self.recovery_steps > 0
                and 0 < int(lost_before_observe) <= int(self.recovery_steps))
            eligible = (not requires_actor_window) or in_actor_window
            if eligible:
                denom = max(int(self.recovery_steps), 1)
                speed_factor = float(np.clip(
                    1.0 - float(max(lost_before_observe - 1, 0)) / float(denom),
                    0.25, 1.0))
                bonus = float(w_reacquire * speed_factor)
                if payout_mode == "immediate":
                    _pay_reacquire(bonus)
                elif payout_mode == "sustained":
                    if hit or sustained_steps <= 1:
                        _pay_reacquire(bonus)
                    else:
                        self._reacquire_pending_bonus = bonus
                        self._reacquire_visible_streak = 1
                elif payout_mode == "hit":
                    if hit:
                        _pay_reacquire(bonus)
                    else:
                        self._reacquire_pending_bonus = bonus
                        self._reacquire_visible_streak = 0
        self.prev_los_error_norm = e_norm
        self.prev_m_true = m_true
        # ------------------------------------------------------------------

        fov_gate = self._distance_gate(
            dist,
            getattr(rw, "fov_risk_gate_min_dist_m", 0.0),
            getattr(rw, "fov_risk_gate_max_dist_m", 0.0),
        )
        truncated_gate = self._distance_gate(
            dist,
            getattr(rw, "truncated_gate_min_dist_m", 0.0),
            getattr(rw, "truncated_gate_max_dist_m", 0.0),
        )
        if det is not None:
            # Separate horizontal/vertical centering weights: failures are
            # dominated by horizontal FOV exits (|cx| ~0.77 at loss) while
            # successful terminal hits keep a systematic +cy pitch offset, so
            # taxing cy like cx mostly penalises good trajectories.
            w_cx = float(getattr(rw, "w_fov_cx", rw.w_fov))
            w_cy = float(getattr(rw, "w_fov_cy", rw.w_fov))
            components["bbox_center"] = -float(
                step_scale * (w_cx * float(obs[0]) ** 2 + w_cy * float(obs[1]) ** 2))
            edge_weight = float(getattr(rw, "w_fov_edge", 0.0)) * step_scale
            if edge_weight > 0.0:
                threshold = float(getattr(rw, "fov_edge_threshold", 0.7))
                ex = max(0.0, abs(float(obs[0])) - threshold)
                ey = max(0.0, abs(float(obs[1])) - threshold)
                components["bbox_edge"] = -float(edge_weight * (ex * ex + ey * ey))
            # Use the named V4 feature index. obs[11] is detection_age_norm,
            # not FOV risk; the old index silently made this penalty almost zero
            # on valid detections (age is reset to zero when visible).
            components["fov_risk"] = fov_gate * fov_risk_penalty(
                obs, float(rw.w_fov_risk) * step_scale)
            guard_weight = float(getattr(rw, "w_fov_risk_guard", 0.0)) * step_scale
            if guard_weight > 0.0:
                guard_threshold = float(getattr(rw, "fov_risk_guard_threshold", 0.7))
                risk = float(np.clip(obs[OBS_INDEX["fov_risk"]], 0.0, 1.0))
                components["fov_risk_guard"] = -float(
                    guard_weight * max(0.0, risk - guard_threshold) ** 2 * fov_gate)
            components["bbox_truncated"] = (
                -float(rw.w_truncated * step_scale) * truncated_gate
                if self.last_box and self.last_box.truncated else 0.0)
        else:
            components["bbox_center"] = 0.0
            components["fov_risk"] = 0.0
            components["bbox_truncated"] = 0.0
            components["detection_lost"] = -float(rw.invalid_penalty * step_scale)
            # Immediate loss-entry penalty: the transition that first makes the
            # target invisible still has transition_policy_mask=1, so this is
            # the only point where the loss can be credited directly to the
            # actor's action. It counteracts the long delayed timeout penalty.
            if policy_mask > 0.5 and was_obs_valid:
                loss_entry = float(getattr(rw, "loss_entry_penalty", 0.0))
                if loss_entry > 0.0:
                    components["loss_entry"] = -loss_entry
            edge_weight = float(getattr(rw, "w_fov_edge", 0.0))
            if edge_weight > 0.0:
                components["bbox_edge"] = 0.0

        # Committed-loss penalty: a single miss is common (detector `miss_base`
        # and 1-frame bbox dropouts occur in most successful episodes too), so
        # penalising every loss entry is wrong. Instead, once the target has
        # been invisible for `loss_commit_steps` consecutive policy frames
        # (default 10 frames = 0.5 s, matching C++ detection_timeout), emit one
        # immediate penalty. This moves the loss consequence close enough to
        # the causing action for GAE credit assignment, instead of relying on
        # the terminal timeout 210 frames later.
        commit_steps = int(getattr(rw, "loss_commit_steps", 0))
        commit_penalty = float(getattr(rw, "loss_commit_penalty", 0.0))
        if commit_steps > 0 and commit_penalty > 0.0 and self.lost_count == commit_steps:
            components["loss_commit"] = -commit_penalty

        # TTC progress is only compared across adjacent valid estimates. A gap,
        # re-acquisition, invalid TTC or confidence reset breaks the comparison.
        if (det is not None and out is not None and out.ttc_valid and
                self.prev_ttc is not None and not reacquired):
            rate = (float(self.prev_ttc) - float(out.optical_ttc_s)) / self.dt
            components["ttc_progress"] = float(
                rw.w_ttc_progress * step_scale *
                np.clip(rate, -rw.ttc_rate_clip, rw.ttc_rate_clip))
        else:
            components["ttc_progress"] = 0.0

        # Optional terminal-band payout gate: do not pay positive close-range
        # shaping on the transition that loses the target (unless it also hit).
        # This prevents rewarding a blind dive that happens to reduce distance.
        if (bool(getattr(rw, "terminal_close_requires_valid", False))
                and "terminal_close_progress" in components
                and det is None and not hit):
            components["terminal_close_progress"] = 0.0

        reward = float(sum(components.values()))
        self.steps += 1
        terminated = False
        truncated = False
        outcome = ""
        if hit:
            reward += float(rw.hit_bonus)
            components["terminal_hit"] = float(rw.hit_bonus)
            visible_hit_weight = float(getattr(rw, "w_visible_hit", 0.0))
            if visible_hit_weight > 0.0 and det is not None:
                components["terminal_visible_hit"] = float(visible_hit_weight)
                reward += float(visible_hit_weight)
            hit_quality_weight = float(getattr(rw, "w_hit_quality", 0.0))
            if hit_quality_weight > 0.0:
                quality = float(np.clip(
                    (self.hit_radius - step_min) / max(self.hit_radius, 1e-6),
                    0.0, 1.0))
                components["terminal_hit_quality"] = float(hit_quality_weight * quality)
                reward += float(hit_quality_weight * quality)
            hit_accuracy_weight = float(getattr(rw, "w_hit_accuracy", 0.0))
            if hit_accuracy_weight > 0.0:
                accuracy = float(np.clip(
                    (self.hit_radius - step_min) / max(self.hit_radius, 1e-6),
                    0.0, 1.0))
                value = float(hit_accuracy_weight * accuracy)
                components["terminal_hit_accuracy"] = value
                reward += value
            hit_safety_weight = float(getattr(rw, "w_hit_safety", 0.0))
            if hit_safety_weight > 0.0:
                value = float(hit_safety_weight * self._hit_safety_quality(action_applied))
                components["terminal_hit_safety"] = value
                reward += value
            hit_approach_weight = float(getattr(rw, "w_hit_approach", 0.0))
            if hit_approach_weight > 0.0:
                value = float(hit_approach_weight * float(np.clip(
                    geom["v_app"] / app_scale, -1.0, 1.0)))
                components["terminal_hit_approach"] = value
                reward += value
            terminated = True
            outcome = "hit"
        elif self.lost_count >= c.loss.lost_steps + c.loss.search_timeout_steps:
            reward -= float(rw.fov_lost_penalty)
            components["terminal_fov_lost"] = -float(rw.fov_lost_penalty)
            terminated = True
            outcome = "fov_lost"
        elif p1[2] > c.env.ground_z:
            reward -= float(rw.ground_penalty)
            components["terminal_ground"] = -float(rw.ground_penalty)
            terminated = True
            outcome = "ground"
        elif self.steps >= self.max_steps:
            reward -= float(rw.timeout_penalty)
            components["terminal_timeout"] = -float(rw.timeout_penalty)
            truncated = True
            outcome = "timeout"

        if det is not None and out is not None and out.ttc_valid:
            self.prev_ttc = float(out.optical_ttc_s)
        else:
            self.prev_ttc = None
        self.prev_dist = dist
        if reacquired:
            self.prev_action = np.zeros(ACT_DIM, dtype=np.float32)

        # Loss-event geometry (diagnostics only; never an Actor input).  Emitted
        # on the first blind frame after a visible frame so the 5 m/s FOV-loss
        # analysis (P0-3 / P0-2) can separate "physically unreachable" from
        # "policy did not recover" without re-simulating the episode.
        loss_event = None
        if was_obs_valid and det is None:
            horiz = math.hypot(float(rel[0]), float(rel[1]))
            out_prev = out
            loss_event = {
                "dist_m": float(dist),
                "bearing_rad": float(wrap_angle(
                    math.atan2(float(rel[1]), float(rel[0]))
                    - float(self.dynamics.yaw))),
                "elevation_rad": float(math.atan2(-float(rel[2]), max(horiz, 1e-9))),
                "los_error_norm": float(e_norm),
                "true_visible": bool(m_true > 0.5),
                "target_speed_mps": float(np.linalg.norm(self.target_vel)),
                "relative_speed_mps": float(np.linalg.norm(
                    self.target_vel - self.dynamics.vel)),
                "roll_deg": float(math.degrees(float(self.dynamics.roll))),
                "pitch_deg": float(math.degrees(float(self.dynamics.pitch))),
                "yaw_rate_rad_s": float(self.dynamics.yaw_rate),
                "roll_rate_rad_s": float(self.dynamics.roll_rate),
                "pitch_rate_rad_s": float(self.dynamics.pitch_rate),
                "los_rate_rad_s": float(
                    np.linalg.norm(out_prev.los_angular_velocity_ned)
                    if out_prev is not None else float("nan")),
                "fov_margin_x_rad": float(
                    getattr(out_prev, "fov_margin_x_rad", float("nan"))),
                "fov_margin_y_rad": float(
                    getattr(out_prev, "fov_margin_y_rad", float("nan"))),
                "bbox_cx": float(obs[0]),
                "bbox_cy": float(obs[1]),
                "lost_count": int(self.lost_count),
                "actor_owned": bool(policy_mask > 0.5),
                "in_recovery_window": bool(
                    0 < int(lost_before_observe) <= int(self.recovery_steps)),
            }

        info = self._info(
            teacher, det, recurrent_reset=recurrent_reset,
            recurrent_reset_reason=recurrent_reset_reason)
        info.update({
            "transition_policy_mask": policy_mask,
            "action_requested": action.copy(),
            "action_applied": action_applied.copy(),
            "reward_components": components,
        })
        if loss_event is not None:
            info["loss_event"] = loss_event
        if outcome:
            info.update(outcome=outcome, min_dist=float(self.min_dist),
                        episode_steps=int(self.steps), mode=self.episode_mode)
        return obs, float(reward), terminated, truncated, info


class VecInterceptEnv:
    """Small serial vector wrapper with auto-reset and final-observation retention."""
    def __init__(self, num_envs, cfg=None, mode="mixed", seed=0):
        self.envs = [SVPNTTCInterceptEnv(cfg, mode, seed + i) for i in range(num_envs)]
        self.num_envs = int(num_envs)

    def set_hit_radius(self, hit_radius):
        for env in self.envs:
            env.set_hit_radius(hit_radius)

    def reset(self):
        rows = [e.reset() for e in self.envs]
        obs = np.stack([x[0] for x in rows])
        infos = [x[1] for x in rows]
        priv = np.stack([x["priv_obs"] for x in infos])
        return obs, priv, infos

    def step(self, actions):
        obs_rows, priv_rows, rewards, terms, truncs, infos = [], [], [], [], [], []
        for env, action in zip(self.envs, actions):
            obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            if done:
                final_obs = obs.copy()
                final_priv = info["priv_obs"].copy()
                final_info = dict(info)
                reset_obs, reset_info = env.reset()
                info = dict(reset_info)
                info["final"] = final_info
                info["final_observation"] = final_obs
                info["final_priv"] = final_priv
                info["final_terminated"] = bool(terminated)
                info["final_truncated"] = bool(truncated)
                info["transition_policy_mask"] = final_info["transition_policy_mask"]
                info["action_requested"] = final_info["action_requested"]
                info["action_applied"] = final_info["action_applied"]
                info["reward_components"] = final_info["reward_components"]
                obs = reset_obs
            obs_rows.append(obs)
            priv_rows.append(info["priv_obs"])
            rewards.append(reward)
            terms.append(bool(terminated))
            truncs.append(bool(truncated))
            infos.append(info)
        return (np.stack(obs_rows), np.stack(priv_rows),
                np.asarray(rewards, dtype=np.float32),
                np.asarray(terms, dtype=np.float32),
                np.asarray(truncs, dtype=np.float32), infos)
