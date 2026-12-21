"""20 Hz NED acceleration intercept environment.

The Actor sees only the 26-D camera/SVPN-TTC/ego feature vector. The Critic
additionally receives a 9-D privileged simulation state. This environment is
purpose-built to match the ROS state-machine action overrides and action scales.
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
        self.dt = float(c.dynamics.dt)  # policy / camera update period (20 Hz)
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
        obs = self.features.build(
            det, self.last_feature_output, self.dynamics.vel,
            self.dynamics.roll, self.dynamics.pitch, self.dynamics.yaw,
            self.dt, self.prev_action)
        teacher = self._teacher_action(det)
        return obs, teacher, det, reacquired

    def _teacher_action(self, det):
        c = self.cfg
        if det is not None and self.last_output is not None:
            yaw_delta = wrap_angle(self.last_output.yaw_ref - self.dynamics.yaw)
            return encode_teacher_action(
                self.last_output.acceleration_ned, yaw_delta,
                c.action.accel_xy_max, c.action.accel_z_max, c.action.yaw_delta_max_rad)
        acc = (np.zeros(3, dtype=np.float64) if self.lost_count < c.loss.coast_steps
               else -float(c.loss.brake_gain) * self.dynamics.vel)
        return encode_teacher_action(
            acc, 0.0, c.action.accel_xy_max, c.action.accel_z_max,
            c.action.yaw_delta_max_rad)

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
        out = self.last_feature_output
        return {
            "teacher_action": np.asarray(teacher, dtype=np.float32),
            "priv_obs": self._privileged(),
            "dist": float(np.linalg.norm(self.target_pos - self.dynamics.pos)),
            "valid": bool(valid),
            "ttc_valid": bool(valid and out is not None and out.ttc_valid),
            "ttc_s": float(out.optical_ttc_s) if valid and out is not None and out.ttc_valid else float("inf"),
            "ttc_confidence": float(out.ttc_confidence) if valid and out is not None else 0.0,
            "fov_margin_x": float(out.fov_margin_x_rad) if valid and out is not None else -float("inf"),
            "fov_margin_y": float(out.fov_margin_y_rad) if valid and out is not None else -float("inf"),
            "fov_risk": float(out.fov_risk) if valid and out is not None else 1.0,
            "bbox_truncated": bool(valid and self.last_box is not None and self.last_box.truncated),
            "lost_count": int(self.lost_count),
            "policy_action_mask": float(valid),
            "action_source": ("svpn_ttc" if valid else "state_machine_override"),
            "recurrent_reset": bool(recurrent_reset),
            "recurrent_reset_reason": str(recurrent_reset_reason),
            "impairment_active": bool(self.impairment.active),
            "impairment_latency_frames": int(self.impairment.latency_frames),
        }

    def step(self, action):
        c = self.cfg
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(ACT_DIM), -1.0, 1.0)
        policy_mask = float(self.lost_count == 0)
        prev_action_before = self.prev_action.copy()

        # Match the deployment state machine: actor outputs are ignored while
        # target visibility is lost; PPO masks these transitions from actor loss.
        acc_cmd, yaw_delta_cmd = decode_action(
            action, c.action.accel_xy_max, c.action.accel_z_max, c.action.yaw_delta_max_rad)
        yaw_ref_cmd = wrap_angle(self.dynamics.yaw + yaw_delta_cmd)

        # The ROS node runs its acceleration/jerk limiter and PX4 setpoint loop
        # at 200 Hz while the policy updates at 20 Hz. Hold the actor command
        # for ten inner ticks and update the limiter/plant/target at 5 ms.
        hit = False
        step_min = float("inf")
        for _inner in range(self.substeps):
            if policy_mask > 0.5:
                desired_acc = acc_cmd
                desired_yaw_ref = yaw_ref_cmd
                action_applied = action.copy()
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
        obs, teacher, det, reacquired = self._observe()
        recurrent_reset = bool(self._last_recurrent_reset)
        recurrent_reset_reason = self._last_recurrent_reset_reason
        out = self.last_feature_output
        rw = c.env.reward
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
        components["time_penalty"] = -float(rw.time_penalty)
        components["action_smoothness"] = -float(
            rw.w_smooth * np.sum((action_applied - prev_action_before) ** 2))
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
                w_cx * float(obs[0]) ** 2 + w_cy * float(obs[1]) ** 2)
            edge_weight = float(getattr(rw, "w_fov_edge", 0.0))
            if edge_weight > 0.0:
                threshold = float(getattr(rw, "fov_edge_threshold", 0.7))
                ex = max(0.0, abs(float(obs[0])) - threshold)
                ey = max(0.0, abs(float(obs[1])) - threshold)
                components["bbox_edge"] = -float(edge_weight * (ex * ex + ey * ey))
            # Use the named V4 feature index. obs[11] is detection_age_norm,
            # not FOV risk; the old index silently made this penalty almost zero
            # on valid detections (age is reset to zero when visible).
            components["fov_risk"] = fov_gate * fov_risk_penalty(obs, rw.w_fov_risk)
            guard_weight = float(getattr(rw, "w_fov_risk_guard", 0.0))
            if guard_weight > 0.0:
                guard_threshold = float(getattr(rw, "fov_risk_guard_threshold", 0.7))
                risk = float(np.clip(obs[OBS_INDEX["fov_risk"]], 0.0, 1.0))
                components["fov_risk_guard"] = -float(
                    guard_weight * max(0.0, risk - guard_threshold) ** 2 * fov_gate)
            components["bbox_truncated"] = (
                -float(rw.w_truncated) * truncated_gate
                if self.last_box and self.last_box.truncated else 0.0)
        else:
            components["bbox_center"] = 0.0
            components["fov_risk"] = 0.0
            components["bbox_truncated"] = 0.0
            components["detection_lost"] = -float(rw.invalid_penalty)
            # Immediate loss-entry penalty: the transition that first makes the
            # target invisible still has transition_policy_mask=1, so this is
            # the only point where the loss can be credited directly to the
            # actor's action. It counteracts the long delayed timeout penalty.
            if policy_mask > 0.5:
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
                rw.w_ttc_progress * np.clip(rate, -rw.ttc_rate_clip, rw.ttc_rate_clip))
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

        info = self._info(
            teacher, det, recurrent_reset=recurrent_reset,
            recurrent_reset_reason=recurrent_reset_reason)
        info.update({
            "transition_policy_mask": policy_mask,
            "action_requested": action.copy(),
            "action_applied": action_applied.copy(),
            "reward_components": components,
        })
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
