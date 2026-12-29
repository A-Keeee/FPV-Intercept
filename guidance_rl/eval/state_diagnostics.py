"""Diagnostic-only controllers for measuring the state-information gap.

These controllers are *not* deployments.  They deliberately use privileged
simulator target state to answer a narrow question: how much of the current
teacher's miss rate is caused by what the teacher can see vs. by the guidance
law or the FOV/action limits?  The production observation and action contracts
are untouched.

The normal teacher path remains the environment's ``teacher_action``.  The
diagnostic reference reproduces the SVPN guidance law but can substitute true
LOS, true LOS rate and/or true TTC/range for the vision-derived signals.  The
same action limits, FOV-risk term, dynamics and detection/FOV geometry are
used; recovery ownership is 0 unless the caller explicitly constructs a
``no_fov`` relaxation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from ..config import load_config
from ..envs import SVPNTTCInterceptEnv
from ..features import encode_teacher_action
from ..geometry import euler_to_r_b2n, wrap_angle
from .target_state_estimator import TargetStateKalman, target_position_measurement


DEFAULT_CONFIG = "configs/svpn_ttc_v5_3_ppo_eval_clean.yaml"
NO_FOV_STEPS = 10_000_000


@dataclass(frozen=True)
class ReferenceSpec:
    """Which signals come from true simulator state instead of vision."""

    name: str
    true_los: bool
    true_omega: bool
    true_ttc: bool
    ignore_fov: bool = False

    @property
    def uses_privileged_state(self) -> bool:
        return self.true_los or self.true_omega or self.true_ttc


# W1: current teacher, full true-state teacher, and a diagnostic no-FOV
# relaxation.  W2: one signal at a time plus the target-velocity-related
# combination.  "true_velocity" is the combination of true LOS rate and true
# TTC; target velocity enters the guidance law through those two quantities,
# so it is not separately identifiable without changing the law itself.
REFERENCE_SPECS = {
    "teacher": None,
    "true_state": ReferenceSpec("true_state", True, True, True),
    "true_state_no_fov": ReferenceSpec(
        "true_state_no_fov", True, True, True, ignore_fov=True),
    "true_los": ReferenceSpec("true_los", True, False, False),
    "true_omega": ReferenceSpec("true_omega", False, True, False),
    "true_ttc": ReferenceSpec("true_ttc", False, False, True),
    "true_velocity": ReferenceSpec("true_velocity", False, True, True),
}


def diagnostic_config(config_path: str, hit_radius: float, *,
                      recovery_steps: int = 0, no_fov: bool = False):
    """Return an isolated config for a diagnostic rollout.

    Only the diagnostic process mutates the returned object.  The production
    YAML/config objects remain unchanged.  ``no_fov`` is a deliberate
    relaxation for measuring the FOV/yaw contribution: the Actor owns all
    frames and the FOV-loss termination is pushed beyond the episode horizon.
    """
    cfg = load_config(config_path)
    cfg.env.hit_radius = float(hit_radius)
    cfg.loss.policy_recovery_steps = int(NO_FOV_STEPS if no_fov else recovery_steps)
    if no_fov:
        cfg.loss.lost_steps = int(NO_FOV_STEPS)
        cfg.loss.search_timeout_steps = int(NO_FOV_STEPS)
        cfg.loss.coast_steps = int(NO_FOV_STEPS)
    return cfg


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError("cannot normalize a zero/non-finite vector")
    return v / n


def _vision_signals(env) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return the teacher's current vision-derived (LOS, omega, TTC, FOV risk)."""
    out = env.last_output
    if out is None:
        raise RuntimeError("diagnostic reference requires an initialized observer")
    los = _unit(np.asarray(out.los_ned, dtype=np.float64))
    omega = np.asarray(out.los_angular_velocity_ned, dtype=np.float64)
    if not np.isfinite(omega).all():
        omega = np.zeros(3, dtype=np.float64)
    ttc = float(out.optical_ttc_s) if bool(out.ttc_valid) else math.inf
    fov_risk = float(out.fov_risk)
    return los, omega, ttc, fov_risk


def _true_signals(env) -> tuple[np.ndarray, np.ndarray, float]:
    rel = np.asarray(env.target_pos - env.dynamics.pos, dtype=np.float64)
    relv = np.asarray(env.target_vel - env.dynamics.vel, dtype=np.float64)
    dist = float(np.linalg.norm(rel))
    if dist < 1e-9:
        raise ValueError("target and interceptor coincide")
    los = rel / dist
    omega = np.cross(rel, relv) / (dist * dist)
    closing = -float(relv @ los)
    ttc = dist / closing if closing > 0.05 else math.inf
    return los, omega, ttc


def guidance_action(env, los: np.ndarray, omega: np.ndarray, tau: float,
                    fov_risk: float) -> np.ndarray:
    """Apply the SVPN guidance law to a caller-supplied state estimate.

    This is also the shared implementation used by the diagnostic reference
    controllers and the causal-estimator bridge.  It is not a deployment
    entry point.
    """
    c = env.cfg
    rw = c.svpn_ttc
    los = _unit(np.asarray(los, dtype=np.float64))
    omega = np.asarray(omega, dtype=np.float64)
    if not np.isfinite(omega).all():
        omega = np.zeros(3, dtype=np.float64)
    tau = float(tau)
    fov_risk = float(fov_risk) if math.isfinite(float(fov_risk)) else 0.0

    forward = euler_to_r_b2n(
        env.dynamics.roll, env.dynamics.pitch, env.dynamics.yaw)[:, 0]
    cosine = float(np.clip(forward @ los, -1.0, 1.0))
    v_nom = float(rw.nominal_forward_speed_mps)
    v_closing_nom = v_nom * max(0.0, cosine)

    if math.isfinite(tau) and tau > 0.0:
        n_gain = rw.navigation_gain_min + (
            rw.navigation_gain_max - rw.navigation_gain_min
        ) * tau / (tau + rw.ttc_gain_horizon_s)
        cruise_factor = float(np.clip(
            tau / rw.ttc_speed_horizon_s, rw.min_cruise_factor, 1.0))
    else:
        n_gain = rw.navigation_gain_base
        cruise_factor = 1.0

    a_pn = n_gain * v_closing_nom * np.cross(omega, forward)
    a_pn -= forward * float(forward @ a_pn)
    los_tangent = los - cosine * forward
    a_vis = (rw.visibility_gain * v_nom / rw.visibility_time_constant_s
             * fov_risk * los_tangent)
    throttle = max(
        rw.min_cruise_factor,
        cruise_factor * (1.0 - rw.fov_throttle_gain * fov_risk))
    a_forward = rw.cruise_acceleration_mps2 * throttle * forward
    acc = a_forward + a_pn + a_vis

    longitudinal = float(forward @ acc)
    lateral = acc - longitudinal * forward
    lateral_norm = float(np.linalg.norm(lateral))
    if lateral_norm > rw.max_lateral_acceleration_mps2:
        lateral *= rw.max_lateral_acceleration_mps2 / lateral_norm
    acc = longitudinal * forward + lateral
    total = float(np.linalg.norm(acc))
    if total > rw.max_total_acceleration_mps2:
        acc *= rw.max_total_acceleration_mps2 / total

    horizontal_los = math.hypot(float(los[0]), float(los[1]))
    yaw_ref = math.atan2(float(los[1]), float(los[0])) if horizontal_los > 1e-8 else 0.0
    yaw_delta = wrap_angle(yaw_ref - env.dynamics.yaw)
    return encode_teacher_action(
        acc, yaw_delta,
        c.action.accel_xy_max, c.action.accel_z_max,
        c.action.yaw_delta_max_rad)


def reference_action(env, info, spec: ReferenceSpec) -> np.ndarray:
    """Recompute the SVPN law with the requested true/vision signal mix."""
    if env.last_output is None:
        # On an invalid frame with normal recovery ownership this action is
        # ignored by the environment.  The no-FOV relaxation, however, must be
        # able to act immediately from true state.
        if not spec.ignore_fov:
            return np.zeros(4, dtype=np.float32)
        los_v = np.zeros(3, dtype=np.float64)
        los_v[0] = 1.0
        omega_v = np.zeros(3, dtype=np.float64)
        ttc_v = math.inf
        fov_risk_v = 0.0
    else:
        los_v, omega_v, ttc_v, fov_risk_v = _vision_signals(env)
    los_t, omega_t, ttc_t = _true_signals(env)

    los = los_t if spec.true_los else los_v
    omega = omega_t if spec.true_omega else omega_v
    tau = ttc_t if spec.true_ttc else ttc_v
    fov_risk = 0.0 if spec.ignore_fov else fov_risk_v
    return guidance_action(env, los, omega, tau, fov_risk)


def controller_action(controller: str, env, info) -> np.ndarray:
    """Return an action for a named W1/W2 controller."""
    if controller == "teacher":
        return np.asarray(info["teacher_action"], dtype=np.float32)
    if controller not in REFERENCE_SPECS or REFERENCE_SPECS[controller] is None:
        raise ValueError(f"Unknown diagnostic controller: {controller!r}")
    return reference_action(env, info, REFERENCE_SPECS[controller])


def estimated_state_action(env, estimator: TargetStateKalman, info=None) -> np.ndarray:
    """Run the same SVPN law on the causal filter's target-state estimate."""
    del info
    if not estimator.initialized:
        return np.zeros(4, dtype=np.float32)
    rel = estimator.target_position_ned - np.asarray(env.dynamics.pos, dtype=np.float64)
    relv = estimator.target_velocity_ned - np.asarray(env.dynamics.vel, dtype=np.float64)
    dist = float(np.linalg.norm(rel))
    if not math.isfinite(dist) or dist < 1e-8:
        return np.zeros(4, dtype=np.float32)
    los = rel / dist
    omega = np.cross(rel, relv) / (dist * dist)
    closing = -float(relv @ los)
    tau = dist / closing if closing > 0.05 else math.inf
    fov_risk = (float(env.last_output.fov_risk)
                if getattr(env, "last_output", None) is not None else 0.0)
    return guidance_action(env, los, omega, tau, fov_risk)


def run_episode(controller: str, config_path: str, hit_radius: float,
                seed: int, *, no_fov: bool = False,
                recovery_steps: int = 0) -> dict:
    """Run one fixed-seed episode with a diagnostic controller."""
    spec = REFERENCE_SPECS.get(controller)
    if spec is not None and spec.ignore_fov:
        no_fov = True
    cfg = diagnostic_config(
        config_path, hit_radius, recovery_steps=recovery_steps, no_fov=no_fov)
    env = SVPNTTCInterceptEnv(cfg, mode="mixed", seed=int(seed))
    obs, info = env.reset(seed=int(seed))
    done = False
    steps = 0
    estimator = TargetStateKalman() if controller == "estimated_state" else None
    position_errors = []
    velocity_errors = []
    if estimator is not None:
        measurement = (target_position_measurement(env)
                       if bool(info.get("valid", False)) else None)
        if measurement is not None:
            estimator.initialize(measurement)
            position_errors.append(float(np.linalg.norm(
                estimator.target_position_ned - np.asarray(env.target_pos))))
            velocity_errors.append(float(np.linalg.norm(
                estimator.target_velocity_ned - np.asarray(env.target_vel))))
    first_iteration = True
    while not done:
        if estimator is not None:
            already_initialized_at_reset = first_iteration and estimator.initialized
            if not first_iteration and estimator.initialized:
                estimator.predict(float(env.dt))
            if not already_initialized_at_reset:
                measurement = (target_position_measurement(env)
                               if bool(info.get("valid", False)) else None)
                if measurement is not None:
                    if estimator.initialized:
                        estimator.update(measurement)
                    else:
                        estimator.initialize(measurement)
                    position_errors.append(float(np.linalg.norm(
                        estimator.target_position_ned - np.asarray(env.target_pos))))
                    velocity_errors.append(float(np.linalg.norm(
                        estimator.target_velocity_ned - np.asarray(env.target_vel))))
            action = estimated_state_action(env, estimator, info)
        else:
            action = controller_action(controller, env, info)
        obs, _reward, term, trunc, info = env.step(action)
        done = bool(term or trunc)
        steps += 1
        first_iteration = False
        if steps > int(cfg.env.episode_max_steps) + 5:
            raise RuntimeError("diagnostic episode exceeded its configured horizon")
    outcome = str(info.get("outcome", "unknown"))
    return {
        "controller": controller,
        "hit_radius": float(hit_radius),
        "episode_seed": int(seed),
        "mode": str(env.episode_mode),
        "outcome": outcome,
        "hit": int(outcome == "hit"),
        "fov_lost": int(outcome == "fov_lost"),
        "ground": int(outcome == "ground"),
        "timeout": int(outcome == "timeout"),
        "min_dist": float(info.get("min_dist", env.min_dist)),
        "steps": int(steps),
        "episode_steps": int(info.get("episode_steps", steps)),
        "target_speed_mps": float(info.get("target_speed_mps", float("nan"))),
        "policy_recovery_steps": int(env.recovery_steps),
        "no_fov": bool(no_fov),
        "estimate_pos_rmse": float(np.sqrt(np.mean(np.square(position_errors))))
        if position_errors else float("nan"),
        "estimate_vel_rmse": float(np.sqrt(np.mean(np.square(velocity_errors))))
        if velocity_errors else float("nan"),
    }


__all__ = [
    "DEFAULT_CONFIG", "NO_FOV_STEPS", "REFERENCE_SPECS", "ReferenceSpec",
    "diagnostic_config", "reference_action", "controller_action", "run_episode",
]
