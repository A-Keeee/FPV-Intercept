"""Reduced-order velocity/yaw response, deliberately separate from guidance."""
from dataclasses import dataclass
import math

import numpy as np

from .geometry import wrap


@dataclass
class State:
    position: np.ndarray
    velocity: np.ndarray
    yaw: float
    yaw_rate: float = 0.
    roll: float = 0.
    pitch: float = 0.

    @property
    def attitude(self):
        return self.roll, self.pitch, self.yaw


def advance(state, command, yaw_command, dt, c):
    """Exact first-order v response per step, with bounded constant acceleration
    on saturated axes. Position uses the matching analytic integral.
    """
    old_v = state.velocity.copy()
    if c["model"] == "ideal":
        new_v = command.copy()
        displacement = command * dt
        new_rate = yaw_command
        yaw_delta = new_rate * dt
    else:
        tau = c["velocity_tau"]
        alpha = -math.expm1(-dt/tau)
        dv = (command-old_v) * alpha
        limited = dv.copy()
        xy = np.linalg.norm(limited[:2])
        if xy > c["max_accel_xy"]*dt:
            limited[:2] *= c["max_accel_xy"]*dt / xy
        limited[2] = np.clip(limited[2], -c["max_accel_z"]*dt, c["max_accel_z"]*dt)
        new_v = old_v + limited
        displacement = command*dt - (command-old_v)*tau*alpha
        # Saturated axes use constant acceleration over the step.
        saturated = np.abs(limited-dv) > 1e-14
        displacement[saturated] = (old_v + 0.5*limited)[saturated] * dt
        yaw_alpha = -math.expm1(-dt/c["yaw_tau"])
        new_rate = state.yaw_rate + (yaw_command-state.yaw_rate)*yaw_alpha
        yaw_delta = yaw_command*dt - (yaw_command-state.yaw_rate)*c["yaw_tau"]*yaw_alpha
    acceleration = (new_v-old_v)/dt
    state.position += displacement
    state.velocity = new_v
    state.yaw = wrap(state.yaw + yaw_delta)
    state.yaw_rate = float(new_rate)
    state.roll = state.pitch = 0.
    if c["attitude_from_accel"]:
        # Approximate thrust alignment; no rotor, torque or attitude-loop model.
        cy, sy = math.cos(state.yaw), math.sin(state.yaw)
        forward = cy*acceleration[0] + sy*acceleration[1]
        right = -sy*acceleration[0] + cy*acceleration[1]
        vertical = max(0.1, 9.81-acceleration[2])
        state.pitch = math.atan2(-forward, vertical)
        state.roll = math.atan2(right, math.hypot(forward, vertical))
    return acceleration
