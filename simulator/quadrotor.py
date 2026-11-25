"""Official ISB thrust/body-rate model, with NED/FRD at simulator boundaries.

The ideal body-rate inner loop matches the upstream OCP: no motor/torque model.
"""
from dataclasses import dataclass
import math

import numpy as np

from .geometry import rotation
from .plant import State

GRAVITY = 9.8066
NED_TO_ENU = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
FRD_TO_FLU = np.diag([1., -1., -1.])


def unit_quaternion(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid attitude quaternion")
    return q / norm


def quaternion_matrix(q):
    w, x, y, z = unit_quaternion(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def matrix_quaternion(r):
    r = np.asarray(r, dtype=float)
    if np.trace(r) > 0:
        s = 2*math.sqrt(1+np.trace(r))
        q = [s/4, (r[2, 1]-r[1, 2])/s, (r[0, 2]-r[2, 0])/s, (r[1, 0]-r[0, 1])/s]
    else:
        i = int(np.argmax(np.diag(r)))
        j, k = (i+1) % 3, (i+2) % 3
        s = 2*math.sqrt(max(0., 1+r[i, i]-r[j, j]-r[k, k]))
        q = np.zeros(4)
        q[0] = (r[k, j]-r[j, k])/s
        q[i+1] = s/4
        q[j+1] = (r[j, i]+r[i, j])/s
        q[k+1] = (r[k, i]+r[i, k])/s
    q = unit_quaternion(q)
    return q if q[0] >= 0 else -q


def bearing_quaternion(ray):
    """Spin-free quaternion rotating the optical +z axis onto a camera ray."""
    ray = np.asarray(ray, dtype=float)
    norm = np.linalg.norm(ray)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid camera bearing")
    ray = ray/norm
    if ray[2] < -1+1e-10:
        return np.array([0., 1., 0., 0.])
    return unit_quaternion([1+ray[2], -ray[1], ray[0], 0.])


@dataclass
class BodyRateCommand:
    thrust: float
    rates_frd: np.ndarray


class QuadrotorState(State):
    def __init__(self, position, velocity, yaw):
        super().__init__(position, velocity, yaw)
        self.quaternion = matrix_quaternion(NED_TO_ENU @ rotation(0., 0., yaw) @ FRD_TO_FLU)
        self.body_rates_frd = np.zeros(3)

    def sync_attitude(self):
        r = NED_TO_ENU.T @ quaternion_matrix(self.quaternion) @ FRD_TO_FLU
        self.roll = math.atan2(r[2, 1], r[2, 2])
        self.pitch = math.asin(float(np.clip(-r[2, 0], -1., 1.)))
        self.yaw = math.atan2(r[1, 0], r[0, 0])
        p, q, rr = self.body_rates_frd
        cp = math.cos(self.pitch)
        self.yaw_rate = (q*math.sin(self.roll)+rr*math.cos(self.roll))/max(1e-9, cp)


def derivative(x, thrust, rates_flu):
    """p,q(wxyz),v in official ENU/FLU coordinates, same equations as ACADO."""
    w, xq, y, z = x[3:7]
    wx, wy, wz = rates_flu
    qdot = .5*np.array([-wx*xq-wy*y-wz*z, wx*w+wz*y-wy*z,
                        wy*w-wz*xq+wx*z, wz*w+wy*xq-wx*y])
    acceleration = np.array([2*(w*y+xq*z)*thrust,
                             2*(y*z-w*xq)*thrust,
                             (1-2*xq*xq-2*y*y)*thrust-GRAVITY])
    return np.r_[x[7:10], qdot, acceleration]


def advance_quadrotor(state, command, dt):
    old_v = state.velocity.copy()
    x = np.r_[NED_TO_ENU @ state.position, state.quaternion, NED_TO_ENU @ state.velocity]
    rates = FRD_TO_FLU @ command.rates_frd
    k1 = derivative(x, command.thrust, rates)
    k2 = derivative(x+.5*dt*k1, command.thrust, rates)
    k3 = derivative(x+.5*dt*k2, command.thrust, rates)
    k4 = derivative(x+dt*k3, command.thrust, rates)
    x += dt/6*(k1+2*k2+2*k3+k4)
    state.position = NED_TO_ENU.T @ x[:3]
    state.velocity = NED_TO_ENU.T @ x[7:10]
    state.quaternion = unit_quaternion(x[3:7])
    state.body_rates_frd = command.rates_frd.copy()
    state.sync_attitude()
    return (state.velocity-old_v)/dt


def recovery_command(state, velocity_ned, yaw_rate_ned, plant, limits):
    """Own-state-only velocity/heading recovery outside NMPC interception.

    The old phase machine supplies coasting/braking/searching setpoints. Its
    velocity and yaw time constants define this geometric recovery loop.
    """
    a = (np.asarray(velocity_ned)-state.velocity)/plant["velocity_tau"]
    horizontal = np.linalg.norm(a[:2])
    if horizontal > plant["max_accel_xy"]:
        a[:2] *= plant["max_accel_xy"]/horizontal
    a[2] = np.clip(a[2], -plant["max_accel_z"], plant["max_accel_z"])
    force = NED_TO_ENU @ a + np.array([0., 0., GRAVITY])
    z = force/np.linalg.norm(force)
    r = quaternion_matrix(state.quaternion)
    heading = NED_TO_ENU @ np.array([math.cos(state.yaw), math.sin(state.yaw), 0.])
    y = np.cross(z, heading)
    y /= max(1e-12, np.linalg.norm(y))
    desired = np.column_stack((np.cross(y, z), y, z))
    error = .5*(r.T @ desired-desired.T @ r)
    rates = np.array([error[2, 1], error[0, 2], error[1, 0]])/plant["yaw_tau"]
    rates += r.T @ np.array([0., 0., -yaw_rate_ned])
    bounds = np.array([limits["max_bodyrate_"+axis] for axis in "xyz"])
    rates = np.clip(rates, -bounds, bounds)
    thrust = float(np.clip(force @ r[:, 2], limits["min_thrust"], limits["max_thrust"]))
    return BodyRateCommand(thrust, FRD_TO_FLU @ rates)
