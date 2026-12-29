"""NED acceleration + absolute yaw-reference dynamics for the V5.2 Gym.

The Actor emits a relative yaw offset; the environment resolves it to an absolute
NED yaw reference. The limiter models a first-order yaw-reference filter plus a
bounded reference slew. Vehicle yaw follows the reference through a first-order
heading/rate response. This is a reduced-order SITL approximation, not PX4.
"""
import math
import numpy as np

G = 9.81


def wrap_angle(angle):
    return float(math.atan2(math.sin(float(angle)), math.cos(float(angle))))


class AccelerationLimiter:
    def __init__(self, cfg):
        self.total = float(cfg.max_total_accel)
        self.xy = float(cfg.max_accel_xy)
        self.z = float(cfg.max_accel_z)
        self.jerk = float(cfg.max_jerk)
        self.yaw_ref_slew_rate = float(cfg.max_yaw_ref_slew_rate)
        self.yaw_filter_tau = float(cfg.yaw_filter_tau_s)
        self.reset()

    def reset(self, yaw_ref=0.0):
        self.acc = np.zeros(3, dtype=np.float64)
        self.yaw_ref = wrap_angle(yaw_ref)

    def update(self, target, yaw_ref_target, dt):
        target = np.asarray(target, dtype=np.float64).reshape(3).copy()
        if not np.all(np.isfinite(target)):
            target[:] = 0.0
        target[2] = np.clip(target[2], -self.z, self.z)
        nxy = float(np.linalg.norm(target[:2]))
        if nxy > self.xy:
            target[:2] *= self.xy / nxy
        nt = float(np.linalg.norm(target))
        if nt > self.total:
            target *= self.total / nt

        dt = float(np.clip(dt, 0.0, 0.05))
        delta = target - self.acc
        nd = float(np.linalg.norm(delta))
        max_delta = self.jerk * dt
        if nd > max_delta and nd > 1e-12:
            delta *= max_delta / nd
        self.acc += delta

        if not math.isfinite(float(yaw_ref_target)):
            yaw_ref_target = self.yaw_ref
        yaw_error = wrap_angle(float(yaw_ref_target) - self.yaw_ref)
        alpha = dt / (self.yaw_filter_tau + dt) if dt > 0.0 else 0.0
        filtered_step = alpha * yaw_error
        max_step = self.yaw_ref_slew_rate * dt
        self.yaw_ref = wrap_angle(
            self.yaw_ref + float(np.clip(filtered_step, -max_step, max_step)))
        return self.acc.copy(), self.yaw_ref


class AccelerationDynamics:
    def __init__(self, cfg):
        self.cfg = cfg
        self.tau_acc = float(cfg.tau_acc)
        self.tau_yaw_rate = float(cfg.tau_yaw_rate)
        self.yaw_track_gain = float(cfg.yaw_track_gain)
        self.max_yaw_rate = float(cfg.max_yaw_rate)
        self.tau_att = float(cfg.tau_att)
        self.a_max = float(cfg.a_max)
        self.v_max = float(cfg.v_max)
        self.tilt_max = float(cfg.tilt_max)
        self.drag = float(cfg.velocity_damping_gain_s_inv)
        self.reset(np.zeros(3), 0.0)

    def reset(self, pos, yaw):
        self.pos = np.asarray(pos, dtype=np.float64).copy()
        self.vel = np.zeros(3, dtype=np.float64)
        self.yaw = wrap_angle(yaw)
        self.yaw_rate = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        # Finite-difference attitude rates (diagnostics/reward only; they do
        # not feed back into the plant).  V5.3.1 uses them to penalise roll/pitch
        # oscillation that the yaw-only body-rate reward could not see.
        self.roll_rate = 0.0
        self.pitch_rate = 0.0
        self.acc = np.zeros(3, dtype=np.float64)

    def step(self, acc_cmd, yaw_ref_cmd, dt):
        pos_prev = self.pos.copy()
        cmd = np.asarray(acc_cmd, dtype=np.float64)
        self.acc += (cmd - self.acc) * min(1.0, dt / max(self.tau_acc, 1e-4))
        an = float(np.linalg.norm(self.acc))
        if an > self.a_max:
            self.acc *= self.a_max / an
        actual_acc = self.acc - self.drag * self.vel
        self.vel += actual_acc * dt
        vn = float(np.linalg.norm(self.vel))
        if vn > self.v_max:
            self.vel *= self.v_max / vn
        self.pos += self.vel * dt

        yaw_error = wrap_angle(float(yaw_ref_cmd) - self.yaw)
        yaw_rate_target = float(np.clip(
            self.yaw_track_gain * yaw_error, -self.max_yaw_rate, self.max_yaw_rate))
        self.yaw_rate += (yaw_rate_target - self.yaw_rate) * min(
            1.0, dt / max(self.tau_yaw_rate, 1e-4))
        self.yaw = wrap_angle(self.yaw + self.yaw_rate * dt)

        a_fwd = actual_acc[0] * math.cos(self.yaw) + actual_acc[1] * math.sin(self.yaw)
        a_side = -actual_acc[0] * math.sin(self.yaw) + actual_acc[1] * math.cos(self.yaw)
        pitch_des = float(np.clip(-math.atan2(a_fwd, G), -self.tilt_max, self.tilt_max))
        roll_des = float(np.clip(math.atan2(a_side, G), -self.tilt_max, self.tilt_max))
        alpha_att = min(1.0, dt / max(self.tau_att, 1e-4))
        new_pitch = self.pitch + (pitch_des - self.pitch) * alpha_att
        new_roll = self.roll + (roll_des - self.roll) * alpha_att
        if dt > 0.0:
            self.pitch_rate = (new_pitch - self.pitch) / dt
            self.roll_rate = (new_roll - self.roll) / dt
        else:
            self.pitch_rate = 0.0
            self.roll_rate = 0.0
        self.pitch = new_pitch
        self.roll = new_roll
        return pos_prev, self.pos.copy()
