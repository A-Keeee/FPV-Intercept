"""Target truth. Analytic trajectories; seeded piecewise acceleration for random walk."""
import numpy as np

MODES = ("hover", "constant_velocity", "constant_acceleration", "circle", "sinusoidal",
         "zigzag", "figure_eight", "helix", "random_walk")


class Target:
    def __init__(self, config, duration, seed, self_position=None):
        self.c = config
        self.p0 = np.array(config["position"], dtype=float)
        self.v0 = np.array(config["velocity"], dtype=float)
        self.acc = np.array(config["acceleration"], dtype=float)
        self.mode = config["mode"]
        self.transverse_direction = None
        if self.mode not in MODES:
            raise ValueError(self.mode)
        if self.mode in ("constant_velocity", "constant_acceleration") and config.get("translation_frame", "world_vector") == "initial_los_perpendicular":
            origin = np.zeros(3) if self_position is None else np.asarray(self_position, dtype=float)
            separation = self.p0-origin
            xy = np.linalg.norm(separation[:2])
            # Fixed WORLD direction, never recomputed from the moving pursuer.
            # With vertically aligned origins every horizontal direction is
            # perpendicular; choose East deterministically.
            self.transverse_direction = (np.array([-separation[1], separation[0], 0.])/xy
                                         if xy > 1e-12 else np.array([0., 1., 0.]))
            self.v0 = config["speed"]*self.transverse_direction
            self.acc = (config["accel"]*self.transverse_direction
                        if self.mode == "constant_acceleration" else np.zeros(3))
        if self.mode == "random_walk":
            interval = config["random_interval"]
            n = int(np.ceil(duration / interval)) + 2
            rng = np.random.default_rng(seed)
            # Random motion is horizontal. Retain configured constant vertical velocity.
            samples = rng.normal(0, config["random_accel_std"], (n, 2))
            self.ps = [self.p0.copy()]
            self.vs = [self.v0.copy()]
            self.as_ = []
            limit = config["random_speed_limit"]
            v = self.v0.copy()
            v[:2] *= min(1.0, limit / max(np.linalg.norm(v[:2]), 1e-12))
            self.vs[0] = v.copy()
            for sample in samples:
                vn = v.copy()
                vn[:2] += sample * interval
                vn[:2] *= min(1.0, limit / max(np.linalg.norm(vn[:2]), 1e-12))
                a = (vn - v) / interval
                self.as_.append(a)
                self.ps.append(self.ps[-1] + v * interval + 0.5 * a * interval**2)
                self.vs.append(vn)
                v = vn

    def state(self, t):
        """Return position, velocity, acceleration at time t, in one shared NED frame."""
        c, p, v = self.c, self.p0.copy(), np.zeros(3)
        a = np.zeros(3)
        w, r = c["omega"], c["radius"]
        q = w * t
        if self.mode == "hover":
            pass
        elif self.mode == "constant_velocity":
            p += self.v0 * t
            v = self.v0.copy()
        elif self.mode == "constant_acceleration":
            p += self.v0 * t + 0.5 * self.acc * t**2
            v = self.v0 + self.acc * t
            a = self.acc.copy()
        elif self.mode in ("circle", "helix"):
            p += [r * (np.cos(q) - 1), r * np.sin(q), 0]
            v = np.array([-r*w*np.sin(q), r*w*np.cos(q), 0.0])
            a = np.array([-r*w*w*np.cos(q), -r*w*w*np.sin(q), 0.0])
            if self.mode == "helix":
                p[2] += c["helix_climb_rate"] * t
                v[2] = c["helix_climb_rate"]
        elif self.mode == "sinusoidal":
            amp = c["amplitude"]
            p += self.v0 * t + [0, amp*np.sin(q), 0]
            v = self.v0 + [0, amp*w*np.cos(q), 0]
            a[1] = -amp*w*w*np.sin(q)
        elif self.mode == "zigzag":
            half = c["zigzag_period"] / 2
            index = int(t / half)
            u = t - index * half
            sign = 1 if index % 2 == 0 else -1
            p += self.v0 * t
            p[1] += c["zigzag_speed"] * (u if sign > 0 else half - u)
            v = self.v0 + [0, sign*c["zigzag_speed"], 0]
            # Acceleration is zero between instantaneous velocity reversals.
        elif self.mode == "figure_eight":
            h = c["vertical_amplitude"]
            p += [r*np.sin(q), 0.5*r*np.sin(2*q), h*np.sin(q)]
            v = np.array([r*w*np.cos(q), r*w*np.cos(2*q), h*w*np.cos(q)])
            a = np.array([-r*w*w*np.sin(q), -2*r*w*w*np.sin(2*q), -h*w*w*np.sin(q)])
        elif self.mode == "random_walk":
            interval = c["random_interval"]
            index = min(int(t / interval), len(self.as_) - 1)
            u = t - index * interval
            a = self.as_[index].copy()
            v = self.vs[index] + a*u
            p = self.ps[index] + self.vs[index]*u + 0.5*a*u*u
        return p, v, a
