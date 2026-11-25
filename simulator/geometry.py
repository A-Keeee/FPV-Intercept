"""Exact camera bearing; truth position is used only here and in evaluation."""
from dataclasses import dataclass
import math

import numpy as np

R_C2B = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])


def wrap(angle):
    value = (angle + math.pi) % (2 * math.pi) - math.pi
    # Original while (>pi)/(<-pi) preserves the sign at exactly +/-pi.
    return math.pi if value == -math.pi and angle > 0 else value


def rotation(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
                     [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
                     [-sp, cp*sr, cp*cr]])


def los_angles(los):
    # Preserve C++ atan2(North, East), which differs from PX4 yaw.
    return np.array([math.atan2(los[2], math.hypot(los[0], los[1])),
                     math.atan2(los[0], los[1])])


@dataclass
class Observation:
    los_ned: np.ndarray   # UNIT direction only; no target position/range/velocity
    ex: float
    ey: float
    in_fov: bool
    valid: bool
    camera_ray: np.ndarray | None = None


def observe(self_position, target_position, attitude, c):
    rb = rotation(*attitude)
    camera_position = np.asarray(self_position) + rb @ np.asarray(c.get("camera_offset_body", [0., 0., 0.]))
    r = np.asarray(target_position) - camera_position
    n = np.linalg.norm(r)
    direction = r / n if n > 1e-12 else np.array([1., 0., 0.])
    camera = R_C2B.T @ rb.T @ direction
    front = camera[2] > 1e-9
    f = c["focal_length"]
    if front:
        ex, ey = f * camera[:2] / camera[2]
    else:
        # Ideal mode extends angular observation behind the camera. These are
        # virtual, finite errors for saturated yaw/vertical control, not pixels.
        ex = math.copysign(f * 1000, camera[0] if camera[0] != 0 else 1.)
        ey = float(np.clip(f * camera[1] / 1e-6, -f*1000, f*1000))
    in_fov = bool(front and c.get("near_clip", 0.) <= camera[2]*n <= c.get("far_clip", math.inf)
                  and abs(ex) <= c["image_width"]/2 and abs(ey) <= c["image_height"]/2)
    # Exact camera ray + own attitude reconstruct NED bearing. This remains a
    # bearing-only interface even for the omnidirectional ideal mode.
    los_ned = rb @ R_C2B @ camera
    return Observation(los_ned, float(ex), float(ey), in_fov, c["mode"] == "ideal" or in_fov, camera)
