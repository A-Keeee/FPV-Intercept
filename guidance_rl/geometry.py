"""Camera/body/NED geometry shared by simulation and feature construction."""
import math
import numpy as np

# roc_fpv_camera rotates the raw 1440x1080 image clockwise by 90 degrees and
# publishes an *upright* 1080x1440 portrait image in frame
# `roc_fpv_camera_optical`. For an upright camera whose optical axes are
# (x right, y down, z forward), the transform to body FRD
# (x forward, y right, z down) is the standard optical-to-FRD mapping:
#
#   camera +x (image right)   -> body +y (right)
#   camera +y (image down)    -> body +z (down)
#   camera +z (forward)       -> body +x (forward)
#
# Tests in scripts/check_sitl_camera.py and the archived camera_rotation.png
# show red (world left) on image left and green (world right) on image right,
# i.e. the portrait image is upright. V5.1 used a 90-degree-rolled matrix here
# ([[0,0,1],[0,1,0],[-1,0,0]]), which made the Gym camera geometry inconsistent
# with the real SITL camera. See docs/V5_2_DIAGNOSIS.md.
R_C2B = np.array([[0.0, 0.0, 1.0],
                  [1.0, 0.0, 0.0],
                  [0.0, 1.0, 0.0]], dtype=np.float64)

def wrap_angle(a):
    return math.remainder(float(a), 2.0 * math.pi)

def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if not np.all(np.isfinite(v)) or not math.isfinite(n) or n < 1e-12:
        raise ValueError("zero/non-finite vector")
    return v / n

def euler_to_r_b2n(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx

def project_to_pixel(rel_ned, roll, pitch, yaw, fx, fy, cx, cy):
    r_b2n = euler_to_r_b2n(roll, pitch, yaw)
    p_body = r_b2n.T @ np.asarray(rel_ned, dtype=np.float64)
    p_cam = R_C2B.T @ p_body
    if p_cam[2] <= 0.1:
        return None
    return (fx * p_cam[0] / p_cam[2] + cx,
            fy * p_cam[1] / p_cam[2] + cy,
            float(np.linalg.norm(rel_ned)),
            float(p_cam[2]))

def camera_ray_from_pixel(u, v, fx, fy, cx, cy):
    return unit(np.array([(u-cx)/fx, (v-cy)/fy, 1.0], dtype=np.float64))

def segment_min_distance(p1a, p1b, p2a, p2b):
    d0 = np.asarray(p1a) - np.asarray(p2a)
    dv = (np.asarray(p1b)-np.asarray(p1a)) - (np.asarray(p2b)-np.asarray(p2a))
    dv2 = float(dv @ dv)
    if dv2 < 1e-12:
        return float(np.linalg.norm(d0))
    t = max(0.0, min(1.0, -float(d0 @ dv) / dv2))
    return float(np.linalg.norm(d0 + t*dv))
