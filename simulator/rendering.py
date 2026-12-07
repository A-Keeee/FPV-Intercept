"""CPU-only perspective camera and external 3D view for the live Tk window.

All camera geometry uses the same intrinsics/extrinsics as the bearing sensor.
Drawn drone size/terrain are visualization assumptions, not controller inputs.
"""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry import R_C2B, observe, rotation

BLUE, ORANGE = "#2563a6", "#b56a15"
FONT_PATHS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")


@lru_cache(maxsize=16)
def font(size):
    for path in FONT_PATHS:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def camera_view_size(observer, bounds):
    width, height = observer["image_width"], observer["image_height"]
    scale = min(bounds[0]/width, bounds[1]/height)
    return max(1, round(width*scale)), max(1, round(height*scale))


class Camera:
    def __init__(self, position, attitude, config, size):
        self.c, self.size = config, size
        self.rb = rotation(*attitude)
        self.position = np.asarray(position) + self.rb @ np.array(config["camera_offset_body"])
        self.world_to_camera = R_C2B.T @ self.rb.T
        self.fx = config["focal_length"] * size[0] / config["image_width"]
        self.fy = config["focal_length"] * size[1] / config["image_height"]
        self.cx, self.cy = size[0]/2, size[1]/2

    def camera_point(self, point):
        return self.world_to_camera @ (np.asarray(point)-self.position)

    def project(self, point):
        p = self.camera_point(point)
        if p[2] < self.c["near_clip"] or p[2] > self.c["far_clip"]:
            return None
        return self.cx+self.fx*p[0]/p[2], self.cy+self.fy*p[1]/p[2]

    def line(self, draw, a, b, fill, width=1):
        pa, pb = self.camera_point(a), self.camera_point(b)
        near, far = self.c["near_clip"], self.c["far_clip"]
        for bound, sign in ((near, 1), (far, -1)):
            va, vb = sign*(pa[2]-bound), sign*(pb[2]-bound)
            if va < 0 and vb < 0:
                return
            if va < 0:
                pa += (pb-pa) * va/(va-vb)
            elif vb < 0:
                pb += (pa-pb) * vb/(vb-va)
        points = [(self.cx+self.fx*p[0]/p[2], self.cy+self.fy*p[1]/p[2]) for p in (pa, pb)]
        draw.line(points, fill=fill, width=width)


def _ground_polygon(cam):
    w, h = cam.size
    polygon = [(0., 0.), (float(w), 0.), (float(w), float(h)), (0., float(h))]
    rz = cam.rb[2]
    def down(p):
        return rz[0] + rz[1]*(p[0]-cam.cx)/cam.fx + rz[2]*(p[1]-cam.cy)/cam.fy
    clipped = []
    for i, a in enumerate(polygon):
        b = polygon[(i+1) % len(polygon)]
        da, db = down(a), down(b)
        if da >= 0:
            clipped.append(a)
        if (da >= 0) != (db >= 0):
            fraction = da/(da-db)
            clipped.append((a[0]+fraction*(b[0]-a[0]), a[1]+fraction*(b[1]-a[1])))
    return clipped


def camera_image(own, target, attitude, config, t=0., size=None, box_measurement=None):
    c = config["observer"]
    if size is None:
        size = int(c["image_width"]), int(c["image_height"])
    image = Image.new("RGB", size, "#dce7ef")
    draw = ImageDraw.Draw(image)
    font_size = max(12, min(20, size[0]//22))
    text_font = font(font_size)
    line_height = font_size+8
    cam = Camera(own, attitude, c, size)
    ground = _ground_polygon(cam)
    if len(ground) >= 3:
        draw.polygon(ground, fill="#c8cfb7")
    # Static world grid; camera pitch and roll move both the horizon and terrain.
    extent, step = 65, 5
    center_n, center_e = (round(float(x)/step)*step for x in own[:2])
    for i in range(-extent, extent+1, step):
        cam.line(draw, [center_n+i, center_e-extent, 0], [center_n+i, center_e+extent, 0], "#a7b599")
        cam.line(draw, [center_n-extent, center_e+i, 0], [center_n+extent, center_e+i, 0], "#a7b599")
    ob = observe(own, target, attitude, c)
    center = cam.project(target)
    span = config["visualization"]["target_size"]
    # A simple fixed-size quadrotor mesh; perspective size grows naturally on approach.
    target = np.asarray(target)
    motor_offsets = np.array([[span/2, span/2, 0.], [span/2, -span/2, 0.],
                              [-span/2, -span/2, 0.], [-span/2, span/2, 0.]])
    scale_mode = config["controller"].get("method") == "scale_aware_isb_nmpc"
    if center is not None and not scale_mode:
        for offset in motor_offsets:
            cam.line(draw, target-offset*.2, target+offset, "#303d47", 3)
            motor = cam.project(target+offset)
            if motor is not None:
                depth = cam.camera_point(target+offset)[2]
                radius = max(1., cam.fx*(span*.18)/depth)
                draw.ellipse((motor[0]-radius, motor[1]-radius*.35,
                              motor[0]+radius, motor[1]+radius*.35), fill="#414e56")
        depth = cam.camera_point(target)[2]
        radius = max(2., cam.fx*span*.12/depth)
        draw.ellipse((center[0]-radius, center[1]-radius*.6,
                      center[0]+radius, center[1]+radius*.6), fill=ORANGE)
        if ob.in_fov:
            half = max(7., cam.fx*span*.8/depth)
            draw.rectangle((center[0]-half, center[1]-half*.55,
                            center[0]+half, center[1]+half*.55), outline="#23814f", width=2)
            draw.ellipse((center[0]-2, center[1]-2, center[0]+2, center[1]+2), fill="#23814f")
            position_text = f"目标  u={ob.ex+c['image_width']/2:.1f}  v={ob.ey+c['image_height']/2:.1f}"
            text_right = size[0]-8-draw.textlength(position_text, font=text_font)
            draw.text((max(8, min(center[0]-half, text_right)), max(8, center[1]-half*.55-line_height)),
                      position_text, fill="#175d38", font=text_font)
    if scale_mode:
        from .scale_sensor import project_box
        geometry = project_box(own, target, attitude, c, config["scale_sensor"], t)
        sx, sy = size[0]/c["image_width"], size[1]/c["image_height"]
        points = [(u*sx, v*sy) for u, v in geometry.projected_corners]
        if points:
            if len(points) == 8:
                for i in range(8):
                    for j in range(i+1,8):
                        if (i^j) in (1,2,4):
                            draw.line((points[i],points[j]), fill=ORANGE, width=2)
            else:
                draw.polygon([points[i] for i in (0,1,3,2)], outline=ORANGE)
        if box_measurement is not None and box_measurement[4]:
            u,v,w,h,valid,truncated = box_measurement
            rectangle = ((u-w/2)*sx,(v-h/2)*sy,(u+w/2)*sx,(v+h/2)*sy)
            draw.rectangle(rectangle,outline="#b56a15" if truncated else "#23814f",width=2)
        elif box_measurement is None and geometry.rectangle:
            left,top,right,bottom=geometry.rectangle
            draw.rectangle((left*sx,top*sy,right*sx,bottom*sy),outline="#23814f",width=2)
    cx, cy = size[0]/2, size[1]/2
    for a, b in (((cx-14, cy), (cx-5, cy)), ((cx+5, cy), (cx+14, cy)),
                 ((cx, cy-14), (cx, cy-5)), ((cx, cy+5), (cx, cy+14))):
        draw.line((a, b), fill="#ffffff", width=2)
    heading = f"前向相机 · {c['image_width']:g}×{c['image_height']:g}"
    details = f"f={c['focal_length']:.1f}px · t={t:.2f}s"
    one_line = f"{heading} · {details}"
    header_lines = [one_line] if draw.textlength(one_line, font=text_font) <= size[0]-16 else [heading, details]
    draw.rectangle((0, 0, size[0], 4+line_height*len(header_lines)), fill="#243642")
    for index, line in enumerate(header_lines):
        draw.text((8, 2+index*line_height), line, fill="white", font=text_font)
    state_text = "画内：准确检测" if ob.in_fov else "目标在视场外：无检测" if c["mode"] == "fov" else "视场外：理想全向观测"
    if scale_mode and box_measurement is not None:
        state_text = "检测框截断：尺度仅预测" if box_measurement[5] else "原始像素检测框" if box_measurement[4] else "当前帧无有效检测框"
    pose_text = f"roll {math.degrees(attitude[0]):+.1f}°  pitch {math.degrees(attitude[1]):+.1f}°"
    pose_width = draw.textlength(pose_text, font=text_font)
    split_footer = draw.textlength(state_text, font=text_font)+pose_width+24 > size[0]
    footer_top = size[1]-4-line_height*(1+split_footer)
    draw.rectangle((0, footer_top, size[0], size[1]), fill="#243642")
    draw.text((8, footer_top+2), state_text, fill="#b8e3c2" if ob.in_fov else "#f0c68c", font=text_font)
    draw.text((8 if split_footer else size[0]-8-pose_width, size[1]-line_height-2), pose_text,
              fill="white", font=text_font)
    return image


def trajectory_image(own_history, target_history, attitude, config, t=0., size=(960, 540)):
    image = Image.new("RGB", size, "#f6f8fa")
    draw = ImageDraw.Draw(image)
    own, target = np.asarray(own_history), np.asarray(target_history)
    points = np.vstack((own, target))
    # Isometric projection, preserving all three NED coordinates.
    basis = np.array([[.80, -.60, 0.], [.30, .40, -.86]])
    ground_points = points.copy()
    ground_points[:, 2] = 0.
    all_xy = np.vstack((points, ground_points)) @ basis.T
    low, high = all_xy.min(axis=0), all_xy.max(axis=0)
    center = (low+high)/2
    padding = min(130, min(size)//2)
    scale = min((size[0]-padding)/max(10., high[0]-low[0]), (size[1]-padding)/max(8., high[1]-low[1]))
    def project(p):
        q = (np.asarray(p) @ basis.T-center)*scale
        return float(q[0]+size[0]/2), float(size[1]/2-q[1]+10)
    lo = np.floor(points[:, :2].min(axis=0)/5)*5-5
    hi = np.ceil(points[:, :2].max(axis=0)/5)*5+5
    for n in np.arange(lo[0], hi[0]+1, 5):
        draw.line((project([n, lo[1], 0]), project([n, hi[1], 0])), fill="#e0e5eb")
    for e in np.arange(lo[1], hi[1]+1, 5):
        draw.line((project([lo[0], e, 0]), project([hi[0], e, 0])), fill="#e0e5eb")
    for history, color in ((own, BLUE), (target, ORANGE)):
        stride = max(1, len(history)//900)
        path = [project(p) for p in history[::stride]]
        path.append(project(history[-1]))
        if len(path) > 1:
            draw.line(path, fill=color, width=3)
        x, y = project(history[-1])
        draw.ellipse((x-5, y-5, x+5, y+5), fill=color)
        foot = history[-1].copy()
        foot[2] = 0.
        draw.line((project(foot), (x, y)), fill="#acb6bf")
    a, b = project(own[-1]), project(target[-1])
    draw.line((a, b), fill="#9ba6b2", width=1)
    # Show where the mounted camera is looking and its finite viewing pyramid.
    rb = rotation(*attitude)
    c = config["observer"]
    camera_pos = own[-1]+rb@np.asarray(c["camera_offset_body"])
    corners = []
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        ray = np.array([sx*c["image_width"]/2/c["focal_length"], sy*c["image_height"]/2/c["focal_length"], 1.])
        endpoint = camera_pos+rb@R_C2B@ray*5.
        corners.append(project(endpoint))
        draw.line((project(camera_pos), corners[-1]), fill="#8fb19e")
    draw.line(corners+[corners[0]], fill="#8fb19e")
    origin = np.array([75., size[1]-min(85, size[1]//2)])
    for delta, label in (([1, 0, 0], "N"), ([0, 1, 0], "E"), ([0, 0, -1], "Up")):
        projected = basis @ delta
        end = tuple(origin+np.array([projected[0], -projected[1]])*min(45, size[1]//5))
        draw.line((tuple(origin), end), fill="#586774", width=2)
        draw.text(end, label, fill="#455360", font=font(14))
    draw.text((15, 12), f"三维追击 · t={t:.2f}s", fill="#243642", font=font(18))
    draw.text((15, size[1]-30), "蓝：自身轨迹    橙：目标轨迹    绿：相机视锥    地面网格：5m", fill="#455360", font=font(16))
    return image
