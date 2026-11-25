"""Independent pixel-box sensor. Physical dimensions never enter a controller.

Geometry is evaluated in the sensor/evaluation layer. There is no minimum
screen-size clamp: both measurements and rendering use original image pixels.
"""
from dataclasses import dataclass
import itertools

import numpy as np

from .geometry import R_C2B, rotation


@dataclass(frozen=True)
class BoxMeasurement:
    timestamp: float
    frame_id: int
    u: float
    v: float
    width: float
    height: float
    confidence: float
    valid: bool
    truncated: bool


@dataclass(frozen=True)
class BoxGeometry:
    rectangle: tuple | None
    camera_depth: float
    full_visible: bool
    truncated: bool
    projected_corners: tuple = ()


def project_box(own_position, target_position, own_attitude, observer, sensor, t):
    """Truth-side projection, also used to draw the exact measured object."""
    rb = rotation(*own_attitude)
    camera_position = np.asarray(own_position)+rb @ np.asarray(observer['camera_offset_body'])
    rcw = R_C2B.T @ rb.T
    center = rcw @ (np.asarray(target_position)-camera_position)
    dimensions = np.array([sensor['target_depth'],sensor['target_width'],sensor['target_height']])
    if sensor['shape']=='billboard':
        offsets = np.array([[sx*dimensions[1]/2,sy*dimensions[2]/2,0.] for sx,sy in itertools.product((-1,1),repeat=2)])
        points = center+offsets
    else:
        offsets = np.array(list(itertools.product((-1,1),repeat=3)))*dimensions/2
        yaw = sensor['target_yaw']+sensor['target_yaw_rate']*t
        offsets = offsets @ rotation(0,0,yaw).T
        points = (np.asarray(target_position)+offsets-camera_position) @ rcw.T
    if center[2]<=observer['near_clip'] or center[2]>observer['far_clip'] or np.any(points[:,2]<=observer['near_clip']):
        return BoxGeometry(None,float(center[2]),False,False)
    pixels = observer['focal_length']*points[:,:2]/points[:,2,None]
    pixels += [observer['image_width']/2,observer['image_height']/2]
    left,top = pixels.min(axis=0);right,bottom = pixels.max(axis=0)
    w,h = observer['image_width'],observer['image_height']
    intersects = right>0 and left<w and bottom>0 and top<h
    full = bool(intersects and left>=0 and right<=w and top>=0 and bottom<=h)
    return BoxGeometry((float(left),float(top),float(right),float(bottom)),float(center[2]),full,bool(intersects and not full),tuple(map(tuple,pixels)))


class BoxSensor:
    def __init__(self, observer, parameters, seed):
        self.observer=observer
        self.parameters=parameters
        # Independent stream: it must never change target motion RNG samples.
        self.random=np.random.default_rng(np.random.SeedSequence([seed,71937]))

    def sample(self, own_position, target_position, own_attitude, timestamp, frame_id):
        # Consume identical random draws for every source frame, even offscreen,
        # so paired methods share the same dropout mask despite different paths.
        noise=self.random.normal(0,self.parameters['noise_std_px'],4)
        dropped=self.random.random()<self.parameters['drop_probability']
        geometry=project_box(own_position,target_position,own_attitude,self.observer,self.parameters,timestamp)
        if geometry.rectangle is None:
            return BoxMeasurement(timestamp,frame_id,0.,0.,0.,0.,0.,False,False),geometry
        raw=np.array(geometry.rectangle)
        w,h=self.observer['image_width'],self.observer['image_height']
        raw+=noise
        quantum=self.parameters['pixel_quantization']
        if quantum>0:
            raw=np.round(raw/quantum)*quantum
        left,top,right,bottom=raw
        intersects=right>0 and left<w and bottom>0 and top<h and right>left and bottom>top
        truncated=bool(intersects and (left<=0 or right>=w or top<=0 or bottom>=h))
        left,right=np.clip([left,right],0,w);top,bottom=np.clip([top,bottom],0,h)
        valid=bool(intersects and right>left and bottom>top)
        if dropped:
            valid=False
        return BoxMeasurement(timestamp,frame_id,float((left+right)/2),float((top+bottom)/2),
                              float(max(0,right-left)),float(max(0,bottom-top)),
                              float(self.parameters['confidence']) if valid else 0.,valid,truncated),geometry
