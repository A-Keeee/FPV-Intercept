"""Four-state linear log-size KF and confidence-gated optical TTC.

This module accepts pixels, timestamps, bearings and own angular rates only.
It does not estimate metric target distance or receive physical target size.
"""
from dataclasses import dataclass
import math

import numpy as np


REASONS={name:i for i,name in enumerate(('uninitialized','warming','valid','not_expanding','uncertain',
    'truncated','missing','stale','innovation','shape_change','off_axis','camera_rotation'))}


def transition(dt):
    f=np.eye(4);f[0,2]=f[1,3]=dt
    return f


def propagate(x,p,dt,q):
    f=transition(max(0.,dt));dt=max(0.,dt)
    process=np.block([[np.eye(2)*dt**3/3,np.eye(2)*dt**2/2],
                      [np.eye(2)*dt**2/2,np.eye(2)*dt]])*q
    return f@x,f@p@f.T+process


@dataclass
class ScaleEstimate:
    timestamp: float
    width: float
    height: float
    sigma: float
    gamma_w: float
    gamma_h: float
    gamma: float
    gamma_std: float
    ttc: float | None
    confidence: float
    valid: bool
    reason: str
    state: np.ndarray | None
    covariance: np.ndarray | None


class LogScaleKF:
    def __init__(self, parameters, image_width, image_height):
        self.c=parameters
        self.image_size=np.array([image_width,image_height],dtype=float)
        self.reset()

    def reset(self):
        self.x=self.p=None
        self.time=self.last_good=self.last_seen=None
        self.count=0
        self.measurement_confidence=0.
        self.last_reason='uninitialized'
        self.last_frame_id=None
        self.updates=0

    def update(self, measurement):
        stamp=measurement.timestamp
        if not math.isfinite(stamp):
            return False
        if self.last_seen is not None and (stamp<=self.last_seen+1e-12 or measurement.frame_id==self.last_frame_id):
            return False
        self.last_seen=stamp;self.last_frame_id=measurement.frame_id
        if self.x is not None:
            self.x,self.p=propagate(self.x,self.p,stamp-self.time,self.c['process_noise'])
            self.time=stamp
        if not measurement.valid or not all(math.isfinite(v) for v in (measurement.width,measurement.height,measurement.confidence)) or min(measurement.width,measurement.height)<1.:
            self.last_reason='missing';return False
        if measurement.truncated:
            self.last_reason='truncated';return False
        sizes=np.array([measurement.width,measurement.height])
        z=np.log(sizes/self.image_size)
        variances=np.maximum((self.c['measurement_std_px']/sizes)**2,self.c['log_variance_floor'])
        r=np.diag(variances)
        if self.x is None or self.last_good is None or stamp-self.last_good>self.c['reset_gap']:
            self.x=np.r_[z,0.,0.]
            self.p=np.diag([*variances,self.c['initial_rate_std']**2,self.c['initial_rate_std']**2])
            self.time=stamp;self.count=1
        else:
            innovation=z-self.x[:2]
            s=self.p[:2,:2]+r
            if float(innovation @ np.linalg.solve(s,innovation))>self.c['innovation_gate']:
                self.last_reason='innovation';return False
            gain=np.linalg.solve(s,self.p[:2,:]).T
            self.x+=gain@innovation
            ih=np.eye(4);ih[:,:2]-=gain
            self.p=ih@self.p@ih.T+gain@r@gain.T
            self.p=(self.p+self.p.T)/2
            self.count+=1
        self.updates+=1
        self.last_good=stamp
        self.measurement_confidence=measurement.confidence
        self.last_reason='valid'
        return True

    def query(self, timestamp, camera_ray, own_rate=0.):
        if self.x is None:
            return ScaleEstimate(timestamp,0.,0.,0.,0.,0.,0.,0.,None,0.,False,self.last_reason,None,None)
        x,p=propagate(self.x,self.p,max(0.,timestamp-self.time),self.c['process_noise'])
        sizes=self.image_size*np.exp(np.clip(x[:2],-30,15))
        gamma=float((x[2]+x[3])/2)
        sigma_gamma=math.sqrt(max(0.,float(p[2,2]+p[3,3]+2*p[2,3])/4))
        ray=np.asarray(camera_ray,dtype=float);ray/=max(1e-12,np.linalg.norm(ray))
        angle=math.acos(float(np.clip(ray[2],-1.,1.)))
        shape=math.exp(-.5*((x[2]-x[3])/self.c['shape_rate_sigma'])**2)
        age=max(0.,timestamp-self.last_good)
        confidence=self.measurement_confidence*shape*math.exp(-age/self.c['max_age'])/(1+sigma_gamma)
        reason=self.last_reason
        if self.count<self.c['warmup_frames']:reason='warming'
        elif age>self.c['max_age']:reason='stale'
        elif reason not in ('valid',):pass
        elif shape<self.c['confidence_min']:reason='shape_change'
        elif angle>math.radians(self.c['max_bearing_angle_deg']):reason='off_axis'
        elif own_rate>self.c['max_camera_rate']:reason='camera_rotation'
        elif gamma-self.c['uncertainty_sigma']*sigma_gamma<=self.c['gamma_min']:
            reason='not_expanding' if gamma+self.c['uncertainty_sigma']*sigma_gamma<=self.c['gamma_min'] else 'uncertain'
        elif confidence<self.c['confidence_min']:reason='uncertain'
        valid=reason=='valid'
        if reason in ('off_axis','camera_rotation','truncated','missing','stale','innovation','shape_change','warming'):
            confidence*=.1
        return ScaleEstimate(timestamp,float(sizes[0]),float(sizes[1]),float(math.exp(np.mean(x[:2]))),
            float(x[2]),float(x[3]),gamma,sigma_gamma,1/gamma if valid else None,float(np.clip(confidence,0,1)),
            valid,reason,x,p)


@dataclass
class ScaleSchedule:
    desired_speed: float
    los_speed: float
    ttc_factor: float
    half_extents: np.ndarray
    cost_radii: np.ndarray
    weight_gains: np.ndarray
    prediction_risk: bool
    impossible_nodes: np.ndarray


class ScaleGuidance:
    def __init__(self, parameters, observer, isb_parameters):
        self.c=parameters;self.observer=observer;self.isb=isb_parameters
        self.base=np.array([observer['image_width'],observer['image_height']])/2/observer['focal_length']-isb_parameters['image_bound_margin']
        self.factor=1.;self.time=None

    def update(self, estimate, los_speed, timestamp, bbox_offset=(0.,0.)):
        dt=0. if self.time is None else max(0.,timestamp-self.time)
        self.time=timestamp
        if estimate.valid:
            alpha=float(np.clip((estimate.ttc-self.c['tau_slow'])/(self.c['tau_fast']-self.c['tau_slow']),self.c['alpha_min'],1.))
            candidate=1-estimate.confidence*(1-alpha)
        elif estimate.reason=='not_expanding' and estimate.confidence>=self.c['confidence_min']:
            candidate=1.
        else:
            candidate=self.factor  # uncertainty cannot release already effective braking
        self.factor=min(candidate,self.factor+self.c['factor_release_rate']*dt)
        n=11
        extents=np.zeros((n,2))
        risk=False
        if estimate.state is not None:
            risk=max(0.,estimate.gamma_w,estimate.gamma_h)*.5>self.c['gamma_horizon_limit']
            for i in range(n):
                x,p=propagate(estimate.state,estimate.covariance,i*.05,self.c['process_noise'])
                std=np.sqrt(np.maximum(0.,np.diag(p)[:2]))
                log_upper=x[:2]+self.c['uncertainty_sigma']*std
                pixels=np.array([self.observer['image_width'],self.observer['image_height']])*np.exp(np.clip(log_upper,-30,math.log(self.c['max_prediction_factor'])))
                extents[i]=pixels/2/self.observer['focal_length']+np.asarray(bbox_offset)/self.observer['focal_length']
        # Prediction also drives the independently switchable centering cost.
        # The native bridge ignores extents for constraints when box_fov is off.
        safe=self.base-extents
        impossible=np.any(safe<=0,axis=1) if self.c['box_fov_enabled'] else np.zeros(n,dtype=bool)
        risk=bool(risk or np.any(impossible))
        gains=np.ones((n,2))
        if self.c['dynamic_cost_enabled']:
            gains=np.minimum(self.c['max_visual_weight_gain'],
                (self.base/np.maximum(safe,self.base/math.sqrt(self.c['max_visual_weight_gain'])))**2)
            gains=np.maximum(1.,gains)
        radii=self.base/np.sqrt(gains)
        factor=self.factor if self.c['ttc_enabled'] else 1.
        desired=self.isb['min_intercept_speed']+(los_speed-self.isb['min_intercept_speed'])*factor
        if risk and (self.c['ttc_enabled'] or self.c['box_fov_enabled']):
            desired=min(desired,self.isb['min_intercept_speed'])
        return ScaleSchedule(float(desired),float(los_speed),float(factor),extents,radii,gains,risk,impossible)
