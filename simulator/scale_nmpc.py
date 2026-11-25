"""Scale-aware controller: own state + pixel measurements, never metric target truth."""
import ctypes
import fcntl
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile
import time
import weakref

import numpy as np

from .geometry import R_C2B
from .isb_nmpc import ISBNMPC, NATIVE, ROOT, VENDOR, WEIGHT_KEYS, pointer
from .quadrotor import BodyRateCommand, FRD_TO_FLU, NED_TO_ENU, bearing_quaternion, matrix_quaternion, quaternion_matrix
from .scale_estimation import LogScaleKF, ScaleGuidance

ACADO_COMMIT='b8e586639fc714bf3263152637da3b0efce23a32'


def scale_library():
    codegen=NATIVE/'scale_aware_codegen';qp=VENDOR/'externals/qpoases'
    sources=[*sorted(codegen.glob('*.c')),*sorted(codegen.glob('*.cpp')),
             *sorted((qp/'SRC').glob('*.cpp')),qp/'SRC/EXTRAS/SolutionAnalysis.cpp',NATIVE/'scale_bridge.cpp']
    digest=hashlib.sha256()
    for p in sorted([*sources,*codegen.glob('*.h'),*codegen.glob('*.hpp'),*qp.rglob('*.hpp'),*qp.rglob('*.ipp')]):
        digest.update(p.read_bytes())
    version=subprocess.run(['g++','-dumpfullversion'],capture_output=True,check=True).stdout
    digest.update(version+b'scale-abi-1-O3-Bsymbolic')
    cache=ROOT/'.cache/scale_aware'/digest.hexdigest()[:20];cache.mkdir(parents=True,exist_ok=True)
    library=cache/'libscale_aware.so'
    with open(cache/'build.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not library.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                output=Path(tmp)/library.name
                cmd=['g++','-std=c++17','-O3','-fPIC','-shared','-fopenmp','-pthread','-Wl,-Bsymbolic',
                     '-DQPOASES_CUSTOM_INTERFACE=acado_qpoases_interface.hpp',
                     *[f'-I{p}' for p in [codegen,qp,qp/'INCLUDE',qp/'SRC',Path('/usr/include/eigen3')]],
                     *map(str,sources),'-o',str(output)]
                completed=subprocess.run(cmd,capture_output=True,text=True)
                (cache/'build.log').write_text(completed.stdout+completed.stderr)
                if completed.returncode:
                    raise OSError(f'Scale-Aware 求解器编译失败，详情：{cache/"build.log"}\n{completed.stderr[-2500:]}')
                output.replace(library)
    lib=ctypes.CDLL(str(library))
    p=ctypes.POINTER(ctypes.c_float)
    lib.scale_create.argtypes=[p,p,p];lib.scale_create.restype=ctypes.c_void_p
    lib.scale_destroy.argtypes=[ctypes.c_void_p];lib.scale_destroy.restype=None
    lib.scale_reset.argtypes=[ctypes.c_void_p];lib.scale_reset.restype=None
    lib.scale_step.argtypes=[ctypes.c_void_p,p,p,p,ctypes.c_float,ctypes.c_int,p,p,p,p,p]
    lib.scale_step.restype=ctypes.c_int
    lib.scale_error.restype=ctypes.c_char_p
    return lib


class ScaleNative:
    def __init__(self, isb, observer):
        self.lib=scale_library()
        weights=np.array([isb[k] for k in WEIGHT_KEYS],dtype=np.float32)
        self.base=np.array([observer['image_width'],observer['image_height']])/2/observer['focal_length']-isb['image_bound_margin']
        self.settings=np.array([isb[k] for k in ('min_thrust','max_thrust','max_bodyrate_x','max_bodyrate_y',
            'max_bodyrate_z','max_roll_angle_deg','intercept_speed','min_intercept_speed','los_speed_schedule_kh',
            'los_speed_schedule_kv','max_delta_intercept_speed','nominal_target_range','min_solver_range',
            'max_invalid_retries','max_zero_control_retries','Q_terminal_line')]+list(self.base),dtype=np.float32)
        camera=matrix_quaternion(FRD_TO_FLU@R_C2B).astype(np.float32)
        self.handle=self.lib.scale_create(pointer(weights),pointer(self.settings),pointer(camera))
        if not self.handle:raise OSError(self.lib.scale_error().decode())
        self._finalizer=weakref.finalize(self,self.lib.scale_destroy,self.handle)
        self.prediction=np.zeros((11,18),dtype=np.float32)
        self.inputs=np.zeros((10,7),dtype=np.float32)
        self.initial_state=np.zeros(18,dtype=np.float32)
        self.diagnostics=np.zeros(6,dtype=np.float32)
        self.status=-2;self.solve_ms=0.

    def close(self):self._finalizer()

    def reset(self):
        self.lib.scale_reset(self.handle);self.status=-2;self.diagnostics[:]=0
        self.prediction[:]=0;self.inputs[:]=0;self.initial_state[:]=0;self.solve_ms=0.

    def solve(self, own_state, camera_ray, schedule, box_enabled):
        own=np.r_[own_state.quaternion,NED_TO_ENU@own_state.velocity].astype(np.float32)
        focus=bearing_quaternion(camera_ray).astype(np.float32)
        horizon=np.column_stack((schedule.half_extents,schedule.cost_radii)).astype(np.float32)
        if not np.all(np.isfinite(np.r_[own,focus,horizon.ravel(),schedule.desired_speed])):
            raise ValueError('Non-finite scale controller input')
        output=np.zeros(4,dtype=np.float32)
        start=time.perf_counter()
        self.status=self.lib.scale_step(self.handle,pointer(own),pointer(focus),pointer(horizon),
            schedule.desired_speed,int(box_enabled),pointer(output),pointer(self.diagnostics),
            pointer(self.prediction),pointer(self.inputs),pointer(self.initial_state))
        self.solve_ms=(time.perf_counter()-start)*1000
        if self.status<0:raise OSError(self.lib.scale_error().decode())
        return BodyRateCommand(float(output[0]),FRD_TO_FLU@output[1:4].astype(float))


class ScaleAwareISBNMPC:
    def __init__(self, config):
        # Deliberately do not retain config or scale_sensor physical dimensions.
        self.c=dict(config['scale_aware']);self.isb=dict(config['isb_nmpc']);self.observer=dict(config['observer'])
        self.estimator=LogScaleKF(self.c,self.observer['image_width'],self.observer['image_height'])
        self.guidance=ScaleGuidance(self.c,self.observer,self.isb)
        self.legacy=not any(self.c[k] for k in ('ttc_enabled','box_fov_enabled','dynamic_cost_enabled'))
        self.backend=ISBNMPC(config) if self.legacy else ScaleNative(self.isb,self.observer)
        self.last_estimate=None;self.last_schedule=None;self.last_measurement=None
        self.solve_ms=0.
        self.horizon_records=[]

    def observe(self, measurement):
        self.last_measurement=measurement
        self.estimator.update(measurement)

    def activate(self):
        # Reacquisition resets the optimizer but retains reliable braking history.
        self.backend.reset()

    def reset(self):
        self.backend.reset();self.estimator.reset()
        self.guidance=ScaleGuidance(self.c,self.observer,self.isb)
        self.last_estimate=self.last_schedule=self.last_measurement=None
        self.solve_ms=0.
        self.horizon_records=[]

    def solve(self, own_state, camera_ray, timestamp):
        start=time.perf_counter()
        ray=np.asarray(camera_ray,dtype=float);ray=ray/np.linalg.norm(ray)
        self.last_estimate=self.estimator.query(timestamp,ray,float(np.linalg.norm(own_state.body_rates_frd)))
        e=1e-4
        hu=ray[0]/math.sqrt(ray[0]**2+ray[2]**2+e)
        hv=ray[1]/math.sqrt(ray[1]**2+ray[2]**2+e)
        alpha=math.exp(-(self.isb['los_speed_schedule_kh']*hu*hu+self.isb['los_speed_schedule_kv']*hv*hv))
        los_speed=self.isb['min_intercept_speed']+alpha*(self.isb['intercept_speed']-self.isb['min_intercept_speed'])
        offsets=np.zeros(2)
        m=self.last_measurement
        if m is not None and m.valid and ray[2]>1e-6:
            center=ray[:2]/ray[2]*self.observer['focal_length']+np.array([self.observer['image_width'],self.observer['image_height']])/2
            offsets=abs(np.array([m.u,m.v])-center)
        self.last_schedule=self.guidance.update(self.last_estimate,los_speed,timestamp,offsets)
        if self.legacy:
            command=self.backend.solve(own_state,camera_ray)
        else:
            command=self.backend.solve(own_state,camera_ray,self.last_schedule,self.c['box_fov_enabled'])
        self.solve_ms=(time.perf_counter()-start)*1000
        for i in range(11):
            s=self.last_schedule
            n=quaternion_matrix(self.prediction[i,10:14])[:,2] if np.linalg.norm(self.prediction[i,10:14])>1e-6 else np.array([0.,0.,1.])
            pi=n[:2]/(n[2]+.01)
            slack=[np.nan,np.nan] if self.legacy else self.prediction[i,16:18]
            self.horizon_records.append([timestamp,i,i*.05,*s.half_extents[i],*s.cost_radii[i],
                *s.weight_gains[i],*pi,*slack,int(s.impossible_nodes[i]),s.desired_speed,self.status])
        return command

    def close(self):self.backend.close()

    @property
    def prediction(self):return self.backend.prediction
    @property
    def inputs(self):return self.backend.inputs
    @property
    def initial_state(self):return self.backend.initial_state
    @property
    def diagnostics(self):return self.backend.diagnostics
    @property
    def status(self):return self.backend.status
