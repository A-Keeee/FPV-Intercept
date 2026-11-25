"""Lazy ctypes binding to the pinned official ISB-NMPC numerical core.

Only own attitude/velocity and a camera ray cross the solve interface. Target
truth is deliberately absent. A handle owns an independent ACADO snapshot.
"""
import ctypes
import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import weakref

import numpy as np

from .geometry import R_C2B
from .quadrotor import (BodyRateCommand, FRD_TO_FLU, NED_TO_ENU,
                        bearing_quaternion, matrix_quaternion)

UPSTREAM_COMMIT = "77d0d8f70cfd1f167f607c6fbbb4ef08e725b534"
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "third_party" / "isb_nmpc" / "src" / "isb_nmpc"
NATIVE = Path(__file__).with_name("native")
WEIGHT_KEYS = ("Q_velocity", "Q_velocity", "Q_velocity", "Q_perception_u", "Q_perception_v",
               "Q_image_rate_v", "Q_image_rate_u", "Q_image_rate_z", "Q_speed",
               "R_thrust", "R_roll", "R_pitch", "R_yaw", "R_speed_delta", "R_slack_u", "R_slack_v")


def native_library():
    """Build only on first ISB use; source hash invalidates stale binaries."""
    compiler = shutil.which("g++")
    eigen = Path("/usr/include/eigen3")
    if not compiler or not (eigen/"Eigen/Core").is_file():
        raise OSError("ISB-NMPC 需要 g++ 和 Eigen3。请安装 build-essential、libeigen3-dev；PNG 无需这些依赖。")
    codegen = VENDOR/"model/so3_quadrotor_mpc_codegen"
    qp = VENDOR/"externals/qpoases"
    sources = [*sorted((qp/"SRC").glob("*.cpp")), qp/"SRC/EXTRAS/SolutionAnalysis.cpp",
               codegen/"acado_qpoases_interface.cpp", *sorted(codegen.glob("*.c")),
               VENDOR/"src/so3_mpc_wrapper.cpp", NATIVE/"isb_bridge.cpp"]
    digest = hashlib.sha256()
    for path in sorted([*sources, *qp.rglob("*.hpp"), *qp.rglob("*.ipp"),
                        *codegen.glob("*.h"), VENDOR/"include/isb_nmpc/so3_mpc_wrapper.h", NATIVE/"ros/ros.h"]):
        digest.update(path.read_bytes())
    flags = ["-std=c++17", "-O3", "-fPIC", "-shared", "-fopenmp", "-pthread",
             '-DQPOASES_CUSTOM_INTERFACE=acado_qpoases_interface.hpp']
    version = subprocess.run([compiler, "-dumpfullversion"], check=True, capture_output=True).stdout
    digest.update(version + str(flags).encode())
    cache = ROOT/".cache"/"isb_nmpc"/digest.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    library = cache/"libisb_nmpc.so"
    with open(cache/"build.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            print("首次使用 ISB-NMPC：正在构建官方求解器，后续启动将使用缓存。", file=sys.stderr, flush=True)
            includes = [NATIVE, VENDOR/"include", eigen, codegen, qp, qp/"INCLUDE", qp/"SRC"]
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                output = Path(temp)/library.name
                command = [compiler, *flags, *[f"-I{x}" for x in includes],
                           *map(str, sources), "-o", str(output)]
                result = subprocess.run(command, text=True, capture_output=True)
                (cache/"build.log").write_text(result.stdout+result.stderr, encoding="utf-8")
                if result.returncode:
                    raise OSError(f"ISB-NMPC 官方求解器编译失败；详情：{cache/'build.log'}\n{result.stderr[-2500:]}")
                output.replace(library)
    lib = ctypes.CDLL(str(library))
    pointer = ctypes.POINTER(ctypes.c_float)
    lib.isb_create.argtypes = [pointer, pointer, pointer]
    lib.isb_create.restype = ctypes.c_void_p
    lib.isb_destroy.argtypes = [ctypes.c_void_p]
    lib.isb_destroy.restype = None
    lib.isb_reset.argtypes = [ctypes.c_void_p]
    lib.isb_reset.restype = None
    lib.isb_step.argtypes = [ctypes.c_void_p, *([pointer]*7)]
    lib.isb_step.restype = ctypes.c_int
    lib.isb_error.restype = ctypes.c_char_p
    return lib


def pointer(array):
    return array.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class ISBNMPC:
    def __init__(self, config):
        c = config["isb_nmpc"]
        obs = config["observer"]
        self.lib = native_library()
        weights = np.array([c[key] for key in WEIGHT_KEYS], dtype=np.float32)
        radius_u = obs["image_width"]/2/obs["focal_length"]-c["image_bound_margin"]
        radius_v = obs["image_height"]/2/obs["focal_length"]-c["image_bound_margin"]
        self.settings = np.array([c[key] for key in ("min_thrust", "max_thrust", "max_bodyrate_x",
            "max_bodyrate_y", "max_bodyrate_z", "max_roll_angle_deg", "intercept_speed",
            "min_intercept_speed", "los_speed_schedule_kh", "los_speed_schedule_kv",
            "max_delta_intercept_speed", "nominal_target_range", "min_solver_range",
            "max_invalid_retries", "max_zero_control_retries", "Q_terminal_line")]+[radius_u, radius_v], dtype=np.float32)
        # Optical camera axes stay right/down/forward; body changes FRD -> FLU.
        self.camera_quaternion = matrix_quaternion(FRD_TO_FLU @ R_C2B).astype(np.float32)
        self.handle = self.lib.isb_create(pointer(weights), pointer(self.settings), pointer(self.camera_quaternion))
        if not self.handle:
            raise OSError(self.lib.isb_error().decode())
        self._finalizer = weakref.finalize(self, self.lib.isb_destroy, self.handle)
        self.prediction = np.zeros((11, 18), dtype=np.float32)
        self.inputs = np.zeros((10, 7), dtype=np.float32)
        self.initial_state = np.zeros(18, dtype=np.float32)
        self.diagnostics = np.zeros(6, dtype=np.float32)
        self.status = -2  # no solve yet; 0 solved, 1 reused, 2 recovery, 3 terminal
        self.solve_ms = 0.

    def close(self):
        self._finalizer()

    def reset(self):
        if not self._finalizer.alive:
            raise RuntimeError("ISB-NMPC session is closed")
        self.lib.isb_reset(self.handle)
        self.status = -2
        self.solve_ms = 0.
        self.diagnostics[:] = 0

    def solve(self, state, camera_ray):
        if not self._finalizer.alive:
            raise RuntimeError("ISB-NMPC session is closed")
        own = np.r_[state.quaternion, NED_TO_ENU @ state.velocity].astype(np.float32)
        focus = bearing_quaternion(camera_ray).astype(np.float32)
        if not np.all(np.isfinite(own)):
            raise ValueError("Non-finite own state")
        output = np.zeros(4, dtype=np.float32)
        started = time.perf_counter()
        self.status = self.lib.isb_step(self.handle, pointer(own), pointer(focus), pointer(output),
            pointer(self.diagnostics), pointer(self.prediction), pointer(self.inputs), pointer(self.initial_state))
        self.solve_ms = (time.perf_counter()-started)*1000
        if self.status < 0:
            raise OSError(self.lib.isb_error().decode())
        return BodyRateCommand(float(output[0]), FRD_TO_FLU @ output[1:4].astype(float))
