#!/usr/bin/env python3
"""Compile generated reference/scale solvers and compare their RHS to upstream."""
from pathlib import Path
import ctypes
import hashlib
import json
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from simulator.config import load_config
from simulator.isb_nmpc import ISBNMPC, VENDOR, pointer
from simulator.quadrotor import FRD_TO_FLU, matrix_quaternion
from simulator.geometry import R_C2B


def compiled(directory):
    qp=VENDOR/'externals/qpoases'
    sources=[*sorted(directory.glob('*.c')),*sorted(directory.glob('*.cpp')),
             *sorted((qp/'SRC').glob('*.cpp')),qp/'SRC/EXTRAS/SolutionAnalysis.cpp']
    digest=hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest()[:16]
    cache=ROOT/'.cache'/('dynamics-'+digest);cache.mkdir(exist_ok=True)
    globals_file=cache/'globals.cpp'
    globals_file.write_text('extern "C" {\n#include "acado_common.h"\nACADOvariables acadoVariables;\nACADOworkspace acadoWorkspace;\n}\n')
    library=cache/'model.so'
    if not library.exists():
        cmd=['g++','-std=c++17','-O2','-fPIC','-shared','-fopenmp','-Wl,-Bsymbolic',
             '-DQPOASES_CUSTOM_INTERFACE=acado_qpoases_interface.hpp',
             *[f'-I{p}' for p in [directory,qp,qp/'INCLUDE',qp/'SRC']],
             *map(str,sources),str(globals_file),'-o',str(library)]
        result=subprocess.run(cmd,capture_output=True,text=True)
        (cache/'build.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError(result.stderr[-2000:])
    lib=ctypes.CDLL(str(library))
    lib.acado_rhs.argtypes=[ctypes.POINTER(ctypes.c_float)]*2
    return lib


def verify(directory, nod):
    native=ISBNMPC(load_config())
    try:
        original=native.lib
        original.acado_rhs.argtypes=[ctypes.POINTER(ctypes.c_float)]*2
        generated=compiled(directory)
        rng=np.random.default_rng(20261120)
        error=0.
        for _ in range(100):
            x=rng.normal(size=18).astype(np.float32)
            x[3:7]/=np.linalg.norm(x[3:7]);x[10:14]/=np.linalg.norm(x[10:14]);x[14]=16
            u=np.r_[10.,rng.normal(size=6)].astype(np.float32)
            od=np.zeros(nod,dtype=np.float32)
            od[:4]=matrix_quaternion(FRD_TO_FLU@R_C2B)
            od[4:7]=rng.normal(size=3);od[20]=1
            incoming=np.r_[x,u,od].astype(np.float32)
            before=np.zeros(18,dtype=np.float32);after=before.copy()
            original.acado_rhs(pointer(incoming[:51]),pointer(before))
            generated.acado_rhs(pointer(incoming),pointer(after))
            np.testing.assert_allclose(before,after,rtol=2e-6,atol=2e-6)
            error=max(error,float(np.max(abs(before-after))))
        return {'directory':str(directory.relative_to(ROOT)),'samples':100,'maximum_rhs_error':error}
    finally:native.close()


if __name__=='__main__':
    results=[verify(ROOT/'.cache/reference_codegen/so3_quadrotor_mpc_codegen',26),
             verify(ROOT/'simulator/native/scale_aware_codegen',29)]
    path=ROOT/'simulator/native/scale_aware_codegen/dynamics_verification.json'
    path.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
