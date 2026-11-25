#!/usr/bin/env python3
"""Reproduce independent ACADO solvers using a pinned, local code-generator build.

This is a developer tool; checked-in generated C/C++ runs without ACADO.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import shutil

ROOT = Path(__file__).resolve().parents[1]
ACADO_COMMIT = 'b8e586639fc714bf3263152637da3b0efce23a32'
UPSTREAM = ROOT/'third_party/isb_nmpc/src/isb_nmpc/model/so3_quadrotor_model.cpp'


def model_source():
    source = UPSTREAM.read_text()
    def change(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f'Unexpected upstream model location: {old[:70]}')
        source = source.replace(old, new)
    change('  OnlineData            tan_max_roll;',
           '  OnlineData            tan_max_roll;\n'
           '  OnlineData            safe_radius_u, safe_radius_v;\n'
           '  OnlineData            terminal_fov_enable;')
    change('    << sv1 << sv2;', '    << sv1_accumulator << sv2_accumulator;')
    change('     << terminal_img_err_v;',
           '     << terminal_img_err_v\n     << sv1_accumulator << sv2_accumulator;')
    change('  ocp.subjectTo(sv_min <= sv1 <= sv_max);\n  ocp.subjectTo(sv_min <= sv2 <= sv_max);',
           '  // Last two controls are slack rates; last two states are instantaneous slack.\n'
           '  ocp.subjectTo(-sv_max/dt <= sv1 <= sv_max/dt);\n'
           '  ocp.subjectTo(-sv_max/dt <= sv2 <= sv_max/dt);\n'
           '  ocp.subjectTo(sv_min <= sv1_accumulator <= sv_max);\n'
           '  ocp.subjectTo(sv_min <= sv2_accumulator <= sv_max);\n'
           '  ocp.subjectTo(AT_END, sv_min <= sv1_accumulator <= sv_max);\n'
           '  ocp.subjectTo(AT_END, sv_min <= sv2_accumulator <= sv_max);')
    for old,new in [
        ('img_u - sv1 - img_center_u - img_radius_u','img_u - sv1_accumulator - img_center_u - safe_radius_u'),
        ('img_center_u - img_radius_u - img_u - sv1','img_center_u - safe_radius_u - img_u - sv1_accumulator'),
        ('img_v - sv2 - img_center_v - img_radius_v','img_v - sv2_accumulator - img_center_v - safe_radius_v'),
        ('img_center_v - img_radius_v - img_v - sv2','img_center_v - safe_radius_v - img_v - sv2_accumulator')]:
        change(f'  ocp.subjectTo({old} <= 0.0);',
               f'  ocp.subjectTo({new} <= 0.0);\n'
               f'  ocp.subjectTo(AT_END, terminal_fov_enable * ({new}) <= 0.0);')
    change('  ocp.setNOD(26);','  ocp.setNOD(29);')
    change('mpc.exportCode("so3_quadrotor_mpc_codegen")', 'mpc.exportCode("scale_aware_codegen")')
    # These two states no longer accumulate historical violations as a diagnostic.
    source = source.replace('  // ACADO codegen drops controls that do not enter the dynamics. These unused\n'
        '  // accumulator states keep sv1/sv2 as optimized controls while the FOV\n'
        '  // constraints below use sv1/sv2 directly as slack variables.',
        '  // Slack-state reparameterization permits stage AND terminal soft FOV.\n'
        '  // Initialize these states to the current minimum required slack each solve.')
    return '// SPDX-License-Identifier: GPL-3.0-only\n// Derived from the pinned ISB-NMPC model; original files are unchanged.\n'+source


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reference',action='store_true',help='Generate an unchanged original-model copy first')
    args=p.parse_args()
    src=ROOT/'.cache'/('acado-'+ACADO_COMMIT)
    build=ROOT/'.cache/acado-build'
    if not (build/'lib/libacado_toolkit_s.so').exists():
        raise SystemExit('Build the pinned ACADO CGT first; see repository documentation.')
    directory=ROOT/'.cache/reference_codegen' if args.reference else ROOT/'simulator/native'
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/('reference_model.cpp' if args.reference else 'scale_aware_model.cpp')
    path.write_text(UPSTREAM.read_text() if args.reference else model_source())
    binary=ROOT/'.cache'/('reference_model_codegen' if args.reference else 'scale_model_codegen')
    includes=[src,src/'acado',src/'external_packages',src/'external_packages/eigen3',build]
    cmd=['g++','-std=c++11','-O2','-w','-DACADO_CMAKE_BUILD',*[f'-I{x}' for x in includes],
         str(path),f'-L{build/"lib"}',f'-Wl,-rpath,{build/"lib"}','-lacado_toolkit_s','-o',str(binary)]
    subprocess.run(cmd,check=True)
    subprocess.run([str(binary)],cwd=directory,check=True)
    out=directory/('so3_quadrotor_mpc_codegen' if args.reference else 'scale_aware_codegen')
    shutil.copyfile(src/'LICENSE.txt',out/'ACADO-LICENSE.txt')
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())
           if p.is_file() and p.name not in ('generation.json','dynamics_verification.json')}
    (out/'generation.json').write_text(json.dumps({'acado_commit':ACADO_COMMIT,
       'upstream_model_sha256':hashlib.sha256(UPSTREAM.read_bytes()).hexdigest(),
       'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
       'states':18,'inputs':7,'online_data':26 if args.reference else 29,
       'stage_residuals':16,'terminal_residuals':3 if args.reference else 5,
       'sha256':files},indent=2)+'\n')
    print('Generated:',out)

if __name__=='__main__':
    main()
