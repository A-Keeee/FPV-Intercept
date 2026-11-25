#!/usr/bin/env python3
"""Reproducible PNG/official ISB experiments; controller and plant code is untouched."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulator.config import DEFAULT_CONFIG, load_config, set_value, validate
from simulator.engine import simulate
from simulator.geometry import rotation
from simulator.targets import MODES

CORE = ['simulator/controller.py','simulator/engine.py','simulator/isb_engine.py',
        'simulator/isb_nmpc.py','simulator/native/isb_bridge.cpp','simulator/geometry.py',
        'simulator/quadrotor.py','simulator/plant.py','simulator/targets.py','configs/default.yaml']


def cases():
    rows=[]
    def add(key, family, motion, label, patch=None, seed=42):
        rows.append(dict(case_id=key, family=family, motion=motion, label=label,
                         overrides=patch or {}, seed=seed))
    for mode in MODES: add('base_'+mode,'baseline',mode,mode)
    for seed in range(1,20): add(f'random_{seed:02d}','random','random_walk',f'随机运动 seed={seed}',seed=seed)
    for speed in (.5,2.,3.,4.):
        add(f'transverse_{speed:g}','target_speed','constant_velocity',f'横向速度 {speed:g} m/s',{'target.speed':speed})
    for accel in (.2,.4):
        add(f'acceleration_{accel:g}','target_speed','constant_acceleration',f'横向加速度 {accel:g} m/s²',{'target.accel':accel})
    for mode in ('circle','helix'):
        for omega in (.2,.8,1.):
            add(f'{mode}_omega_{omega:g}','turn_rate',mode,f'{mode} 角频率 {omega:g} rad/s',{'target.omega':omega})
    for speed in (-1.,1.,2.,3.5):
        add(f'radial_{speed:g}','radial','constant_velocity',f'目标径向速度 {speed:g} m/s',
            {'target.translation_frame':'world_vector','target.velocity':[speed,0.,0.]})
    for mode in ('constant_velocity','helix'):
        for height in (-6.,-10.,-2.):
            add(f'{mode}_height_{height:g}','height',mode,f'{mode} 目标初始 NED z={height:g} m',{'target.position.2':height})
    for mode in ('hover','helix'):
        for distance in (5.,10.,40.,60.):
            add(f'{mode}_range_{distance:g}','range',mode,f'{mode} 初始 North={distance:g} m',{'target.position.0':distance})
    for mode in ('constant_velocity','circle'):
        for yaw in (-30.,30.,60.):
            add(f'{mode}_yaw_{yaw:g}','initial_yaw',mode,f'{mode} 初始偏航 {yaw:g}°',{'initial.self_yaw':float(np.radians(yaw))})
    for mode in ('constant_velocity','figure_eight','helix'):
        for fps in (10.,5.):
            add(f'{mode}_fps_{fps:g}','frame_rate',mode,f'{mode} 图像 {fps:g} FPS',{'observer.source_fps':fps})
    for mode in ('hover','constant_velocity','helix'):
        for cutoff in (2.,5.):
            add(f'{mode}_cutoff_{cutoff:g}','stream_stop',mode,f'{mode} {cutoff:g} s 后永久断流',{'observer.stream_stop_at':cutoff})
    for mode in ('figure_eight','helix'):
        for focal in (1000.,2000.):
            add(f'{mode}_focal_{focal:g}','camera_fov',mode,f'{mode} 焦距 {focal:g} px',{'observer.focal_length':focal})
    add('figure_eight_speed10','high_speed','figure_eight','八字，速度参数 10/2 m/s',
        {'controller.speed_cmd':10.,'isb_nmpc.intercept_speed':10.,'isb_nmpc.min_intercept_speed':2.})
    for mode in ('hover','helix'):
        add(f'{mode}_initial_retreat','initial_velocity',mode,f'{mode} 初始速度 North=-2 m/s',{'initial.self_velocity':[-2.,0.,0.]})
    for climb in (-.5,-1.,.5):
        add(f'helix_climb_{climb:g}','vertical_speed','helix',f'螺旋，NED 垂直速度 {climb:g} m/s',{'target.helix_climb_rate':climb})
    return rows


def config_for(base, case, method):
    c=deepcopy(base)
    c['controller']['method']=method;c['plant']['model']='auto'
    c['scale_sensor']['apply_to_baseline']=False
    c['simulation']['seed']=case['seed'];c['target']['mode']=case['motion']
    for key,value in case['overrides'].items():set_value(c,key,value)
    validate(c)
    return c


def metrics(result, until=None):
    t=result.column('time_s');end=float(t[-1]) if until is None else min(float(until),float(t[-1]))
    w=np.maximum(0,np.minimum(np.r_[t[1:],t[-1]],end)-np.minimum(t,end))
    def mean(x):return float(w@x/end) if end>0 else 0.
    v=result.vector('v');a=result.vector('a');tp=result.vector('target_');own=result.vector('self_')
    ray=tp-own;ray/=np.maximum(1e-12,np.linalg.norm(ray,axis=1))[:,None]
    forward=np.array([rotation(*x)[:,0] for x in np.column_stack([result.column(k) for k in ('roll','pitch','yaw')])])
    body=np.einsum('ij,ij->i',v,forward);toward=np.einsum('ij,ij->i',v,ray)
    rdot=np.einsum('ij,ij->i',result.vector('target_v')-v,ray)
    phase=result.column('phase');track=phase==1
    tracking_time=float(w@track)
    samples=np.arange(0,end+1e-10,.05)
    aa=np.column_stack([np.interp(samples,t,a[:,i]) for i in range(3)])
    jerk=np.diff(aa,axis=0)/.05
    return dict(window_s=end,fov_fraction=mean(result.column('in_fov')),
        bearing_rms_deg=float(np.sqrt(mean(result.column('bearing_error_deg')**2))),
        acceleration_rms_mps2=float(np.sqrt(mean(np.sum(a*a,axis=1)))),
        jerk_20hz_rms_mps3=float(np.sqrt(np.mean(np.sum(jerk*jerk,axis=1)))) if len(jerk) else None,
        backward_fraction=mean(body<-.05),normal_tracking_backward_fraction=float(w@(track&(body<-.05))/tracking_time) if tracking_time else None,
        moving_away_from_target_fraction=mean(toward<-.05),separating_fraction=mean(rdot>.05),
        loss_recovery_s=float(w@np.isin(phase,[2,3,4])),waiting_s=float(w@(phase==0)),
        mean_signed_toward_speed_mps=mean(toward))


def run_one(payload):
    base,case,method,output=payload
    c=config_for(base,case,method)
    directory=Path(output)/case['case_id']/method
    start=time.perf_counter();result=simulate(c);wall=time.perf_counter()-start
    result.save(directory)
    m=metrics(result)
    row=dict(case)
    row.update(result.summary)
    row.update(m)
    row.update(method=method,wall_s=wall,
        time_to_hit_or_budget_s=result.summary['hit_time_s'] if result.summary['hit'] else c['simulation']['duration'],
        result_directory=str(directory.relative_to(output)))
    if method=='isb_nmpc':
        times=result.column('time_s');mask=(np.abs(times/.05-np.round(times/.05))<1e-8)&(result.column('phase')==1)
        ms=result.column('solver_solve_ms')[mask]
        row.update(solver_p95_ms=float(np.percentile(ms,95)) if len(ms) else None,
                   solver_max_ms=float(ms.max()) if len(ms) else None)
    # Compact time series for paired common-time metrics and interactive plots.
    t=result.column('time_s');indices=np.unique(np.r_[np.searchsorted(t,np.arange(0,t[-1],.1)),len(t)-1])
    series={k:result.column(k)[indices].tolist() for k in ('time_s','distance_m','bearing_error_deg','phase')}
    v=result.vector('v')[indices]
    series['speed_mps']=np.linalg.norm(v,axis=1).tolist()
    return row,series


def load_result(base, case, method, output):
    from simulator.engine import Result
    directory=Path(output)/case['case_id']/method
    data=np.genfromtxt(directory/'trace.csv',delimiter=',',names=True)
    names=list(data.dtype.names)
    return Result(config_for(base,case,method),names,np.column_stack([data[k] for k in names]),
                  json.loads((directory/'summary.json').read_text()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    p.add_argument('--suite',choices=('all','baseline'),default='all')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    base=load_config(args.config);base['source']['sync']=False
    selected=cases() if args.suite=='all' else [x for x in cases() if x['family']=='baseline']
    hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in CORE}
    protocol=dict(date=datetime.now(ZoneInfo('Asia/Shanghai')).date().isoformat(),
        duration_s=base['simulation']['duration'],hit_radius_m=base['simulation']['hit_radius'],dt_s=base['simulation']['dt'],
        methods=['png','isb_nmpc'],cases=selected,core_sha256=hashes,
        isb_official_commit='77d0d8f70cfd1f167f607c6fbbb4ef08e725b534',
        camera_noise='none',frame_rate_stress='regular frame subsampling, not random dropouts',
        dynamics='PNG first_order; ISB quadrotor. Different speed and yaw constraint semantics.',
        common_window='min(10 s, both actual run durations)',
        smoothness='physical acceleration RMS and acceleration finite differences at 20 Hz; plant-dependent',
        sensor_failure='stream_stop_at is permanent; no reconnection is simulated',
        aggregate_warning='descriptive counts over selected cases, not population success probability')
    (args.out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+'\n')
    import yaml
    (args.out/'base_config.yaml').write_text(yaml.safe_dump(base,allow_unicode=True,sort_keys=False))
    payloads=[(base,case,method,args.out) for case in selected for method in ('png','isb_nmpc')]
    rows=[];series={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_one,x):x for x in payloads}
        for future in as_completed(futures):
            row,ts=future.result();rows.append(row)
            series.setdefault(row['case_id'],{})[row['method']]=ts
            print(f'[{len(rows)}/{len(payloads)}] {row["case_id"]}/{row["method"]} hit={row["hit"]} '
                  f'min={row["minimum_distance_m"]:.3f}m FOV={row["fov_fraction"]:.1%}',flush=True)
            (args.out/'progress.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    order={x['case_id']:i for i,x in enumerate(selected)}
    rows.sort(key=lambda x:(order[x['case_id']],x['method']))
    pairs=[]
    for case in selected:
        pair={m:next(x for x in rows if x['case_id']==case['case_id'] and x['method']==m) for m in ('png','isb_nmpc')}
        until=min(10.,*[x['duration_s'] for x in pair.values()])
        for m in pair:
            pair[m]['common']=metrics(load_result(base,case,m,args.out),until)
        winner=('isb_nmpc' if pair['isb_nmpc']['hit'] else 'png') if pair['png']['hit']!=pair['isb_nmpc']['hit'] else 'both_hit' if pair['png']['hit'] else 'neither_hit'
        pairs.append(dict(case,winner=winner,png=pair['png'],isb_nmpc=pair['isb_nmpc']))
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with open(args.out/'comparison.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    for filename,value in [('comparison.json',rows),('pairs.json',pairs),('series.json',series)]:
        (args.out/filename).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==v for f,v in hashes.items())
    (args.out/'integrity.json').write_text(json.dumps(dict(unchanged_core_files=CORE,runs=len(rows),paired_cases=len(pairs)),indent=2)+'\n')
    print(f'Completed {len(pairs)} pairs / {len(rows)} runs: {args.out.resolve()}')


if __name__=='__main__':main()
