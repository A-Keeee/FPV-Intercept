#!/usr/bin/env python3
"""Summarize paired numerical experiments and export scientific figures."""
import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

LABELS={'hover':'悬停','constant_velocity':'横向匀速','constant_acceleration':'横向匀加速',
        'circle':'圆周','sinusoidal':'正弦','zigzag':'折线','figure_eight':'八字','helix':'螺旋','random_walk':'随机运动'}
FAMILIES={'baseline':'默认九种运动','random':'随机运动新增种子','target_speed':'横向速度／加速度',
    'turn_rate':'圆周／螺旋角频率','radial':'径向目标速度','height':'初始目标高度',
    'range':'初始距离','initial_yaw':'初始偏航','frame_rate':'低图像帧率',
    'stream_stop':'永久断流','camera_fov':'相机视场变化','high_speed':'高速八字 10/2',
    'initial_velocity':'自身初始倒飞','vertical_speed':'螺旋垂直速度'}
COLORS={'png':'#2467a2','isb_nmpc':'#ad6416'}
NAMES={'png':'PNG','isb_nmpc':'ISB-NMPC'}


def aggregate(rows):
    out=dict(cases=len(rows),winners=dict(Counter(x['winner'] for x in rows)))
    for m in ('png','isb_nmpc'):
        hits=[x[m] for x in rows if x[m]['hit']]
        out[m]=dict(hits=len(hits),hit_fraction=len(hits)/len(rows),
            mean_hit_time_s=float(np.mean([r['hit_time_s'] for r in hits])) if hits else None,
            solver_failures=sum(x[m]['failure_reason'] is not None for x in rows),
            mean_capped_time_s=float(np.mean([x[m]['time_to_hit_or_budget_s'] for x in rows])),
            common_mean={k:float(np.mean([x[m]['common'][k] for x in rows]))
                for k in ('fov_fraction','bearing_rms_deg','acceleration_rms_mps2','jerk_20hz_rms_mps3')})
    both=[x for x in rows if x['winner']=='both_hit']
    out['both_hit']=dict(cases=len(both),png_faster=sum(x['png']['hit_time_s']<x['isb_nmpc']['hit_time_s'] for x in both),
        median_isb_minus_png_hit_time_s=float(np.median([x['isb_nmpc']['hit_time_s']-x['png']['hit_time_s'] for x in both])) if both else None)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);args=parser.parse_args()
    root=args.directory;pairs=json.loads((root/'pairs.json').read_text());series=json.loads((root/'series.json').read_text())
    protocol=json.loads((root/'protocol.json').read_text())
    baseline=[x for x in pairs if x['family']=='baseline']
    random=[x for x in pairs if x['motion']=='random_walk']
    simple=[x for x in baseline if x['motion'] not in ('circle','helix','figure_eight')]
    families={k:aggregate([x for x in pairs if x['family']==k]) for k in FAMILIES if any(x['family']==k for x in pairs)}
    summary=dict(date=protocol['date'],all_selected_cases=aggregate(pairs),baseline=aggregate(baseline),
                 random_20_seeds=aggregate(random),simple_baseline_six=aggregate(simple),families=families,
                 solver_max_recorded_ms=max(x['isb_nmpc']['solver_max_ms'] or 0 for x in pairs),
                 solver_max_run_p95_ms=max(x['isb_nmpc']['solver_p95_ms'] or 0 for x in pairs),
                 note='Counts describe the selected scenarios. Random 20 includes baseline seed 42. Different plant models and speed limits prevent a pure algorithm ranking.')
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.unicode_minus':False})
    fig,axes=plt.subplots(3,3,figsize=(15,12),layout='constrained')
    for ax,case in zip(axes.ravel(),baseline):
        for method in ('png','isb_nmpc'):
            d=series[case['case_id']][method];r=case[method]
            label=NAMES[method]+(f"：命中 {r['hit_time_s']:.2f} s" if r['hit'] else f"：未命中，最近 {r['minimum_distance_m']:.3f} m")
            ax.plot(d['time_s'],d['distance_m'],color=COLORS[method],label=label,ls='-' if method=='png' else '--')
        ax.axhline(protocol['hit_radius_m'],color='.5',ls=':',lw=1)
        ax.set(title=LABELS[case['motion']],xlabel='时间 (s)',ylabel='两机距离 (m)',xlim=(0,protocol['duration_s']))
        ax.grid(alpha=.2);ax.legend(fontsize=8,loc='best')
    fig.suptitle(f'原 PNG 与原 ISB-NMPC：默认九种目标运动\nPNG 命中 {summary["baseline"]["png"]["hits"]}/9；ISB-NMPC 命中 {summary["baseline"]["isb_nmpc"]["hits"]}/9；命中后停止记录',fontsize=16)
    fig.supxlabel(f'来源：{protocol["date"]} 本地数值仿真，{protocol["duration_s"]:g} s 时限，命中半径 {protocol["hit_radius_m"]:g} m，seed=42。PNG 一阶模型；ISB 四旋翼模型。灰线为命中半径。',fontsize=9)
    fig.savefig(root/'baseline_distance.png',dpi=160);plt.close(fig)

    fig,ax=plt.subplots(figsize=(13,10),layout='constrained')
    keys=list(families);y=np.arange(len(keys))
    for method,offset in [('png',-.18),('isb_nmpc',.18)]:
        hits=[families[k][method]['hits'] for k in keys];ns=[families[k]['cases'] for k in keys]
        bars=ax.barh(y+offset,np.array(hits)/ns*100,height=.32,color=COLORS[method],label=NAMES[method])
        for bar,h,n in zip(bars,hits,ns):ax.text(bar.get_width()+1,bar.get_y()+bar.get_height()/2,f'{h}/{n}',va='center',fontsize=9)
    ax.set(yticks=y,yticklabels=[FAMILIES[k]+f"（{families[k]['cases']} 组）" for k in keys],xlabel='所选场景中的命中占比 (%)',xlim=(0,113),title=f'{len(pairs)} 组配对场景、{2*len(pairs)} 次运行：命中情况分组对照')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.legend(loc='lower right')
    fig.supxlabel('随机运动新增种子为 1–19，加上默认 seed=42 共 20 个种子。各组人为选定、难度不同；占比不代表总体成功概率。',fontsize=9)
    fig.savefig(root/'stress_success.png',dpi=160);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained');x=np.arange(9)
    entries=[('acceleration_rms_mps2','实际加速度 RMS','m/s²'),('jerk_20hz_rms_mps3','实际加速度在 20 Hz 采样下的变化率 RMS','m/s³'),
             ('fov_fraction','目标中心在实际相机视场内的时间比例','%'),('bearing_rms_deg','光轴与目标视线夹角 RMS','°')]
    for ax,(key,title,unit) in zip(axes.ravel(),entries):
        for method,offset in [('png',-.18),('isb_nmpc',.18)]:
            values=[r[method]['common'][key]*(100 if key=='fov_fraction' else 1) for r in baseline]
            ax.bar(x+offset,values,width=.32,color=COLORS[method],label=NAMES[method])
        ax.set(xticks=x,xticklabels=[LABELS[r['motion']] for r in baseline],title=title,ylabel=unit,xlabel='目标运动')
        ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('相同时间窗口的控制表现：每组取 min(10 s，两者实际记录时长)',fontsize=15)
    fig.supxlabel('模型内统计：PNG 俯仰／横滚为一阶模型近似，ISB 为推力／角速度动力学。更低加速度可能伴随更慢接近，不能单独认定算法更好。',fontsize=9)
    fig.savefig(root/'common_window_quality.png',dpi=160);plt.close(fig)
    print('Wrote summary and three figures:',root.resolve())


if __name__=='__main__':main()
