#!/usr/bin/env python3
"""Source-grounded control-law diagrams and paired control response figures."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(ROOT))
from simulator.geometry import rotation

COL={'png':'#2467a2','isb_nmpc':'#ad6416'}
NAME={'png':'PNG','isb_nmpc':'ISB-NMPC'}
LABEL={'hover':'悬停','constant_velocity':'横向匀速','constant_acceleration':'横向匀加速','circle':'圆周',
       'sinusoidal':'正弦','zigzag':'折线','figure_eight':'八字','helix':'螺旋','random_walk':'随机运动'}


def read(root,mode,method):
    a=np.genfromtxt(root/f'base_{mode}'/method/'trace.csv',names=True,delimiter=',')
    v=np.column_stack([a['v'+x] for x in 'xyz'])
    rel=np.column_stack([a['target_'+x]-a['self_'+x] for x in 'xyz'])
    n=rel/np.linalg.norm(rel,axis=1)[:,None]
    f=np.array([rotation(*q)[:,0] for q in np.column_stack([a[k] for k in ('roll','pitch','yaw')])])
    return a,dict(body_speed=np.einsum('ij,ij->i',v,f),los_speed=np.einsum('ij,ij->i',v,n),
                  speed=np.linalg.norm(v,axis=1),acceleration=np.linalg.norm(np.column_stack([a[k] for k in ('ax','ay','az')]),axis=1))


def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=180)
    fig.savefig(out/(name+'.svg'))
    plt.close(fig)


def law_diagram(out):
    fig=plt.figure(figsize=(15,12));ax=fig.add_axes([.03,.04,.94,.89]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def box(x,y,w,h,title,lines,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.007',facecolor='#f7f8fa',edgecolor=color,linewidth=1.2))
        ax.text(x+.015,y+h-.025,title,va='top',color=color,fontsize=14)
        for i,line in enumerate(lines):ax.text(x+.015,y+h-.064-i*.034,line,va='top',fontsize=11.5)
    def arrow(x,y,z,w):ax.annotate('',xy=(z,w),xytext=(x,y),arrowprops=dict(arrowstyle='->',color='.35',lw=1.4))
    ax.text(.5,.995,'共同观测：单位视线、像素中心误差与自身状态；无目标位置／速度／距离真值输入',ha='center',va='top',fontsize=13)
    ax.text(.25,.94,'原视觉 PNG：角度递推与独立偏航反馈',ha='center',fontsize=16,color=COL['png'])
    ax.text(.75,.94,'原 ISB-NMPC：模型预测与联合优化',ha='center',fontsize=16,color=COL['isb_nmpc'])
    box(.025,.685,.44,.20,'① 更新速度方向 · 导引定时器 40 Hz',[
        r'$\theta_k=\theta_{k-1}+k_v\Delta\lambda_v$',
        r'$\chi_k=\chi_{k-1}+k_z\Delta\lambda_h$',
        '角增量越过 0.02 rad 门限才更新；限制仰角',
        '相对于上次接受的 LOS 更新，不是逐帧必更新'],COL['png'])
    box(.535,.685,.44,.20,'① 视觉速度需求 + 短时预测 · 求解 20 Hz',[
        r'$s_d=s_{\min}+\alpha_{\rm LOS}(s_{\max}-s_{\min})$',
        r'$\alpha_{\rm LOS}=\exp[-(k_he_h^2+k_ve_v^2)]$',
        '四旋翼 + 球面视线动力学；10 步 × 0.05 s',
        '纯视线接入：名义距离 16 m，目标速度假设为零'],COL['isb_nmpc'])
    arrow(.245,.68,.245,.64);arrow(.755,.68,.755,.64)
    box(.025,.415,.44,.21,'② 速度幅值与偏航分别计算',[
        r'$v_c=\min(\|\mathbf{v}_{self}\|+d,\ v_{\max})$',
        r'$\mathbf{v}_{raw}=v_c\,\mathbf{d}(\theta_k,\chi_k)$',
        r'$\dot\psi_{raw}=k_1 e_u+k_2(e_u-e_{u,prev})$',
        '像素差分项不除以 Δt；可叠加垂直像素补偿'],COL['png'])
    box(.535,.355,.44,.27,'② 联合选择推力、角速度及辅助优化量',[
        r'$\min J=\sum_i\,[\|\mathbf{v}_i-s_i\mathbf{n}\|_{Q_v}^2+q_s(s_i-s_d)^2$',
        r'$\qquad+\|e_{{vis},i}\|_{Q_p}^2+\|e_{{jit},i}\|_{Q_j}^2$',
        r'$\qquad+\|u_{{reg},i}\|_R^2]+V_N$',
        '兼顾速度、居中、视线变化、控制量与软约束',
        '含推力／角速度／横滚限制及中心点视场软约束',
        's 是优化状态；s ≥ 0 不保证实际前向速度 ≥ 0'],COL['isb_nmpc'])
    arrow(.245,.41,.245,.31);arrow(.755,.35,.755,.31)
    box(.025,.13,.44,.17,'③ 执行速度／偏航指令 · 200 Hz',[
        '速度与垂直速度上限；速度指令变化率限制',
        '偏航率和偏航变化率限制',
        '输出 v_cmd (m/s)、yaw-rate_cmd (rad/s)'],COL['png'])
    box(.535,.13,.44,.17,'③ 只执行第一步最优控制量',[
        '输出质量归一化推力 a_T (m/s²)',
        '以及机体系角速度 ω_cmd (rad/s)',
        's、ds 与松弛量不是直接执行的飞行器速度'],COL['isb_nmpc'])
    ax.text(.02,.07,'PNG：当前源码是“视线角增量 → 速度方向”形式，不是直接实现经典加速度式 a = N·Vc·LOS-rate。',fontsize=11)
    ax.text(.02,.035,'ISB：原求解器，不含 Scale-Aware。此图为正常追击分支；失观与恢复过程另见图 06。',fontsize=11)
    fig.suptitle('01　控制律对比：同样的视觉输入，采用不同的反馈与控制输出结构',fontsize=17,y=.98)
    save(fig,out,'01_control_law_structure')


def response_panels(root,out,modes,name,title):
    fig,axes=plt.subplots(4,3,figsize=(15,13),layout='constrained')
    for column,mode in enumerate(modes):
        runs={m:read(root,mode,m) for m in NAME};end=min(10.,*[float(v[0]['time_s'][-1]) for v in runs.values()])
        for method,(a,d) in runs.items():
            mask=a['time_s']<=end;t=a['time_s'][mask]
            values=[a['bearing_error_deg'],d['body_speed'],d['acceleration'],a['yaw_rate']]
            for row,value in enumerate(values):
                axes[row,column].plot(t,value[mask],color=COL[method],ls='-' if method=='png' else '--',label=NAME[method],lw=1.5)
        axes[0,column].set_title(f'{LABEL[mode]} · 共同窗口 0–{end:.2f} s')
        for row,unit in enumerate(['光轴—目标夹角 (°)','沿机头实际速度 (m/s)','实际加速度模长 (m/s²)','实际偏航率 (rad/s)']):
            ax=axes[row,column];ax.set(xlabel='时间 (s)',ylabel=unit,xlim=(0,end));ax.grid(alpha=.2)
            if row in (1,3):ax.axhline(0,color='.5',lw=.8)
            ax.legend(fontsize=9)
    fig.suptitle(title+'\n同工况、共同时间窗口；实线 PNG，虚线 ISB-NMPC',fontsize=16)
    fig.supxlabel('来源：2026-11-22 既有配对实验，seed=42。PNG 一阶速度模型，ISB 推力／角速度模型；沿机头速度为负表示倒飞。\n光轴夹角包含失观阶段，不能单独代替导引质量；更小加速度不等同更好控制。',fontsize=9)
    save(fig,out,name)


def native_outputs(root,out):
    fig,axes=plt.subplots(5,2,figsize=(14,15),layout='constrained')
    for col,mode in enumerate(['hover','helix']):
        a,dp=read(root,mode,'png');b,di=read(root,mode,'isb_nmpc');end=min(10.,a['time_s'][-1],b['time_s'][-1]);mask=a['time_s']<=end;mb=b['time_s']<=end
        ta=a['time_s'][mask];tb=b['time_s'][mb]
        cmd=np.linalg.norm(np.column_stack([a['cmd_'+x] for x in 'xyz']),axis=1)
        axes[0,col].plot(ta,cmd[mask],color=COL['png'],label='PNG 限幅后速度指令模长')
        axes[0,col].plot(ta,dp['speed'][mask],color='.35',ls='--',label='PNG 实际总速度')
        axes[1,col].plot(ta,a['yaw_cmd'][mask],color=COL['png'],label='PNG 偏航率指令')
        axes[1,col].plot(ta,a['yaw_rate'][mask],color='.35',ls='--',label='PNG 实际偏航率')
        if max(np.max(abs(a['yaw_cmd'][mask])),np.max(abs(a['yaw_rate'][mask]))) < .01:
            axes[1,col].set_ylim(-.01,.01)
            axes[1,col].text(.5,.75,'接近零；微小浮点残差不作为振荡解释',transform=axes[1,col].transAxes,ha='center',fontsize=9)
        axes[2,col].plot(tb,b['scheduled_closing_speed_mps'][mb],color=COL['isb_nmpc'],label='ISB 期望速度 s_d')
        axes[2,col].plot(tb,b['optimized_closing_speed_mps'][mb],color='.35',ls='--',label='ISB 优化状态 s（非实测速度）')
        axes[2,col].plot(tb,di['los_speed'][mb],color=COL['png'],ls=':',label='ISB 实际沿 LOS 速度（自身）')
        axes[3,col].plot(tb,b['thrust_mps2'][mb],color=COL['isb_nmpc'],label='ISB 质量归一化推力')
        axes[3,col].axhline(9.8066,color='.5',ls=':',label='重力加速度')
        for axis,style in [('x','-'),('y','--'),('z',':')]:axes[4,col].plot(tb,b[f'bodyrate_{axis}_radps'][mb],color=COL['isb_nmpc'],ls=style,label=f'ISB ω_{axis} 指令（FRD）')
        axes[0,col].set_title(f'{LABEL[mode]} · 共同窗口 0–{end:.2f} s')
        for row,unit in enumerate(['速度 (m/s)','偏航率 (rad/s)','速度 (m/s)','推力/质量 (m/s²)','机体系角速度 (rad/s)']):
            ax=axes[row,col];ax.set(xlim=(0,end),xlabel='时间 (s)',ylabel=unit);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('05　控制律输出与执行响应：分别展示，不把不同物理量直接对比',fontsize=16)
    fig.supxlabel('s_d、s 与实际速度必须区分。ISB 直接执行推力／机体系角速度，不能把它们当作 PNG 速度指令。\nPNG 实际响应来自一阶模型，ISB 来自四旋翼动力学；此图不能用于统一飞机内环的跟随性能排名。',fontsize=9)
    save(fig,out,'05_control_outputs')


def recovery(root,out):
    fig,axes=plt.subplots(4,1,figsize=(13,12),layout='constrained')
    for m in NAME:
        a,d=read(root,'helix',m);t=a['time_s'];color=COL[m];style='-' if m=='png' else '--'
        axes[0].plot(t,a['bearing_error_deg'],color=color,ls=style,label=NAME[m])
        axes[1].plot(t,d['body_speed'],color=color,ls=style,label=NAME[m])
        axes[2].plot(t,d['los_speed'],color=color,ls=style,label=NAME[m])
        axes[3].step(t,a['phase'],where='post',color=color,ls=style,label=NAME[m])
    for ax,unit in zip(axes,['光轴夹角 (°)','沿机头速度 (m/s)','自身速度沿 LOS 投影 (m/s)','控制阶段编号']):
        ax.set(xlim=(0,40),xlabel='时间 (s)',ylabel=unit);ax.grid(alpha=.2);ax.legend()
    axes[1].axhline(0,color='.4',lw=1);axes[2].axhline(0,color='.4',lw=1)
    axes[3].set_yticks([0,1,2,3,4],['等待','追击','续飞','制动','搜索'])
    fig.suptitle('06　螺旋场景失观与恢复：看见目标之后，是否恢复正确运动方向',fontsize=16)
    fig.supxlabel('来源：默认螺旋配对记录。PNG 在 9.89 s 结束记录，之后留空；ISB 记录至 40 s。\n两个完整过程长度不同，不比较全程均值；LOS 投影使用离线真值计算，未馈入控制器。',fontsize=9)
    save(fig,out,'06_helix_recovery')


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'outputs/20261122_png_vs_isb');args=p.parse_args();out=args.data/'control_law_figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),'font.size':10,'axes.unicode_minus':False,'svg.fonttype':'none'})
    law_diagram(out)
    response_panels(args.data,out,['hover','constant_velocity','random_walk'],'02_small_maneuver_response','02　小机动控制效果：启动响应、图像居中与动作变化')
    response_panels(args.data,out,['circle','figure_eight','helix'],'03_large_maneuver_response','03　大机动控制效果：方向、视场误差与转向响应')
    response_panels(args.data,out,['constant_acceleration','sinusoidal','zigzag'],'04_other_motion_response','04　加速与变向目标：控制响应对照')
    native_outputs(args.data,out);recovery(args.data,out)
    notes='''PNG 与原 ISB-NMPC 控制律及控制效果对比图

01：控制律结构及核心公式，依据当前实际源码，而不是教科书控制律的替代实现。
02–04：九种运动全部覆盖；每种取 min(10 s，两者实际记录时长) 的共同窗口。
05：PNG 速度/偏航输出与 ISB 速度优化状态、推力、机体系角速度分别展示。
06：螺旋场景完整恢复过程，展示实际方向；PNG 记录结束后不补值。

所有图提供 PNG（180 DPI）与 SVG（矢量）版本。蓝实线 PNG，橙虚线 ISB。
目标视线真值仅用于离线指标和绘图，不作为新增控制输入。
PNG 原控制器为角度递推导引，χ=atan2(North,East)，不同于机头偏航 ψ。
原 ISB-NMPC 不含 Scale-Aware 的尺度 KF、TTC 或检测框软约束。
源图像 30 FPS、消息 60 Hz、导引定时器 40 Hz；PNG 执行 200 Hz，ISB 求解 20 Hz。
PNG 使用一阶速度模型，ISB 使用推力/角速度四旋翼模型，当前结果不是统一动力学下的纯算法排名。
降低动作变化可能同时降低响应速度；光轴误差、导引方向、动作变化和恢复行为应共同判断。
SVG 使用系统字体，跨设备字体不一致时可使用对应 PNG。
'''
    (out/'图表说明.txt').write_text(notes)
    paths=['simulator/controller.py','simulator/isb_nmpc.py','simulator/native/isb_bridge.cpp','third_party/isb_nmpc/src/isb_nmpc/model/so3_quadrotor_model.cpp']
    (out/'sources.json').write_text(json.dumps({'experiment':'20261122_png_vs_isb','controller_methods':['png','isb_nmpc'],'official_commit':'77d0d8f70cfd1f167f607c6fbbb4ef08e725b534','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}},indent=2)+'\n')
    with zipfile.ZipFile(args.data/'PNG_ISB_control_comparison.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):archive.write(path,path.name)
    print(out.resolve())


if __name__=='__main__':main()
