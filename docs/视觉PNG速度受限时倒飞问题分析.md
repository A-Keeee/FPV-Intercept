# 视觉 PNG 在速度受限工况下出现倒飞的机理与可达性分析

> 分析对象：`FPV-Intercept` 中的视觉 PNG 控制器及其独立 Python 数值仿真。  
> 对应实验：`session_007_constant_acceleration`。  
> 数据区间：仿真时间 0～7.125 s；不是实机飞行数据。  
> 目的：解释“目标速度逐渐超过追击机速度后，追击机反而倒飞、距离进一步增大”的现象。本文不修改原控制律。

阅读顺序：第 3～6 节推导角度累计与反向条件；第 7～11 节结合内环和保存数据解释截图；第 12～17 节推导任务可达性；第 18～20 节说明观测条件、验证指标与适用范围。

## 1. 核心结论与分析边界

这次实验同时存在两个问题：

1. **运动能力问题**：在给定初始位置、目标运动规律和追击机速度上限下，目标不在追击机的理想可达域内。
2. **失效后的控制行为问题**：当前控制器继续执行视线角增量的累计放大，期望速度方向逐渐转过目标侧面，进入背离目标的半平面。

第一个问题解释“为什么无法完成拦截”；第二个问题解释“为什么会主动倒飞并额外增大距离”。两者不能混为一谈。

本次记录中，目标始终处于有效相机视场内、丢失消息计数为 0，控制阶段始终为正常追击。原始导引速度指令先出现背离目标的分量，实际速度随后跟随。因此，截图中的倒飞可以由当前控制律及其内环响应解释，不需要假设目标检测错误、图像显示错误或丢失后的搜索状态切换。

本文得到的结论针对**当前代码实现及本次参数配置**，不构成“所有 PNG 方法都会倒飞”或“所有高速目标都无法拦截”的一般结论。

## 2. 实验条件与证据来源

### 2.1 初始位置与目标运动

采用共享世界 NED 坐标：North、East、Down 分别记为 $N,E,D$，其中 $D$ 向下为正。

追击机初始位置和速度为

$$
\mathbf p_{P0}=
\begin{bmatrix}0\\0\\-6\end{bmatrix}\mathrm m,
\qquad
\mathbf v_{P0}=\mathbf 0.
$$

目标初始位置为

$$
\mathbf p_{T0}=
\begin{bmatrix}20\\0\\-5\end{bmatrix}\mathrm m.
$$

目标沿初始连线的固定水平垂线运动。本次该方向为 East，目标初速度为 0，加速度为 $1\ \mathrm{m/s^2}$，因此

$$
\mathbf p_T(t)=
\begin{bmatrix}
20\\\tfrac12 t^2\\-5
\end{bmatrix},
\qquad
\mathbf v_T(t)=
\begin{bmatrix}0\\t\\0\end{bmatrix},
\qquad
\mathbf a_T(t)=
\begin{bmatrix}0\\1\\0\end{bmatrix}.
$$

上式中时间以 s 计，位置、速度和加速度分别使用 m、m/s、m/s²。

### 2.2 控制器与模型参数

与本问题直接相关的参数为：

- 水平、垂直导引角增益：$k_z=k_v=4$。
- 总速度指令上限：$V_{\max}=3\ \mathrm{m/s}$。
- 速度增量参数：$d_{\mathrm{gain}}=1\ \mathrm{m/s}$。
- LOS 角更新死区：$\delta_\sigma=0.02\ \mathrm{rad}$。
- 速度指令水平、垂直变化率上限：3、0.6 m/s²。
- 数值飞机模型水平、垂直实际加速度上限：5、2 m/s²。
- 一阶速度响应时间常数：$\tau_v=0.3\ \mathrm s$。
- 偏航率响应时间常数：$\tau_\psi=0.15\ \mathrm s$。
- 垂直像素补偿增益：$k_{ey}=0$。
- 成功半径：$r_h=0.8\ \mathrm m$。
- 主控制周期：5 ms；PNG 定时器周期：25 ms。
- 相机源图像：30 FPS；检测消息：60 Hz，按源图像时间戳去重。

`N_png=4` 虽然存在于原参数文件中，但当前导引角更新实际使用的是 `kv`、`kz`。本文中的水平增益均指实际生效的 $k_z$。

### 2.3 可核验文件

原始实验位于：

`/home/ake/SJTU/graduation-project/controller-numerical-sim/outputs/20261118_205453_361855_gui/session_007_constant_acceleration/`

其中：

- `config.yaml`：当次参数快照。
- `trace_partial.csv`：0～7.125 s 的原始记录；实验中途停止，因此没有把它当作完整时限的成功/失败摘要。
- `camera_view.png`、`trajectory_view.png`：当次保存的画面。

另外生成的分析文件为：

- `outputs/backward_analysis/findings.json`：关键指标。
- `outputs/backward_analysis/backward_diagnosis.png`：诊断曲线。

后文数值证据均取自上述原始记录；理论可达性分析采用已知的实验运动规律，不把这些真值假定为视觉控制器能够直接观测到的信息。

## 3. 坐标、角度与“后退”的三种含义

### 3.1 相对位置与距离

令追击机和目标的位置分别为 $\mathbf p_P,\mathbf p_T$，定义

$$
\mathbf r=\mathbf p_T-\mathbf p_P,
\qquad
R=\|\mathbf r\|,
\qquad
\hat{\mathbf r}=\frac{\mathbf r}{R}.
$$

$\hat{\mathbf r}$ 为从追击机指向目标的单位视线方向。这里以两机机体参考位置计算距离；相机光心与机体参考点的安装偏移在观测模型中另行处理。

### 3.2 本文使用的水平角度

为便于解释，本文采用从 North 向 East 增大的方位角：

$$
\lambda=\operatorname{atan2}(r_E,r_N),
\qquad
\chi_P=\operatorname{atan2}(v_{PE},v_{PN}).
$$

其中：

- $\lambda$：目标相对追击机的**视线方位角**，不是目标自身运动方向。
- $\chi_P$：追击机实际速度的水平方向角。
- $\chi_c$：期望速度的水平方向角。
- $\psi$：机体偏航角。

在这一约定下，North 为 $0^\circ$，East 为 $90^\circ$。速度为零时，实际速度方向没有物理意义，不使用其方向角判断倒飞。

原 C++ 的导引方位角定义不同：

$$
\sigma_z=\operatorname{atan2}(r_N,r_E).
$$

在选择一致的展开分支后，有

$$
\sigma_z=\frac\pi2-\lambda,
\qquad
\chi_c=\frac\pi2-\alpha_{z,c},
$$

其中 $\alpha_{z,c}$ 是代码中的 `d_v_angle_z_`。不能把 `d_v_angle_z_` 直接当作本文的 $\chi_c$。

### 3.3 世界坐标反向

例如 $v_{PN}<0$ 只表示速度的 North 分量为负。目标可能主要位于 East 方向，此时负 North 分量仍可能与正 East 分量共同形成朝向目标的速度。

因此，某一世界坐标轴上的速度变负，不能单独证明飞行器正在远离目标。

### 3.4 沿机头方向倒飞

设机体到 NED 的旋转矩阵为 $R_b^n$，则机体系速度为

$$
\mathbf v_P^b=(R_b^n)^\mathsf T\mathbf v_P.
$$

机体前向速度为

$$
v_{Bx}=\mathbf e_1^\mathsf T(R_b^n)^\mathsf T\mathbf v_P.
$$

当 $v_{Bx}<0$ 时，飞行器沿机头方向倒飞。采用 ZYX 欧拉角时，还可以写成

$$
v_{Bx}=\cos\theta\big(v_{PN}\cos\psi+v_{PE}\sin\psi\big)-v_{PD}\sin\theta,
$$

其中 $\theta$ 是俯仰角。该表达式没有忽略俯仰带来的影响。

### 3.5 自身运动背离目标

定义自身速度在目标视线方向上的投影

$$
v_{P,r}=\hat{\mathbf r}^\mathsf T\mathbf v_P.
$$

其意义为：

- $v_{P,r}>0$：自身运动对缩短两机距离有正向贡献。
- $v_{P,r}=0$：自身瞬时速度与视线垂直。
- $v_{P,r}<0$：自身运动正在增加两机距离。

这一量最直接地回答“追击机是不是在主动远离目标”。它与 $v_{Bx}$ 只有在机头与视线充分对准等条件下才近似一致。

## 4. 距离变化的严格运动学关系

对相对位置求导：

$$
\dot{\mathbf r}=\mathbf v_T-\mathbf v_P.
$$

由 $R=\sqrt{\mathbf r^\mathsf T\mathbf r}$，得到

$$
\dot R
=\frac{\mathbf r^\mathsf T\dot{\mathbf r}}{R}
=\hat{\mathbf r}^\mathsf T\mathbf v_T
-\hat{\mathbf r}^\mathsf T\mathbf v_P.
$$

记 $v_{T,r}=\hat{\mathbf r}^\mathsf T\mathbf v_T$，则

$$
\boxed{\dot R=v_{T,r}-v_{P,r}.}
$$

闭合速度若定义为 $V_c=-\dot R$，则

$$
V_c=v_{P,r}-v_{T,r}.
$$

由此可以区分两个阶段：

1. 当 $v_{P,r}>0$ 但 $v_{T,r}>v_{P,r}$ 时，追击机仍有朝向目标的运动分量，然而目标的远离分量更大，因此 $\dot R>0$。
2. 当 $v_{P,r}<0$ 时，追击机自身也在主动拉大距离；若目标同时远离，则两项共同使 $\dot R$ 增大。

所以，“距离开始增大”通常早于“自身沿视线方向开始反向”。本次记录正是这种情况。

### 4.1 平面极坐标形式

令 $R_h=\sqrt{r_N^2+r_E^2}$。在水平面中，追击机、目标速度大小记为 $V_P,V_T$，方向角记为 $\chi_P,\chi_T$。将相对速度投影到径向和切向，得到

$$
\dot R_h=V_T\cos(\chi_T-\lambda)-V_P\cos(\chi_P-\lambda),
$$

$$
R_h\dot\lambda=V_T\sin(\chi_T-\lambda)-V_P\sin(\chi_P-\lambda).
$$

也可以直接对 $\lambda=\operatorname{atan2}(r_E,r_N)$ 求导验证：

$$
\dot\lambda=
\frac{r_N\dot r_E-r_E\dot r_N}{R_h^2}.
$$

本次目标沿 East 运动，即 $\chi_T=\pi/2$。令 $\eta=\chi_P-\lambda$，则

$$
\boxed{\dot R_h=V_T\sin\lambda-V_P\cos\eta,}
$$

$$
\boxed{R_h\dot\lambda=V_T\cos\lambda-V_P\sin\eta.}
$$

当目标横向速度持续增大时，视线仍可持续向 East 旋转；追击机朝向视线的分量则取决于 $\cos\eta$。速度大小较大并不能保证该分量为正。

## 5. 从原代码推导水平导引角的累计关系

### 5.1 更新事件与差分参考

原控制器不是每次收到消息都更新导引角。其行为是：

1. PNG 定时器执行时，只有有效且新鲜的源图像结果才参与计算。
2. 将当前 LOS 与**上一次成功更新导引角时保存的 LOS**比较。
3. 水平或垂直角增量任一超过 0.02 rad，才同时更新两路导引角。
4. 更新后才保存新的 LOS 参考。

因此，差分不是无条件的“相邻图像帧差分”。未触发更新期间，LOS 增量相对上一次更新参考累计。

下面以 $m$ 表示实际发生导引角递推的事件编号，以 $\sigma_{z,m}$ 表示该事件使用的重建 LOS 方位角。

### 5.2 原始递推

原 C++ 核心为：

```cpp
d_v_angle_z_ = kz_ * diff_LOS_z + last_v_angle_z_;
last_v_angle_z_ = d_v_angle_z_;
```

数学形式为

$$
\alpha_{z,c,m}
=\alpha_{z,c,m-1}
+k_z\operatorname{wrap}(\sigma_{z,m}-\sigma_{z,m-1}).
$$

初始化时采用视线方向：

$$
\alpha_{z,c,0}=\sigma_{z,0}.
$$

这里的上一期望角是**上一期望速度角**，不是实际测得的速度方向角。

### 5.3 处理角度展开后求和

定义展开 LOS 角

$$
\widetilde\sigma_{z,m}
=\widetilde\sigma_{z,0}
+\sum_{j=1}^{m}\operatorname{wrap}(\sigma_{z,j}-\sigma_{z,j-1}).
$$

在固定 $k_z$、未重新初始化的区间内，递推求和得到

$$
\boxed{
\alpha_{z,c,m}
=\alpha_{z,c,0}
+k_z(\widetilde\sigma_{z,m}-\widetilde\sigma_{z,0}).
}
$$

选择一致的展开分支，并换成本报告的 North→East 角度约定：

$$
\widetilde\lambda_m=\frac\pi2-\widetilde\sigma_{z,m},
\qquad
\widetilde\chi_{c,m}=\frac\pi2-\alpha_{z,c,m}.
$$

于是

$$
\boxed{
\widetilde\chi_{c,m}
=\widetilde\chi_{c,0}
+k_z(\widetilde\lambda_m-\widetilde\lambda_0).
}
$$

初始化沿 LOS 时，$\chi_{c,0}=\lambda_0$，因此还可写成

$$
\boxed{
\widetilde\chi_{c,m}
=(1-k_z)\widetilde\lambda_0+k_z\widetilde\lambda_m.
}
$$

这是当前水平递推的数学结果，不需要先假设内环能够精确跟踪。

### 5.4 连续、理想化解释

忽略采样、死区、安装偏移、缓存时延和内环滞后，把更新事件的 LOS 视为即时真实 LOS，可得到

$$
\dot\chi_c\approx k_z\dot\lambda.
$$

定义期望速度相对 LOS 的超前角

$$
\eta_c=\chi_c-\lambda.
$$

则

$$
\dot\eta_c\approx(k_z-1)\dot\lambda.
$$

如果初始 $\eta_{c,0}=0$，则

$$
\boxed{\eta_c\approx(k_z-1)(\lambda-\lambda_0).}
$$

这说明：当 $k_z>1$ 且 LOS 持续单向旋转时，期望速度相对 LOS 的超前角会持续增大。它并没有被限制在目标前方的半平面内。

该关系是对当前代码的解释，不能据此把所有具有不同加速度定义、反馈量或模式管理的“比例导引”实现都视为同一种控制器。

## 6. 何时开始出现反向分量

### 6.1 水平径向投影

水平期望速度为

$$
\mathbf v_{c,h}
=V_{c,h}
\begin{bmatrix}\cos\chi_c\\\sin\chi_c\end{bmatrix}.
$$

将其投影到水平视线上：

$$
v_{c,rh}=V_{c,h}\cos(\chi_c-\lambda)=V_{c,h}\cos\eta_c.
$$

因此，反向投影的准确条件是

$$
\boxed{\cos\eta_c<0.}
$$

如果把相对夹角归约到 $[-\pi,\pi]$，该条件等价于 $|\eta_c|>\pi/2$。对未归约的累计角，不能把任意“超过 90°”都视为一直反向，因为三角函数具有 $2\pi$ 周期；这里讨论的是首次进入反向半平面的过程。

### 6.2 本次 $k_z=4$ 的理想临界角

初始 LOS 沿 North，即 $\lambda_0=0$。理想化关系给出

$$
\chi_c\approx4\lambda,
\qquad
\eta_c\approx3\lambda.
$$

首先，沿**初始 North 方向**的速度分量为

$$
v_{cN}=V_{c,h}\cos(4\lambda).
$$

其首次变负的边界是

$$
4\lambda=\frac\pi2
\quad\Longrightarrow\quad
\boxed{\lambda=22.5^\circ.}
$$

但沿**当前目标视线**的投影首次变负需要

$$
3\lambda=\frac\pi2
\quad\Longrightarrow\quad
\boxed{\lambda=30^\circ.}
$$

所以，North 分量可以先变负，而朝向目标的径向分量仍保持正值。两种“后退”不能使用同一个临界时刻。

更一般地，在 $k_z>1$、初始沿 LOS、LOS 单向转动且尚未跨过后续三角函数周期的理想区间内：

$$
|\Delta\lambda|_{\text{初始方向首次反向}}
=\frac{\pi}{2k_z},
$$

$$
|\Delta\lambda|_{\text{相对当前LOS首次反向}}
=\frac{\pi}{2(k_z-1)}.
$$

这些是理想化几何阈值，不是含死区、机体运动和内环滞后的实际时间预测。

### 6.3 三维投影的修正

定义目标视线和速度相对水平面的 NED 倾角分别为

$$
\varepsilon=\operatorname{atan2}(r_D,R_h),
\qquad
\gamma_P=\operatorname{atan2}(v_{PD},V_{P,h}).
$$

注意两者均向 Down 为正。三维单位视线为

$$
\hat{\mathbf r}=
\begin{bmatrix}
\cos\varepsilon\cos\lambda\\
\cos\varepsilon\sin\lambda\\
\sin\varepsilon
\end{bmatrix}.
$$

三维径向投影为

$$
\boxed{
v_{P,r}=V_P\left[
\cos\gamma_P\cos\varepsilon\cos(\chi_P-\lambda)
+\sin\gamma_P\sin\varepsilon
\right].
}
$$

因此，在三维问题中，水平夹角超过 90°不是不带条件的完整判据；还需检查垂直项。本次垂直项很小，后文用完整三维点积核验，而不只依赖平面近似。

## 7. 为什么速度限制器和更大的加速度上限不能直接消除倒飞

### 7.1 当前速度大小的生成方式

原代码使用

$$
V_{\mathrm{raw}}=
\min\big(\|\mathbf v_P\|+d_{\mathrm{gain}},V_{\max}\big),
$$

并把它限制为非负。速度方向来自独立的导引角：

$$
\mathbf v_{\mathrm{raw}}
=V_{\mathrm{raw}}
\begin{bmatrix}
\cos\alpha_{v,c}\sin\alpha_{z,c}\\
\cos\alpha_{v,c}\cos\alpha_{z,c}\\
\sin\alpha_{v,c}
\end{bmatrix}.
$$

在本次 $k_{ey}=0$ 时，没有额外的垂直像素补偿项。

速度大小的计算没有使用 $v_{P,r}$、$\dot R$ 或 $\cos\eta_c$。因此，当方向已经背离目标时，速度大小仍然可以保持接近 3 m/s。

### 7.2 限制速度大小不等于限制速度方向

当前限制器约束总速度、垂直速度、速度指令变化率及偏航率/变化率。其速度允许集合包含类似

$$
\mathcal V=
\left\{\mathbf v:\|\mathbf v\|\le V_{\max},\ |v_D|\le V_{D,\max}\right\}
$$

的约束。

该集合同时包含朝向目标和背离目标的速度。例如，若 $\mathbf v$ 满足上述大小限制，$-\mathbf v$ 也满足。

限制器没有额外施加

$$
\hat{\mathbf r}^\mathsf T\mathbf v\ge0
$$

这一方向性条件。因此，限幅可以减缓转向和速度变化，但不会自动识别“当前速度方向已背离目标”。这里仅用该不等式说明缺失的几何约束，不将其直接当作已经验证的控制改进方案。

### 7.3 一阶内环解释实际速度为何滞后

未触发物理加速度限幅时，模型满足

$$
\tau_v\dot{\mathbf v}_P=\mathbf v_{\mathrm{sp}}-\mathbf v_P,
$$

其中 $\mathbf v_{\mathrm{sp}}$ 为经过指令限制器后的速度。

在水平面、$V_{P,h}>0$ 时，写成大小和方向可得

$$
\dot V_{P,h}
=\frac{V_{\mathrm{sp},h}\cos(\chi_{\mathrm{sp}}-\chi_P)-V_{P,h}}{\tau_v},
$$

$$
\dot\chi_P
=\frac{V_{\mathrm{sp},h}}{\tau_v V_{P,h}}
\sin(\chi_{\mathrm{sp}}-\chi_P).
$$

所以，实际方向会滞后于速度指令方向。原始导引指令、限制器输出、实际速度是三个不同层级。

提高实际加速度上限或减小时间常数，并不会改变前文的期望角累计关系；它们可能使飞行器更快执行不合适的方向。修改这些参数后的具体事件时刻必须重新计算，因为自身轨迹变化也会反过来改变 LOS。

## 8. 为什么相机仍能看到目标，飞机却在倒飞

当前偏航跟踪使用水平像素误差，形式为

$$
\dot\psi_c=
\operatorname{sat}\left(
k_1e_x+k_2(e_x-e_{x,\mathrm{last}})
\right).
$$

原代码第二项是每次更新的差分，没有除以时间间隔。

该通道的任务是让机头和相机朝向目标。平移速度方向则由另一套 PNG 导引角生成。系统没有规定

$$
\chi_P=\psi
\qquad\text{或}\qquad
\mathbf v_P=V_P\mathbf b_x.
$$

多旋翼模型也允许机体前向速度为负。因此可以同时出现

$$
\psi\approx\lambda,
\qquad
\cos(\chi_P-\lambda)<0.
$$

其表现就是：相机继续把目标保持在画面中，飞行器却沿机头后方平移。

“目标在画面中”“水平像素误差较小”“偏航跟踪正常”只能说明视觉/偏航通道的部分行为，不能证明平移速度方向仍在缩短距离。

## 9. 采样、死区和相机安装偏移对理论关系的影响

### 9.1 当前 LOS 与用于递推的 LOS 不完全相同

前文的 $\lambda$ 是由当前两机参考位置计算的真实视线角。控制器实际使用的是：缓存图像中的相机射线，经**执行导引回调时的自身姿态**变换后得到的重建 LOS。

二者差别来自：

- 相机光心相对机体参考点的偏移。
- 图像 30 FPS、消息 60 Hz、导引 40 Hz 的异步采样。
- 缓存图像与当前自身姿态的时间差。
- 0.02 rad 更新死区。

本模型相机安装偏移约为机体系 $[0.13233,0,-0.26078]^\mathsf T\mathrm m$。这些因素会改变实际临界时刻，不能用 $\chi_c=4\lambda$ 把每个记录点都要求为严格相等。

### 9.2 含参考误差的表达式

若 $\lambda_{\mathrm{ref}}$ 表示最后一次更新使用的展开 LOS，且初始参考一致，则

$$
\chi_c=(1-k_z)\lambda_0+k_z\lambda_{\mathrm{ref}}.
$$

相对当前真实 LOS 的超前角为

$$
\boxed{
\eta_c=(k_z-1)(\lambda-\lambda_0)
+k_z(\lambda_{\mathrm{ref}}-\lambda).
}
$$

第一项是累计放大的主要几何效应；第二项包含死区、采样和几何参考差异。

在新鲜观测确实已被 PNG 处理、且未触发递推的时刻，观测相对已保存参考的水平差值不超过 0.02 rad，因此这一部分对期望角的影响量级可达

$$
k_z\delta_\sigma=4\times0.02=0.08\ \mathrm{rad}\approx4.58^\circ.
$$

该值只约束相应更新时刻的死区部分，不是对任意连续时刻真实 LOS 总误差的无条件上界。

### 9.3 本次并非 $\pm\pi$ 跳变造成

在记录区间内，真实水平 LOS 仅从约 $0^\circ$ 转到 $43.1^\circ$。源代码的 LOS 方位角相应从约 $90^\circ$ 减小到 $46.9^\circ$，没有经过 $\pm\pi$ 分支跳变。

期望导引方位角变成负值，则是累计递推的实际结果。不能仅因为 `d_v_angle_z_` 为负，就将现象归因于角度归一化错误。

## 10. 截图时刻的完整数值核验

### 10.1 位置、视线与速度

截图显示的 7.12 s 对应实际记录时刻 $t=7.125\ \mathrm s$，界面按两位小数显示。

该时刻位置为

$$
\mathbf p_P\approx
\begin{bmatrix}
5.045069\\11.397044\\-5.374935
\end{bmatrix},
\qquad
\mathbf p_T=
\begin{bmatrix}
20\\25.382813\\-5
\end{bmatrix}.
$$

因此

$$
\mathbf r\approx
\begin{bmatrix}
14.954931\\13.985769\\0.374935
\end{bmatrix},
\qquad
R\approx20.479069\ \mathrm m,
$$

$$
\hat{\mathbf r}\approx
\begin{bmatrix}
0.730254\\0.682930\\0.018308
\end{bmatrix}.
$$

实际速度为

$$
\mathbf v_P\approx
\begin{bmatrix}
-2.775506\\1.036436\\-0.098331
\end{bmatrix}\mathrm{m/s},
\qquad
\|\mathbf v_P\|\approx2.964338\ \mathrm{m/s}.
$$

### 10.2 三个速度层级

原始 PNG 指令为

$$
\mathbf v_{\mathrm{raw}}\approx
\begin{bmatrix}
-2.954996\\0.505166\\-0.113169
\end{bmatrix}\mathrm{m/s}.
$$

经过指令限制器后的输出为

$$
\mathbf v_{\mathrm{sp}}\approx
\begin{bmatrix}
-2.941385\\0.566544\\-0.110286
\end{bmatrix}\mathrm{m/s}.
$$

两者均已具有显著的负 North 分量。实际速度沿内环响应继续跟随它们。

原始指令范数约为 $3.0000001\ \mathrm{m/s}$，与 3 m/s 的微小偏差来自 float 数值边界；它不是造成倒飞的速度异常。

### 10.3 角度关系

该时刻的主要角度为：

- 真实 LOS：$\lambda\approx43.0820^\circ$。
- 期望速度方向：$\chi_c\approx170.2989^\circ$。
- 实际速度方向：$\chi_P\approx159.5233^\circ$。
- 机体偏航：$\psi\approx40.0292^\circ$。

于是

$$
\eta_c\approx127.2169^\circ,
\qquad
\eta_P\approx116.4413^\circ.
$$

二者均已位于首次反向半平面。

若忽略采样等差异而直接用 $4\lambda$，会得到约 $172.3280^\circ$。实际期望角对应的累计参考 LOS 约为

$$
\lambda_{\mathrm{ref}}\approx\frac{170.2989^\circ}{4}=42.5747^\circ,
$$

与当前真实 LOS 相差约 $0.5073^\circ$。这一差异不会改变已进入反向半平面的判断。

### 10.4 三维径向速度

直接采用完整三维点积：

$$
v_{P,r}=\hat{\mathbf r}^\mathsf T\mathbf v_P
\approx-1.320813\ \mathrm{m/s}.
$$

其中，水平两项的贡献约为 $-1.319013\ \mathrm{m/s}$，垂直项约为 $-0.001800\ \mathrm{m/s}$。因此，平面分析正确抓住了主导机制。

目标速度为

$$
\mathbf v_T=
\begin{bmatrix}0\\7.125\\0\end{bmatrix}\mathrm{m/s}.
$$

其沿视线的投影为

$$
v_{T,r}\approx4.865876\ \mathrm{m/s}.
$$

所以

$$
\boxed{
\dot R\approx4.865876-(-1.320813)
=6.186689\ \mathrm{m/s}.
}
$$

在该瞬间，目标运动提供约 4.866 m/s 的距离增大量，自身运动又额外增加约 1.321 m/s。这个分解是瞬时运动学分解，不是另一条悬停轨迹的完整预测。

### 10.5 机体系倒飞

使用记录的完整姿态变换，得到

$$
\mathbf v_P^b\approx
\begin{bmatrix}
-1.430197\\2.594940\\-0.090132
\end{bmatrix}\mathrm{m/s}.
$$

因此 $v_{Bx}<0$，确认存在沿机头方向的倒飞。

机体仍有较大的侧向速度，因此这里不是严格沿机尾方向直线后退，而是同时具有后退和侧向分量的运动。

## 11. 事件时序：三个“反向”发生在不同时间

以下时刻按 5 ms 保存步长定位，采用约 $10^{-4}\ \mathrm{m/s}$ 的负值阈值区分数值零；它们不是无限时间分辨率的精确连续事件根。

1. **约 4.44 s**：距离降到本次记录的最小值约 12.4003 m，随后开始增大。
2. **约 4.45 s**：原始 PNG 指令的 North 分量首次变负；当时 LOS 约为 $22.93^\circ$，接近理想 $22.5^\circ$ 边界。
3. **约 4.85 s**：实际 North 速度首次变负，但此时 $v_{P,r}\approx1.3002\ \mathrm{m/s}>0$，仍有朝向目标的径向贡献。
4. **约 5.50 s**：原始 PNG 指令沿当前三维 LOS 的投影首次变负；当时 LOS 约 $31.04^\circ$，接近理想 $30^\circ$ 边界。
5. **约 5.845 s**：机体前向速度 $v_{Bx}$ 首次变负；此时自身沿 LOS 的投影仍约为 $+0.1151\ \mathrm{m/s}$。
6. **约 5.95 s**：实际速度沿当前三维 LOS 的投影首次变负；当时 LOS 约为 $34.44^\circ$。
7. **7.125 s**：距离增至 20.4791 m，实际径向投影为 $-1.3208\ \mathrm{m/s}$，机体前向速度为 $-1.4302\ \mathrm{m/s}$。

这条时序支持如下因果解释：两机距离先停止缩小；导引角继续累计；原始指令先越过方向边界；指令限制器和内环随后跟随，最终形成真实倒飞。距离变化率从负变正是局部运动学事件，不代表任务到该时刻才变得不可达；后文证明本次任务从给定初始条件出发便不满足全局可达性条件。

![保存轨迹、距离、方向角与径向速度诊断](assets/backward_diagnosis.png)

图中数据均来自当次保存的 0～7.125 s 记录。左下图采用本文的 North→East 角度约定；右下图负值表示自身运动增加目标距离。

## 12. 从可达域证明：这组条件为什么不能用 3 m/s 完成拦截

### 12.1 首先明确速度上限假设

`speed_cmd` 严格来说是**速度指令上限**，不能在任意 PX4 实机或任意内环模型下直接当作实际速度的绝对硬上限。

以下理论先假设实际速度满足

$$
\|\mathbf v_P(t)\|\le V_{\max}.
$$

本次初速度为零、一阶模型采用相同的各轴速度时间常数。在没有物理加速度饱和的条件下，每个积分区间的速度更新为

$$
\mathbf v_{k+1}=(1-\alpha)\mathbf v_k+\alpha\mathbf v_{\mathrm{sp},k},
\qquad
\alpha=1-e^{-\Delta t/\tau_v}\in(0,1).
$$

它是两端速度的凸组合，因此初始和指令范数均不超过 3 m/s 时，理想精度下实际范数也不超过 3 m/s。本次模型复现未触发物理加速度限幅；原始保存区间内实际速度峰值约为 2.9778 m/s，满足该假设。

浮点边界的微小误差不影响下文米级的不可达间隙。但这一速度界不能未经核验地推广到其他飞行器模型。

### 12.2 一般的理想可达域外界

对任意满足速度界的轨迹，有

$$
\|\mathbf p_P(t)-\mathbf p_{P0}\|
=\left\|\int_0^t\mathbf v_P(s)\,ds\right\|
\le\int_0^t\|\mathbf v_P(s)\|\,ds
\le V_{\max}t.
$$

因此，时刻 $t$ 的追击机可达位置必定位于以初始位置为中心、半径 $V_{\max}t$ 的球内。

定义目标相对**追击机初始位置**的距离

$$
D(t)=\|\mathbf p_T(t)-\mathbf p_{P0}\|.
$$

注意：$D(t)$ 与当前两机距离 $R(t)$ 不同。利用反三角不等式：

$$
R(t)
\ge D(t)-\|\mathbf p_P(t)-\mathbf p_{P0}\|
\ge D(t)-V_{\max}t.
$$

因此进入成功半径 $r_h$ 的必要条件为

$$
\boxed{D(t)\le V_{\max}t+r_h.}
$$

若对所有允许的 $t>0$，该条件均不成立，则任何满足该速度界的控制器都无法完成该次拦截。

这一判据忽略加速度、转弯、姿态和采样限制，是比真实飞机更乐观的外界。在允许瞬间改变速度方向的理想模型中，它也可作为该时刻的几何可达条件；对当前飞机模型只作为必要条件使用。

### 12.3 固定横向目标的一般表达式

设初始分离向量为 $\mathbf r_0$，$D_0=\|\mathbf r_0\|$，目标固定横向单位方向为 $\mathbf n$，满足

$$
\mathbf n^\mathsf T\mathbf r_0=0,
\qquad \|\mathbf n\|=1.
$$

目标位移为

$$
s(t)=v_{T0}t+\tfrac12 a_Tt^2.
$$

于是

$$
\mathbf p_T(t)-\mathbf p_{P0}=\mathbf r_0+\mathbf n s(t),
$$

利用正交关系，有

$$
\boxed{D(t)=\sqrt{D_0^2+\left(v_{T0}t+\tfrac12a_Tt^2\right)^2}.}
$$

因此一般必要条件为

$$
\boxed{
\sqrt{D_0^2+\left(v_{T0}t+\tfrac12a_Tt^2\right)^2}
\le V_{\max}t+r_h.
}
$$

该式适用于本仿真中固定初始横向的匀速/匀加速运动；若目标方向随时间变化，则不能直接沿用该距离表达式。

## 13. 零初速匀加速目标：零成功半径时的解析边界

先取 $v_{T0}=0$、$a_T=a>0$、$r_h=0$。目标相对初始位置的距离为

$$
D(t)=\sqrt{D_0^2+\frac{a^2t^4}{4}}.
$$

理想模型要在时刻 $t$ 到达目标位置，平均速度至少为

$$
V_{\mathrm{req}}(t)=\frac{D(t)}t
=\sqrt{\frac{D_0^2}{t^2}+\frac{a^2t^2}{4}}.
$$

最小化其平方：

$$
\frac{d}{dt}V_{\mathrm{req}}^2
=-\frac{2D_0^2}{t^3}+\frac{a^2t}{2}=0.
$$

得到

$$
t_*^4=\frac{4D_0^2}{a^2},
\qquad
\boxed{t_*^2=\frac{2D_0}{a}.}
$$

代回可得

$$
V_{\mathrm{req,min}}^2=aD_0,
\qquad
\boxed{V_{\mathrm{req,min}}=\sqrt{aD_0}.}
$$

这是一条几何可达性的理想速度边界，不包含 PNG 增益。

本次三维初始距离为

$$
D_0=\sqrt{20^2+1^2}=\sqrt{401}\approx20.024984\ \mathrm m.
$$

因此

$$
t_*\approx6.328504\ \mathrm s,
\qquad
V_{\mathrm{req,min}}\approx4.474928\ \mathrm{m/s}.
$$

还可以直接对可达条件平方。令 $u=t^2$，有

$$
\frac{a^2}{4}u^2-V_{\max}^2u+D_0^2\le0.
$$

该二次式存在非正区间需要判别式满足

$$
\Delta=V_{\max}^4-a^2D_0^2\ge0.
$$

本次代入 $V_{\max}=3$、$a=1$、$D_0^2=401$：

$$
\Delta=81-401=-320<0.
$$

因此，零成功半径时，对任意 $t>0$ 都不可达。

## 14. 包含有限成功半径的解析下界

实际使用 $r_h=0.8\ \mathrm m$，需要把成功半径纳入推导，不能只引用上一节的点目标结论。

假设 $0<r_h<D_0$，仍取零初速、恒定横向加速度 $a>0$。定义进入目标成功球所需的理想平均速度下界

$$
F(t)=\frac{D(t)-r_h}{t},
\qquad
D(t)=\sqrt{D_0^2+\frac{a^2t^4}{4}}.
$$

其导数为

$$
F'(t)=\frac{tD'(t)-D(t)+r_h}{t^2},
$$

且

$$
D'(t)=\frac{a^2t^3}{2D(t)}.
$$

令 $F'(t)=0$，两边乘以 $D(t)$ 得到

$$
\frac{a^2t^4}{2}-D(t)^2+r_hD(t)=0.
$$

代入 $D(t)^2=D_0^2+a^2t^4/4$：

$$
\frac{a^2t^4}{4}-D_0^2+r_hD(t)=0.
$$

令 $Y=D(t)$，有 $a^2t^4/4=Y^2-D_0^2$，于是

$$
Y^2+r_hY-2D_0^2=0.
$$

取正根：

$$
\boxed{Y_*=
\frac{\sqrt{r_h^2+8D_0^2}-r_h}{2}.}
$$

由 $Y_*^2=D_0^2+a^2t_*^4/4$，可得

$$
\boxed{
t_*=
\left[\frac{4(Y_*^2-D_0^2)}{a^2}\right]^{1/4},
}
$$

$$
\boxed{
V_{\mathrm{req,min}}(r_h)=\frac{Y_*-r_h}{t_*}.
}
$$

因为 $r_h<D_0$，$F(t)$ 在 $t\to0^+$ 和 $t\to\infty$ 时均趋于正无穷。上述方程只给出一个满足 $Y\ge D_0$ 的正驻点，因此它对应全局最小值。

当 $r_h\to0$ 时，$Y_*\to\sqrt2D_0$，上式退化为上一节的 $t_*^2=2D_0/a$ 和 $V_{\mathrm{req,min}}=\sqrt{aD_0}$，两种推导一致。

代入本次数据：

$$
Y_*\approx27.922429\ \mathrm m,
$$

$$
t_*\approx6.238468\ \mathrm s,
$$

$$
\boxed{V_{\mathrm{req,min}}(0.8)\approx4.347611\ \mathrm{m/s}>3\ \mathrm{m/s}.}
$$

所以，即便允许瞬间加速和任意改变速度方向，速度上限为 3 m/s 的理想飞行器也不能进入本次目标的 0.8 m 成功球。当前控制器的失败不可能仅靠调整导引增益消除。

**4.347611 m/s 是理想几何下界，不是当前 PNG 的成功保证，也不是建议直接采用的调参值。**真实加速、内环和转弯限制会进一步缩小可达域。

上述最优时刻在 40 s 实验时限内。如果实验时限 $T<t_*$，则应在 $0<t\le T$ 内重新取最小值；本零初速匀加速情形对应在 $T$ 处取受限最小值，而不能使用无限时域的最优点。

## 15. 固定 3 m/s 时的最小不可达间隙

还可以不求所需速度，而直接研究理想外界与目标成功位置之间的间隙：

$$
G(t)=D(t)-V_{\max}t.
$$

由第 12 节，对任何满足速度界的追击轨迹都有

$$
R(t)\ge G(t).
$$

本次 $G(t)$ 的驻点满足

$$
D'(t)=V_{\max},
$$

即

$$
\frac{a^2t^3}{2\sqrt{D_0^2+a^2t^4/4}}=V_{\max}.
$$

数值求解得到最小间隙出现于约 5.26769 s，且

$$
\boxed{\min_{t>0}G(t)\approx8.558695\ \mathrm m>0.8\ \mathrm m.}
$$

这意味着任何满足 3 m/s 实际速度界的理想轨迹，其与目标的距离都不可能小于这一外界给出的下限。实际 PNG 最近距离约为 12.4003 m，高于该下界是合理的，因为它还受到加速、方向选择和响应滞后的限制。

这里的 8.5587 m 是乐观的距离下界，不是某条已经构造出来的实际飞行轨迹的最近距离。

## 16. 匀速横向目标的对照：不能仅凭瞬时速度大小判断

为避免把本次匀加速结论错误推广，考虑固定横向匀速 $u=|v_T|$，则

$$
D(t)=\sqrt{D_0^2+u^2t^2}.
$$

### 16.1 零成功半径

点目标可达需要

$$
D_0^2+u^2t^2\le V_{\max}^2t^2.
$$

因此，在该特定横向几何下：

- 若 $V_{\max}>u$，理想可达时刻满足 $t\ge D_0/\sqrt{V_{\max}^2-u^2}$。
- 若 $V_{\max}\le u$，$D_0>0$ 时不存在有限时刻的点目标捕获。

这是固定横向、无限时间和理想可达域的结论；对迎面运动等不同几何条件不能直接套用。

### 16.2 有限成功半径的细节

当 $r_h>0$ 时仍应使用 $D(t)-V_{\max}t\le r_h$。

若 $u=V_{\max}>0$，则条件变为

$$
t\ge\frac{D_0^2-r_h^2}{2V_{\max}r_h}.
$$

本次初始距离和成功半径若改成这种等速横向工况，理想所需时间约为 83.41 s，已经超过 40 s 时限。它说明“无限时间存在有限半径相遇”与“当前实验时限内可以成功”是不同判断。

若 $u>V_{\max}$，理想最小间隙为

$$
\min_{t\ge0}\left[\sqrt{D_0^2+u^2t^2}-V_{\max}t\right]
=D_0\sqrt{1-\left(\frac{V_{\max}}u\right)^2}.
$$

因此有限成功半径下，严格条件应由该最小间隙是否超过 $r_h$ 判断，而不是笼统使用“目标更快就一定无法进入成功半径”。

同样，当前 PNG 会不会倒飞，还取决于 LOS 是否持续转动、累计角大小和内环响应。若 LOS 近似固定，目标即使远离较快，当前角度递推也不会自动产生相同的连续转向过程。

## 17. 加速度与内环约束只会使实际可达性更严格

第 12～15 节已经用最乐观的速度球证明本次不可达，因此不需要依赖复杂内环也能得出结论。

若另外给出实际总加速度界 $\|\mathbf a_P\|\le A_{\max}$、初速度为零，则忽略转弯的最大路程外界为

$$
L_{\max}(t)=
\begin{cases}
\tfrac12 A_{\max}t^2,&0\le t\le V_{\max}/A_{\max},\\
V_{\max}t-\dfrac{V_{\max}^2}{2A_{\max}},&t>V_{\max}/A_{\max}.
\end{cases}
$$

可将必要条件收紧为

$$
D(t)\le L_{\max}(t)+r_h.
$$

使用这个式子时必须保证 $A_{\max}$ 是实际总加速度的上界，不能直接把水平指令变化率当作它。模型给出的水平和垂直实际加速度上限若分别为 $A_{xy},A_D$，可构造有效但较松的总界 $\sqrt{A_{xy}^2+A_D^2}$。

对于未饱和、统一时间常数的一阶速度模型，零初速及 $\|\mathbf v_{\mathrm{sp}}\|\le V_{\max}$ 还给出

$$
\|\mathbf v_P(t)\|\le V_{\max}(1-e^{-t/\tau_v}),
$$

从而

$$
\|\mathbf p_P(t)-\mathbf p_{P0}\|
\le V_{\max}\left[t-\tau_v(1-e^{-t/\tau_v})\right].
$$

它来自一阶模型卷积核的非负性和三角不等式。该模型还受到速度指令变化率等限制时，实际可达域通常更小。这里不把该未饱和公式直接推广到不同的实际飞控内环。

## 18. 当前视觉信息能判断什么，不能直接判断什么

本文使用目标位置、速度和已知加速度，是因为它们属于仿真实验设置和分析真值。原视觉 PNG 不读取这些量。

只要有有效的相机视线和自身速度，便可以计算相对于相机 LOS 的自身速度投影

$$
\hat{\mathbf r}_{\mathrm{camera}}^\mathsf T\mathbf v_P.
$$

它不需要目标距离，能够诊断“自身运动是否背离当前相机视线”。机体参考点 LOS 与相机 LOS 之间还存在安装偏移差异，近距离时需要注意。

但是，完整闭合速度

$$
V_c=\hat{\mathbf r}^\mathsf T(\mathbf v_P-\mathbf v_T)
$$

还包含目标的径向速度；一般不能仅凭无噪声的目标中心角度和自身速度就直接精确得到。前文的全局可达性判据还需要距离和目标运动规律。

所以，不能把“在仿真后处理中能算出不可达”直接等同于“当前纯视觉控制器已经具备在线不可达判定能力”。若后续设计新的模式管理或判据，应明确额外使用了哪些测量、估计或运动假设。

## 19. 后续研究应区分的问题与验证指标

本报告没有把任何新保护逻辑加入原控制律。后续若开展改进研究，宜保留原版作为对照，并分别讨论以下问题。

### 19.1 任务能力与控制行为分开评价

“能否完成给定拦截任务”首先受可达性限制；“未完成任务时是否仍保持合理的跟踪行为”则是另一个控制目标。

在已经不可达的场景中，不能只以成功/失败评价所有控制器差异。仍可比较是否出现背离目标的速度、反向持续时间、视场保持和控制平滑性。

### 19.2 不把减小增益当成普遍修复

理想化首次反向边界与 $k_z$ 有关，减小 $k_z$ 会改变边界。但它同时改变导引行为，不会增加速度上限或使本次不可达场景自动可达。

特别是，不能由本次失败直接推断应把所有场景的 $k_z$ 调成某个更小值；应在可达与不可达工况下分别验证。

### 19.3 不把加快内环当成方向性修复

更大的实际加速度上限和更小的响应时间常数主要改变指令执行过程。若期望方向本身已进入反向半平面，更快的执行也可能更快产生倒飞。

### 19.4 建议保留的诊断量

除位置和速度大小外，至少记录：

- LOS 方位角 $\lambda$、期望和实际速度方向 $\chi_c,\chi_P$。
- 机体偏航 $\psi$ 和机体前向速度 $v_{Bx}$。
- 原始导引、限幅后和实际速度的 LOS 投影。
- 相对距离 $R$、在有真值的分析中计算的 $\dot R$。
- 视场有效性、丢失消息数、重初始化和控制模式。

以这些量区分指令层反向、执行滞后、目标远离、观测丢失等不同原因。

## 20. 数据复核方法与结论的适用范围

### 20.1 复现原实验参数

在项目目录运行：

```bash
./run.sh run \
  --config outputs/20261118_205453_361855_gui/session_007_constant_acceleration/config.yaml \
  --out outputs/backward_analysis/reproduction_from_snapshot
```

该命令按保存的参数快照运行到配置时限；原始观测证据只有 0～7.125 s。延长复现后的结果应明确标记为模型预测，不与原始保存区间混用。

若只复核截图前的原始数据，可直接读取 `trace_partial.csv`，采用

$$
\mathbf r=\mathbf p_T-\mathbf p_P,
\quad
v_{P,r}=\frac{\mathbf r^\mathsf T\mathbf v_P}{\|\mathbf r\|},
\quad
\dot R=\frac{\mathbf r^\mathsf T(\mathbf v_T-\mathbf v_P)}{\|\mathbf r\|}
$$

即可独立核验本文的径向速度与距离增长率，不依赖界面视觉判断。

### 20.2 理论结论的限制

- 本文的数值轨迹来自简化数值飞机模型，尚不是 PX4/Gazebo 或实机的完整动力学验证。
- $\chi_c\approx4\lambda$、理想 22.5°/30°边界是有条件的平面解释；精确数值判断使用三维速度和保存数据。
- 可达性闭式公式针对固定初始横向、零初速、恒加速度和给定成功半径；改变目标运动规律后需回到一般判据。
- 可达域外界用于证明不可能性；外界满足不表示当前 PNG 必然成功。
- 实际速度硬界、目标真值和闭合速度的可获得性必须与指令限幅、纯视觉输入分别说明。
- 当前累计角出现反向，不等价于已经证明整个非线性系统在所有工况下不稳定；本文也未建立一般的全局稳定性定理。

### 20.3 可以直接用于实验讨论的归纳

在本次横向匀加速目标实验中，追击机速度能力不足使任务处于理想可达域之外。原视觉 PNG 在这一工况下仍继续累计放大 LOS 方位角变化，使期望速度方向相对 LOS 的超前角进入反向半平面。经过速度指令限制器和一阶速度内环后，实际速度也出现背离目标的投影；与此同时，独立偏航通道继续把相机朝向目标，因此呈现出“目标仍在画面中，但飞行器倒飞、距离加快增大”的现象。该结果同时揭示了任务可达性限制和当前实现缺少相应失效后行为管理的问题，不能仅用检测误差或单一增益大小解释。

## 21. 本地实现与数据引用

- [原视觉 PNG 控制实现](/home/ake/SJTU/graduation-project/FPV-Intercept/uav_vision_png/src/vision_png_control.cpp)：重点为 `png_calculate()`、`handle_intercept()`。
- [原速度指令限制器](/home/ake/SJTU/graduation-project/FPV-Intercept/uav_vision_png/include/uav_vision_png/setpoint_limiter.hpp)。
- [原 launch 默认参数](/home/ake/SJTU/graduation-project/FPV-Intercept/uav_vision_png/config/params.yaml)。
- [Python 导引移植](/home/ake/SJTU/graduation-project/controller-numerical-sim/simulator/controller.py)。
- [数值闭环与记录字段](/home/ake/SJTU/graduation-project/controller-numerical-sim/simulator/engine.py)。
- [数值飞机模型](/home/ake/SJTU/graduation-project/controller-numerical-sim/simulator/plant.py)。
- [原始参数快照](/home/ake/SJTU/graduation-project/controller-numerical-sim/outputs/20261118_205453_361855_gui/session_007_constant_acceleration/config.yaml)。
- [原始部分轨迹记录](/home/ake/SJTU/graduation-project/controller-numerical-sim/outputs/20261118_205453_361855_gui/session_007_constant_acceleration/trace_partial.csv)。
- [诊断指标 JSON](/home/ake/SJTU/graduation-project/controller-numerical-sim/outputs/backward_analysis/findings.json)。

公式推导为对上述本地实现及实验条件的数学分析；本文没有将外部文献中的其他 PNG 变体直接当作当前代码的等价实现。
