# SVPN-TTC：基于球面视线与光学 TTC 的视觉比例导引方法

> 版本：研究原型 v0.1  
> 定位：FPV-Intercept 数值仿真的第四种算法  
> 算法简称：**SVPN-TTC（Spherical Visual Proportional Navigation with TTC adaptation）**  
> 坐标约定：世界 NED，机体 FRD，相机 optical frame 为右–下–前  
>
> 本文和代码是从当前问题定义重新建立的独立方法，不替换原 PNG、ISB-NMPC 或 Scale-Aware ISB-NMPC。

---

## 1. 问题定义与可观测性边界

拦截机的视觉输入为：

1. 单目相机检测框中心 \((u_c,v_c)\)；
2. 检测框宽高 \((w,h)\)、置信度、截断标志和图像时间戳；
3. 拦截机自身姿态 \(R_{WB}\)。

不向制导器提供：

- 目标距离 \(R\)；
- 目标真实物理尺寸；
- 目标速度或加速度；
- 目标三维位置；
- 拦截机自身速度反馈。

仿真器当然需要目标真值来生成图像、积分运动和评估命中，但这些真值不进入 `SVPNTTCController.update()`。

### 1.1 单目尺度不可观测性

针孔相机中，若目标横向物理尺寸为 \(D\)，光轴深度为 \(Z\)，其像素宽度近似为：

\[
w \simeq \frac{f_xD}{Z}
\]

仅观测到 \(w\)，无法分别确定 \(D\) 和 \(Z\)。对任意正数 \(c\)，变换

\[
(D,Z)\longrightarrow(cD,cZ)
\]

产生相同的像素宽度。因此，**未知尺寸单目视觉不能仅凭单帧检测框恢复绝对距离**。

### 1.2 TTC 也不等于距离或闭合速度

对尺寸固定、姿态变化较小的目标：

\[
\frac{\dot w}{w}\simeq-\frac{\dot Z}{Z}
\]

所以：

\[
\tau_{\mathrm{opt}}
=
\frac{1}{\frac{d}{dt}\ln w}
\simeq
-\frac{Z}{\dot Z}
\]

它给出的是光轴深度方向的时间尺度。即使 \(\tau_{\mathrm{opt}}\) 已知，也不能分别求出 \(Z\) 和 \(-\dot Z\)。

如果目标径向速度未知，则真实闭合速度为：

\[
V_c=-\dot R
=(\mathbf v_c-\mathbf v_t)^T\mathbf n
\]

目标径向速度 \(\mathbf v_t^T\mathbf n\) 不能由单目尺度变化单独辨识。因此本方法**不把 TTC 伪装成距离，也不声称能对任意未知机动目标提供无条件拦截保证**。

### 1.3 本方法采用的明确工作假设

第四种方法采用一个适合前向飞行拦截器的工作区间：

- 拦截机具有已配置的名义巡航速度 \(V_0\)；
- 飞行器机体前向轴近似代表巡航速度方向；
- 目标静止或径向运动相对较小，目标横向运动通过 LOS 角速度反映；
- 目标在短时间窗口内近似刚体，检测框尺度变化主要来自相对接近；
- 相机内参、相机与机体外参、姿态时间戳已标定和同步。

名义闭合速度定义为：

\[
\boxed{
\hat V_c^{\,\mathrm{nom}}
=
V_0\max(0,\hat{\mathbf f}^{T}\hat{\mathbf n})
}
\]

其中 \(\hat{\mathbf f}\) 是机体前向单位向量，\(\hat{\mathbf n}\) 是目标世界系单位视线。它是基于巡航假设的名义量，不是目标真实闭合速度测量。

若目标径向速度不可忽略、拦截机实际速度明显偏离 \(V_0\)，则 PN 加速度尺度会产生偏差。实际部署时可以把飞控速度估计作为可选增强输入，但本版本严格不依赖它。

---

## 2. 坐标系与相机反投影

### 2.1 坐标系

- 世界系 \(W\)：NED，\(x\) 北、\(y\) 东、\(z\) 下；
- 机体系 \(B\)：FRD，\(x\) 前、\(y\) 右、\(z\) 下；
- 相机系 \(C\)：\(x\) 右、\(y\) 下、\(z\) 光轴前方。

设 \(R_{WB}\) 将机体系向量变换到世界系，\(R_{BC}\) 将相机系变换到机体系。当前仿真使用：

\[
R_{BC}=
\begin{bmatrix}
0&0&1\\
1&0&0\\
0&1&0
\end{bmatrix}
\]

### 2.2 检测框中心反投影

设相机内参为 \(f_x,f_y,c_x,c_y\)，检测框中心为 \((u_c,v_c)\)。相机系未归一化射线为：

\[
\mathbf q_c=
\begin{bmatrix}
(u_c-c_x)/f_x\\
(v_c-c_y)/f_y\\
1
\end{bmatrix}
\]

归一化后：

\[
\mathbf b_c=\frac{\mathbf q_c}{\|\mathbf q_c\|}
\]

世界系 LOS 为：

\[
\boxed{
\hat{\mathbf n}
=
R_{WB}R_{BC}\mathbf b_c
}
\]

这一步只恢复方向，不包含距离。

---

## 3. 球面 LOS 运动学

令相对位置和相对速度分别为：

\[
\mathbf r=\mathbf p_t-\mathbf p_c,\qquad
\mathbf v_r=\mathbf v_t-\mathbf v_c
\]

定义：

\[
R=\|\mathbf r\|,\qquad
\mathbf n=\frac{\mathbf r}{R}
\]

对 \(\mathbf r=R\mathbf n\) 求导：

\[
\mathbf v_r=\dot R\mathbf n+R\dot{\mathbf n}
\]

两边左乘 \(\mathbf n^T\)，利用 \(\mathbf n^T\dot{\mathbf n}=0\)，得到：

\[
\dot R=\mathbf n^T\mathbf v_r
\]

代回：

\[
\boxed{
\dot{\mathbf n}
=
\frac{1}{R}
(I-\mathbf n\mathbf n^T)\mathbf v_r
}
\]

因此：

\[
\mathbf n^T\dot{\mathbf n}=0
\]

LOS 的变化始终处在单位球面 \(S^2\) 的切平面内。

### 3.1 球面 LOS 角速度

定义最小 LOS 角速度向量：

\[
\boxed{
\boldsymbol\omega_L
=
\mathbf n\times\dot{\mathbf n}
}
\]

利用向量三重积：

\[
\boldsymbol\omega_L\times\mathbf n
=
(\mathbf n\times\dot{\mathbf n})\times\mathbf n
=
\dot{\mathbf n}
\]

所以：

\[
\boxed{
\dot{\mathbf n}
=
\boldsymbol\omega_L\times\mathbf n
}
\]

并且：

\[
\boldsymbol\omega_L^T\mathbf n=0
\]

该定义只保留改变视线方向所需的最小旋转，不人为添加绕 LOS 自身的自旋分量。

### 3.2 由离散图像估计球面角速度

将相邻两次世界系单位视线记为 \(\mathbf n_{k-1},\mathbf n_k\)：

\[
\mathbf c_k=\mathbf n_{k-1}\times\mathbf n_k
\]

\[
s_k=\|\mathbf c_k\|,\qquad
\theta_k=
\operatorname{atan2}
\left(s_k,\mathbf n_{k-1}^T\mathbf n_k\right)
\]

当 \(s_k\) 不接近零时：

\[
\boxed{
\boldsymbol\omega_{L,k}^{m}
=
\frac{\theta_k}{s_k\Delta t}\mathbf c_k
}
\]

这相当于球面两点之间的测地线有限差分，而不是直接对像素坐标做普通欧氏差分。

为了抑制检测框中心抖动，对角速度进行一阶低通：

\[
\hat{\boldsymbol\omega}_{L,k}
=
(1-\alpha)\hat{\boldsymbol\omega}_{L,k-1}
+\alpha\boldsymbol\omega_{L,k}^{m}
\]

\[
\alpha=\frac{\Delta t}{T_f+\Delta t}
\]

并投影回当前 LOS 的切平面：

\[
\hat{\boldsymbol\omega}_{L,k}
\leftarrow
(I-\mathbf n_k\mathbf n_k^T)
\hat{\boldsymbol\omega}_{L,k}
\]

实现位置：`simulator/svpn_ttc.py::SphericalBearingObserver`。

### 3.3 为什么先变换到世界系

如果直接对相机系射线求导，机体自身旋转也会出现在观测角速度中。这里每帧先通过当前姿态将相机射线变换到世界系：

\[
\mathbf n^W_k=R_{WB,k}R_{BC}\mathbf b^C_k
\]

再对 \(\mathbf n^W\) 求导。姿态变化引起的相机坐标变化因此不会被误认为目标相对运动。

这要求相机时间戳和姿态时间戳足够同步；若存在明显延迟，需要在工程接入时对姿态插值到图像曝光时刻。

---

## 4. 光学 TTC 观测器

### 4.1 尺度变量

从检测框宽高构造归一化表观尺度：

\[
\sigma
=
\sqrt{
\frac{w}{f_x}\frac{h}{f_y}
}
\]

取对数：

\[
\ell=\ln\sigma
=
\frac12
\left[
\ln\left(\frac{w}{f_x}\right)
+
\ln\left(\frac{h}{f_y}\right)
\right]
\]

定义两个方向的对数扩张率：

\[
\gamma_w=\frac{d}{dt}\ln\left(\frac{w}{f_x}\right)
\]

\[
\gamma_h=\frac{d}{dt}\ln\left(\frac{h}{f_y}\right)
\]

综合扩张率：

\[
\boxed{
\gamma=\dot\ell=\frac12(\gamma_w+\gamma_h)
}
\]

### 4.2 TTC 推导

在目标尺寸不变、目标姿态短时稳定、针孔模型成立时：

\[
w\propto\frac1Z,\qquad h\propto\frac1Z
\]

于是：

\[
\gamma_w\simeq\gamma_h\simeq-\frac{\dot Z}{Z}
\]

因此：

\[
\boxed{
\tau_{\mathrm{opt}}=\frac1\gamma
\simeq-\frac{Z}{\dot Z}
}
\]

仅在 \(\gamma>\gamma_{\min}\) 且估计置信度足够高时输出正 TTC。

如果框尺寸稳定、目标远离或尺度趋势不可靠，则 TTC 标记为无效，不把负扩张率取绝对值，也不强行输出正时间。

### 4.3 为什么同时使用宽和高

只用宽度可能受到目标偏航影响；只用高度也可能受到目标俯仰或截断影响。这里分别估计 \(\gamma_w,\gamma_h\)，并使用二者的一致性构造置信度：

\[
c_{\mathrm{shape}}
=
\exp\left(
-\frac{|\gamma_w-\gamma_h|}{s_\gamma}
\right)
\]

另外使用对数尺度拟合残差 \(r\)：

\[
c_{\mathrm{fit}}=\exp(-r/s_r)
\]

最终置信度：

\[
c_{\mathrm{TTC}}
=
c_{\mathrm{det}}\,
c_{\mathrm{shape}}\,
c_{\mathrm{fit}}\,
c_{\mathrm{trunc}}
\]

其中截断框使用小于 1 的置信度系数。当前实现用滑动时间窗口内的 Theil–Sen 斜率估计，降低少数异常检测框对导数的影响。

实现位置：`simulator/svpn_ttc.py::OpticalTTCObserver`。

### 4.4 TTC 的使用边界

以下情况会使尺度扩张不再等价于接近：

- 目标自身转动导致投影宽高改变；
- 检测框在图像边界被裁切；
- 目标形状不规则、检测框抖动或检测器更换了框定义；
- 目标发生明显形变；
- 相机变焦或焦距变化。

因此 TTC 必须带有效标志和置信度。TTC 无效时，本方法退回固定名义导航系数，不把不可靠的尺度趋势用于控制。

---

## 5. 球面比例导引律

### 5.1 从二维 PN 到三维向量形式

二维平面内，令 LOS 角为 \(\lambda\)，飞行方向为 \(\chi\)。经典比例导引的横向加速度形式为：

\[
a_N=N V_c\dot\lambda
\]

在三维中，用球面 LOS 角速度向量表示：

\[
\boldsymbol\omega_L=\mathbf n\times\dot{\mathbf n}
\]

令机体前向单位向量为 \(\hat{\mathbf f}\)。利用叉积，得到：

\[
\boxed{
\mathbf a_{\mathrm{PN}}
=
N\hat V_c^{\,\mathrm{nom}}
(\hat{\boldsymbol\omega}_L\times\hat{\mathbf f})
}
\]

它天然垂直于 \(\hat{\mathbf f}\)，是横向制导加速度。

二维符号检查：若

\[
\mathbf n=[\cos\lambda,\sin\lambda,0]^T,\quad
\hat{\mathbf f}=[1,0,0]^T
\]

则：

\[
\boldsymbol\omega_L=[0,0,\dot\lambda]^T
\]

\[
\boldsymbol\omega_L\times\hat{\mathbf f}
=[0,\dot\lambda,0]^T
\]

因此当目标位于机头右侧且 LOS 方位角正向变化时，加速度指向右侧，符号与二维 PN 一致。

### 5.2 名义闭合速度

本版本没有目标速度和目标距离，因此使用：

\[
\boxed{
\hat V_c^{\,\mathrm{nom}}
=
V_0\max(0,\hat{\mathbf f}^T\mathbf n)
}
\]

\(V_0\) 是设计巡航速度。当前配置用恒定前向推进加线性阻尼构造：

\[
V_0\simeq\frac{a_{\mathrm{cruise}}}{k_d}
\]

默认 \(a_{\mathrm{cruise}}=1.5\,\mathrm{m/s^2}\)，\(k_d=0.5\,\mathrm{s^{-1}}\)，所以名义平衡速度为 \(3\,\mathrm{m/s}\)。

这里的 \(V_c^{nom}\) 是**模型假设下的制导尺度**，不是从 TTC 单独恢复的真实闭合速度。

### 5.3 TTC 自适应导航系数

采用：

\[
\boxed{
N(\tau)
=
N_{\min}
+
(N_{\max}-N_{\min})
\frac{\tau}{\tau+\tau_N}
}
\]

其性质：

- TTC 较大：\(N\) 接近 \(N_{\max}\)，允许较强的横向修正；
- TTC 较小：\(N\) 向 \(N_{\min}\) 下降，减轻近距离过度转向和姿态饱和；
- TTC 无效：使用 \(N_{\mathrm{base}}\)。

该调度是一个可检验的控制设计选择，不是由 PN 定理唯一推出的最优解。需要通过不同目标运动、机动能力和观测噪声的消融实验验证参数。

最终 PN 项：

\[
\boxed{
\mathbf a_{\mathrm{PN}}
=
N(\tau)\hat V_c^{\,\mathrm{nom}}
(\hat{\boldsymbol\omega}_L\times\hat{\mathbf f})
}
\]

---

## 6. 检测框完整可见性约束

仅保证目标中心在 FOV 内是不够的。目标中心可能仍在画面内，但目标外缘已经越界。

### 6.1 当前框的角度占用

相机水平、垂直半视场：

\[
\alpha_x=\arctan\frac{W}{2f_x},\qquad
\alpha_y=\arctan\frac{H}{2f_y}
\]

相机射线为 \(\mathbf b_c=[b_x,b_y,b_z]^T\)，目标中心角：

\[
\theta_x=\operatorname{atan2}(b_x,b_z)
\]

\[
\theta_y=\operatorname{atan2}(b_y,b_z)
\]

检测框对应的角半宽、角半高：

\[
\beta_x=\arctan\frac{w}{2f_x},\qquad
\beta_y=\arctan\frac{h}{2f_y}
\]

当前完整可见的近似条件：

\[
|\theta_x|+\beta_x+m_x<\alpha_x
\]

\[
|\theta_y|+\beta_y+m_y<\alpha_y
\]

其中 \(m_x,m_y\) 是安全角度裕量。

定义当前边界余量：

\[
h_x=\alpha_x-|\theta_x|-\beta_x-m_x
\]

\[
h_y=\alpha_y-|\theta_y|-\beta_y-m_y
\]

### 6.2 预测边界余量

相机角速度从相邻图像中心角估计：

\[
\dot\theta_x\simeq
\frac{\theta_{x,k}-\theta_{x,k-1}}{\Delta t}
\]

垂直方向同理。预测时间 \(T_h\) 后：

\[
\hat\theta_x=\theta_x+\dot\theta_xT_h
\]

\[
\hat\theta_y=\theta_y+\dot\theta_yT_h
\]

使用光学扩张率预测检测框角尺寸：

\[
\hat\beta_x
=
\arctan\left(
\tan\beta_x\,e^{\gamma_wT_h}
\right)
\]

\[
\hat\beta_y
=
\arctan\left(
\tan\beta_y\,e^{\gamma_hT_h}
\right)
\]

预测余量：

\[
\boxed{
\hat h_x=\alpha_x-|\hat\theta_x|-\hat\beta_x-m_x
}
\]

\[
\boxed{
\hat h_y=\alpha_y-|\hat\theta_y|-\hat\beta_y-m_y
}
\]

这一步显式区分目标中心和目标外缘。

### 6.3 视场风险

令：

\[
h=\min(\hat h_x,\hat h_y)
\]

设置预警余量 \(h_{\mathrm{warn}}\) 和危险余量 \(h_{\mathrm{hard}}\)，定义：

\[
\boxed{
\rho_{\mathrm{FOV}}
=
\operatorname{clip}
\left(
\frac{h_{\mathrm{warn}}-h}
{h_{\mathrm{warn}}-h_{\mathrm{hard}}},
0,1
\right)
}
\]

当预测余量充足时，风险为 0；接近边缘时逐渐增大；预测外缘越界时达到 1。

### 6.4 可见性修正加速度

将 LOS 投影到当前前向方向的切平面：

\[
\mathbf e_{\mathrm{LOS}}
=
(I-\hat{\mathbf f}\hat{\mathbf f}^T)\mathbf n
\]

构造视觉回中项：

\[
\boxed{
\mathbf a_{\mathrm{vis}}
=
k_{\mathrm{vis}}\frac{V_0}{T_{\mathrm{vis}}}
\rho_{\mathrm{FOV}}\mathbf e_{\mathrm{LOS}}
}
\]

其单位为 \(\mathrm{m/s^2}\)，方向指向目标 LOS 在前向切平面上的投影。它只在预测完整框余量变小时增强，不替代 PN 主项。

如果目标中心已经在光轴附近，但目标框本身大到无法完整放进视场，则转向不能解决问题。实现会标记 `fov_infeasible`。这类情况需要更大 FOV、变焦或接受部分目标可见，不能靠控制律凭空解决。

---

## 7. 总制导加速度与 TTC 前向推进调度

前向推进加速度基值为：

\[
\mathbf a_{\mathrm{cruise}}
=
a_0\alpha_\tau(1-k_f\rho_{\mathrm{FOV}})\hat{\mathbf f}
\]

其中：

\[
\alpha_\tau=
\operatorname{clip}
\left(
\frac{\tau}{\tau_s},
\alpha_{\min},1
\right)
\]

TTC 越短，前向推进加速度越小；视场风险越大，也适度减小前向推进。为避免制导器因一次异常 TTC 完全失去前向推进，设置最小推进系数 \(\alpha_{\min}\)。

总加速度：

\[
\boxed{
\mathbf a_d
=
\operatorname{sat}_{a_{\max}}
\left(
\mathbf a_{\mathrm{cruise}}
+\mathbf a_{\mathrm{PN}}
+\mathbf a_{\mathrm{vis}}
\right)
}
\]

再分别限制横向和总加速度。

需要强调：这里调度的是前向推进加速度，不是由单目 TTC 直接恢复出的真实速度，也不是严格的最优速度轨迹。

---

## 8. 从期望加速度到四旋翼推力与机体系角速度

本算法的制导器输出世界 NED 系期望加速度 \(\mathbf a_d\)。底层几何姿态控制将其转换成推力和机体系角速度。

### 8.1 期望推力方向

NED 中重力为：

\[
\mathbf g_{\mathrm{NED}}=
[0,0,g]^T
\]

FRD 机体系的 \(b_3\) 轴指向下方。期望推力轴：

\[
\boxed{
\mathbf b_{3,d}
=
\frac{g\mathbf e_D-\mathbf a_d}
{\|g\mathbf e_D-\mathbf a_d\|}
}
\]

期望偏航朝向目标水平 LOS：

\[
\psi_d=\operatorname{atan2}(n_E,n_N)
\]

构造水平期望朝向：

\[
\mathbf h_d=
[\cos\psi_d,\sin\psi_d,0]^T
\]

然后：

\[
\mathbf b_{2,d}
=
\frac{\mathbf b_{3,d}\times\mathbf h_d}
{\|\mathbf b_{3,d}\times\mathbf h_d\|}
\]

\[
\mathbf b_{1,d}=\mathbf b_{2,d}\times\mathbf b_{3,d}
\]

\[
R_{WB,d}=
[\mathbf b_{1,d},\mathbf b_{2,d},\mathbf b_{3,d}]
\]

### 8.2 姿态误差与角速度

工程代码使用 ENU/FLU 表示的当前四元数，并将期望姿态转换到同一坐标约定。定义：

\[
E_R=
\frac12
(R^TR_d-R_d^TR)
\]

\[
\mathbf e_R=
[E_{R,32},E_{R,13},E_{R,21}]^T
\]

角速度指令：

\[
\boxed{
\boldsymbol\omega_{\mathrm{cmd}}=K_R\mathbf e_R
}
\]

并按机体角速度上限限幅。飞控内环负责跟踪该角速度。

### 8.3 总推力

在 ENU/FLU 坐标中：

\[
\mathbf F_d=
R_{\mathrm{ENU}\leftarrow\mathrm{NED}}\mathbf a_d
+
[0,0,g]^T
\]

推力加速度指令：

\[
\boxed{
T_d=\|\mathbf F_d\|
}
\]

最终输出为：

- 总推力加速度 \(T_d\)；
- FRD 机体系角速度 \((p_d,q_d,r_d)\)。

仿真器使用现有 `QuadrotorState` 和 `advance_quadrotor()` 积分四元数、推力和机体系角速度，并在第四种方法专属分支中加入线性阻尼项。

---

## 9. 闭环结构与模块分工

```text
检测框中心、宽高、置信度、时间戳
                  │
                  ▼
          针孔模型反投影
                  │
                  ▼
       相机射线 + 本机姿态
                  │
                  ▼
        世界系单位 LOS n
            ┌─────┴─────┐
            ▼           ▼
     球面角速度观测器   对数尺度观测器
            │           │
        omega_LOS       gamma_w, gamma_h
            │           │
            │          TTC
            │           │
            └─────┬─────┘
                  ▼
          TTC 自适应球面 PN
                  │
                  ├─────────────┐
                  ▼             ▼
              a_PN       检测框 FOV 预测
                                │
                            FOV risk
                                │
                                ▼
                           a_visibility
                  │             │
                  └──────┬──────┘
                         ▼
               前向推进 + 总加速度
                         │
                         ▼
               姿态 / 推力几何控制
                         │
                         ▼
                  推力 + 机体系角速度
                         │
                         ▼
                   四旋翼运动模型
                         │
                         └────── 图像反馈
```

模块边界：

| 模块 | 输入 | 输出 | 是否读取目标真值 |
|---|---|---|---|
| 相机传感器 | 仿真几何、相机参数 | 像素检测框 | 仅传感器生成层使用 |
| 球面 LOS 观测器 | 像素射线、姿态、时间 | LOS、LOS 角速度 | 否 |
| 光学 TTC 观测器 | 框宽高、置信度、时间 | \(\gamma_w,\gamma_h,\tau\) | 否 |
| FOV 预测器 | 框尺寸、中心角、扩张率 | 边界余量、风险 | 否 |
| SVPN 制导器 | LOS、LOS 角速度、TTC、姿态 | 期望加速度 | 否 |
| 几何姿态控制器 | 期望加速度、当前姿态 | 推力、机体系角速度 | 否 |
| 仿真评估器 | 两机真实状态 | 命中、距离、可见性指标 | 是，仅离线评估 |

---

## 10. 数值仿真模型

### 10.1 四旋翼运动模型

集成分支复用现有四旋翼四元数和推力/角速度模型。为使名义巡航速度 \(V_0\) 有明确的平衡意义，SVPN 专属仿真分支在平动模型中加入线性阻尼：

\[
\dot{\mathbf p}=\mathbf v
\]

\[
\dot{\mathbf v}
=
\mathbf a_{\mathrm{thrust}}
-\mathbf g
-k_d\mathbf v
\]

姿态由四元数和机体系角速度积分。这里的阻尼是简化气动近似，不代表已经辨识出真实机体阻力。

### 10.2 传感器模型

仿真使用检测框传感器生成：

- 中心像素；
- 框宽和框高；
- 置信度；
- 是否截断；
- 图像时间戳。

目标真实尺寸只存在于传感器投影和离线评估模块，不进入制导器。

### 10.3 采样频率

默认沿用工作空间的多速率设置：

| 环节 | 频率 |
|---|---:|
| 数值积分 | 200 Hz |
| 图像源帧 | 30 FPS |
| 制导更新 | 40 Hz |
| 目标检测消息发布 | 由现有传感器配置控制 |

控制器只在有新鲜检测框时更新，不把同一帧重复使用造成的重复采样当成新的尺度观测。

### 10.4 命中判据

沿用仿真器的连续线段命中检测：

\[
\|\mathbf p_t-\mathbf p_c\|\le r_{\mathrm{hit}}
\]

默认 \(r_{\mathrm{hit}}=0.8\,\mathrm m\)。这只是数值仿真判据，不是实际飞行安全距离建议。

---

## 11. 当前参数与调参顺序

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `nominal_forward_speed_mps` | 3.0 | 名义巡航速度 |
| `cruise_acceleration_mps2` | 1.5 | 前向推进加速度 |
| `drag_coefficient_s_inv` | 0.5 | 线性阻尼系数 |
| `navigation_gain_base` | 3.5 | TTC 无效时的 PN 系数 |
| `navigation_gain_min` | 2.5 | 近距离 PN 系数下限 |
| `navigation_gain_max` | 4.5 | 远距离 PN 系数上限 |
| `ttc_gain_horizon_s` | 1.5 | PN 系数调度时间尺度 |
| `ttc_speed_horizon_s` | 2.0 | 前向推进调度时间尺度 |
| `min_cruise_factor` | 0.55 | 最小前向推进系数 |
| `los_filter_tau_s` | 0.08 | LOS 角速度低通时间常数 |
| `scale_window_s` | 0.50 | 对数尺度拟合窗口 |
| `scale_min_samples` | 5 | TTC 最少样本数 |
| `scale_gamma_min` | 0.02 | 正扩张率有效阈值 |
| `scale_confidence_min` | 0.35 | TTC 最低置信度 |
| `fov_prediction_horizon_s` | 0.35 | 框边界预测时间 |
| `fov_margin_deg` | 2.0 | 完整框可见安全角裕量 |
| `visibility_gain` | 1.0 | FOV 风险回中增益 |
| `max_lateral_acceleration_mps2` | 4.5 | 横向加速度限制 |
| `max_total_acceleration_mps2` | 6.0 | 总加速度限制 |
| `attitude_gain` | 4.0 | 几何姿态误差反馈增益 |

建议按以下顺序调参：

1. 先关闭噪声，使用悬停目标，检查相机坐标、LOS 方向和 PN 符号；
2. 固定 TTC 调度，检查球面 LOS 角速度与 PN 横向加速度；
3. 加入目标横向匀速，检查名义闭合速度假设；
4. 开启 TTC 调度，检查 TTC 是否随距离缩短而下降；
5. 开启 FOV 预测，检查完整检测框余量；
6. 加入检测噪声、量化、截断和丢帧；
7. 最后再加入圆周、八字和高机动目标。

不要同时大幅调整 \(N\)、巡航速度、视觉回中增益和姿态增益，否则难以定位失败原因。

---

## 12. 独立验证结果

本交付包中的 `standalone/simulate_svpn_ttc.py` 使用同一个 `SVPNTTCController`，运行一个独立的降阶验证模型：

- 点质量平动；
- 一阶加速度响应；
- 线性速度阻尼；
- 有限机体角速度的理想化姿态跟踪；
- 30 FPS 检测框观测；
- 200 Hz 数值积分；
- 40 Hz 制导更新；
- 命中半径 0.8 m。

该独立验证模型不是完整的 PX4/Gazebo，也不是仓库集成版 `svpn_engine.py` 的运行记录。它用于验证制导律方向、TTC 调度和可见性预测的数学实现。

### 12.1 场景结果

| 场景 | 目标运动 | 是否命中 | 命中时间 | 最小距离 |
|---|---|---:|---:|---:|
| Hover | 悬停 | 是 | 8.61 s | 0.788 m |
| Transverse 1 | 横向匀速 1 m/s | 是 | 8.99 s | 0.798 m |
| Circle | 圆周运动 | 是 | 5.42 s | 0.789 m |
| Figure-eight | 三维八字 | 是 | 7.73 s | 0.798 m |
| Transverse 4 | 横向匀速 4 m/s | 否 | 40 s 内未命中 | 13.771 m |

前四个场景中，检测到目标时完整检测框可见比例为 100%。快速横向目标未命中是有意义的失败结果：它的横向速度超过该降阶模型的名义巡航能力，不能把算法描述为对任意目标运动均可拦截。

另外加入一个初始偏轴约 31° 的悬停目标场景，对 TTC/FOV 模块做单项消融：

| 变体 | TTC 调度 | FOV 修正 | 命中时间 | 最小预测框余量 | 检测期间完整框可见率 |
|---|---:|---:|---:|---:|---:|
| Full | 开 | 开 | 9.805 s | +0.915° | 100% |
| No TTC | 关 | 开 | 9.750 s | +0.915° | 100% |
| No FOV | 开 | 关 | 9.720 s | -1.994° | 100% |
| No TTC + No FOV | 关 | 关 | 9.620 s | -10.627° | 99.48% |

这个小样本结果说明：FOV 修正主要改善预测边界余量，而不是必然缩短命中时间；在该场景下 TTC 调度也没有表现出命中时间优势。不能把它解读为统计显著的性能提升。后续需要在更多偏轴、机动、检测噪声和目标尺寸下做配对实验。

详细轨迹、TTC、导航系数、消融结果和图表位于 `standalone/results/`。

### 12.2 当前测试覆盖

纯制导模块单元测试覆盖：

- 球面角速度方向和切平面约束；
- 时间戳间隔过大时的观测器重置；
- 不同未知物理尺寸下 TTC 的尺度不变性；
- 非扩张目标不输出正 TTC；
- 截断框降低 TTC 置信度；
- 目标中心居中但检测框过大时判定 FOV 不可行；
- PN 横向加速度符号；
- 控制器接口不含目标距离、目标速度或本机速度；
- 加速度输出有限且满足配置限幅。

运行：

```bash
python -m unittest discover -s tests -v
python standalone/simulate_svpn_ttc.py --out standalone/results
```

纯制导模块当前 11 项单元测试全部通过。

**尚未完成的验证：** 当前环境未能取得仓库本地副本，GitHub 写入接口也拒绝创建分支。因此，集成版 `svpn_engine.py` 尚未在原仓库的完整测试集和四旋翼运行时中执行。不能把独立降阶仿真结果当成仓库集成版的验收结果。应用集成脚本后，应先运行原有全部测试，再运行第四种方法的多场景批量实验。

---

## 13. 与前三种算法的区别

| 维度 | PNG | ISB-NMPC | Scale-Aware ISB-NMPC | SVPN-TTC |
|---|---|---|---|---|
| 主体制导思想 | LOS 角度递推 | 球面 bearing OCP | bearing OCP + 尺度约束 | 球面向量 PN |
| LOS 角速度 | 间接累计 | 预测优化 | 预测优化 | 球面测地差分 |
| TTC | 无 | 无显式尺度 TTC | 有 | 用于 PN 系数与推进调度 |
| 检测框完整可见 | 无显式保证 | 主要约束中心 | 框尺寸预测约束 | 角半径 + 预测边界余量 |
| 优化器 | 无 | NMPC | NMPC | 无 |
| 控制输出 | 速度/偏航指令 | 推力/机体系角速度 | 推力/机体系角速度 | 推力/机体系角速度 |
| 绝对距离 | 不需要 | bearing 分支使用名义量 | TTC 仍不是绝对距离 | 不估计 |
| 目标速度真值 | 不使用 | bearing 模式不使用 | 不使用 | 不使用 |

SVPN-TTC 的主要区别不是“又增加了一个 TTC”，而是将球面 LOS 角速度直接放入三维 PN 加速度律，使用光学 TTC 调节导航系数和前向推进，并通过检测框角半径预测完整目标可见性。

---

## 14. 已知局限与下一步研究

1. **目标径向运动不可观测。** 如果目标高速迎面/背离运动，名义闭合速度会失准。可进一步研究已知自身机动条件下的 bearing-only 目标状态观测器，但不能把 TTC 单独当成距离。
2. **目标旋转会污染尺度导数。** 可引入目标关键点、姿态/长宽比稳定性判断，或者对多个检测框尺度线索做鲁棒融合。
3. **机体前向轴与真实速度方向可能不一致。** 当前 \(V_0\hat f\) 是前向飞行假设。真实多旋翼应通过飞控速度估计或空速估计校准。
4. **FOV 软约束不构成硬保证。** 目标框大到无法放入相机视场时，控制器只能报告不可行；不能凭空保证完整可见。
5. **姿态时间同步很重要。** 图像曝光时间与姿态时间戳不一致会污染世界系 LOS 角速度。
6. **当前模型不是完整气动模型。** 线性阻尼、理想内环和简化检测器需要用真实飞行日志、PX4 SITL 或 Gazebo 进一步辨识。
7. **高速目标失败需要作为边界条件报告。** 不能通过只挑成功案例得出“普遍可拦截”的结论。

推荐后续研究顺序：

- 先完成仓库集成和四算法相同场景对照；
- 做 TTC-only、FOV-only、PN-only、完整算法的配对消融；
- 加入检测噪声、帧延迟、相机姿态延迟和目标旋转；
- 再研究未知目标径向速度下的 bearing-only 可观测性与可辨识条件；
- 最后用真实相机和飞控日志辨识 \(V_0\)、阻尼、姿态响应和最大横向加速度。

---

## 15. 源码文件

| 文件 | 作用 |
|---|---|
| `simulator/svpn_ttc.py` | 球面 LOS 观测器、光学 TTC 观测器、FOV 预测器、SVPN 制导律 |
| `simulator/svpn_engine.py` | 仓库第四种方法的四旋翼仿真引擎 |
| `configs/svpn_ttc.yaml` | 第四种方法的独立配置 |
| `tests/test_svpn_ttc.py` | 新算法单元测试 |
| `standalone/simulate_svpn_ttc.py` | 不依赖原仓库其余模块的降阶验证脚本 |
| `apply_integration.py` | 安全注册第四种方法的集成脚本 |
