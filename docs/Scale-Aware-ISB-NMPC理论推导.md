# Scale-Aware ISB-NMPC 理论推导

原 ISB-NMPC 用**球面视线**描述目标方向，联合预测四旋翼运动和目标像点，协调接近速度与视场保持。项目的 `scale_aware_isb_nmpc` 在这个优化框架里增加了**检测框扩张率、光学 TTC 和未来框尺寸**。它们分别回答三个问题：目标在图像上扩大得多快、速度参考应当怎样调整、整个预测框还剩多少画面余量。

本文先推导原方法，再沿着「像素框 → 尺度滤波 → 速度参考和预测框 → NMPC」推导扩展。原方法对应 [Hong 等，ISB-NMPC，§II–IV](https://arxiv.org/html/2610.34789v1#S4)。扩展公式对应本项目的 [尺度估计](../simulator/scale_estimation.py)、[控制调用](../simulator/scale_nmpc.py) 和 [预测模型](../simulator/native/scale_aware_model.cpp)。

## 1. 原 ISB-NMPC 的问题与基本模型

ISB-NMPC 的全称是 *Interception-Oriented Spherical-Bearing Nonlinear Model Predictive Control*。四旋翼前向相机固定在机体上。飞行器通过倾斜改变推力方向，机体倾斜又会转动相机，因此「飞向目标」和「让目标留在画面里」需要联立考虑。例如向前加速时，俯仰会带动相机转动，即使世界系里的目标方向几乎不变，像点也可能在画面上显著移动。

### 1.1 从像素到球面视线

令 $W,H$ 为图像宽高，$f_x,f_y$ 为焦距（px），$(c_u,c_v)$ 为主点，$(u_c,v_c)$ 为目标中心像素。反投影先得到归一化平面坐标，再归一化成相机系单位视线：

$$
\boldsymbol\pi =
\begin{bmatrix}
(u_c-c_u)/f_x\\
(v_c-c_v)/f_y
\end{bmatrix},
\qquad
\mathbf n^c =
\frac{[\pi_u,\pi_v,1]^\top}{\sqrt{1+\pi_u^2+\pi_v^2}}
\in \mathbb S^2 .
\tag{1}
$$

相机光轴为 $\mathbf e_3=[0,0,1]^\top$。若空间点在相机系为 $\mathbf r^c=[X,Y,Z]^\top$，则 $\boldsymbol\pi=[X/Z,Y/Z]^\top=[n_x/n_z,n_y/n_z]^\top$。把 $\mathbf r^c$ 乘任意正数，像点和单位视线都相同。这解释了单帧方向测量为何无法提供米制距离。

本文用 $R_{ab}$ 表示从 $b$ 系到 $a$ 系的旋转。视线转到世界系满足 $\mathbf n^w=R_{wb}R_{bc}\mathbf n^c$。论文的预测模型采用 $+z$ 向上的世界系、$+z$ 沿推力的机体系写法；项目在求解器边界完成与仿真 NED/FRD 的转换。仿真传感器投影包含相机安装平移，以下预测运动学沿用论文的近似，省略小安装杆臂引起的旋转平移速度。 [论文 §II-B、§IV-A](https://arxiv.org/html/2610.34789v1)

### 1.2 距离变化与真实闭合速度

设世界系相对位移 $\mathbf r^w=\mathbf p_t^w-\mathbf p_b^w$，距离 $r=\|\mathbf r^w\|$，单位视线 $\mathbf n^w=\mathbf r^w/r$。对 $r=\sqrt{(\mathbf r^w)^\top\mathbf r^w}$ 求导：

$$
\dot r=(\mathbf n^w)^\top(\mathbf v_t^w-\mathbf v_b^w),
\qquad
s_c=-\dot r=(\mathbf n^w)^\top(\mathbf v_b^w-\mathbf v_t^w).
\tag{2}
$$

$s_c>0$ 表示距离正在缩短。给定自身速度模长 $V_b$，由 Cauchy–Schwarz 不等式有 $(\mathbf n^w)^\top\mathbf v_b^w\le V_b$。因此在**当前几何和目标速度固定**时，自身速度对准视线可以最大化瞬时径向闭合。目标随后运动、相机转动和执行器限制仍决定实际轨迹。

记 $\mathbf v_r^w=\mathbf v_b^w-\mathbf v_t^w$ 并令 $P_{\mathbf n}=I_3-\mathbf n\mathbf n^\top$，则

$$
\dot{\mathbf n}^w=-\frac{P_{\mathbf n^w}\mathbf v_r^w}{r},
\qquad
\dot s_c=(\mathbf n^w)^\top(\mathbf a_b^w-\mathbf a_t^w)
-\frac{\|P_{\mathbf n^w}\mathbf v_r^w\|^2}{r}.
\tag{3}
$$

第一式来自对 $\mathbf n^w=\mathbf r^w/r$ 求导。将它代入 $\dot s_c=(\dot{\mathbf n}^w)^\top\mathbf v_r^w+(\mathbf n^w)^\top\dot{\mathbf v}_r^w$，得到第二式。它说明为什么原方法既鼓励沿视线的速度，也惩罚相对速度的横向分量。 [论文式 (4)–(7)](https://arxiv.org/html/2610.34789v1#S2)

### 1.3 四旋翼动力学与相机视线预测

用标量在前的单位四元数 $q_{wb}$ 表示姿态。以质量归一化总推力 $T$（$\mathrm{m/s^2}$）和机体角速度 $\boldsymbol\omega^b$ 为物理输入：

$$
\dot{\mathbf p}_b^w=\mathbf v_b^w,\quad
\dot{\mathbf v}_b^w=T R(q_{wb})\mathbf e_3-g\mathbf e_3,\quad
\dot q_{wb}=\tfrac12 q_{wb}\otimes[0,\boldsymbol\omega^b].
\tag{4}
$$

同一个 $q_{wb}$ 决定推力方向和相机指向。设 $\mathbf v_{t/b}^c=R_{cw}(\hat{\mathbf v}_t^w-\mathbf v_b^w)$，并令 $\boldsymbol\omega^c=R_{bc}^\top\boldsymbol\omega^b$。相机旋转会让固定方向在相机坐标中反向转动，所以有

$$
\dot{\mathbf r}^c=\mathbf v_{t/b}^c-\boldsymbol\omega^c\times\mathbf r^c.
$$

对 $\mathbf n^c=\mathbf r^c/\|\mathbf r^c\|$ 求导，把 $\dot{\mathbf r}^c$ 投影到单位球切平面：

$$
\dot{\mathbf n}^c=-\boldsymbol\omega^c\times\mathbf n^c+
\frac{I_3-\mathbf n^c(\mathbf n^c)^\top}{r}\mathbf v_{t/b}^c,\qquad
\dot r=(\mathbf n^c)^\top\mathbf v_{t/b}^c.
\tag{5}
$$

相机旋转项与 $\mathbf n^c$ 垂直，对当下的距离导数没有贡献。相对平移中只有垂直于视线的分量会改变方向，而 $1/r$ 表示同样的横向速度在近处引起更大的视线角变化。项目预测器在这个分母使用 $r+0.01$ m 作数值正则化。

为了与姿态一起用四元数积分，原方法将视线提升为旋转四元数 $q_n$。初始值用从 $\mathbf e_3$ 到 $\mathbf n^c$ 的最小旋转构造：

$$
q_{n,0}=
\frac{[1+n_z,\;(\mathbf e_3\times\mathbf n^c)^\top]^\top}
{\sqrt{2(1+n_z)}},
\quad
\mathbf n^c=R(q_n)\mathbf e_3 .
\tag{6}
$$

因为单位视线满足 $(\mathbf n^c)^\top\dot{\mathbf n}^c=0$，由向量三重积恒等式可得

$$
\boldsymbol\omega_n^c=\mathbf n^c\times\dot{\mathbf n}^c,\quad
\boldsymbol\omega_n^c\times\mathbf n^c=\dot{\mathbf n}^c,\quad
\dot q_n=\tfrac12[0,\boldsymbol\omega_n^c]\otimes q_n .
\tag{7}
$$

这选取了垂直于视线的角速度，避免让四元数沿着视线产生与方向无关的自旋。式 (4) 的角速度在机体系表达，乘在姿态四元数右边；式 (7) 的角速度在相机系表达，乘在视线四元数左边。 [论文式 (12)–(20)](https://arxiv.org/html/2610.34789v1#S4)

### 1.4 原速度参考、视觉目标与滚动优化

每次求解把**当前**相机视线转成世界系 $\mathbf n_0^w$，在整个预测窗固定它作为速度和终端直线的参考。预测各节点的 $\mathbf n_i^c$ 仍随自身和相机运动改变。由当前 $\mathbf n_0^c=[n_x,n_y,n_z]^\top$ 求

$$
e_h=\frac{n_x}{\sqrt{n_x^2+n_z^2+10^{-4}}},\quad
e_v=\frac{n_y}{\sqrt{n_y^2+n_z^2+10^{-4}}},
$$

$$
\alpha_{\mathrm{los}}=\exp\!\left(-k_h e_h^2-k_v e_v^2\right),\quad
s_d^{\mathrm{LOS}}=s_{\min}+\alpha_{\mathrm{los}}(s_{\max}-s_{\min}).
\tag{8}
$$

接近光轴时，$e_h$ 和 $e_v$ 小，参考接近 $s_{\max}$；离轴时参考降低。这个参考求解前已固定，预测器无法通过自己制造像点偏移来降低本次速度要求。

优化器还包含状态 $s$ 和虚拟输入 $u_s=\dot s$。令 $\hat{\mathbf v}_r^w=\mathbf v_b^w-\hat{\mathbf v}_t^w$，原接近代价为

$$
L_{\mathrm{int},i}=
\|\hat{\mathbf v}_{r,i}^w-s_i\mathbf n_0^w\|_{Q_v}^2
+q_s(s_i-s_d^{\mathrm{LOS}})^2.
\tag{9}
$$

这里 $\|\mathbf x\|_Q^2=\mathbf x^\top Q\mathbf x$。当 $Q_v=q_vI$ 时，第一项可展开为

$$
q_v\left[
\left((\mathbf n_0^w)^\top\hat{\mathbf v}_{r,i}^w-s_i\right)^2+
\left\|P_{\mathbf n_0^w}\hat{\mathbf v}_{r,i}^w\right\|^2
\right].
\tag{10}
$$

默认 $q_v=550$、$q_s=55$。因此，$s_d^{\mathrm{LOS}}$ 是给优化器的参考，$s_i$ 是它在代价和约束之间选出的规划状态，$s_c$ 是式 (2) 从实际相对运动得到的有符号径向速度。在本项目的纯视线分支，$\hat{\mathbf v}_t^w=\mathbf 0$，每次求解从 $r_0=16$ m 的名义值开始，上一轮的第 1 个速度状态用于下一轮初始化。即使 $s_d^{\mathrm{LOS}}\ge s_{\min}>0$，$s_i$ 仍允许为零，实际 $s_c$ 也可能小于零。

原方法以正则化中心投影 $\pi_{\epsilon,j}=n_j/(n_z+0.01)$ 检查约束。此处 $j\in\{u,v\}$ 分别对应视线的 $x,y$ 分量。以归一化主点为零、共用焦距 $f$ 的项目配置为例，基础半视场为

$$
b_u=\frac{W}{2f}-m,\qquad b_v=\frac{H}{2f}-m,\qquad
m=\texttt{image\_bound\_margin}.
\tag{11}
$$

$m$ 是归一化像平面的边界留量，$fm$ 是每边对应的像素数。默认 $f=1397.2$ px、$m=0.05$，边界内缩约 $69.9$ px。它改变优化中可用的画面范围，真实相机仍按原内参和图像边界投影。原视觉代价与中心点软约束为

$$
L_{\mathrm{vis},i}
=\sum_j q_{\mathrm{vis},j}
   \left(\frac{\pi_{\epsilon,j,i}}{b_j}\right)^2
 +\|\boldsymbol\omega_{n,i}^c\|_{Q_{\mathrm{jit}}}^2,\qquad
|\pi_{\epsilon,j,i}|\le b_j+\varepsilon_{j,i},
\quad 0\le \varepsilon_{j,i}\le \varepsilon_{\max}.
\tag{12}
$$

$\varepsilon_{j,i}$ 是原求解器每阶段的松弛输入。剩余阶段代价惩罚 $T-g$、机体角速度、$u_s$ 和 $\varepsilon_{j,i}$。末端还惩罚中心偏移及 $\|(\mathbf p_N-\mathbf p_{\ell,0})\times\mathbf n_0^w\|$，后者是终端位置到当前视线直线的横向距离。源码在该范数内加入正则小量。

离散化后在 $x_{i+1}=F_{\Delta t}(x_i,u_i)$、输入上下界、$0\le s_i\le s_{\max}$、距离下界、前向视线下界和姿态约束下，最小化阶段代价和终端代价。每轮只执行第一个推力与角速度指令。在本项目，预测 $N=10$ 步、每步 $\Delta t=0.05$ s，预测窗 0.5 s；控制更新 20 Hz，仿真积分 200 Hz。论文报道的机载控制频率为 50 Hz。 [论文式 (21)–(27)](https://arxiv.org/html/2610.34789v1#S4) · [原后端](../simulator/native/isb_bridge.cpp)

## 2. 原 ISB-NMPC 的哪些局限由尺度反馈补上

1. **离轴角相同，接近趋势可以完全不同。** 目标正居中时，式 (8) 对稳定小框和急速变大的框给出相同的速度参考。原预测器仍然预测视线和距离状态，但纯视线分支的初始距离是名义量，原速度参考式也没有尺度扩张项。扩展加入 $\dot{\ln\sigma}$ 和光学 TTC，使这两种视觉情形可以产生不同参考。
2. **中心点在画面内，目标外缘仍可能被裁切。** 原式 (12) 对同一中心位置的小框和大框给出相同的边界。例如可用盒边距只剩 40 px 时，半宽 20 px 的框能放下，半宽 60 px 的框会越界 20 px。扩展从横纵半视场中扣除预测半框，在阶段和终端都检查四条边。
3. **同样的中心偏差，所占可用空间不同。** 原代价以固定 $b_j$ 为分母。若预测框扩大，把中心可移动范围压缩一半，相同误差会占用原先两倍的范围。扩展用缩小后的半范围归一化居中误差，并限制平方代价的放大倍数。

论文的感知前端已经使用框面积、置信度与边界信息来确定视线测量噪声，并使用多分辨率检测和 ROI 预测。这里的扩展点是**将框的时序尺度及其预测尺寸显式用于速度参考、视场约束和代价**。本数值仿真沿用已有 bearing 前端，新增独立的合成框观测和尺度 KF。 [论文 §III–IV](https://arxiv.org/html/2610.34789v1#S3) · [仿真观测接入](../simulator/isb_engine.py)

## 3. 从目标像素尺寸推导光学 TTC

### 3.1 未知尺寸为何能消去

设 $D_w(t),D_h(t)$ 为该姿态下的有效投影宽高，以目标中心光轴深度 $Z$ 表示针孔成像。对近轴、目标厚度相对深度较小的情况，有

$$
w\simeq\frac{f_xD_w}{Z},\qquad
h\simeq\frac{f_yD_h}{Z}.
\tag{13}
$$

若目标是平面且平行于图像平面，上式在理想针孔模型中成立。长方体的不同角点有不同深度，因此对其包围框，$D_w,D_h$ 是有效量。定义归一化线性尺度与其对数：

$$
\sigma=\sqrt{\frac{w}{W}\frac{h}{H}},\qquad
\ell_w=\ln(w/W),\quad \ell_h=\ln(h/H),\quad
\ln\sigma=\tfrac12(\ell_w+\ell_h).
\tag{14}
$$

代入投影式并对时间求导：

$$
\gamma=\frac{d\ln\sigma}{dt}
\simeq
-\frac{\dot Z}{Z}
+\frac12\left(\frac{\dot D_w}{D_w}+\frac{\dot D_h}{D_h}\right).
\tag{15}
$$

当有效投影形状在近期近似固定，尺寸只出现在对数的常量项中，于是

$$
\tau_{\mathrm{opt}}\simeq -\frac{Z}{\dot Z}\simeq\frac1{\gamma},
\qquad \gamma>0 .
\tag{16}
$$

$\gamma$ 的单位是 $\mathrm{s}^{-1}$。如果使用归一化面积 $A=(w/W)(h/H)=\sigma^2$，则 $\tau_{\mathrm{opt}}\simeq 2/(d\ln A/dt)$。系数 2 来自面积是线性尺度的平方。

深度和距离的区别可以直接展开。以相机光心为原点，设 $r_c=\|\mathbf r^c\|$，离轴角 $\theta=\arccos n_z$，则

$$
Z=r_c\cos\theta,\qquad
-\frac{\dot Z}{Z}=-\frac{\dot r_c}{r_c}+\tan\theta\,\dot\theta .
\tag{17}
$$

当 $\theta$ 很小或近似不变、并可忽略相机和机体原点间差异时，才有 $\tau_{\mathrm{opt}}\approx r/s_c$。若相机转动让目标远离光轴，$\dot\theta>0$ 可以在距离不变时造成光轴深度减小。目标姿态也可能让 $D_w,D_h$ 同时增大。两种情况都可能产生表观扩张。换句话说，未知的**常尺寸**可以通过求导消去，未知的**时变投影形状**会留在式 (15) 中。光学 TTC 用于表达当前的接近时间尺度，米制深度与实际到达仿真成功半径的时间仍无法由它单独确定。 [Lee，1976，光学 TTC](https://journals.sagepub.com/doi/10.1068/p050437)

### 3.2 四状态对数尺度 Kalman 滤波

直接差分两帧对数宽高时，像素抖动误差被除以帧间隔。小框同样发生 1 px 变化时，相对误差尤其大。项目为两个尺度通道各建一个「对数尺寸 + 对数尺寸变化率」模型：

$$
\mathbf x_\sigma =
[\ell_w,\ell_h,\gamma_w,\gamma_h]^\top,\qquad
F_\sigma(\delta)=
\begin{bmatrix} I_2 & \delta I_2\\ 0 & I_2 \end{bmatrix},
\qquad H_\sigma=[I_2\;\;0].
\tag{18}
$$

这里 $\delta$ 由源图像时间戳计算。假设 $\dot{\boldsymbol\ell}=\boldsymbol\gamma$，$\dot{\boldsymbol\gamma}$ 为谱密度 $q_\sigma I_2$ 的白噪声。对演化后的噪声影响积分：

$$
Q_\sigma(\delta)=q_\sigma
\int_0^\delta
\begin{bmatrix} aI_2\\ I_2\end{bmatrix}
\begin{bmatrix} aI_2 & I_2\end{bmatrix}\, da
=q_\sigma
\begin{bmatrix}
(\delta^3/3)I_2 & (\delta^2/2)I_2\\
(\delta^2/2)I_2 & \delta I_2
\end{bmatrix}.
\tag{19}
$$

预测公式为 $\mathbf x^-_\sigma=F_\sigma\mathbf x^+_\sigma$、$P^-=F_\sigma P^+F_\sigma^\top+Q_\sigma$。帧的宽高进入滤波器前取对数，得到测量 $\mathbf y=[\ln(w/W),\ln(h/H)]^\top$。因为 $\partial\ln w/\partial w=1/w$，像素测量噪声标准差 $\sigma_{\mathrm{px}}$ 对应的对数方差近似为 $(\sigma_{\mathrm{px}}/w)^2$。因此

$$
R_\sigma=\operatorname{diag}\!\left(
\max[(\sigma_{\mathrm{px}}/w)^2,R_{\min}],
\max[(\sigma_{\mathrm{px}}/h)^2,R_{\min}]
\right).
\tag{20}
$$

默认 $q_\sigma=0.05,\;\sigma_{\mathrm{px}}=1$ px、$R_{\min}=10^{-6}$。$\sigma_{\mathrm{px}}$ 是滤波器的噪声假设，合成框默认可无噪声生成。状态转移和对数域测量模型都是线性的，因此这里使用线性 KF。

令 $\boldsymbol\nu=\mathbf y-H_\sigma\mathbf x_\sigma^-$，$S=H_\sigma P^-H_\sigma^\top+R_\sigma$。当 $\boldsymbol\nu^\top S^{-1}\boldsymbol\nu\le13.82$ 时，用

$$
K=P^-H_\sigma^\top S^{-1},\quad
\mathbf x_\sigma^+=\mathbf x_\sigma^-+K\boldsymbol\nu,\quad
P^+=(I-KH_\sigma)P^-(I-KH_\sigma)^\top+KR_\sigma K^\top .
\tag{21}
$$

最后一式是 Joseph 形式。首个合格框初始化对数尺寸，两个变化率置零；距离上次有效框超过 0.5 s 后，第一个合格框重新初始化。新图像丢失、发生截断或创新异常时，仅执行预测；任一边小于 1 px 的框也不参与测量更新。同一源帧重复发布时跳过更新。控制器需要估计时，从滤波状态传播到当前求解时刻，查询本身不会额外做一次测量更新。 [滤波实现](../simulator/scale_estimation.py#L46) · [默认参数](../configs/default.yaml#L128)

### 3.3 变化率、置信度与失效条件

滤波后取线性组合 $\hat\gamma=(\hat\gamma_w+\hat\gamma_h)/2$。设 $\mathbf a=[0,0,1/2,1/2]^\top$，则

$$
\sigma_\gamma=\sqrt{\mathbf a^\top P\mathbf a}
=\frac12\sqrt{P_{33}+P_{44}+2P_{34}},
\tag{22}
$$

其中矩阵下标从 1 开始。宽高变化率差近似满足

$$
\gamma_w-\gamma_h=\frac{d}{dt}\ln(w/h).
$$

深度变化在宽和高上引起相同的相对缩放，因此从这个差值中消失。代码用它惩罚宽高变化不一致，再乘检测置信度和观测年龄项：

$$
c_{\mathrm{shape}}=\exp\!\left[-\frac{(\hat\gamma_w-\hat\gamma_h)^2}{2\sigma_{\mathrm{shape}}^2}\right],
\qquad
c_\sigma=\frac{c_{\mathrm{det}}\,c_{\mathrm{shape}}
\,\exp(-t_{\mathrm{age}}/t_{\max})}{1+\sigma_\gamma}.
\tag{23}
$$

式 (23) 是工程置信分数，按源码中的数值单位计算。默认至少 5 个接受的尺度更新，$t_{\max}=0.25$ s，$\sigma_{\mathrm{shape}}=0.5\,\mathrm{s^{-1}}$。有效 TTC 还要求最近一帧通过更新，$c_{\mathrm{shape}}$ 和 $c_\sigma$ 均达到 0.35，离轴角不超过 $20^\circ$，自身角速度模长不超过 $0.8$ rad/s，以及

$$
\hat\gamma-2\sigma_\gamma>0.02\,\mathrm{s^{-1}} .
\tag{24}
$$

通过门控才生成 $\hat\tau_{\mathrm{opt}}=1/\hat\gamma$。若连上界 $\hat\gamma+2\sigma_\gamma$ 也不超过 $0.02\,\mathrm{s^{-1}}$，该帧可标记为 `not_expanding`；区间跨越阈值时标为不确定。几何、缺帧和预热等原因另记状态。无效 TTC 在轨迹中留空。形状一致但同时扩大的旋转投影仍可能通过门控，置信分数不会消除这种歧义。 [TTC 门控实现](../simulator/scale_estimation.py#L100)

## 4. 用 TTC 改写速度参考

保留原 LOS 因子。可靠的 $\hat\tau_{\mathrm{opt}}$ 通过分段截断映射成速度因子：

$$
\alpha_{\mathrm{TTC}}
=\operatorname{clip}\left(
\frac{\hat\tau_{\mathrm{opt}}-\tau_{\mathrm{slow}}}
{\tau_{\mathrm{fast}}-\tau_{\mathrm{slow}}},
\alpha_{\min},1\right),
\qquad
\beta_{\mathrm{cand}}=1-c_\sigma(1-\alpha_{\mathrm{TTC}}).
\tag{25}
$$

默认 $\tau_{\mathrm{slow}}=0.7$ s、$\tau_{\mathrm{fast}}=3.0$ s、$\alpha_{\min}=0.1$。当 TTC 大于等于 3.0 s，候选因子为 1；当 TTC 降低时，可靠观测使候选因子降低。用默认值时，线性段在 $0.7+0.1(3.0-0.7)=0.93$ s 触及因子下限。置信度插值位于有效性判断之后。

如果当前尺度不可靠，$\beta_{\mathrm{cand}}$ 取上一求解时刻的因子；可靠且判为不扩张时，候选因子可回到 1。时间更新为

$$
\beta_k=\min\bigl(\beta_{\mathrm{cand}},\;\beta_{k-1}+\lambda\delta_k\bigr),
\quad \beta_0=1,\quad \lambda=1\,\mathrm{s}^{-1}.
\tag{26}
$$

因此加大减速作用可以立即生效，释放则受斜率限制。保持的是 **TTC 因子**；原 LOS 因子仍随观测变动，其他模块的风险限速也单独计算。没有可信的历史减速时，TTC 因子从 1 开始。重新获得目标时重置求解器热启动，保留尺度模块已有的减速因子。

最终将式 (8) 代入下面的乘积，两种系数共同作用于 $s_{\min}$ 以上的部分：

$$
\boxed{s_d^{\mathrm{SA}}=
s_{\min}+\beta_k(s_d^{\mathrm{LOS}}-s_{\min})
=s_{\min}+\beta_k\alpha_{\mathrm{los}}(s_{\max}-s_{\min}).}
\tag{27}
$$

这个数值在整个预测窗内固定，代入式 (9) 的速度跟踪项。风险条件触发时，见第 5.2 节，项目另将速度参考收紧到 $s_{\min}$。这个量的物理作用是改变优化的速度偏好，真实径向闭合仍取决于式 (2)。 [速度调度实现](../simulator/scale_estimation.py#L148)

## 5. 预测检测框和完整可见性软约束

### 5.1 指数预测与协方差膨胀

求解开始时，KF 已传播到当前控制时刻。对第 $i$ 个预测节点 $t_i=i\Delta t$，继续用式 (18)–(19) 传播得到 $\hat{\boldsymbol\ell}_i$ 和 $P_i$。若窗口内 $\gamma_j$ 短时近似常量，则 $\ell_{j,i}=\ell_{j,0}+\gamma_j t_i$，因而像素尺寸指数变化。默认使用两倍预测标准差：

$$
\bar w_i=W\exp\bigl(\hat\ell_{w,i}+2\sqrt{P_{ww,i}}\bigr),\qquad
\bar h_i=H\exp\bigl(\hat\ell_{h,i}+2\sqrt{P_{hh,i}}\bigr).
\tag{28}
$$

实现中指数输入被截断在 $[-30,\ln4]$，因此宽、高分别至多预测为整幅图像宽、高的 4 倍。这里的两倍标准差是**对数域单通道膨胀**，没有约束未来四条边的联合概率，也不覆盖目标旋转等系统偏差。尚未获得尺度状态时，代码令预测半框为零，对应中心点几何。

真实框中心可能偏离由 bearing 投出的中心。设最近收到的有效框中心和当前 bearing 像素中心的差为 $(\Delta u,\Delta v)$。项目把差值的绝对量加到两个半框上：

$$
d_{u,i}=\frac{\bar w_i/2+|\Delta u|}{f},\qquad
d_{v,i}=\frac{\bar h_i/2+|\Delta v|}{f}.
\tag{29}
$$

由三角不等式，框中心相对 bearing 中心的偏移加上半尺寸，可以包住当前假设下的两侧外缘。这样保留原 bearing 作为预测中心，框中心只提供额外包络。这个偏移在一次求解内固定；动态目标框与视线运动的未来相对偏移没有单独建立状态模型。 [框预测和中心偏移实现](../simulator/scale_estimation.py#L159) · [控制调用](../simulator/scale_nmpc.py#L126)

### 5.2 短时模型为何需要风险处理

即使目标形状固定、以恒定光轴速度 $v_Z=-\dot Z>0$ 接近，真实针孔宽度也为

$$
w(t)=\frac{w_0}{1-\gamma_0t},
\quad \gamma_0=\frac{v_Z}{Z_0},
\qquad
w_{\exp}(t)=w_0e^{\gamma_0t}.
\tag{30}
$$

两者分别展开为 $w_0[1+\gamma_0t+(\gamma_0t)^2+\cdots]$ 与 $w_0[1+\gamma_0t+(\gamma_0t)^2/2+\cdots]$。它们一阶相同；接近越快、窗口越长，常变化率指数模型越容易低估这种由恒深度速度产生的加速膨胀。目标姿态或速度改变时，误差方向还会随场景改变。

项目在 $\max(0,\hat\gamma_w,\hat\gamma_h)N\Delta t>0.25$ 时标记快速扩张风险。框约束开启时，任一预测节点的可用中心半范围 $b_j-d_{j,i}\le0$ 也触发风险，其中等号表示范围退化为一个点。在 TTC 或框约束模块启用时，风险把本轮 $s_d^{\mathrm{SA}}$ 收紧到 $s_{\min}$。风险逻辑使用当前尺度模型状态，与「是否输出有效 TTC」是独立判断；例如大框几何可能触发风险，同时 TTC 为空。 [风险分支](../simulator/scale_estimation.py#L159)

### 5.3 从四条框边推到软约束

忽略松弛并以主点为对称中心时，水平方向希望最右边缘和最左边缘分别满足

$$
\pi_{\epsilon,u,i}+d_{u,i}\le b_u,\qquad
\pi_{\epsilon,u,i}-d_{u,i}\ge-b_u.
$$

移项后，框越大，中心可移动范围越窄。令 $a_{j,i}=b_j-d_{j,i}$，为每个方向引入共用的非负松弛 $z_{j,i}$：

$$
\boxed{
\pi_{\epsilon,j,i}-z_{j,i}\le a_{j,i},\qquad
-\pi_{\epsilon,j,i}-z_{j,i}\le a_{j,i},
\quad j\in\{u,v\}.}
\tag{31}
$$

两轴共四项，每项都对应一条框边，适用于阶段节点 $i=0,\ldots,N-1$ 以及终端 $i=N$。给定某节点中心和半框，满足这两条边界所需的最小松弛是

$$
z_{j,i}^{\mathrm{req}}
=\max\bigl\{0,|\pi_{\epsilon,j,i}|+d_{j,i}-b_j\bigr\}.
\tag{32}
$$

若 $a_{j,i}<0$，即使框居中也要至少使用 $-a_{j,i}$ 的松弛；若 $a_{j,i}>0$，中心偏离可用范围也会使用松弛。这是在**模型归一化图像平面**里的代价与约束。真实成像使用 $n_j/n_z$，而优化使用 $n_j/(n_z+0.01)$，几何评估则用实际投影。因此求解器报告低松弛只代表模型约束下所需的放宽量低。

原后端用阶段控制 $\varepsilon_{j,i}$ 作瞬时松弛，两个辅助状态只起积分作用。终端 $x_N$ 对应位置和视线，但不存在一个同时属于该预测窗的 $u_N$。项目调整两维辅助变量的含义，让瞬时松弛成为状态：

$$
\dot z_j=u_{z,j},
\qquad 0\le z_j\le 1000,\qquad
|u_{z,j}|\le 1000/\Delta t .
\tag{33}
$$

实际的状态导数写法与原模型的两个辅助通道相同，但约束、代价和初始化现在都使用 $z_j$。每次求解用式 (32) 计算 $z_{j,0}$，消除上次窗内积分结果对本次初值的影响。超出上限时进入恢复流程。终端四边约束现在只依赖 $x_N$ 和该节点在线数据，满足 ACADO 对终端约束的要求。终端代价也可直接惩罚 $z_{j,N}$。 [四边约束](../simulator/native/scale_aware_model.cpp#L284) · [初始松弛计算](../simulator/native/scale_bridge.cpp#L125) · [ACADO 终端约束检查](https://github.com/acado/acado/blob/b8e586639fc714bf3263152637da3b0efce23a32/acado/code_generation/export_nlp_solver.cpp#L1463-L1465)

## 6. 动态居中代价如何推导

有足够空间时，可把式 (12) 中的误差分母改成真正剩余的半范围 $a_{j,i}$。由原项和新项相除，在 $\pi_{\epsilon,j,i}\ne0$ 时有

$$
\frac{q_{\mathrm{vis},j}(\pi_{\epsilon,j,i}/a_{j,i})^2}
     {q_{\mathrm{vis},j}(\pi_{\epsilon,j,i}/b_j)^2}
=\left(\frac{b_j}{a_{j,i}}\right)^2 .
\tag{34}
$$

但 $a_{j,i}\to0$ 时代价会发散，甚至未必存在能容纳预测框的区域。要求相对二次权重最多放大 $G_{\max}$，就必须让归一化分母至少为 $b_j/\sqrt{G_{\max}}$。于是

$$
G_{j,i}=
\operatorname{clip}\left[
\left(\frac{b_j}{\max(a_{j,i},\,b_j/\sqrt{G_{\max}})}\right)^2,\ 1,\ G_{\max}
\right],
\qquad
\rho_{j,i}^{\mathrm{cost}}=\frac{b_j}{\sqrt{G_{j,i}}}.
\tag{35}
$$

默认 $G_{\max}=4$。例如中心半范围缩成原来一半时，归一化误差达到原来的 2 倍，二次项达到 4 倍；进一步收窄时，权重停在 4 倍。代价使用 $\pi_{\epsilon,j,i}/\rho_{j,i}^{\mathrm{cost}}$，四边约束仍使用未经这一截断的 $a_{j,i}$。因此权重上限不会放宽约束。动态权重只作用于两个中心误差通道，未改写 bearing 角变化率、推力或角速度惩罚。阶段和终端均使用各自节点的 $\rho_{j,i}^{\mathrm{cost}}$。 [动态权重实现](../simulator/scale_estimation.py#L175) · [代价残差](../simulator/native/scale_aware_model.cpp#L142)

## 7. 合并成项目中的 Scale-Aware NMPC

将第 4–6 节的输出代入原框架。阶段和终端的最小二乘残差分别为

$$
\begin{aligned}
\mathbf h_i^{\mathrm{SA}}=\big[&
(\hat{\mathbf v}_{r,i}^w-s_i\mathbf n_0^w)^\top,\ 
\pi_{\epsilon,u,i}/\rho_{u,i}^{\mathrm{cost}},\
\pi_{\epsilon,v,i}/\rho_{v,i}^{\mathrm{cost}},\
(\boldsymbol\omega^c_{n,i})^\top,\\
& s_i-s_d^{\mathrm{SA}},\ T_i-g,\
(\boldsymbol\omega_i^b)^\top,\ u_{s,i},\ z_{u,i},\ z_{v,i}\big]^\top,\\[2pt]
\mathbf h_N^{\mathrm{SA}}=\big[&
e_{\ell,N},\
\pi_{\epsilon,u,N}/\rho_{u,N}^{\mathrm{cost}},\
\pi_{\epsilon,v,N}/\rho_{v,N}^{\mathrm{cost}},\
z_{u,N},\ z_{v,N}\big]^\top .
\end{aligned}
\tag{36}
$$

扩展优化问题写为

$$
\begin{aligned}
\min_{\mathbf x_{0:N},\,\mathbf u_{0:N-1}}\quad&
\sum_{i=0}^{N-1}\|\mathbf h_i^{\mathrm{SA}}\|_{Q}^2
+\|\mathbf h_N^{\mathrm{SA}}\|_{Q_N}^2\\
\mathrm{s.t.}\quad&
\mathbf x_0=\hat{\mathbf x}_0,\qquad
\mathbf x_{i+1}=F_{\Delta t}(\mathbf x_i,\mathbf u_i;\hat{\mathbf v}_t^w),\\
&\text{原输入、规划速度、距离、前向视线和姿态约束},\\
&\text{式 (31) 的阶段和终端四边软约束及式 (33) 的松弛边界}.
\end{aligned}
\tag{37}
$$

预测状态仍为 18 维 $[\mathbf p_b^w,q_{wb},\mathbf v_b^w,q_n,r,s,z_u,z_v]$，输入仍为 7 维 $[T,\boldsymbol\omega^b,u_s,u_{z,u},u_{z,v}]$。前 16 个状态及前 5 个输入沿用原动力学与定义。阶段残差 16 维，终端残差由 3 维增加到 5 维。实际送入仿真飞机的是首节点的 $T$ 和三轴角速度，$u_s$ 和 $u_{z,j}$ 只用于求解器内规划。默认横纵居中权重分别为 1800 和 900，横纵松弛权重分别为 1500 和 2000。项目用 ACADO 生成多重打靶、Gauss–Newton 近似和 qpOASES 求解过程，每轮用更新后的在线数据做一次准备和反馈。

四状态尺度 KF 在优化器**外部**。每轮先输出 $s_d^{\mathrm{SA}}$ 和各节点的 $a_i,\rho_i^{\mathrm{cost}}$，优化时将它们视为已知。因而不同候选控制轨迹可以改变预测中心 $\boldsymbol\pi_{\epsilon,i}$，不会各自重新计算指数框尺寸。它是「外部尺度预测 + 内部中心预测」的组合，允许以原状态维度运行，但没有在每条候选轨迹中计算自身推力如何进一步改变未来目标的投影尺寸。在线数据共 29 维，新增的是每节点横纵约束半范围和终端框约束开关，视觉分母和速度参考沿用各自原有的输入位置。 [模型及权重装载](../simulator/native/scale_aware_model.cpp#L194) · [本地求解器桥接](../simulator/native/scale_bridge.cpp#L64)

三个消融开关的理论含义如下。

- `ttc_enabled=false` 使 $\beta_k=1$ 进入式 (27)。框模块仍可通过风险逻辑把参考收紧到 $s_{\min}$。
- `box_fov_enabled=false` 时，阶段约束用原中心范围 $b_j$，新增终端框约束和终端松弛代价关闭。动态居中模块仍可独立使用预测半框。
- `dynamic_cost_enabled=false` 时，$\rho_{j,i}^{\mathrm{cost}}=b_j$，恢复固定的中心归一化。三个开关全部关闭时直接调用原 ISB 后端。其余消融仍使用独立生成的求解器，阶段松弛以状态形式实现，因此应将其与原后端的严格数值对照区分开。

## 8. 一组可手算的例子

以下设主点居中、$f=1397.2$ px、$W\times H=1920\times1080$、$m=0.05$，且观察轴近似固定。取一轮已经通过门控的估计：

$$
(w,h)=(600,260)\ \mathrm{px},\qquad
\hat\gamma_w=\hat\gamma_h=0.4\,\mathrm{s^{-1}},\qquad c_\sigma=0.8.
$$

1. **接近时间尺度。** 由式 (16) 得 $\hat\tau_{\mathrm{opt}}=1/0.4=2.5$ s。等价地，若 $Z=5$ m、$-\dot Z=2$ m/s 且目标有效尺寸固定，也会出现该扩张率。这里只用这组深度数值解释投影；控制器以框测量得到 $\hat\gamma$。
2. **速度参考。** 中心正对相机时 $\alpha_{\mathrm{los}}=1$。取 $s_{\min}=0.8$、$s_{\max}=3.0$ m/s，原参考为 3.0 m/s。由式 (25) 得 $\alpha_{\mathrm{TTC}}=(2.5-0.7)/2.3=0.7826$，$\beta=1-0.8(1-0.7826)=0.8261$。假设此刻无需限制释放且没有预测风险，$s_d^{\mathrm{SA}}=0.8+0.8261(3.0-0.8)=2.6174$ m/s。
3. **终端预测框。** 对 $t_N=0.5$ s，例设预测对数尺寸标准差两个方向均为 0.05，框中心与 bearing 中心重合，则预测倍率 $e^{0.4\times0.5+2\times0.05}=e^{0.3}=1.3499$，预测框约 $810\times351$ px。水平方向 $b_u\simeq0.6371$，$d_{u,N}\simeq0.2898$，故 $a_{u,N}\simeq0.3473$。
4. **边界与代价。** 若某个候选终端中心为 $\pi_{\epsilon,u,N}=0.40$，原点约束有 $0.40<0.6371$。扩展要求 $0.40\le0.3473+z_{u,N}$，至少需要 $z_{u,N}\simeq0.0527$ 的松弛。该节点居中二次权重为原来的 $(0.6371/0.3473)^2\simeq3.37$ 倍。也就是说，虽然预测中心仍在画内，该候选解会因为目标外缘缺乏空间而付出更大代价。

## 9. 证据范围与可用于论文的结论

本项目的合成传感器用针孔模型投影长方体角点或 billboard，输出原始像素中心、宽高、时间戳、置信度和截断标记。目标尺寸、位置和速度作为传感器及离线评估所需的仿真量；两个控制分支继续以名义距离和零目标速度初始化预测。检测框尺度扩张即使有效，也没有替换 $r_0$ 或估计米制速度。当前接口把它用于参考调节和视觉约束。 [传感器接口](../simulator/scale_sensor.py) · [尺度评估](../simulator/scale_metrics.py)

以项目保存的 2026-11-20 验收样本为例，默认速度设置的九种运动中，原 ISB 和完整扩展各命中 7/9。平均完整可见率从 87.58% 到 88.58%，平均截断率从 1.70% 到 1.40%。高速八字场景两者均命中，但完整可见率从原 ISB 的 63.41% 到扩展的 61.90%。理想悬停的有效 optical TTC 样本 MAE 约 0.191 s，加入噪声、丢帧和目标转动后，扰动组的误差明显变大。各运行默认命中即结束，因此完整可见率按各自实际时长计算。 [验收记录与配对数据](Scale-Aware-ISB-NMPC验收记录.md)

适合写入论文的方法表述是：

> 本文在球面视线非线性模型预测控制中引入目标检测框的时序尺度。利用对数宽高滤波获得表观扩张率及其不确定性，在可靠扩张条件下以光学 TTC 调节接近速度参考。同时，对短时预测框施加阶段与终端视场软约束，并依据剩余中心可移动范围调整视觉居中代价。数值仿真用于评估该设计对速度参考、框完整可见时间和求解开销的影响。

这项工作的贡献在于把尺度信息接入 ISB-NMPC 的三个控制环节。其有效性受目标投影形状变化、短期预测近似和软约束权衡影响；现有配对样本支持实现的可复现性与模块差异，尚不足以支持命中率提升或完整可见性保证。

源码对照入口：[原模型和上游版本](../third_party/isb_nmpc/UPSTREAM.json) · [当前参数](../configs/default.yaml) · [扩展模型](../simulator/native/scale_aware_model.cpp) · [生成维度与版本](../simulator/native/scale_aware_codegen/generation.json) · [运行和消融说明](Scale-Aware-ISB-NMPC接入说明.md)。
