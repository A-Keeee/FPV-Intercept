# Scale-Aware ISB-NMPC 接入说明

本次新增第三种方法 `scale_aware_isb_nmpc`。原 PNG、原 ISB-NMPC 和默认选择 `isb_nmpc` 均保留。
这是当前数值仿真的研究原型；未接入真实 YOLO、ROS、DC-S²EKF 或实机。

## 运行与切换

在项目目录执行：

```bash
./run.sh gui --config configs/scale_aware.yaml
./run.sh run --controller scale_aware_isb_nmpc --motion hover --replay
./run.sh gui --controller isb_nmpc
./run.sh gui --controller png
```

窗口切换方法后点击“重启 / 应用参数”。每次重启创建独立实验，清空尺度滤波、速度调度和求解器状态。
新方法和原 ISB 共用原四旋翼推力/机体系角速度模型、NED/FRD 坐标转换、相机内外参、命中判据，
求解周期 0.05 s，积分周期默认 0.005 s，预测 10 步共 0.5 s。PNG 仍使用原来的速度飞机模型。

窗口提供“尺度感知”“检测框仿真”页签及 TTC、框约束、动态代价三个开关。
目标宽高、纵深、偏航和自转属于传感器生成参数，不传给控制器。

```bash
# 带噪声、量化、丢帧、目标自转的例子
./run.sh run --controller scale_aware_isb_nmpc --motion figure_eight \
  --set scale_sensor.noise_std_px=0.75 --set scale_sensor.pixel_quantization=1 \
  --set scale_sensor.drop_probability=0.1 --set scale_sensor.target_yaw_rate=0.5

# billboard 用于隔离姿态投影变化，不能代表真实旋转目标
./run.sh run --controller scale_aware_isb_nmpc --motion hover --set scale_sensor.shape=billboard

# 全部关闭：直接调用原 ISB 库，不加载新的求解器
./run.sh run --controller scale_aware_isb_nmpc \
  --set scale_aware.ttc_enabled=false --set scale_aware.box_fov_enabled=false \
  --set scale_aware.dynamic_cost_enabled=false
```

最后一条命令用于严格回归。默认忽略新增检测框对原 bearing 有效性的影响；
配对实验会显式设置 `scale_sensor.apply_to_baseline=true`，使原 ISB 和所有消融组共同接受检测丢帧。
该选项只作用于 ISB 两个分支，PNG 行为保持原样。

## 观测边界

`scale_sensor.py` 在传感器层投影长方体的八个顶点，形成真实图像坐标的包围框。
`BoxMeasurement` 只包含中心、宽高、图像时间戳、帧号、置信度、有效性及截断标记。
没有物理尺寸、目标位置、距离、速度或深度字段。
独立随机流固定为实验种子，且每个源帧固定消耗随机数；不同控制轨迹不会改变后续丢帧掩码。

框噪声施加在四条边上，随后量化、裁剪并标记截断。屏幕显示和测量使用相同投影，
不再将原相机示意图中的最小显示尺寸用作尺度测量。小于 1 px 的框不参与尺度更新。
原 bearing 前端沿用现有观测逻辑；本版的框噪声未额外转换为 bearing 噪声。

仅检测消息实际送达后更新 KF。图像默认 30 FPS，发布默认 60 Hz，重复发布的源帧不重复更新；
话题停止后不会从仍运行的传感器获得隐藏更新。原丢失计数、续飞、制动和搜索流程保留。
搜索使用自身状态，未从目标真值恢复控制。

## 四状态对数尺度 KF 与 optical TTC

状态为

\[
x_s=[\ln(w/W),\ln(h/H),\gamma_w,\gamma_h]^T,\qquad
F(\Delta t)=\begin{bmatrix}I_2&\Delta t I_2\\0&I_2\end{bmatrix},\qquad H=[I_2\;0].
\]

状态转移与观测均线性，所以使用 KF。过程噪声采用连续白噪声变化率模型，
测量方差按像素噪声与当前框宽高换算成对数域方差，并设置正的下限；协方差采用 Joseph 更新。
查询控制时刻只传播副本，不能重复使用同一图像降低协方差。
截断、丢失和异常创新不更新测量，仍随时间传播状态及协方差。

\[
\sigma=\sqrt{(w/W)(h/H)},\qquad \gamma=(\gamma_w+\gamma_h)/2,\qquad
\tau_{opt}=1/\gamma.
\]

只有预热结束、观测及时、宽高变化一致、离轴角和自身转动可接受、置信度达到阈值，
且 `gamma - uncertainty_sigma * std_gamma > gamma_min` 时才输出有效 TTC。
否则 CSV 的 `optical_ttc_s` 留空，`scale_reason` 保存无效原因；编号映射保存在摘要的 `scale_reason_codes`。
宽高一致性只是一种可信度检查，无法完整消除目标旋转的影响。

针孔关系首先是 `w ~ 1/Z`，所以该 TTC 对应光轴深度 `-Z/Zdot`，受投影形状变化影响。
它不是未知目标的米制距离，也不一般等于径向距离除以闭合速度或实际剩余命中时间。
面积对数变化率须除以 2，不能直接代替线性尺度变化率。

## 速度需求与预测框

沿用原 LOS 调度，计算一次求解内固定的参考：

\[
\alpha_{ttc}=\operatorname{clip}\left(\frac{\tau_{opt}-0.7}{3.0-0.7},0.1,1\right),\quad
\alpha_{eff}=1-c_{scale}(1-\alpha_{ttc}),
\]
\[
s_d^{new}=s_{min}+\alpha_{los}\alpha_{eff}(s_{max}-s_{min}).
\]

阈值和因子下限可调。无可靠观测时保持之前有效的 TTC 减速因子；
可靠观测恢复后以 `factor_release_rate` 限速释放；可靠的非扩张观测也允许平滑恢复。
关闭 TTC 开关则不应用此因子。速度参考不构成实际总速度硬限，也不保证捕获。

预测节点使用

\[
\hat w_i=W\exp(\ell_{w,i}+k\sqrt{P_{ww,i}}),\qquad
\hat h_i=H\exp(\ell_{h,i}+k\sqrt{P_{hh,i}}),\quad k=2.
\]

控制查询时先传播到当前时刻，再传播到各预测节点。默认始终进行两倍标准差膨胀，包含预热阶段。
框中心与原 bearing 中心的当前像素偏差作为额外包络量加入半尺寸。
指数预测只适用于短时。`max(gamma_w,gamma_h)*0.5 > gamma_horizon_limit` 默认阈值 0.25 时标记风险；
框安全区域退化也标记风险。TTC 或框模块开启时，风险状态将速度需求收紧至 `min_intercept_speed`。
指数上限 `max_prediction_factor=4` 指归一化宽高最多 4 倍整幅图像，防止溢出，并非概率保证。

## 独立软约束与动态居中代价

设基础半视场 `b=[W,H]/(2f)-image_bound_margin`，预测半框 `d_i`，安全半范围 `a_i=b-d_i`。
新模型分别施加 `pi_u-z_u <= a_u`、`-pi_u-z_u <= a_u`，垂直同理，阶段和终端均生效。
原球面模型的投影仍保留官方 `n_z+0.01` 正则项；边界是软约束，不能据此声明真实图像必然完整可见。

动态居中代价按文稿式（38）缩小归一化分母，但独立于约束半范围计算：

\[
G_j=\max\left(1,\min\left(G_{max},\left[\frac{b_j}{\max(a_j,b_j/\sqrt{G_{max}})}\right]^2\right)\right),
\qquad \rho_{cost,j}=b_j/\sqrt{G_j},\quad G_{max}=4.
\]

所以视觉二次权重相对基础最多增大 4 倍；即使安全区域退化，代价分母仍为正。
框约束开关与动态代价开关独立。关闭框约束后恢复原中心点阶段约束，关闭新增终端约束及终端松弛惩罚。
全关闭时直接调用原 ISB 后端，提供严格数值回归基准。

新求解器保留原模型前 16 个状态、前 5 个控制输入和全部物理/视线微分方程。
状态 16/17 改解释为瞬时非负松弛量，控制 5/6 为其变化率：`z_dot=u_z`。
状态上限 1000，变化率界限 ±1000/0.05。每次求解重新计算初始最小所需松弛，不继承历史累积值。
初始所需松弛超过上限时明确失败并走恢复流程。
保持 18 状态、7 输入、阶段残差 16；终端残差增至 5，在线参数增至 29。
终端约束只依赖状态和在线参数，不依赖控制量，满足 ACADO 的代码生成限制。

本地扩展后端在每次新在线参数写入后重新准备再反馈，确保本次尺寸、速度和动态权重实际生效。
保留官方推力/角速度限制、横滚保护、有限重试和悬停恢复策略；耗尽恢复后记录 phase=6 并结束，
不自动切换控制方法。原后端没有改动。

## 代码生成、来源与许可证

原始 ISB 固定在 [作者提交](https://github.com/HOLYNOTBAD/ISB-NMPC/tree/77d0d8f70cfd1f167f607c6fbbb4ef08e725b534)，
ACADO 固定在 [代码生成器提交](https://github.com/acado/acado/tree/b8e586639fc714bf3263152637da3b0efce23a32)。
`third_party/isb_nmpc/UPSTREAM.json` 中的 102 个官方文件字节保持不变。
本地扩展源和桥接使用 GPL-3.0-only，ACADO 生成文件保留原版权说明及 LGPL 许可证副本。
qpOASES 复用官方随附文件和许可证。

正常运行只需现有 Python 依赖、g++、OpenMP 和 Eigen3；首次编译独立库，使用内容哈希缓存、文件锁和局部符号绑定。
原 ISB/新 ISB 的全局 ACADO 符号隔离；每个实例保存自己的变量和工作区。选择 PNG 不构建或加载这些库。

需要重新生成时，依次执行：

```bash
.venv/bin/python scripts/build_acado.py --jobs 2
.venv/bin/python scripts/generate_scale_solver.py --reference
.venv/bin/python scripts/generate_scale_solver.py
.venv/bin/python scripts/verify_generated_dynamics.py
env -u PYTHONPATH .venv/bin/python -m unittest discover -s tests -v
```

`--reference` 生成未经修改的官方模型副本至缓存；随后分别编译原副本和扩展模型，
对照官方库验证随机输入下的 18 维微分方程。
生成版本、维度及源文件哈希保存在 `simulator/native/scale_aware_codegen/generation.json`；
动力学对照保存在同目录 `dynamics_verification.json`。
运行时不下载 ACADO。新库构建失败会给出独立构建日志，原两种方法仍可正常选择。

源码入口分别是 `scale_sensor.py`、`scale_estimation.py`、`scale_nmpc.py`、`native/scale_bridge.cpp`、
`native/scale_aware_model.cpp`、`scale_metrics.py`、`scale_comparison.py`。

## 配对比较与输出解释

```bash
./run.sh compare-scale --config configs/scale_aware.yaml --motions all --seeds 1 2 3 --no-plots
./run.sh compare-scale --config configs/isb_nmpc_figure_eight.yaml --motions figure_eight --no-plots
./run.sh compare-scale --config configs/scale_aware.yaml --motions hover \
  --variants original_isb all_off full --no-plots
```

默认五组为 `original_isb`、`ttc_only`、`box_only`、`full_fixed_cost`、`full`。
`box_only` 关闭 TTC 和动态代价，`full_fixed_cost` 仅关闭动态代价。
不同组使用相同目标运动、相机时钟、参数、随机种子及源帧丢帧流，目标物理尺寸不进入任何控制器。
严格回归 `all_off` 可另外加入。每个结果保存完整配置、轨迹、摘要、来源核对；
汇总保存 `comparison.csv/json`、`aggregates.json`、`protocol.json`。

新方法另外保存 `scale_horizon.csv`，逐次记录 11 个预测节点的半框、居中分母、权重增益、
预测中心、松弛量、不可满足标记与本次速度参考；`scale_diagnostics.png` 展示尺度、TTC、置信度、调度和松弛。
`trace.csv` 中无效 TTC 为空；旧 PNG 专属指令字段在 ISB 路径仍为空，不改字段含义。

完整可见率及截断率由运行后评估按源相机时钟、实际运行时长计算。
命中后默认提前结束，各组分母可能不同；不能据可见率小幅差异宣称公平的全时域优势。
TTC 误差仅统计有效估计，并按尺度查询时刻对齐离线 `-Z/Zdot` 参考；
旋转导致的误差、低有效率以及接近 `Zdot=0` 时的大误差均需同时解释。
尺度方法耗时包括控制查询的 KF 传播、调度及本地求解，不含冷启动编译、记录和绘图；
原 ISB 耗时仅本地求解，汇总协议中注明该差异。记录均值、P95、最大值及超 50 ms 占比。

本版不提供碰撞、递归可行性、概率可见性或真实飞行性能保证；组合方法是否更好需要更多配对实验支持。
