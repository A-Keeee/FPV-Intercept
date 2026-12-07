# Scale-Aware ISB-NMPC / ISB-NMPC / 视觉 PNG 数值仿真

从同级 `FPV-Intercept` 提炼的 Python 闭环实验，不需要运行 ROS、PX4、Gazebo 或检测网络。
PNG 路径直接读取原视觉 PNG launch 使用的参数；三种方法均提供原生实时窗口、三维追击轨迹与前向相机视角。
原工程文件没有改动。

## Scale-Aware ISB-NMPC（第三种方法）

已新增 `scale_aware_isb_nmpc`，默认方法仍为 `isb_nmpc`。窗口选择方法后点击“重启 / 应用参数”。
新方法使用现有四旋翼模型和 bearing 前端，增加像素检测框、四状态对数尺度 KF、光学 TTC 速度调度、
阶段及终端检测框软约束、最多 4 倍的动态居中代价。求解 20 Hz，积分 200 Hz；三个模块可分别关闭。
控制器只获得图像测量和自身状态，目标物理尺寸保留在传感器及离线评估层。

```bash
# 新方法窗口；ISB-NMPC、PNG 仍可从同一窗口切换
./run.sh gui --config configs/scale_aware.yaml
./run.sh gui --controller scale_aware_isb_nmpc

# 保存尺度诊断图、预测框、轨迹和离线回放
./run.sh run --config configs/scale_aware.yaml --motion hover --replay

# 九种运动，五组配对消融：原 ISB、TTC-only、Box-only、完整但固定权重、完整方法
./run.sh compare-scale --config configs/scale_aware.yaml --motions all --seeds 1 --no-plots

# 原截图的 10/2 m/s 高速八字，使用同一组参数比较
./run.sh compare-scale --config configs/isb_nmpc_figure_eight.yaml --motions figure_eight --no-plots

# 单独关闭动态视觉代价；全部关闭则直接使用原 ISB 后端
./run.sh run --controller scale_aware_isb_nmpc --set scale_aware.dynamic_cost_enabled=false
```

新求解器的生成产物已包含在项目中，首次使用只编译独立本地库并缓存到 `.cache/scale_aware/`，
无需运行时安装 ACADO。官方 102 个文件及原控制后端保持原样。
完整说明、公式、参数、源码位置及代码生成步骤见 [Scale-Aware 接入说明](docs/Scale-Aware-ISB-NMPC接入说明.md)。
验收结果见 [Scale-Aware 验收记录](docs/Scale-Aware-ISB-NMPC验收记录.md)。

这是可消融的研究原型；光学 TTC 对应光轴深度变化，软约束不保证完整可见性或拦截成功。
现有小样本实验没有证明新方法全面优于原 ISB。

关于速度受限时出现倒飞的现象，见[视觉 PNG 速度受限时倒飞问题分析](docs/视觉PNG速度受限时倒飞问题分析.md)，包含原控制律推导、截图对应数据核验和任务可达性证明。
关于“只用上一次数据是否能避免累计”，见[角度累计与逐次视线参考的简要分析](docs/视觉PNG角度累计与逐次视线参考的简要分析.md)。


## 新增 ISB-NMPC 与方法切换

**现在默认使用 ISB-NMPC。** 原视觉 PNG 的控制律、限幅和飞机模型均保留。
窗口上方“控制方法”可选择 `isb_nmpc`、`png` 或上述第三种方法，点击“重启 / 应用参数”切换。
两种方法共用原有目标、相机、观测时序和命中判据；ISB-NMPC 使用新增推力/角速度动力学，PNG 使用原速度模型。
因此结果是两套仿真方案的比较，不能把全部差异归因于控制算法。

```bash
# 默认新方法；也可以显式指定
./run.sh gui --controller isb_nmpc

# 切回原 PNG，原参数与原模型保持不变
./run.sh gui --controller png

# 无窗口运行及全运动批量测试
./run.sh run --controller isb_nmpc --motion constant_velocity --replay
./run.sh batch --controller isb_nmpc --out outputs/isb_test
./run.sh batch --controller png --out outputs/png_test

# 调整新方法期望接近速度，而不是实际总速度硬限
./run.sh gui --controller isb_nmpc --set isb_nmpc.intercept_speed=3.0

# 核对原 PNG 与 ROS launch 的一致性
./run.sh check-params --config configs/png.yaml
```

使用[作者官方源码](https://github.com/HOLYNOTBAD/ISB-NMPC)，固定提交
`77d0d8f70cfd1f167f607c6fbbb4ef08e725b534`；源码及许可证保存在 `third_party/isb_nmpc/`。
官方 ACADO 生成求解器、qpOASES 和 `So3MpcWrapper` 原样编译，控制层提供无 ROS 的纯视线接入。
首次选择新方法时自动构建本地库并缓存到 `.cache/isb_nmpc/`；需要 `g++`、OpenMP 和 Eigen3
（Ubuntu 软件包 `build-essential libeigen3-dev`），当前环境已构建验证。PNG 不加载此库。

新方法只读取相机视线和自身状态，不读取目标真值。使用官方纯视线分支的 16 m 名义距离，
目标速度假设为零；默认最大期望接近速度 3 m/s，求解 20 Hz，积分 200 Hz。
相机仍为原 30 FPS / 60 Hz 发布 / 40 Hz 观测更新，不新增检测网络或状态估计器。

为保持官方源码逻辑，求解周期配置为 `0.05 s`，与官方每次继承的预测节点步长一致，
避免原先 20 ms 执行／50 ms 预测节点导致速度状态推进快 2.5 倍。
当前相机的默认归一化视场裕量改为 `0.05`，优化垂直半视场约 ±18.6°；实际相机视场保持原值。
ISB 阶段文字改为“视觉跟踪中”，表示观测与控制正在运行，不承诺距离一定缩短。

复测截图中的 10/2 m/s 八字场景：

```bash
./run.sh gui --config configs/isb_nmpc_figure_eight.yaml --autoplay
```

已经打开的旧窗口需要将“求解周期”设为 `0.05`、“归一化视场裕量”设为 `0.05`，然后点击“重启 / 应用参数”；
重新启动程序会读取新默认值。历史实验配置继续保留原有数值，不自动改写。

新实验默认 `plant.model=auto`，随方法选择匹配模型。旧 YAML 缺少 `controller.method` 时按 PNG 读取，
避免改变历史实验；`--controller` 可显式覆盖并自动匹配模型，也提供 `configs/png.yaml` 和 `configs/isb_nmpc.yaml`。
保存的新实验快照包含所选方法和实际飞机模型。

结果保存方法、模型、官方提交号、推力、机体系角速度和求解状态。
ISB-NMPC 不适用的 PNG 速度指令及角度列在 CSV 中留空，对应速度跟踪指标在 JSON 中为 `null`。
求解恢复耗尽会记录 `failure_reason`，不会静默切换到 PNG。
详细接入、参数和结果说明见 [ISB-NMPC 接入说明](docs/ISB-NMPC接入说明.md)。

**以下“原 launch 一致性”“PNG 控制律”和 PNG 参数说明均针对原 PNG 路径；通用目标与相机说明仍适用于两种方法。**

## 打开实时窗口

```bash
cd /home/ake/SJTU/graduation-project/controller-numerical-sim
./run.sh
# 等同于
./run.sh gui

# 指定目标运动；打开后自动开始
./run.sh gui --motion circle --autoplay
```

窗口左侧是三维追击轨迹和相机视锥，右侧是前向相机。相机默认使用 `1080×1440`（宽×高），预览随窗口等比缩放。
相机中有随姿态转动的地平线、地面网格、按距离缩放的目标无人机、准确检测框和中心十字。
轨迹下方显示距离、速度、控制阶段和丢失消息计数。
参数区提供六个页签。字段随窗口宽度重新排布，空间不足时可在页签内滚动。
切换运动后，不用于该模式的目标参数会变灰。

- **开始/暂停/继续**：控制实时积分。空格也可切换，编辑参数时除外。
- **目标运动、观测模式**：选好后点击“重启 / 应用参数”。
- **速度**：只改变播放与积分相对墙上时钟的倍率，不改变控制周期和数值模型。
- **控制参数**：编辑后点击“重启 / 应用参数”；更改会在参数核对中标记。
- **恢复原 launch 参数**：重新读取控制器基准值，保留窗口中的目标运动和数值模型设置。
- **参数核对**：逐项查看原参数、当前参数和是否一致。
- **保存当前画面**：保存轨迹视图、原分辨率相机视图及组合预览。

窗口从起飞后的状态开始。每次重启形成独立 session，完成后保存数据和曲线；
关闭尚未完成的实验时保存部分轨迹、参数和当前画面。

`run.sh` 使用本目录 `.venv`，首次不存在时创建并安装依赖，并清除外部 `PYTHONPATH` 以避免 ROS 的 Python 包干扰。
当前环境已安装完成。原生窗口使用系统 Tkinter；当前系统已验证可用。

## 水平横向匀速/匀加速与可调速度

窗口中的 `constant_velocity` 和 `constant_acceleration` 都沿**垂直于初始两机连线的固定水平方向**运动。
设初始连线为 `r0=p_target0-p_self0`，运动单位方向为：

```text
n = [-r0_E, r0_N, 0] / sqrt(r0_N²+r0_E²)
匀速：  p(t) = p0 + n * speed * t
匀加速：p(t) = p0 + n * (speed*t + 0.5*accel*t²)
```

所以速度、加速度与初始连线点积为零，目标高度不变；两机初始高度不同时也成立。
方向在实验开始时计算一次，不随追击机当前位置变化。
默认初始连线水平投影沿 North，因此目标沿 East 方向水平横移。
若两机初始水平位置重合，任意水平方向都垂直于竖直连线，此时固定选择 East。

“目标运动”页签可调整 `target.speed`（初速度，m/s）和 `target.accel`（加速度，m/s²）。
两者都支持负号：负速度反向横移，反向加速度可使目标减速、停止后再反向。
匀速模式只使用 speed，匀加速模式同时使用 speed 和 accel；两者均不人为限速或加边界回复力。

“自身速度与加速度”页签提供：

- 自身总速度上限、垂直速度上限、速度增量。
- 水平/垂直**指令变化率**，对应原控制器的速度指令限幅。
- 一阶飞机模型的水平/垂直**实际加速度上限**，与指令变化率独立。
- 速度与偏航响应时间常数、自身 N/E/D 初速度、实验时限。

“播放倍率”只影响实验播放快慢，不改变这些物理参数或控制周期。
调整后点击“重启 / 应用参数”开始新的实验。
改控制器参数时会标记为相对原 launch 的实验覆盖；目标或数值模型参数变化不改变控制公式。

```bash
./run.sh gui --motion constant_acceleration \
  --set target.speed=1.5 --set target.accel=0.2 \
  --set controller.speed_cmd=5.0 \
  --set controller.max_accel_xy=4.0 --set plant.max_accel_xy=2.0
```

批量命令与窗口使用相同的横向运动定义，也可比较不同目标加速度：

```bash
./run.sh sweep --param target.accel --values 0 0.1 0.2 0.4 --motions constant_acceleration
```

完整结果摘要中保存实际初始目标速度、加速度和横向单位方向，便于核对几何关系。
为复现以前保存的三维矢量实验，命令行 `run` 保留显式的 `target.translation_frame=world_vector`；
没有方向字段但含 velocity/acceleration 的旧 YAML 也按原矢量定义读取。
实时窗口的匀速/匀加速实验始终采用上述横向定义。

## 与原 launch 一致的范围

新实验默认 `source.sync=true`，启动时读取：

1. `FPV-Intercept/install/uav_vision_png/share/uav_vision_png/launch/vision_png.launch.py`。
2. 该安装目录的 `config/params.yaml`；当前是指向源码 YAML 的符号链接。
3. `uav_vision_png/src/vision_png_control.cpp` 中的实际控制周期、导引周期、角度阈值和仰角限制。
4. `uav_ARD-MAV/config/params.yaml` 的检测消息发布率。
5. `~/PX4-Autopilot/Tools/simulation/gz/models/OakD-Lite/model.sdf` 和 `x500_depth/model.sdf` 的相机帧率、安装位置、近远裁剪面。

对应原命令 **没有额外 launch 覆盖** 的情况：

```bash
ros2 launch uav_vision_png vision_png.launch.py
```

如果 ROS 启动时指定了 `params_file:=...`，数值仿真也可指定同一个文件：

```bash
./run.sh gui --set source.params_file=/absolute/path/ros_params.yaml
```

如果 ROS 使用了 `speed_cmd:=4.0` 等命令行覆盖，应在数值仿真中显式使用同值，例如
`--set controller.speed_cmd=4.0`；核对报告以原 YAML 为基准，仍会将这种覆盖标记出来。

当前基准包括：`N_png=4`、`kv=kz=4`、`speed_cmd=3 m/s`、`d_gain=1 m/s`、
`k1_yaw=0.002`、`k2_yaw=0.0002`、`k_ey=0`；水平/垂直指令变化率 `3/0.6 m/s²`，
垂直速度上限 `1 m/s`，偏航率和变化率上限分别 `1 rad/s`、`1 rad/s²`。
原 launch 相机为 `1920×1080`、焦距 `1397.2 px`，待机 NED 高度为 `-6 m`，成功半径为 `0.8 m`。
数值仿真默认使用 `1080×1440`，继续从原配置读取焦距。参数核对会列出宽高差异。
复现原 launch 的分辨率可使用 `--set source.sync_camera_resolution=true`，或载入 `configs/png.yaml`。

**实际源码是控制 200 Hz、导引 40 Hz。** 原源码的“20 Hz”注释与实现不一致：
`timer_png_` 使用 `milliseconds(25)`。第一版独立仿真曾按注释设置为 20 Hz，现已纠正。

相机源帧率是 **30 FPS**，检测消息发布率是 **60 Hz**。
重复消息保留源帧时间戳，PNG 消费新源结果，不能因为同一图像被再次发布而重复更新 LOS。
丢失续飞/搜索使用原始 **30/90 条无效消息计数**，不再换算成近似秒数。
检测话题断流超过 `0.5 s` 时减速搜索，重捕获重新初始化 PNG。

`N_png` 与原节点一样保留，但原控制律实际使用 `kv`、`kz`，修改 `N_png` 不改变导引结果。
`record_csv`、`csv_path` 是原节点的记录设置，完整保存在来源快照中；
数值仿真输出写入自己的目录，不向原节点的 CSV 路径写数据。
起飞过程及悬停推力估计没有移植，`standby_altitude` 用来初始化起飞后的自身高度。

可单独检查所有控制参数、周期和相机设置：

```bash
./run.sh check-params --out outputs/launch_parity
```

生成 `parameter_audit.json`，正常默认配置结论为 `identical: true`。
存在显式实验覆盖时会逐项列出差异，命令返回非零状态。
每个实验还保存原文件路径和 SHA-256，用于识别采用的来源版本。

## 控制律保持什么行为

PNG 控制器只接收相机单位视线/像素中心误差和自身速度，不读取目标位置、距离、速度或加速度。
真值只由目标发生器、观测、显示和统计模块使用。

1. 首次由 LOS 初始化期望速度方向。
2. 处理角度 ±π 穿越；LOS 变化量相对上次更新值累计，超过 `0.02 rad` 才递推。
3. `theta_v += kv * delta_LOS_v`、`theta_z += kz * delta_LOS_z`，更新后的仰角限 ±45°。
4. 速度幅值为 `min(|v_self| + d_gain, speed_cmd)`。
5. 偏航为 `k1_yaw*ex + k2_yaw*(ex-last_ex)`，按原代码**不除以 dt**。
6. 保留垂直像素补偿及速度/偏航限制器；水平、垂直速度增量使用共同缩放比例。
7. 速度反馈、原始速度指令和偏航指令保留 C++ 的 float 精度边界，限制器内部为 double。

测试会直接提取并编译当前原工程的 `png_calculate()`、`handle_intercept()`，
加上原 `setpoint_limiter.hpp`，对 80 组连续输入与 Python 逐步比较，包含姿态、角度穿越和限幅。
这不是另外手写一份公式充当基准。

## 相机模型与准确检测

默认 `observer.mode=fov`：检测无噪声、无识别错误，但必须满足真实视场与相机前后裁剪范围。
投影使用原内参、相机朝向和安装位置，俯仰、横滚、偏航都会改变画面。
相机机体安装偏移由 SDF 的模型安装位姿加传感器位姿，转换成 FRD 坐标得到。
原模型对应 `[0.13233, 0, -0.26078] m`。

采样图像先在 30 FPS 时钟上产生，再由 60 Hz 消息流发布，40 Hz 导引定时器读取最新新鲜图像。
与原代码相同，像素是缓存的源图像值，LOS 补偿使用执行导引回调时的自身姿态。
所有回调在下一个积分 tick 分派，因此确定性调度分辨率是 `dt`，默认最多 5 ms。
原 ROS 执行器的调度抖动、传输延迟与推理时延未模拟。

`observer.mode=ideal` 可用于隔离导引律：不因目标出画而中断准确视线观测。
后半球没有物理针孔像素，这种模式会使用有限的大虚拟误差使偏航饱和；相机画面依然只显示物理视场。
对比真实相机条件时使用默认 `fov`。

相机画面是数值透视示意，不是 Gazebo 的图像渲染。
地面是 z=0 网格。原两种方法使用可调尺寸的简化四旋翼，绘图尺寸不参与导引。
Scale-Aware 路径使用同一投影几何生成并显示长方体或 billboard 检测框，允许噪声、量化、截断、丢帧及目标自转。
三种方法均未模拟遮挡、光照、畸变或检测网络。

## 九种目标运动

所有模式从同一个 `target.position` 出发，使用世界 NED 坐标：x North、y East、z Down。

- `hover`：悬停。只用目标中心时，原地自旋与悬停等效。
- `constant_velocity`：沿初始连线的水平垂线匀速平移，速度用 `target.speed` 调整。
- `constant_acceleration`：沿同一固定水平垂线匀加速，初速度/加速度用 `target.speed`、`target.accel` 调整。
- `circle`：水平圆周，位移 `[R*(cos(wt)-1), R*sin(wt), 0]`。
- `sinusoidal`：匀速平移叠加 East 方向 `A*sin(wt)` 位移。
- `zigzag`：匀速平移叠加交替侧向速度，转折处理想速度突变，用于压力测试。
- `figure_eight`：三维八字，位移 `[R*sin(wt), R/2*sin(2wt), H*sin(wt)]`。
- `helix`：圆周叠加恒定 `helix_climb_rate` 的 NED 垂直速度，负值上升。
- `random_walk`：固定时间间隔更新随机加速度，区间内解析积分，速度连续且水平速度限幅。

`target.velocity` 用于正弦、折线、随机运动，以及显式 world_vector 的旧实验；默认横向匀速/匀加速使用标量 speed/accel。
圆周/螺旋/八字使用幅值和角频率。
`omega` 单位 rad/s。随机轨迹固定种子且不随自身积分步长变化。
匀速/匀加速没有边界回复力和目标速度限制，避免破坏定义。
不模拟地面/障碍物碰撞，请选择适合的初始高度和运动时限。

## 批量实验与调参

```bash
# 无窗口运行，输出数据与诊断曲线
./run.sh run --motion constant_acceleration --replay

# 全部目标模式
./run.sh batch --replay

# 参数比较，其他条件不变
./run.sh sweep --param controller.kz --values 2 3 4 5 \
  --motions constant_velocity circle zigzag

# 多个随机种子
./run.sh batch --motions random_walk --seeds 1 2 3 4 5

# 同时改两项增益及初始条件
./run.sh gui --set controller.kv=3 --set controller.kz=3 \
  --set target.speed=1.5 --set target.accel=0.2
```

源同步开启时，`configs/default.yaml` 内的 ROS 对应项会从原文件读取。相机宽高默认取仿真配置。
调参请使用窗口输入框、`--set`，或新建只写覆盖项的 YAML 后通过 `--config` 传入。
优先级为：原 launch 参数 → 实验 YAML → `--set`。
`source.sync=false` 可以完全使用独立配置；没有来源快照时不会声称与原参数一致。

默认输出目录 `outputs/日期时间_命令/` 每次新建。
`--out outputs/my_experiment` 指定位置，同目录同名结果会覆盖。
旧的 `outputs/baseline` 是第一版 20 Hz 的结果；当前一致性实验见 `outputs/launch_matched`。

每个完成实验输出：

- `config.yaml`：实际完整参数及原文件快照；保存时关闭后续自动同步，保证复现实验时不受原文件后续修改影响。
- `parameter_audit.json`：与该原 launch 版本的逐项比较。
- `trace.csv`：200 Hz 轨迹、两机状态、指令、LOS、姿态、像素、阶段和丢失消息计数。
- `summary.json`：成功时间、最近距离、视场内时间占比、离轴角 RMS、速度响应误差、加速度等。
- `diagnostics.png`：轨迹及控制诊断图。
- `replay.html`：命令行加 `--replay` 后生成的俯视/侧视离线回放。

窗口 session 还包含 `camera_view.png`、`trajectory_view.png`、`window_preview.png`。
中途关闭的实验保存 `trace_partial.csv`，不伪造完成摘要。
批量/比较实验额外生成 `comparison.csv/json/png`；`--no-plots` 适合快速运行。

成功定义为进入 `hit_radius`，不模拟撞击。相邻积分点间用相对位置线段求球面进入事件，
避免跨过成功半径而漏判。这是线性子步近似，可用更小 `dt` 检查。
默认成功后停止，所以成功场景的最近距离通常为 0.8 m，重点比较时间、视场保持和控制平滑程度。
`stop_on_hit=false` 时成功后进入 DONE 并制动，继续记录到时限，不会继续执行拦截。
未成功时 `hit_time_s=null`。像素 RMS 只计算视场内时间，无入画时间则为 null。
`phase`：0 等待、1 追击、2 续飞、3 减速、4 搜索、5 DONE。

## 动力学范围（PNG 分支）

控制参数和原导引代码已对齐，**飞机动力学仍是一阶数值近似**：
`dv/dt=(v_cmd-v)/velocity_tau`，偏航率同理。物理加速度另行限幅，
与控制器的指令变化率限制是两组独立参数。
无饱和时对每段速度/位置解析积分，饱和时用等加速度近似。
`plant.model=ideal` 可以直接跟随速度指令，指令限制器仍然保留。

相机 roll/pitch 根据实际加速度估算，可用 `attitude_from_accel=false` 关闭。
没有完整姿态环、转子、电机、气动阻力、推力分配、解锁和起飞过程。
所以“控制器参数一致”不等于“与 PX4/Gazebo 飞行轨迹完全一致”；
内环时间常数仍需日志辨识，选定参数后应回到原仿真验证。

角度内部为 rad，显示为 deg。NED 高度显示取 `-z`。
原导引方位角为 `atan2(North,East)`，North 为 π/2；PX4 偏航为 `atan2(East,North)`，两者不同。
`dt` 可以减小以验证积分误差，控制周期仍保持原来的 0.005 s。
控制周期、导引周期和时限必须是 `dt` 的整数倍。

## 测试与文件分工

```bash
env -u PYTHONPATH .venv/bin/python -m unittest discover -s tests -v
```

覆盖原 C++ 对照、launch 参数、真实定时器、帧时间戳去重、消息丢失计数、断流超时、
相机投影、GUI/批量一致性、解析轨迹、限幅、数值积分、步长收敛和随机可复现。
另覆盖尺度解析输入、旋转干扰、丢帧、终端软约束、松弛状态、动态权重上限、独立实例、消融及原后端严格回归。
C++ 对照使用本机 g++ 与 Eigen，不连接 ROS 或运行中的飞机。

`ros_source.py` 读取并核对来源，`controller.py` 控制律，`engine.py` 共享的增量闭环，
`geometry.py` 观测，`plant.py` 动力学，`targets.py` 目标，`live.py` 窗口，
`rendering.py` 相机/三维绘图，`plotting.py` 诊断图。
依赖为 NumPy、Matplotlib、PyYAML、Pillow 和系统 Tkinter。

## SVPN-TTC（第四种方法）

第四种独立方法：球面视线比例导引 + 光学 TTC 自适应 + 检测框完整可见性预测。
不替换 PNG、ISB-NMPC 或 Scale-Aware ISB-NMPC。

```bash
# 单次实验
./run.sh run --config configs/svpn_ttc.yaml --replay

# 实时窗口
./run.sh gui --config configs/svpn_ttc.yaml

# 显式选择方法
./run.sh run --controller svpn_ttc --motion constant_velocity --replay

# 多种目标运动批量测试
./run.sh batch --controller svpn_ttc --motions hover constant_velocity circle figure_eight --no-plots
```

控制器输入只有检测框中心反投影得到的相机视线、检测框宽高/置信度/截断标志/时间戳，以及本机姿态。
不读取目标距离、目标速度、目标物理尺寸或本机速度。名义闭合速度来自配置的前向巡航速度模型，
因此对目标径向运动有明确的可观测性假设。仿真使用独立的带线性阻尼四旋翼分支；具体推导、
参数含义、局限和验收方法见 `docs/SVPN-TTC理论推导与仿真方案.md`。
