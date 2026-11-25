# ISB-NMPC 接入说明

## 来源与保留的官方实现

- 官方项目：https://github.com/HOLYNOTBAD/ISB-NMPC
- 论文：https://arxiv.org/abs/2610.34789
- 固定提交：`77d0d8f70cfd1f167f607c6fbbb4ef08e725b534`。
- `third_party/isb_nmpc/UPSTREAM.json` 保存每个上游文件的 SHA-256；所收录的上游文件均未修改。
- `LICENSE`、`THIRD_PARTY.md` 和 qpOASES 自带许可证随源码保存。衍生的本地 C++ 接口注明 GPL-3.0-only 及源码来源。

直接编译官方 `acado_solver.c`、`acado_integrator.c`、辅助函数、qpOASES 和 `so3_mpc_wrapper.cpp`。
`simulator/native/ros/ros.h` 仅替代该数值包装器的日志宏，不提供 ROS 节点或通信。
`simulator/native/isb_bridge.cpp` 按官方控制器提取纯视线状态构造、热启动、横滚输出保护及失败重试逻辑。
原官方控制器、模型生成器与配置也收录在上游快照中，便于逐项核对。

求解器维度保持官方生成版本：18 状态、7 优化输入、26 在线参数、10 个预测区间，每区间 0.05 s。
7 个优化输入中，实际执行前 4 项：单位质量推力和三轴机体角速度；其余为接近速度变化率和两项视场松弛变量。

## 与现有仿真的边界

默认 `controller.method=isb_nmpc`、`plant.model=auto`。自动模型匹配如下：

- `isb_nmpc` → `quadrotor`：执行官方推力／角速度动力学。
- `png` → `first_order`：原有速度／偏航率响应模型；PNG 仍可显式选择原 `ideal` 模型。

不把 ISB 的推力转换成速度指令，也不将 PNG 自动改成推力控制。
不同命令类型与飞机模型组合会在配置校验时拒绝。
目标发生器、相机投影、源图像时间戳、消息计数、观测更新频率、命中半径及连续段命中判定共用原有定义。
两套模型的结果可并列测试，但不构成同一动力学下的纯控制器优劣证明。

新动力学内部为官方 ENU/FLU 坐标，积分状态为位置、四元数和速度；模拟器界面仍输出 NED/FRD。
使用 RK4 积分并归一化四元数；重力 `9.8066 m/s²` 与官方预测模型相同。
机体角速度直接执行，属于官方模型假设的理想角速度内环，没有新增电机、转动惯量或力矩模型。
原 PNG 的重力近似、速度模型和 float 精度边界未改动。

控制周期相互独立：

- 物理积分及非拦截恢复更新：默认 200 Hz。
- 原相机：30 FPS；结果消息发布：60 Hz；新鲜观测更新：40 Hz。
- ISB 优化求解：20 Hz；两次求解之间保持实际推力／角速度指令。
- 官方预测节点间隔：0.05 s；当前求解周期配置为同样的 0.05 s。

官方控制层直接继承第一个预测节点的接近速度状态。为不改写这段源码逻辑，
本项目通过配置将执行周期与该 50 ms 节点对齐；这样 `max_delta_intercept_speed=1.3` 对应的状态推进约为 1.3 m/s²，
消除以前 20 ms 执行却继承 50 ms 状态带来的 2.5 倍差异。积分、相机和观测更新周期均不变。
历史配置中的 0.02 s 仍可按原值复现旧实验；当前修复配置和预设采用 0.05 s。

两种控制器均不接收目标真值。ISB 接口只有自身四元数、自身速度和相机单位视线。
官方纯视线分支每次以 `nominal_target_range=16 m` 构造距离状态，预测目标速度设为零；
该名义距离不是仿真实际距离的测量。当前没有移植 DC-S2EKF、检测网络或额外目标运动估计器。
图像之间只补偿自身姿态变化，不凭空添加目标运动信息。

## 参数与恢复行为

新参数位于 `isb_nmpc` 节。权重、推力和角速度限制取自官方
`isb_nmpc_sim_outdoor_20ms_0degree.yaml`，最大期望接近速度改为 3 m/s；
执行周期及相机裕量在本地实验配置中适配，官方和本地数值控制代码均未改动。
终端项、权重映射等遵循该提交实际执行的代码；不会因 YAML 中存在未生效的字段而自行改变控制公式。

`intercept_speed` 是优化接近速度状态的最大参考，**不是飞机实际总速度硬限**；
原 `controller.speed_cmd` 只在 PNG 中生效。ISB 窗口中相关 PNG 参数变灰。

相机内外参沿用当前模拟器。当前默认 `image_bound_margin=0.05` 从归一化图像半宽高直接扣除，
对应垂直优化半视场约 ±18.6°，保留约 87% 的垂直归一化半视场。
原来直接沿用的 0.35 会将优化器垂直半视场压到 ±2.09°，使居中代价过强；
本次只调整参数，不改动官方归一化公式、优化权重、目标函数、约束或实际相机检测规则。
可以在 ISB 参数页调整裕量，值必须小于图像归一化半宽高。

正常拦截时执行官方输出及横滚保护。失观时沿用原消息计数和阶段转换：
短暂续飞 → 30 条无效消息后制动 → 90 条后偏航搜索；断流超过 0.5 s 进入搜索。
这些非拦截阶段使用仅依赖自身状态的几何速度恢复环，将续飞、零速度及偏航搜索意图变成推力／角速度；
其速度响应、姿态响应和加速度参数沿用 `plant` 页现有设置，并在窗口标注为恢复参数。
恢复参数不对正常 NMPC 拦截施加原速度模型的加速度硬限。
重捕获、重启或切换实验会清空 NMPC 热启动。

官方求解失败处理顺序保留：最多 5 次复用上一次有效指令及热启动，然后最多 5 次悬停推力／零角速度恢复；
没有历史有效解的冷启动失败直接进入零角速度恢复。恢复耗尽即结束本次实验并记录失败，绝不自动换成 PNG。
不同实例独立保存 ACADO 工作区，并串行访问上游全局缓冲区，避免窗口切换或交错仿真污染状态。

## 使用与结果字段

```bash
./run.sh gui                         # 默认 ISB-NMPC
./run.sh gui --controller png        # 原 PNG 与原模型
./run.sh gui --config configs/isb_nmpc_figure_eight.yaml --autoplay  # 截图 10/2 m/s 八字场景修复预设
./run.sh run --controller isb_nmpc --replay
./run.sh batch --controller isb_nmpc --out outputs/isb_batch
./run.sh batch --controller png --out outputs/png_batch
./run.sh sweep --controller isb_nmpc --param isb_nmpc.intercept_speed --values 2 3 4
./run.sh check-params --controller png
```

首次 ISB 运行构建本地库，需要 g++、OpenMP 和 Eigen3；构建日志与按源内容区分的缓存位于 `.cache/isb_nmpc/`。
运行时无需 ROS、PX4、Gazebo、ACADO 工具包或网络下载。原 PNG 路径不加载本地库。

旧 YAML 若缺少 `controller.method` 则继续按 PNG 读取，包括原 `configs/ideal_plant.yaml`。
新配置须显式写入方法，或使用 `--controller`；该命令行参数自动选择匹配模型，除非同时显式指定 `plant.model`。
控制器窗口选择在“重启 / 应用参数”时生效。
“恢复原 launch 参数”仅恢复原 PNG 的参数值，保留所选方法、新方法参数和模型设置。
已经打开的旧窗口需手动将求解周期与视场裕量都设为 0.05 后重启实验；新默认值在重新启动程序时读取。
ISB 的有效观测阶段显示“视觉跟踪中”，不再把“目标有效”直接描述成“正常追击”。

通用 CSV 轨迹字段保留原含义。ISB 不适用的 `cmd_*`、`raw_*`、`cmd_elevation`、`cmd_azimuth`、`yaw_cmd` 留空，
Python 内部为 NaN；这些空值不代表仿真数值失败。JSON 的 `velocity_tracking_rms_mps` 为 null。
ISB 追加记录：

- `thrust_mps2`：实际执行的单位质量推力。
- `bodyrate_x_radps`、`bodyrate_y_radps`、`bodyrate_z_radps`：实际 FRD 机体系角速度指令。
- `solver_status`：-2 尚未求解、0 正常、1 复用有效指令、2 零角速度恢复、3 恢复耗尽。
- `solver_feedback_status`、`solver_preparation_ok`、`solver_kkt`：上一次实际求解的官方诊断值。
- `solver_solve_ms`：上一次求解的墙钟耗时，不参与物理仿真或可复现性比较。
- `scheduled_closing_speed_mps`、`optimized_closing_speed_mps`：官方速度参考和优化状态。

两次求解之间，求解诊断沿用上一次值；非拦截阶段由 `phase` 区分。
`phase=6` 表示求解恢复耗尽；`summary.json` 的 `failure_reason` 给出原因。
摘要另存方法、实际模型、上游提交、纯视线条件及期望最大接近速度；新实验快照明确保存实际模型和方法。
所有真实位置、速度与距离日志只供显示和评估，未反馈给控制器。

## 验证

```bash
.venv/bin/python -m unittest discover -s tests -v
```

原 40 项测试仍使用显式 PNG 配置，包含对原 C++ 控制律和限制器的逐步对照。
另外对修改前后的默认 PNG 完整轨迹进行核验，60,606 个数值逐项完全一致。
新增测试覆盖上游文件校验、直接调用官方数值包装器及编译原版输出函数的对照、动力学与坐标转换、
控制器重置、交错实例隔离、九种运动、丢失与断流、失败恢复、旧配置、结果导出、回放和真实 Tk 窗口切换。

本次新增速度状态推进与执行时间一致的检查，以及 10/2 m/s 八字目标丢失、重捕获后成功拦截的回归检查。
截图修复预设在保持名义距离 16 m、命中半径 0.8 m 和目标运动不变时，约 15.25 s 成功拦截。
本次验证结果保存在 `outputs/isb_nmpc_camera_fix/`；之前的 `outputs/isb_nmpc_validation/` 保留旧配置实验数据。
这些是固定场景和 seed=42 的功能验证，不声称复现论文的统计成功率。
