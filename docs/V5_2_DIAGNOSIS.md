# V5.2 问题诊断：为什么 V5.1 BC 在 Gym 好、在 SITL 差

> 说明：文中的 `results/` 路径为 V5.2/V5.1 交付证据位置，主仓库当前未包含
> `results/` 目录；需要时从对应工作区复制，或按验证文档重新生成。

> 结论先行：**V5.1 的相机-机体旋转矩阵存在 90° 滚转错误**。Gym 的目标投影和
> 特征/教师使用同一个错误矩阵，因此训练与测试自洽，91.5% 的 Gym 成绩没有验证
> 相机几何；SITL 的真实相机输出是正立竖图，而 V5.1 RL 节点用滚转矩阵反算 LOS，
> 导致 bbox 特征与 LOS/yaw 误差互相矛盾，yaw 跟踪错误、目标出视场。除此之外，
> 动作接口（yaw rate vs 期望 yaw）、策略频率（30 Hz vs 训练 20 Hz）、丢失计数单位、
> 目标框尺度/高度分布与 SITL 不一致、checkpoint 选择 bug 共同放大了问题。

本页记录证据、控制变量实验与 V5.2 的对应修复。原始运行日志在
`results/legacy_v5_1/`，V5.2 的 SITL 复现实验在 `results/v5_2_sitl_run*/`。

---

## 1. V5.1 现象

### 1.1 Gym 测试

`results/legacy_v5_1/v5_dagger3_test_seed950000/summary.json`：

| 指标 | V5.1 BC |
|---|---:|
| Mixed episodes | 200 |
| Hit rate | 91.5% |
| FOV Lost | 8.5% |
| Mean min distance | 0.830 m |
| Visible rate | 91.18% |
| TTC valid rate | 59.15% |

训练/测试集 seed 不重叠，Python 侧的数据、评估逻辑基本自洽；问题不在“Gym 分数
造假”，而在 **Gym 本身模拟的相机/目标环境与 SITL 不一致**。

### 1.2 SITL 失败

`results/legacy_v5_1/logs_20261217_000420/`（2026-12-17 00:04 运行）：

- 对象：`roc_fpv` 拦截机 + 悬停目标（目标 setpoint 为 local NED `(5,5,−10)`，
  即相对拦截机约 25 m、上方约 4.5 m、视场左缘约 11°）；
- 目标从检测到丢失约 1.3–2 s；FOV risk 由 0.52 升到 1.0；
- 拦截机最小 GPS 距离约 16.46 m 后持续 TRACK_LOST，未命中；
- 日志显示策略 `policy_hz=30.0`，输出字段为 `yaw_rate`；
- 日志同时有 ARD-MAV `ROI homography failed` 与短时丢失，但目标丢失开始于
  目标离开视场之后；同场景 SVPN 基线在相同目标布置下可以命中（见 §5）。

---

## 2. 主因：相机-机体 90° 滚转错误

### 2.1 真实相机是正立的

`docs/roc_fpv/validation.md` 与 `scripts/check_sitl_camera.py` 的方向标记验证：

- 原始 1440×1080 横图经 `rotate_sitl_camera` **顺时针 90°** 得到 1080×1440 竖图；
- 存档 `camera_rotation.png`：红色（世界左侧）在图像左侧，绿色（世界右侧）在
  图像右侧，地平线水平；`camera.json` 记录红/绿竖图中心约 `(325.9,546.9)`、
  `(754.3,547.0)`，宽高均正确；
- 因此输出竖图是**正立**的：图像右 = 机体右，图像下 = 机体下，光轴向前。

正立光学系到机体 FRD 的标准矩阵为：

\[
R_{C\to B}=
\begin{bmatrix}
0&0&1\\
1&0&0\\
0&1&0
\end{bmatrix}.
\]

独立 `uav_vision_svpn_ttc` 包使用的正是该矩阵；这也是 2026-12-14 16:19 SVPN SITL
成功运行（27.9 m → 0.686 m，命中）所用的矩阵。

### 2.2 V5.1 用错了矩阵

V5.1 的以下位置全部使用滚转矩阵
`[[0,0,1],[0,1,0],[-1,0,0]]`：

- `guidance_rl/geometry.py`（`R_C2B`）；
- `guidance_rl/export.py`（ONNX metadata）；
- `src/uav_rl_guidance/include/uav_rl_guidance/svpn_ttc_controller.hpp`（`cameraToBody`）；
- `guidance_rl/tests/test_core.py`（甚至把“图像右→机体上”写成断言）；
- V5.1/V5.2-rolled 采集数据、checkpoint 与 ONNX。

滚转矩阵的几何后果：

| 真实方向 | V5.1 训练/部署矩阵解释为 |
|---|---|
| 目标在机体右（图像右） | 机体上（-z）；yaw 误差≈0，横向误差被当成纵向误差 |
| 目标在机体上（图像上） | 机体左（-y）；yaw 误差由俯仰误差驱动 |
| 目标在机体下（图像下） | 机体右（+y） |

### 2.3 Gym 自洽，所以测试暴露不了

Gym 同时用错误的 `R_C2B` 做两件事：

1. 目标投影 `project_to_pixel`：把“目标在右”渲染成“图像下方”；
2. 特征/教师反投影：把“图像下方”再反算回“目标在右”。

因此在 Gym 内，Actor 学到的映射是“图像下方偏移 → yaw 右转”；但在 SITL 中：
图像右侧偏移才是“目标在右”，而 C++ 用滚转矩阵把图像右解释为机体上。Actor
面对的 bbox 特征与 LOS/yaw 特征互相矛盾，学到的 yaw 关联失效。SITL 日志中
actor 的 yaw 命令与真实目标方位/俯仰的相关性也支持这一点：yaw 命令更强地跟随
错误矩阵下的“俯仰误差”，而不是真实方位误差。

### 2.4 控制变量探针

把**同一个 V5.2-rolled BC checkpoint**（在滚转几何下训练）放到**仅修正
`R_C2B` 为正立矩阵**的 Gym 中评估（`results/v5_2_diagnostics/`）：

| 评估集 | 几何 | Hit | FOV Lost | Visible | Mean min dist |
|---|---|---:|---:|---:|---:|
| V5.2-rolled BC, mixed 200（全量） | 滚转（原训练） | 90.5% | 9.5% | 90.5% | 0.835 m |
| V5.2-rolled BC, mixed 100（探针） | **正立（修正）** | **41.0%** | **57.0%** | 51.0% | 2.113 m |
| SVPN teacher, mixed 200（滚转）/ mixed 100（正立） | 滚转 / 正立 | 91.0% / 90.0% | 9.0% / 10.0% | 90.8% / 89.3% | 0.840 / 0.873 m |

- BC 在正立几何下 220 个配对 episode 中 **118 个 hit→fov_lost、2 个 hit→ground**；
- Teacher/student 动作 L2 从 0.052 增到 0.319（6.1×）；首次动作偏离中位步从 84.5
  降到 2.0；
- 首步配对诊断：初始物理状态相同，只有相机系特征显著变化（bbox cx/cy 差
  0.422/0.365、FOV margin 差 0.297/0.227、FOV risk 差 0.218），LOS/TTC/速度/
  yaw 误差差 ≤0.0013；但 BC 动作变化远大于 Teacher 动作变化；
- SVPN Teacher 自己在两种几何下由同一投影/反投影，性能基本不变。

这组实验直接把“相机滚转”与 BC 失效绑定在一起。

---

## 3. 次要原因与放大因素

### 3.1 动作语义：yaw rate 与当前期望 yaw 接口不一致

- V5.1 RL Actor 第 4 维学习 yaw rate，节点发布 `msg.yawspeed`，`msg.yaw=NaN`；
- 当前 SVPN-TTC 与目标接口已经是期望 yaw 角（`msg.yaw=yaw_ref`，`yawspeed=NaN`）；
- V5.1 训练环境与 RL 节点内部都自洽于 yaw rate，因此 Gym 结果是“yaw-rate 策略”
  的成绩，不是“yaw 参考策略”的成绩；
- 在 SITL 中通过 yaw-rate 积分跟踪目标，对大幅/快速偏转的响应依赖积分与限幅，
  不如直接给绝对 yaw 参考；且与系统其他部分的接口语义不统一。

V5.2 将 RL 动作统一为“NED 加速度 + 相对 yaw 参考偏差”，部署端还原为绝对
`yaw_ref`，与 SVPN-TTC 及 PX4 `TrajectorySetpoint.yaw` 完全对齐。

### 3.2 策略频率：训练 20 Hz，SITL 实测 30 Hz

- Gym：`dynamics.dt=0.05`（20 Hz），动作保持 10 个 5 ms 子步；
- V5.1 SITL 日志：`policy_hz=30.0`（且配置源码/安装参数为 50 Hz，说明运行时还
  被覆盖），`[INFER] rate=30.0Hz`；
- GRU 的观测时序、动作节奏与训练不同；固定动作保持时间改变，yaw/加速度响应
  与训练分布错位；
- V5.2 节点强制 `policy_update_hz` 在 19.5–20.5 Hz，默认 20 Hz；`control_hz=200`；
  启动日志打印 `policy_hz=20.0 control_hz=200.0`。

### 3.3 丢失状态机计数单位

- V5.1 C++ 在 `detectionCallback` 中按 60 Hz ARD-MAV 消息累加 `lost_frames_`；
  `coast_thresh=30`/`lost_thresh=90` 实际约 0.5 s/1.5 s 就触发；
- Gym 按 20 Hz 策略帧计数：coast 30 帧 = 1.5 s、lost 90 帧 = 4.5 s；
- V5.1 SITL 中目标一旦丢失很快进入制动/搜索，与训练行为不一致；
- V5.2 将丢失计数移至 20 Hz guidance 循环，按策略帧累加；独立 SVPN 节点同样对齐；
  同时默认 `repeat_latest_observation=false`，避免训练中不存在的陈旧重复观测。

### 3.4 训练目标分布与 SITL 不一致（重要）

V5.1 Gym 与 SITL 2026-12-17 运行的目标几何有明显差异：

| 项目 | V5.1 Gym | SITL 失败 run |
|---|---|---|
| 目标框在 25 m 处尺度 | 约 21×34 px（0.30×0.50 m，**高>宽**） | 约 49–60×29–40 px（**宽>高**，aspect≈1.7） |
| 目标高度 | 约低于无人机 1 m | 约高于无人机 4–4.5 m（+10–11° 仰角） |
| 初始方位 | ±14.3° | 相对机头约 −11°（图像左缘） |
| 目标行为 | 移动目标/悬停逃逸 | 悬停 |

这些差异使 FOV margin/risk、bbox log-area/aspect、TTC 与 LOS 垂直分量分布不同。
V5.2 按 SITL 日志标定（0.75×0.45 m 目标、相对高度 −1.5…+4.5 m、方位 ±0.28 rad），
重新采集数据并重训（见 [架构](V5_2_ARCHITECTURE.md) §3.4/§9）。

> 证据：V5.2 第一版“只修相机、不标定目标”的模型（scratch-long）在 SITL 中已能
> 稳定跟踪、FOV risk 保持 0.15–0.34、从 25.8 m 接近到 **1.46 m**，但最终过冲
> 未命中；标定目标分布后的 B2 模型在同场景 **0.718 m 命中**。说明相机修复解决
> “跟不住/丢失”，目标分布标定解决“最后一段过冲/脱靶”。

### 3.5 Checkpoint 选择 bug

V5.1 `bc_policy_v5_dagger3.metrics.csv`（V5.2 副本在 `checkpoints/legacy_v5_1/`）：

| epoch | val_loss |
|---:|---:|
| 2（实际发布） | 0.00067060 |
| 8（最低） | 0.00063379 |
| 9 | 0.00063612 |
| 10（last） | 0.00064376 |

`min_delta=5e-5` 使 epoch 8 的改善（3.7e-5）不足以更新 best，最终发布 epoch 2。
V5.2 将 `min_delta` 设为 `1e-6`，并增加独立 selection seed 闭环选择；B2/B3/C
的对比证明“val loss 更低”不等于“闭环更好”，最终 B2 的 val 0.000814 并非最低，
但 selection 90% 最优。

### 3.6 异步推理与参考 yaw

V5.2 之前的异步链路存在：

- 相对 yaw 动作在推理完成时用最新 yaw 解码的风险（V5.2 在 job/result 中携带
  观测时刻 `reference_yaw` 修复）；
- 结果年龄按“排队 + 推理”两段 0.15 s 检查，最坏可达 0.30 s（V5.2 改为从观测
  提交时刻起算总年龄 ≤0.15 s）。

### 3.7 ARD-MAV 跟踪失锁

SITL 日志中 ARD-MAV 出现多次 `ROI homography failed; velocity prediction only`，
并在目标出画后丢失/重捕获。相同警告在 2026-12-14 SVPN 成功运行中也出现过
（`lost=0` 期间），因此它是**独立视觉/跟踪鲁棒性问题**，不是 V5.1 BC 失败的主因，
但会在目标边缘/遮挡时放大失效。V5.2 保留 ARD-MAV，不声称 RL 能修复检测器失锁；
这部分需要单独验证（目标框质量、homography、重捕获策略）。

---

## 4. 为什么“训练测试效果好”不能证明可以上 SITL

1. **Gym 的相机几何与 SITL 不同**（主因）：Gym 自洽，所以测试无法发现；
2. **Gym 的检测/跟踪模型是简化的**：真实 ARD-MAV 有 ROI 跟踪、homography、
   Kalman 预测、检测丢失与重捕获；
3. **Gym 的动力学是点质量一阶模型**：真实 PX4 有姿态/角速率内环、气动、延迟、
   风扰；
4. **Gym 的目标分布来自 V5.1 假设**：真实目标尺寸/高度/初始方位不同；
5. **训练/部署频率与状态机时序不一致**：30 Hz、丢失计数、异步年龄；
6. **离线动作误差小 ≠ 闭环稳定**：BC 的分布偏移在闭环中累积。

---

## 5. V5.2 的修复与验证

| 问题 | V5.2 修复 | 验证 |
|---|---|---|
| 相机 90° 滚转 | Python/C++/ONNX/数据/测试统一正立 `R_C2B`，`feature_version=5`，schema 8 存 `camera_to_body` | 几何单测、C++ 相机测试、ONNX metadata 检查、探针实验 |
| yaw-rate 接口 | 动作 2：NED 加速度 + 相对 yaw 参考；PX4 `yaw=yaw_ref`、`yawspeed=NaN` | 动作单测、ONNX parity、SITL setpoint 记录（4585 条全部 yaw 有限/yawspeed NaN） |
| 30 Hz vs 20 Hz | 节点强制 20 Hz（19.5–20.5）；control 200 Hz | SITL 启动/推理日志 `policy_hz=20.0` |
| 丢失计数单位 | 20 Hz 策略帧；coast 1.5 s、lost 4.5 s；独立 SVPN 节点同步 | C++ 审计测量（brake ~1.5 s、TRACK_LOST ~4.5 s）；静态契约测试 |
| 目标分布 | 0.75×0.45 m、相对高度 −1.5…+4.5 m、方位 ±0.28 rad | 采集 1800+200 集并重训；SITL 目标框实测匹配 |
| 异步 yaw/年龄 | 观测时刻 yaw 快照；总年龄 ≤0.15 s；默认不重复旧观测 | C++ 审计与代码检查；SITL 运行 |
| Checkpoint 选择 | `min_delta=1e-6`；selection seed 独立选择 | metrics + selection 表；B2 选中 |
| 数据集混用 | schema 8 + feature 5 + action 2；旧数据/ONNX 拒绝 | pytest + C++ metadata 拒绝测试 |

### 5.1 SITL 复现（目标场景与 V5.1 失败 run 相同）

目标 hover `(5,5,−10)`，拦截机起飞高度 6 m；2026-12-17 22:40–22:46：

| 制导 | 最小距离 | 结果 | 说明 |
|---|---:|---|---|
| V5.1 BC（滚转几何、30 Hz、yaw rate） | 16.46 m | 未命中/TRACK_LOST | 目标出视场后丢失 |
| V5.2 B0（修相机、未标定目标） | 1.46 m | 未命中（过冲） | FOV 跟踪正常，最后一段过冲 |
| V5.2 SVPN-TTC（同场景） | 0.632 m | 命中 | 场景可行性对照 |
| **V5.2 B2（最终，修相机+标定，run3）** | 0.718 m | **命中** | 稳定跟踪并命中；20 Hz CPU 推理 avg 0.183 ms / p95 0.367 ms |
| **V5.2 最终代码/ONNX 复测（run4）** | **0.717 m** | **命中** | 最终二进制 + audit 修复 + 最终 ONNX；6511 条 setpoint 全部 yaw 有限/yawspeed NaN |

### 5.2 边界与未验证项

- 以上是 Gazebo/PX4 SITL，不是实飞；
- 真机相机（`hikrobot_camera`）当前 frame/旋转/CameraInfo 与 V5.2 严格契约不一致，
  实机接入前必须适配和标定；
- SITL 只复现了一个目标场景（悬停、高位、视场边缘）；移动目标、风扰、检测丢失
  和长时间飞行仍需要更多测试；
- ARD-MAV 的 homography/跟踪失锁未在 V5.2 中修改；
- 不能把本页的因果证据扩展为“所有 SITL 失败都由相机几何造成”；它是最主要、
  可复现、可解释的原因，但目标分布、频率、状态机与检测器均有贡献。
