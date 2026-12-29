# FPV-Intercept V5.2 强化学习架构与控制逻辑

> 说明：主仓库当前包含 V5.2 代码、配置、模型与文档；`data/`、`results/` 为可选
> 的大体积训练/实验产物，当前未纳入。文中这些路径表示复现时生成或交付证据的位置。

> 版本：V5.2（2026-12-17）  
> 适用范围：保留 `uav_ard_mav` 检测/跟踪与 PX4 Offboard 链路，仅将拦截制导决策替换为
> SVPN-TTC 条件化的 GRU 策略。  
> 对应契约：`feature_version=5`、`dataset_schema_version=8`、
> `action_contract_version=2`、`recurrent_reset_contract_version=2`。  
> 相关文档： [问题诊断](V5_2_DIAGNOSIS.md) · [数据与训练](V5_2_TRAINING.md) ·
> [部署](V5_2_DEPLOYMENT.md) · [验证记录](V5_2_VALIDATION.md)。

本文说明 V5.2 的**系统边界、观测/动作语义、SVPN-TTC 教师、网络结构、仿真环境、
数据与训练流程、部署运行时**，并解释 V5.1 BC “Gym 测试好、SITL 实际差”的原因与
V5.2 的修复方式。数学符号与代码实现一一对应，代码位置见文末文件地图。

---

## 1. 目标与系统边界

### 1.1 目标

在保持原有 `uav_ard_mav` 视觉检测/跟踪、ROS 2 通信、PX4 Offboard 与底层飞控
不变的前提下，用可离线训练、可导出 ONNX 的循环策略（GRU Actor）替代拦截阶段的
SVPN-TTC 制导决策。SVPN-TTC 继续承担：

1. BC / DAgger 的专家标签来源；
2. 同条件闭环性能基线；
3. 推理异常或超时时的 watchdog fallback；
4. 可解释性与回归对照。

### 1.2 边界

- **替换范围**：仅 `INTERCEPT` 阶段的制导输出。`TAKE_OFF`、`SEARCHING`、
  `TRACK_LOST`、`DONE` 状态机逻辑仍由 C++ 节点负责。
- **不替换**：`uav_ard_mav` 检测/跟踪网络、相机驱动、PX4 内环（姿态/角速率/推力）、
  电机分配、Offboard 通信。
- **输入**：ROS 2 中的目标框、CameraInfo、PX4 里程计/速度/姿态与目标 GPS
  （GPS 仅用于统计和命中判定，不进入 Actor 输入）。
- **输出**：NED 期望加速度 `[a_N, a_E, a_D]` 与绝对期望航向 `yaw_ref`，
  经限幅/滤波后写入 PX4 `TrajectorySetpoint`。
- **不把仿真真值输入 Actor**：目标真实位置、真实速度、相对距离等 9-D 特权状态
  只进入训练期 Critic。

### 1.3 数据流

```text
ROC FPV Camera (1080x1440 竖屏, roc_fpv_camera_optical)
        │  /camera/image + /camera/camera_info
        ▼
uav_ard_mav ── /camera_detect_result (RectMsg)
        │
        ├── CameraInfo：内参 / 分辨率 / frame 校验
        ├── PX4 VehicleOdometry / VehicleLocalPosition：姿态、速度、位置
        │
        ▼
uav_rl_guidance（C++，20 Hz 观测/推理 + 200 Hz 控制）
        │
        ├── 观测构造：26-D feature_version=5
        │      ├── 目标框/可见性/归一化 FOV margin/risk
        │      ├── LOS(NED) / LOS 角速度 / 自机速度 / yaw 误差
        │      └── 上一时刻加速度动作
        │
        ├── Actor（ONNX GRU 128，输出 4-D tanh；动作契约 2）
        │      ├── a_N, a_E, a_D = normalized * [4.5, 4.5, 2.0] m/s²
        │      └── Δψ = action[3] * π；yaw_ref = wrap(ψ_obs + Δψ)
        │
        ├── SVPN-TTC Teacher（fallback / baseline，同一动作语义）
        │      └── 加速度 + yaw_ref（与 RL 相同接口）
        │
        ├── 加速度/加加速度限幅 + yaw 参考一阶滤波/速率限幅
        │
        └── PX4 TrajectorySetpoint
               acceleration = [a_N, a_E, a_D] (NED m/s²)
               yaw          = yaw_ref (rad)
               yawspeed     = NaN
```

### 1.4 与参考 RL 分支的关系

参考工程 `End2End-FPVIntercept` 的 RL 分支采用“感知冻结、决策学习”：
bbox / LOS 结构化特征 → GRU Actor → BC 初始化 → PPO，Critic 使用特权状态。
V5.2 沿用这一路线和 GRU/BC/DAgger/PPO 的训练组织方式，但没有复用其 PNG 专属的
15-D 观测与 PNG 角度前置动作接口；V5.2 以本工程 SVPN-TTC 的 TTC/FOV/NED 特征和
加速度 + 期望 yaw 接口为基线。

---

## 2. 核心设计决策

| 编号 | 决策 | 理由 |
|---|---|---|
| D1 | 感知冻结，只学制导 | 复用已验证的 ARD-MAV；不把视觉检测与制导耦合进一个难审计的端到端网络 |
| D2 | 26-D 结构化特征 + GRU(128) | TTC、FOV margin/risk、LOS、速度、yaw 误差显式进入 Actor；GRU 处理时序与遮蔽 |
| D3 | Actor 只使用部署可得信息 | 目标真值只进 Critic；ONNX 仅导出 Actor |
| D4 | 动作 = NED 加速度 + 相对 yaw 偏差（解码为绝对 `yaw_ref`） | 与当前 SVPN-TTC/PX4 接口一致；避免绝对角跨 ±π 的回归不连续 |
| D5 | 相机-机体变换使用标准 upright optical→FRD 矩阵 | 修正 V5.1 90° 滚转错误（见 §3、[诊断](V5_2_DIAGNOSIS.md)） |
| D6 | 20 Hz 策略 / 200 Hz 控制 | 与训练环境对齐；V5.1 SITL 实测 30 Hz 与训练 20 Hz 不一致 |
| D7 | 丢失计数按 20 Hz 策略帧 | `coast=30`（1.5 s）、`lost=90`（4.5 s）与 Gym 状态机一致；不按 60 Hz 检测消息计数 |
| D8 | 训练分布按 SITL 实测标定 | SITL 目标框约 0.75×0.45 m（宽高比 ≈1.7）、可位于 ~4 m 上方/边缘；旧 Gym 目标为 0.30×0.50 m 且略低于无人机 |
| D9 | 版本化契约（feature 5 / schema 8 / action 2） | 旧 90° 滚转数据、yaw-rate ONNX、旧 checkpoint 明确拒绝，避免混用 |
| D10 | 模型选择用独立 selection seed，最终测试用独立 test seeds | V5.1 曾用 `min_delta` 过大导致 best checkpoint 选择错误；测试集不得参与选择 |
| D11 | Agent 不输出电机/姿态角，只输出加速度与 yaw 角参考 | PX4 保留姿态/角速率内环；限幅/滤波器在 C++ 中统一 |
| D12 | 异步推理绑定观测时刻 yaw | 相对 yaw 动作必须相对观测生成时 yaw 解码，不能相对推理完成时 yaw |

---

## 3. 坐标系与相机契约

### 3.1 相机输出

`roc_fpv_camera` 将 Gazebo 原始 1440×1080 横图顺时针旋转 90°，发布正立的
1080×1440 竖图，`frame_id = roc_fpv_camera_optical`，内参：

| 字段 | 值 |
|---|---|
| width × height | 1080 × 1440 |
| fx, fy | 1739.13043, 1739.13043 |
| cx, cy | 539.5, 719.5 |
| distortion | 零（仿真理想镜头） |
| 旋转 | 图像顺时针 90°；输出图像正立 |

`scripts/check_sitl_camera.py` 与存档 `camera_rotation.png` 的方向标记验证表明：
世界左侧红色标记出现在图像左侧，世界右侧绿色标记出现在图像右侧，地平线水平。
即**输出竖图是正立的**：图像右 = 机体右，图像下 = 机体下，光轴向前。

### 3.2 相机光学坐标 → 机体 FRD

正立光学系 `(x=右, y=下, z=前)` 到机体 FRD `(x=前, y=右, z=下)` 的标准变换：

\[
R_{C\to B}=
\begin{bmatrix}
0&0&1\\
1&0&0\\
0&1&0
\end{bmatrix},
\qquad
p_B=R_{C\to B}\,p_C .
\]

即相机 +x（图像右）→ 机体 +y（右），相机 +y（图像下）→ 机体 +z（下），
相机 +z（前）→ 机体 +x（前）。

**V5.1 的错误**：V5.1 的 Python `geometry.py`、`uav_rl_guidance` C++ 头文件、
ONNX metadata 和测试使用

\[
R_{C\to B}^{\text{V5.1}}=
\begin{bmatrix}
0&0&1\\
0&1&0\\
-1&0&0
\end{bmatrix},
\]

它把图像右映射到机体上（-z）、图像下映射到机体右（+y），相当于把相机系再滚转
90°。结果：

- 训练 Gym 中“目标在右”被投影为“目标在图像下方”；
- SITL 真实图像中“目标在右”出现在图像右侧，而 C++ 用上述矩阵反算 LOS 时
  把横向偏差当成纵向/俯仰偏差；
- Actor 看到的 bbox 特征（图像系，正立）与 LOS / yaw 误差特征（滚转系）
  互相矛盾，导致 yaw 跟踪错误、目标出视场。

V5.2 在 Python、两个 C++ 包、ONNX metadata、dataset/checkpoint 契约和测试中
统一改用 `R_C2B = [[0,0,1],[1,0,0],[0,1,0]]`。V5.1 的错误矩阵与数据被版本号
隔离，不能进入 V5.2 训练/部署。

### 3.3 像素 → 相机射线 → 机体 → NED

给定 bbox 中心像素 `(u,v)`：

\[
r_C=\operatorname{unit}\left(\frac{u-c_x}{f_x},\frac{v-c_y}{f_y},1\right)^T,
\qquad
\mathrm{LOS}_{NED}=R_{B\to N}^{T}\,R_{C\to B}\,r_C .
\]

其中 \(R_{B\to N}=R_z(\psi)R_y(\theta)R_x(\phi)\) 与 PX4 姿态一致。
`uav_rl_guidance` 与独立 `uav_vision_svpn_ttc` 共用同一套变换规则。

### 3.4 目标框尺度与初始几何的 SITL 标定

V5.2 训练环境的目标框尺寸与初始高度不是拍脑袋常量，而是按 2026-12-17 SITL
日志标定：

| 项目 | V5.1 Gym | V5.2 Gym（标定后） | SITL 实测 |
|---|---|---|---|
| 目标框宽 × 高 | 0.30 × 0.50 m | 0.75 × 0.45 m（±25%） | 25 m 处约 49–60 × 29–40 px；宽高比 ≈1.7 |
| 初始方位 | yaw ± 0.25 rad | yaw ± 0.28 rad | 相对机头约 −11°（图像左偏） |
| 初始高度 | 固定 −5 m（约低于无人机 1 m） | 相对无人机 −1.5…+4.5 m，按 15° 仰角上限裁剪 | 目标约在无人机上方 4–4.5 m（约 +10–11° 仰角） |

标定后目标框在 25 m 处的像素尺度与 SITL ARD-MAV 输出一致，FOV risk 在目标位于
边缘时也能复现 SITL 的水平（约 0.55）。训练数据中 `log_bbox_aspect` 均值由负转正
（宽大于高），`los_d` 均值约为 −0.08（目标偏上），与 SITL 物理场景一致。

---

## 4. 状态机与 MDP

### 4.1 Episode 与状态机

一个 Gym episode 对应一次 20 Hz 制导闭环。状态机与 C++ 节点一致：

```text
TAKE_OFF ──(高度/推力就绪)──▶ SEARCHING ──(首次有效检测)──▶ INTERCEPT
                                                    │
              ┌─────────────────────────────────────┼──────────────────────┐
              │ 无检测帧 1..29                       │ 无检测帧 30..89       │ ≥90 帧
              ▼                                     ▼                      ▼
          coast：零加速度、保持当前 yaw           brake：-k·v、保持 yaw   TRACK_LOST：制动 + 0.2 rad/s 搜索
                                                                          │
                                                   有效检测重新出现 ──────┘
                                                   （重置 GRU、重置滤波器）
```

| 变量 | 值 | 说明 |
|---|---:|---|
| 策略步长 | 0.05 s（20 Hz） | Gym policy step；C++ `policy_update_hz=20` |
| 控制子步 | 0.005 s（200 Hz） | Gym 每 policy step 10 个子步；C++ setpoint/limiter 循环 |
| `coast_steps` | 30 | 1.5 s 零加速度；与 C++ `coast_thresh=30` 对应 |
| `lost_steps` | 90 | 4.5 s 进入 TRACK_LOST；与 C++ `lost_thresh=90` 对应 |
| `search_timeout_steps` | 120 | Gym 在 90+120=210 帧后判 `fov_lost`；C++ 持续搜索等待重捕获/外部终止 |
| `episode_max_steps` | 1200 | 60 s 超时 |
| `hit_radius` | 0.8 m | 线段最小距离（Gym）/ GPS 距离（C++） |
| 策略更新 | 20 Hz | 动作为零阶保持；limiter 在 200 Hz 更新 |
| 丢失计数单位 | 20 Hz 策略帧 | **不按 60 Hz ARD-MAV 消息计数** |

### 4.2 GRU Reset 契约（`recurrent_reset_contract_version=2`）

在以下时刻重置 GRU 隐状态、上一动作和特征时序年龄：

1. episode 开始；
2. 进入 `TRACK_LOST`（`lost_count >= 90`）；
3. 重新捕获（`reacquired`）；
4. 相机契约/内参变化（C++ `camera_changed`）。

数据集中每帧记录 `recurrent_reset` 与 `recurrent_reset_reason`
（`episode_start` / `track_lost` / `reacquired` / `camera_change` / `none`）。
训练时用 `encode_context()` 从最近一次 reset 之前的历史重放 GRU，保证训练/部署
的隐状态一致。

### 4.3 MDP 四元组

- **状态 \(s_t\)**：26-D 可部署观测 \(o_t\)（§5）+ 9-D 特权状态 \(p_t\)（仅 Critic：
  相对位置/30、相对速度/10、目标速度/5）。
- **动作 \(a_t \in [-1,1]^4\)**：NED 归一化加速度 + 归一化相对 yaw 偏差（§6）。
- **转移 \(T\)**：Gym 多旋翼点质量动力学 + 目标运动 + 视觉投影/检测噪声 + 状态机
  （§9）；C++ 中由 PX4 Offboard 与真实/仿真飞控承担。
- **奖励 \(r_t\)**：距离/CPA 接近项 + FOV 安全项 + TTC 进展 + 平滑/时间惩罚 +
  终端项（§9.5）。
- **终止**：命中、FOV Lost、触地、超时。

---

## 5. 观测空间：26-D（`feature_version=5`）

相机契约固定为 `roc_fpv_camera_optical`、1080×1440、`fx=fy=1739.13043`、
`cx=539.5`、`cy=719.5`。观测顺序与 V4/V5.1 相同，但 `feature_version` 升为 5，
因为相机几何契约已修正。Actor 输入不含目标真值位置/速度。

| 索引 | 名称 | 定义 / 归一化 |
|---:|---|---|
| 0 | `bbox_cx_norm` | `(u - cx)/(width/2)`，clip ±2；无效帧保持上次值 |
| 1 | `bbox_cy_norm` | `(v - cy)/(height/2)`，clip ±2 |
| 2 | `log_bbox_area_norm` | `(log w + log h)`，其中 `logw=(ln w - ln20)/2`, `logh=(ln h - ln20)/2`；clip ±2 |
| 3 | `log_bbox_aspect_norm` | `logw - logh`；正值表示宽>高 |
| 4 | `ttc_norm` | 光学 TTC / 30 s；TTC 无效或未估计时为 1.0 |
| 5 | `ttc_valid` | TTC 有效且当前检测有效 |
| 6 | `ttc_confidence` | TTC 置信度 [0,1]；无效帧置 0 |
| 7 | `fov_margin_x_norm` | `fov_margin_x_rad / atan2(width/2, fx)`，clip ±2 |
| 8 | `fov_margin_y_norm` | `fov_margin_y_rad / atan2(height/2, fy)`，clip ±2 |
| 9 | `fov_risk` | 预测完整目标框出视场风险 [0,1]；无效帧置 1 |
| 10 | `detection_valid` | 当前帧检测是否有效 |
| 11 | `detection_age_norm` | 最近有效检测年龄 / 2 s，clip [0,1] |
| 12–14 | `los_n/e/d` | NED LOS 单位向量，clip ±2 |
| 15–17 | `los_omega_n/e/d_norm` | LOS 角速度 / 2 rad/s，clip ±2 |
| 18–20 | `velocity_n/e/d_norm` | 自机 NED 速度 / 8 m/s，clip ±2 |
| 21–22 | `sin_yaw_error`, `cos_yaw_error` | `yaw_ref = atan2(los_e, los_n)`；`e_yaw = wrap(yaw_ref - yaw)` |
| 23–25 | `previous_accel_n/e/d_norm` | 上一时刻已应用/已下发加速度归一化值 |

**关键索引**：`fov_risk` 是索引 9，`detection_age_norm` 是索引 11。V4/V5.1 的 PPO
reward 曾误用 `obs[11]` 当作 FOV risk；V5.2 统一使用 `OBS_INDEX["fov_risk"]`。
`obs[21:23]` 同时是教师相对 yaw 偏差标签的精确来源：
\(\Delta\psi_E=\operatorname{atan2}(\sin e_\psi,\cos e_\psi)\)。

**特征缺失/陈旧处理**：

- 检测无效时，bbox 四维保持上次值，`detection_valid=0`，`detection_age_norm` 递增，
  `ttc_valid=0`、`ttc_conf=0`、`fov_risk=1`；
- 短时丢失期间 LOS/角速度保留最新有效估计作为上下文，显式由 valid/age 表示陈旧；
- 检测年龄 > 0.25 s 时强制 `ttc_valid=0`，置信度衰减 ×0.8；
- 重新捕获时重置所有时序状态并触发 GRU reset。

---

## 6. 动作空间与期望 yaw 接口（`action_contract_version=2`）

### 6.1 网络输出与解码

Actor 输出 4-D `tanh` 向量 \(u=[u_N,u_E,u_D,u_{\Delta\psi}]\in[-1,1]^4\)：

\[
a_N=u_N\cdot 4.5,\quad a_E=u_E\cdot 4.5,\quad a_D=u_D\cdot 2.0\ \ (\mathrm{m/s^2}),
\]

\[
\Delta\psi=u_{\Delta\psi}\cdot\pi,\qquad
\psi_{\mathrm{ref}}=\operatorname{wrap}(\psi_{\mathrm{obs}}+\Delta\psi).
\]

- 前三维修剪到 `|a_N|,|a_E| ≤ 4.5`、`|a_D| ≤ 2.0`、总加速度 ≤ 6.0 m/s²；
- 第四维语义是**期望 yaw 偏差**（相对观测时刻机头航向），不是 yaw rate；
- 部署端将 `ψ_obs + Δψ` 还原为**绝对期望 yaw**，写入 PX4 `TrajectorySetpoint.yaw`，
  同时 `yawspeed = NaN`；
- Actor 的 `ψ_obs` 在异步推理中必须使用**观测创建时的 yaw**：C++ 中
  `PolicyJob/PolicyResult` 携带 `reference_yaw`，消费结果时使用
  `wrap(result.reference_yaw + action[3]*π)`，不能用推理完成时的最新 yaw。

### 6.2 为什么用相对 yaw 偏差而不是直接回归绝对 yaw

- 绝对 yaw 在 ±π 处不连续，BC 回归在边界会产生大误差；
- 观测中已有 `sin/cos(yaw_error)` 与绝对 LOS，Actor 学习“转多少”比学习“绝对朝北多少”
  更稳定；
- 解码后仍是**绝对 yaw 参考值**，与 SVPN-TTC 输出的 `yaw_ref` 完全对齐；
- 相对 yaw 量纲 `Δψ/π` 与教师标签一一对应，且不会引入额外积分/增益。

因此“输出期望 yaw 值”在 V5.2 中的严格表述是：
**网络第 4 维输出期望 yaw 的相对参数化；部署节点结合观测时刻 yaw 还原为绝对
期望 yaw 后下发 PX4**。从 PX4 setpoint 接口看，下发的是 `yaw` 角设定值，
不是 `yawspeed`。

### 6.3 与 SVPN-TTC 接口的统一

| 项目 | V5.1 RL | V5.2 RL | V5.2 SVPN-TTC（独立包/fallback） |
|---|---|---|---|
| 加速度 | NED 加速度 | NED 加速度 | NED 加速度 |
| yaw 输出 | `yawspeed`（角速度） | `yaw = yaw_ref`（角） | `yaw = yaw_ref`（角） |
| `yawspeed` 字段 | 角速度 | NaN | NaN |
| 策略频率 | 训练 20 Hz / SITL 实测 30 Hz | 20 Hz | 20 Hz |
| 控制频率 | 200 Hz | 200 Hz | 200 Hz |

### 6.4 限幅、滤波与 20 Hz/200 Hz 时序

| 环节 | 参数 | 行为 |
|---|---|---|
| 加速度裁剪 | XY 4.5、Z 2.0、总 6.0 m/s² | 先 Z、再 XY 范数、再总范数 |
| Jerk 限幅 | 25 m/s³ | `max_delta = jerk * dt`，200 Hz 每 tick 更新 |
| yaw 参考低通 | `tau = 0.12 s` | 一阶离散；wrap-aware 角误差 |
| yaw 参考速率限幅 | 0.8 rad/s | 每 tick 最多变化 `0.8*dt` |
| 策略更新 | 20 Hz | 动作在 10 个 200 Hz 子步内保持 |
| 异步推理结果最大年龄 | 0.15 s | 以观测提交时刻计算总年龄；超时回退 SVPN |

Gym 的 `AccelerationLimiter` 与 C++ `AccelerationLimiter` 逐 tick 对齐；
`tests/test_core.py` 与 C++ GTest 检查 5 ms 增量一致性。

---

## 7. SVPN-TTC 教师、基线与回退

### 7.1 观测器

1. **LOS 与角速度**：由 bbox 中心像素反投影得到相机射线，经 \(R_{C\to B}\) 与
   \(R_{B\to N}\) 转到 NED；`SphericalBearingObserver` 对 LOS 做低通并估计
   \(\omega\)（与 LOS 正交）。
2. **光学 TTC**：利用 bbox 宽/高的对数尺度变化率估计 \(\gamma\)，TTC = \(1/\gamma\)；
   在滑动窗口内拟合尺度率与残差，输出 TTC、有效性与置信度。
3. **预测 FOV margin / risk**：把当前 bbox 角尺寸按尺度率外推 `0.35 s`，预测
   \(\theta_x,\theta_y\) 与目标半角尺寸 \(\beta\)，计算
   \[
   m_x=\alpha_x-|\hat\theta_x|-\hat\beta_x-\delta_m,\quad
   m_y=\alpha_y-|\hat\theta_y|-\hat\beta_y-\delta_m,
   \]
   \[
   \rho_{\mathrm{FOV}}=\operatorname{clip}\left(\frac{\omega_{\mathrm{warn}}-\min(m_x,m_y)}
   {\omega_{\mathrm{warn}}-\omega_{\mathrm{hard}}},0,1\right),
   \]
   其中 \(\delta_m=2^\circ,\omega_{\mathrm{warn}}=10^\circ,\omega_{\mathrm{hard}}=-2^\circ\)；
   bbox 截断时 risk=1。`infeasible` 表示目标框已大到即使位于光轴也放不下。

### 7.2 控制律

SVPN-TTC 输出与 RL 相同语义的 `acceleration_ned` 与 `yaw_ref`：

\[
a_{\mathrm{fwd}}=a_{\mathrm{cruise}}\cdot \text{throttle}\cdot \hat f,
\]
\[
a_{\mathrm{PN}}=N\,V_{c,\mathrm{nom}}\,[\omega\times\hat f]_{\perp},
\]
\[
a_{\mathrm{vis}}=\frac{k_{\mathrm{vis}}V_{\mathrm{nom}}}{T_{\mathrm{vis}}}\,
\rho_{\mathrm{FOV}}\,(\mathrm{LOS}-\cos\theta\,\hat f),
\]
\[
a=a_{\mathrm{fwd}}+a_{\mathrm{PN}}+a_{\mathrm{vis}},
\qquad
\psi_{\mathrm{ref}}=\operatorname{atan2}(\mathrm{LOS}_E,\mathrm{LOS}_N).
\]

- \(N=N_{\min}+(N_{\max}-N_{\min})\,T_{N}/(\tau+T_N)\)：TTC 越短，导航增益越高；
- cruise 随 TTC 缩短而降低，并随 FOV risk 增大而节流（`fov_throttle_gain=0.4`）；
- 横向加速度限幅 4.5 m/s²，总加速度限幅 6.0 m/s²；
- 参数：\(V_{\mathrm{nom}}=3.0\), \(a_{\mathrm{cruise}}=1.5\), \(c_{\mathrm{drag}}=0.5\),
  \(T_N=1.5\) s, \(T_{\mathrm{vis}}=1.0\) s；部署 SVPN-TTC 默认增益已于 2026-12-21
  同步为 **HG80**（`base/min/max = 8.0/6.0/10.0`，原 3.5/2.5/4.5；见
  [部署文档](V5_2_DEPLOYMENT.md)）。2026-12-28 曾将独立 SVPN-TTC 节点因 SITL
  噪声放大与末端过冲回调为 `base/min/max = 5.0/4.0/6.5`、`los_filter_tau_s=0.15`、
  `max_jerk=15`、`yaw` 滤波 0.20/0.6、速度阻尼 0.25，该组合现保存在
  `params_new.yaml`（见 [调参记录](SVPN_TTC_TUNING.md)）；2026-12-29 默认
  `params.yaml` 仍为 HG80，纯追击最优 `params_best.yaml` 在 `params_new` 上
  仅去掉速度阻尼（见 [追击基准](SVPN_TTC_PURSUIT_BENCHMARK.md)）。
  `uav_rl_guidance` 的 fallback/PPO/BC 参数未联动修改；训练/评估基线
  `configs/svpn_ttc_v5_2.yaml` 仍为原增益。

### 7.3 教师/基线/回退的一致性要求

- **动作语义一致**：教师、BC 标签、RL Actor、SVPN fallback 与独立 SVPN 节点
  都输出 `acceleration + yaw_ref`，不混用 yaw rate；
- **相机几何一致**：Python 环境、RL C++、独立 SVPN C++ 与 ONNX metadata 使用
  同一正立 `R_C2B`；
- **状态机一致**：coast/lost 阈值按 20 Hz 策略帧；GRU reset 在
  TRACK_LOST/重捕获/相机变化时触发；
- **限幅/滤波一致**：同一组加速度/jerk/yaw 滤波器参数。

训练中教师同时提供：

1. **BC/DAgger 标签**：`action = encode(a_teacher, Δψ_teacher)`；
2. **奖励/诊断参照**：教师动作与 Student 动作差异、首次偏离、override 率；
3. **回退动作**：C++ 在执行器异常/超时/NaN 时使用教师加速度 + 教师 yaw；
4. **同 Seed 基线**：Gym 与 SITL 中与 RL 同条件对比。

---

## 8. 网络结构

### 8.1 Actor

```text
obs [B,26] ──► GRU(hidden=128, batch_first, 1 layer) ──► h_t [B,128]
                                                         │
                                    Linear(128→64) + Tanh
                                                         │
                                       Linear(64→4) + tanh
                                                         │
                                    action [B,4] ∈ [-1,1]^4
```

- 观测单步输入；序列训练时按时间展开并重放 reset；
- 推理只导出 Actor（ONNX）；Critic 不进入部署图；
- ONNX 输入：`obs [1,26]`、`h_in [1,1,128]`；输出：`action [1,4]`、`h_out [1,1,128]`；
- 导出的 `action` 已过 `tanh`；C++ 无需再做 tanh；
- 训练时策略为 `Normal(mean, exp(log_std))` 加 tanh 压缩（`log_std` 裁剪
  \([-2.5,-0.2]\)）；BC/评估使用确定性 `tanh(mean)`。

### 8.2 Critic

训练期 Critic 为 MLP，输入 `26-D obs + 9-D privileged state`：

\[
p=\left[\frac{r_{N,E,D}}{30},\frac{v_{\mathrm{rel},N,E,D}}{10},
\frac{v_{\mathrm{target},N,E,D}}{5}\right]\in\mathbb{R}^9,
\]

用于 PPO 的价值估计；不进入 ONNX。BC 不使用 Critic。

### 8.3 ONNX 元数据契约

导出的 ONNX 内嵌自定义 metadata，`uav_rl_guidance` 加载时逐项校验：

| metadata 键 | V5.2 值 |
|---|---|
| `feature_version` | `5` |
| `action_contract_version` | `2` |
| `action_contract` | `ned_acceleration_plus_relative_yaw_reference` |
| `yaw_delta_max_rad` | `3.141592653589793` |
| `dataset_schema_version` | `8` |
| `training_pipeline_version` | `≥7`（Python parity 工具检查；C++ 不强制） |
| `recurrent_reset_contract_version` | `2` |
| `obs_dim` / `act_dim` / `gru_hidden` | `26` / `4` / `128` |
| `camera_frame` | `roc_fpv_camera_optical` |
| `camera_signature` | `[1080,1440,1739.13043,1739.13043,539.5,719.5]` |
| `camera_to_body` | `[[0,0,1],[1,0,0],[0,1,0]]` |

任意一项缺失/不匹配，节点拒绝加载；旧 V5.1 yaw-rate ONNX、90° 滚转 ONNX、
schema 7 ONNX 均被拒绝。

---

## 9. 仿真环境、动力学与奖励

### 9.1 多旋翼点质量动力学（Gym）

每个 5 ms 子步：

1. 加速度环一阶滞后：\(\dot a=(a_{\mathrm{cmd}}-a)/\tau_a\)，\(\tau_a=0.12\) s；
   限幅 6 m/s²；
2. 速度积分：\(v_{k+1}=v_k+(a-\mathrm{drag}\cdot v)\Delta t\)，`drag=0`，`v_max=8`；
3. 位置积分；
4. yaw 跟踪：先由目标 yaw 角误差生成目标角速率
   \(\dot\psi_{\mathrm{target}}=\operatorname{clip}(k_\psi\operatorname{wrap}(\psi_{\mathrm{ref}}-\psi),
   \pm0.8)\)（\(k_\psi=1.2\)）；再经一阶滞后 \(\tau_{\dot\psi}=0.15\) 生成实际角速率并积分；
5. 姿态：由机体加速度反解期望 roll/pitch 并一阶滞后 \(\tau_{\mathrm{att}}=0.2\) s，
   倾角限幅 0.6 rad（用于相机投影）。

> 注：Gym 的动力学不是完整 PX4 模型；参数需按 SITL 标定。V5.2 的关键对齐在于
> 动作语义、20 Hz/200 Hz 时序、yaw 参考跟踪与相机投影，而非精确气动。

### 9.2 目标运动

| 模式 | 混合概率 | 行为 |
|---|---:|---|
| `circle` | 0.25 | 半径 5 m ±40%，角速度 0.5 rad/s ±40%，方向随机 |
| `sinusoidal` | 0.25 | 前向 1 m/s ±50%，侧向加速度 `0.5 sin(0.5t)`（幅度/频率抖动 ±50%/±40%） |
| `random_walk` | 0.35 | 速度随机游走，σ=0.2 ±50%，最大速度 3 m/s，边界回复 |
| `hover_escape` | 0.15 | 距离 <6 m 前悬停，触发后以 2 m/s² 背离加速，最大 3 m/s |

SITL 失败场景中的纯悬停目标由 `hover_escape` 的悬停阶段覆盖；V5.2 另外按
§3.4 标定了目标初始高度（相对无人机 −1.5…+4.5 m）与方位（±0.28 rad），
使目标可出现在 SITL 常见的“前上方/视场边缘”。

### 9.3 视觉与检测模型

- 目标真实位置按相机内参投影为 bbox；目标尺寸 0.75×0.45 m（±25%），加像素噪声
  （`pixel_noise_frac=0.06`）与尺寸噪声（`size_noise_frac=0.1`）；
- 缺失概率 `miss_base=0.02`，小目标附加缺失（`miss_small_scale=0.25`，
  `miss_small_px=6`）；
- 目标部分出画时 bbox 截断、center 被裁剪到图像内；完全出画则检测无效；
- 观测特征与 C++ 使用同一套公式和归一化。

### 9.4 动作掩码与行为来源

- `policy_action_mask = detection_valid`（可见帧为 Actor-owned）；
- 不可见帧由状态机接管（coast/brake/search），其动作不进入 BC 监督损失；
- 数据集显式记录 `action`（教师标签）、`student_action`（Student 输出）、
  `behavior_action`（实际行为动作）、`action_applied`（限幅/状态机后动作）与
  `behavior_source`（teacher/student/state_machine_override）；
- 训练中只有 `policy_action_mask=1` 的帧参与 Actor 损失与指标统计。

### 9.5 奖励函数

奖励用于 PPO 与诊断；BC 主要使用教师动作监督。形式如下（权重来自
`configs/svpn_ttc_v5_2.yaml`）：

\[
\begin{aligned}
r_t =&\; w_{\mathrm{close}}\frac{d_{t-1}-d_t}{d_{\mathrm{scale}}}
+ w_{\mathrm{CPA}}\big(\gamma\Phi_{\mathrm{CPA},t}-\Phi_{\mathrm{CPA},t-1}\big)
- w_{\mathrm{time}} \\
&- w_{\mathrm{smooth}}\|a_{\mathrm{applied},t}-a_{\mathrm{applied},t-1}\|^2
- w_{\mathrm{center}}(c_x^2+c_y^2)
- w_{\mathrm{fov}}\rho_{\mathrm{FOV}}^2 \\
&- w_{\mathrm{trunc}}\mathbb{1}_{\mathrm{truncated}}
- w_{\mathrm{lost}}\mathbb{1}_{\mathrm{invalid}}
+ w_{\mathrm{TTC}}\operatorname{clip}(\Delta \mathrm{TTC}/\Delta t,-2,2)
+ r_{\mathrm{terminal}},
\end{aligned}
\]

其中：

| 项 | 值 |
|---|---:|
| `w_close`, `distance_scale_m` | 0.35, 2.0 |
| `w_cpa`, `cpa_horizon_s`, `cpa_scale_m`, `cpa_clip_m` | 1.0, 3.0, 5.0, 30.0 |
| `potential_gamma` | 0.995（与 PPO `gamma` 一致） |
| `hit_bonus` / `fov_lost_penalty` / `timeout_penalty` / `ground_penalty` | +50 / −20 / −10 / −20 |
| `w_fov`（bbox 中心）/ `w_fov_risk` | 0.1 / 0.2 |
| `invalid_penalty` / `w_truncated` | 0.2 / 0.15 |
| `w_smooth` / `w_ttc_progress` / `ttc_rate_clip` / `time_penalty` | 0.05 / 0.02 / 2.0 / 0.01 |

CPA 势函数：

\[
\Phi_{\mathrm{CPA}}=-\frac{\min(d_{\mathrm{CPA}},30)}{5},\qquad
d_{\mathrm{CPA}}=\left\|r+t_{\mathrm{CPA}}v_{\mathrm{rel}}\right\|,
\quad t_{\mathrm{CPA}}=\operatorname{clip}\left(-\frac{r\cdot v_{\mathrm{rel}}}
{\|v_{\mathrm{rel}}\|^2},0,3\right).
\]

奖励设计原则：**接近/命中为主，FOV 是安全约束而非压倒性目标**；距离与 CPA
提供稠密接近信号，FOV 使用风险平方惩罚，目标丢失保留终端惩罚。具体权重已在
V5.1 问题分析中讨论；V5.2 未重新调参 PPO，只沿用并修正了特征索引错误。

---

## 10. 数据契约、Schema 与 DAgger

### 10.1 Schema 8 字段

`guidance_rl/data_contract.py` 强制校验：

| 类别 | 字段 |
|---|---|
| 时序/动作 | `obs [N,26]`, `action [N,4]`, `student_action`, `behavior_action`, `action_applied` |
| 掩码/终止 | `policy_action_mask`, `transition_policy_mask`, `done`, `episode_ends` |
| reset | `recurrent_reset`, `recurrent_reset_reason` |
| 归属/审计 | `action_source`, `behavior_source`, `episode_seeds`, `transition_episode_seed` |
| 契约 | `feature_version=5`, `feature_names`, `dataset_schema_version=8`, `camera_signature`, `camera_frame`, `camera_to_body`, `action_contract_version=2`, `action_contract`, `yaw_delta_max_rad`, `recurrent_reset_contract_version=2` |
| 元信息 | `dataset_kind`, `collection_mode`, `seed`, `state_machine_coast_steps`, `state_machine_lost_steps` |

校验规则包括：

- 观测维度/特征名严格匹配；
- `policy_action_mask` 与 `detection_valid` 一致性（训练数据中 mask 必须等于当前有效检测；
  状态机 override 帧 mask=0）；
- `behavior_source` 与动作归属一致（Student-owned 帧不能标为 teacher）；
- `episode_ends`、`episode_seeds`、`transition_episode_seed` 对齐；
- `camera_to_body` 必须等于正立矩阵；旧 90° 滚转数据直接拒绝；
- train/validation 的 episode seeds 不得重叠。

### 10.2 版本为什么升级

| 版本 | 变化 | 影响 |
|---|---|---|
| feature_version 4→5 | 相机几何修正（26-D 顺序/维度不变） | V5.1/V5.2-rolled 数据与权重不可用于 V5.2 |
| dataset_schema 7→8 | 增加 `camera_to_body` 校验 | 防止滚转数据混入训练 |
| action_contract 2 | NED 加速度 + 相对 yaw 参考 | 与当前 SVPN/PX4 yaw 接口一致；旧 yaw-rate 动作不可复用 |
| reset contract 2 | 保留 | GRU 重置时序不变 |

V5.2 **不复用** V5.1 数据；理由见 [诊断](V5_2_DIAGNOSIS.md)：V5.1 数据是在滚转相机
几何下采集的，且目标框尺寸/高度与 SITL 不符。V5.2 重新采集教师数据与 DAgger 数据。

### 10.3 种子分区

| 用途 | Seed 区间 | 说明 |
|---|---|---|
| 教师 BC 训练 | 120000–121799（1800 集） | `bc.train_seed=120000` |
| 教师验证 | 220000–220199（200 集） | `bc.validation_seed=220000` |
| DAgger Round 1 | 620000–620299（300 集） | `dagger.seed_start=620000`；聚合后 2100 集 |
| 模型选择（selection） | mixed 700000–700099；单模式 710000/720000/730000/740000 起各 30 集 | 不参与训练；用于选择模型 |
| 最终测试（test，950000 起点） | mixed 950000–950199；单模式 960000/970000/980000/990000 起各 100 集 | 与 V5.1 历史测试同起点 |
| 最终测试（test，1700000 起点） | mixed 1700000–1700199；单模式 1710000/1720000/1730000/1740000 起各 100 集 | V5.2 新盲测 |

`eval_suite.py` 在评估前检查评估 seeds 与训练/验证/DAgger/选择/checkpoint 记录的
seeds 交集，发现重叠直接报错。

### 10.4 DAgger

- Student 在自身闭环分布上运行，按 \(\beta\) 概率执行教师动作；β 从 0.65 线性衰减到
  0.10（按 episode）；
- 新采集的状态与教师标签并入原训练集，形成聚合数据集；
- 每次采集记录 Student 行为与教师标签差，供诊断；
- V5.2 做了一轮校准分布 DAgger（300 集，聚合 2100 集 / 268,677 transitions），
  但模型选择中 DAgger 模型在 selection seed 上混合模式 88%，低于最终 BC 的 90%，
  因此最终部署模型仍为教师 BC；DAgger 数据保留供后续继续迭代。

---

## 11. 训练流程与模型选择

### 11.1 BC 目标

对 Actor-owned 帧，使用教师动作 \(a^E\) 作为监督，损失为逐帧四维 MSE：

\[
\mathcal L_{\mathrm{BC}}=\frac{\sum_t w_t\sum_{d=1}^4(\hat a_{t,d}-a^E_{t,d})^2}
{\sum_t w_t\cdot 4},
\]

训练帧权重：

\[
w_t=1+0.75\cdot \mathrm{urgent}_{\mathrm{FOV},t}+0.5\cdot
\mathrm{urgent}_{\mathrm{TTC},t},
\]

其中
\(\mathrm{urgent}_{\mathrm{FOV}}=\operatorname{clip}((\rho_{\mathrm{FOV}}-0.7)/0.3,0,1)\)，
\(\mathrm{urgent}_{\mathrm{TTC}}=\mathbb{1}_{\mathrm{TTC\ valid}}\cdot
\operatorname{clip}((0.15-\mathrm{TTC}_{\mathrm{norm}})/0.15,0,1)\)，且仅对
`policy_action_mask=1` 的帧施加；验证损失不加权，用于 checkpoint 选择。

### 11.2 序列采样与 GRU 上下文

- 以 64 步为序列长度、32 步为候选起点，按 episode 收集候选窗口；
- 采样权重按模式平衡 + 风险帧加权（`mode_balance=true`）；
- 对每个窗口，从最近一次 reset 之前的历史构造 context（最多 burn-in 覆盖整集），
  用 `encode_context()` 得到 \(h_0\)，再在窗口内逐帧 forward；
- 训练时在 reset 位置显式清零隐状态（`forward_sequence` 的 `reset_before`）；
- 优化器 AdamW（weight decay 1e-5），梯度裁剪 1.0，lr 3e-4，batch 128。

### 11.3 Checkpoint 选择与独立评估

- 最佳模型按**未加权验证损失**选择，要求 \(val < best - min\_delta\)，
  V5.2 固定 `min_delta=1e-6`（V5.1 的 5e-5 导致 epoch 8 更优却保留 epoch 2）；
- 同时保存 `last.pt`；
- 用独立 selection seed（700000，mixed 100 + 每模式 30）做闭环比较；
  最终模型选择综合 selection hit / fov_lost / visible / min_dist；
- 最终测试仅在模型冻结后运行，seed 950000 与 1700000，mixed 200 + 每模式 100；
- 不得用最终测试结果反选 checkpoint。

### 11.4 最终模型的训练谱系

按时间顺序实际执行的训练与选择：

| 阶段 | 初始化 | 训练数据 | 有效 epoch | 验证损失（best） | selection（mixed / circle） | 结论 |
|---|---|---|---|---:|---|---|
| A1 scratch | 随机 | 校正几何（标定前）1800 集 | 36 | 0.005232（epoch 36） | 22% / 26.7% | 欠拟合，不可部署 |
| A2 scratch-long | A1 | 同上 | +100 | 0.000706 | 92% / 70.0% | 证明需要更长训练；作为 B 的初始化 |
| B1 标定 warm | A2 | SITL 标定 1800 集 | 24 | 0.000979 | 86% / 73.3% | 适应标定分布 |
| B2 标定 warm2（最终） | B1 | SITL 标定 1800 集 | +24 | 0.000814 | **90% / 73.3%** | **选中** |
| B3 标定 warm3 | B2 | SITL 标定 1800 集 | +24 | 0.000734 | 88% / 70.0% | 验证损失更低但闭环更差，未选 |
| C DAgger R1 | B2 | 标定教师 + DAgger R1（2100 集） | 20 | 0.000731 | 88% / 73.3% | 未超过 B2，未选 |

结论：**最终模型为 `checkpoints/bc_policy_v5_2.pt`（B2，`bc_calib_warm2`）**。
该模型从随机初始化模型 A2 继承（A2 本身在修正相机几何后从零训练），并在 SITL
标定数据上完成两阶段微调；没有使用任何 V5.1 滚转几何权重。B3 与 C 说明
“验证损失更低”不必然带来更好闭环，必须使用独立 selection seed 做闭环选择。

> 注：A1/A2 的 selection 数字在“标定前”目标分布上评估，B/C 在“标定后”目标
> 分布上评估；跨分布数字不能直接比较，A1/A2 仅用于说明训练阶段与分布标定的必要性。

### 11.5 PPO 调优（2026-12-18 追加；独立成文）

V5.2 交付基线（本节 §1–§15）仍以 **BC/0.8 m** 为默认模型；在此之上的 0.5m PPO
调优已单独成文：[V5_2_PPO_ARCHITECTURE.md](V5_2_PPO_ARCHITECTURE.md)（架构/奖励/
logprob 修复/Stage-A/Stage-B/评估/部署）与
[V5_2_PPO_EXPERIMENTS.md](V5_2_PPO_EXPERIMENTS.md)（实验矩阵/负结果/消融/SITL）。

要点：

- 新增 `guidance_rl/train/ppo_v52.py`、`train_ppo_v52.py`、reward v4.1、
  精确并行评估、分层 LR（`--gru-lr-mult`）、多半径选择/门控；
- 发现并修复 tanh-Gaussian 饱和动作 logprob 采样/回放不一致 bug；
- 发现 SVPN 教师 `navigation_gain` 瓶颈（HG80：0.5m 教师 93.5%）；
- 路线：原 BC → HG80 0.5m BC 预热 → DAgger R1 → teacher-heavy PPO（W5）；
- **Gym final（seeds 950000/1700000，400 mixed）**：0.5m **91.3%**（BC 82.0%，
  +9.3pp，95% CI [+6.2,+12.5]），0.8m **95.0%**（BC 88.2%）；
- **SITL run5 未通过**（本地最小 0.877m、GPS 1.299m、TRACK_LOST），默认部署
  **保持 BC/0.8**；PPO/0.5 候选通过 `model_path` + `hit_radius:=0.5` 显式启用。

---

## 12. 部署运行时架构（`uav_rl_guidance`）

### 12.1 线程与调度

| 线程/定时器 | 频率 | 职责 |
|---|---:|---|
| 控制线程 | 200 Hz | 读状态、限幅/滤波、发布 PX4 setpoint、状态机 |
| 观测/推理提交 | 20 Hz | 消费最新检测、构造 26-D obs、提交推理 job |
| 推理 worker | 异步 | ONNX Runtime，单 GRU hidden，mailbox 只保留最新 job |
| 诊断/统计 | 1–2 Hz | INFER/STATS/CSV；状态机日志 |

异步推理要点：

1. `PolicyJob` 携带 `obs`、`sequence`、`generation`、`reference_yaw`、`submitted_at`；
2. worker 完成推理后带 `reference_yaw`/`submitted_at` 回传；
3. 控制线程仅在 generation 一致、结果 ok、**总观测年龄** ≤ `max_policy_result_age_s=0.15 s`
   时消费；否则回退 SVPN；
4. 新观测到来时只保留最新待处理 job，旧 job 结果仍用于更新 hidden（若未被新 job 覆盖）；
5. 动作的解码使用 `reference_yaw`，不使用消费时的 yaw；
6. 推理异常/NaN/超时触发 `watchdog_latch=20` 帧 SVPN 回退与 GRU reset。

### 12.2 状态机与丢失计数

- `detectionCallback` 只更新最新检测与新鲜标志；无效检测**不**直接累加丢失计数；
- `guidanceLoop` 每 20 Hz 计算一次 `valid = detection.valid && age <= detection_timeout`，
  有效则清零，否则 `lost_frames = min(lost_frames+1, lost_threshold+1)`；
- `handleIntercept` 使用 `lost_frames`：`0` 用策略；`1..29` 零加速度 coast；
  `30..89` 制动；`≥90` 进入 TRACK_LOST 并 reset GRU；重捕获重置；
- 独立 SVPN 节点采用相同的 20 Hz 丢失帧语义；
- `repeat_latest_observation` 默认 **false**：只在有新检测时生成新观测，避免
  训练中不存在的“valid=1 但 age>0 的重复帧”状态。

### 12.3 相机、ONNX 与安全校验

- 相机：只接受 `roc_fpv_camera_optical`、1080×1440、内参与模型 metadata 一致；
  检测框必须在图像范围内；不匹配则拒绝并保持安全状态；
- 模型：严格校验 §8.3 全部 metadata 与 ONNX tensor 名称/形状；
- `policy_enabled` 默认 `false`，`fallback_svpn` 默认 `true`；必须显式开启 RL；
- 任何推理失败/超时/NaN 回退 SVPN；进入 TRACK_LOST 后不再使用陈旧策略动作；
- 同一时刻只能有一个节点向 PX4 发布 setpoint；
- 所有 setpoint 经加速度/jerk 限幅与 yaw 参考滤波/速率限幅。

### 12.4 SITL 实机/仿真接口

- 发布：`/px4_1/fmu/in/offboard_control_mode`、`/px4_1/fmu/in/trajectory_setpoint`、
  `/px4_1/fmu/in/vehicle_command`；
- 订阅：`/camera/image`、`/camera/camera_info`、`/camera_detect_result`、
  `/px4_1/fmu/out/vehicle_odometry`、`/px4_1/fmu/out/vehicle_local_position`、
  `/px4_2/fmu/out/vehicle_gps_position` 等；
- 统计：GPS 距离用于命中/最小距离，不进入控制器；
- 真机相机需输出与 `roc_fpv_camera_optical` 相同的正立 1080×1440 图像和匹配
  CameraInfo（见 [部署](V5_2_DEPLOYMENT.md) 的硬件适配说明，当前未在真机验证）。

---

## 13. 评估协议与结果

### 13.1 协议

- **训练/验证/DAgger/选择/测试 seed 完全隔离**（§10.3）；评估前自动审计；
- **选择集**：seed 700000，mixed 100，四种单模式各 30；
- **最终测试**：seed 950000 与 1700000，mixed 200，四种单模式各 100；
  与 V5.1 测试同起点 950000，便于历史对照；1700000 为 V5.2 新盲测；
- 指标：hit rate、FOV lost rate、ground rate、timeout rate、mean min distance、
  visible rate、TTC valid rate、valid-only FOV risk、action saturation、teacher/student
  action delta、override rate；失败 episode 可保存逐帧 trace；
- SVPN 与 BC 使用完全相同的 seed 起点与环境配置。

### 13.2 选择集结果（seed 700000）

| 策略 | mixed hit | mixed FOV lost | mixed visible | mean min dist | circle hit | sinusoidal | random walk | hover escape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVPN-TTC | 89.0% | 11.0% | 90.0% | 0.878 m | 63.3% | 100% | 100% | 100% |
| BC B1（标定 warm） | 86.0% | 14.0% | 87.9% | 0.891 m | 73.3% | 100% | 100% | 100% |
| **BC B2（最终）** | **90.0%** | **10.0%** | **90.5%** | **0.891 m** | **73.3%** | 100% | 100% | 100% |
| BC B3（warm3） | 88.0% | 12.0% | 89.4% | 0.882 m | 70.0% | 100% | 100% | 100% |
| BC C（DAgger R1） | 88.0% | 12.0% | 89.3% | 0.884 m | 73.3% | 100% | 100% | 100% |

B2 在 mixed 上与教师持平略优，circle 明显优于教师；最终模型据此选择。

### 13.3 最终测试结果

最终模型 `checkpoints/bc_policy_v5_2.pt` 在模型冻结后评估，SVPN-TTC 使用同一
seed 块与同一环境配置（mixed 200 + 每模式 100）：

**seed 950000（与 V5.1 历史测试同起点）**

| 策略 | mixed hit | mixed FOV lost | mixed visible | mean min dist | circle | sinusoidal | random walk | hover escape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVPN-TTC | 86.5% | 13.5% | 87.6% | 0.889 m | 67% | 93% | 97% | 100% |
| **V5.2 BC** | 86.5% | 13.5% | 87.8% | 0.909 m | 69% | 95% | 98% | 100% |

**seed 1700000（V5.2 新盲测）**

| 策略 | mixed hit | mixed FOV lost | mixed visible | mean min dist | circle | sinusoidal | random walk | hover escape |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVPN-TTC | 87.5% | 12.5% | 88.6% | 0.849 m | 71% | 95% | 95% | 100% |
| **V5.2 BC** | 90.0% | 10.0% | 90.1% | 0.864 m | 74% | 96% | 94% | 100% |

合并两个 seed 的全部 1200 回合（每个 seed 600 回合）：BC 89.9%（1079/1200），
SVPN 88.8%（1066/1200）；BC 相对 SVPN 的配对结果为 28 个 lost→hit、15 个 hit→lost。
BC 在 mixed、circle、sinusoidal 上持平或略优；random_walk 在一个 seed 上略低。
混合模式下两个 seed 合并：BC 88.25%（353/400），SVPN 87.0%（348/400）。

> 注意：V5.2 的标定目标分布比 V5.1 更接近 SITL（目标更宽、可高于无人机、更靠
> 视场边缘），因此 V5.2 的绝对 hit 不应直接与 V5.1 Gym 的 91.5% 相减；
> 同分布下与 SVPN 教师的对比才是有效基线。

### 13.4 SITL 验证

在 2026-12-17 的同一台机器、同一 PX4/Gazebo/ARD-MAV/相机链路下，复现 V5.1 失败
时的目标场景：目标悬停在 local NED `(5,5,−10)`（相对拦截机约 25 m、上方约 4 m、
视场左缘约 11°），拦截机起飞高度 6 m。结果如下：

| 运行 | 制导 | 最小距离 | 结果 | 备注 |
|---|---|---:|---|---|
| V5.1 失败 run（2026-12-17 00:04） | V5.1 BC（滚转几何，30 Hz，yaw rate） | 16.46 m | 未命中，TRACK_LOST | FOV risk 0.52→1.0，yaw 跟不上 |
| V5.2 校正几何但**未标定**目标模型 | B0（scratch_long，标定前） | 1.46 m | 未命中（过冲后丢失） | 已能稳定跟踪并接近；目标框/高度分布与 SITL 不符 |
| V5.2 SVPN 基线（同场景） | SVPN-TTC | 0.632 m | **命中** | 同场景可行性对照 |
| V5.2 校正几何 + **SITL 标定** BC（run3） | **B2（最终）** | 0.718 m | **命中** | 20 Hz，CPU 推理 avg 0.183 ms / p95 0.367 ms，deadline misses=0；4585 条 setpoint 全部 `yaw` 有限、`yawspeed=NaN` |
| V5.2 **最终代码/ONNX 复测**（run4） | **B2（最终）** | **0.717 m** | **命中** | 最终二进制 + audit 修复 + 最终 ONNX；6511 条 setpoint 全部 `yaw` 有限、`yawspeed=NaN`；CPU 推理 avg 0.514 ms / p95 0.957 ms，deadline misses=0 |

SITL 细节、rosbag/CSV 与轨迹证据见 `results/v5_2_sitl_run*/` 和
[验证记录](V5_2_VALIDATION.md)。SITL 仍是 Gazebo + PX4 仿真，不等价于实飞验证。

> **0.5 m PPO 候选（2026-12-18 追加）**：同一 hover 场景下 PPO@0.5m（run5）
> **未通过**——无 GPS hit，本地最小 0.877m、GPS 1.299m，近距丢检后过冲
> （`results/v5_2_ppo/sitl_run5_hit05/README.md`）；而 BC@0.8m（run4）命中
> （本地 0.229m）。因此默认模型仍为 BC/0.8；PPO 的 Gym final 结果为
> 0.5m 91.3%、0.8m 95.0%，详见 [PPO 架构](V5_2_PPO_ARCHITECTURE.md)。

### 13.5 与 V5.1 的对比边界

- V5.1 的 91.5% 与 V5.2 的数字不能直接相减：V5.1 的 Gym 使用了错误的 90° 滚转
  相机几何，且其 SITL 目标场景（上方 4 m、视场边缘）超出其训练分布；
- 控制变量探针（`/tmp/agent_eval/task3`，已复制到 `results/v5_2_diagnostics/`）显示：
  将同一个 V5.2-rolled BC 放到正立几何下，mixed hit 从 90.5% 降到 41.0%，
  FOV lost 从 9.5% 升到 57.0%；SVPN 教师仅从 91.0% 到 90.0%。这直接证明相机几何
  是主要问题；
- V5.2 在修正几何 + 标定目标分布后，BC 与 SVPN 在 selection/最终测试中处于
  同一水平，并在 SITL 失败场景中命中。

---

## 14. V5.1 → V5.2 失败原因与修复摘要

详见 [诊断](V5_2_DIAGNOSIS.md)。核心结论：

1. **相机 90° 滚转错位（主因）**：训练 Gym 自洽于滚转几何，测试无法暴露；SITL
   正立图像与滚转 LOS/yaw 特征矛盾，yaw 跟踪错误，目标出视场。
2. **动作接口未对齐当前 SVPN/PX4**：V5.1 RL 仍输出 yaw rate；当前 SVPN 输出
   yaw 参考角；V5.2 统一为期望加速度 + 期望 yaw。
3. **策略更新频率不一致**：V5.1 策略训练 20 Hz，SITL 实测 30 Hz；V5.2 固定 20 Hz
   并在节点启动时强制校验。
4. **丢失状态机计数单位不一致**：V5.1 按 60 Hz 检测消息计数，TRACK_LOST 提前约 3 倍；
   V5.2 按 20 Hz 策略帧计数。
5. **训练分布与 SITL 目标几何不一致**：目标框尺寸/宽高比、相对高度、初始方位均按
   SITL 重新标定；V5.2 重采数据并重训。
6. **Checkpoint 选择缺陷**：V5.1 `min_delta=5e-5` 导致 epoch 8 更好却发布 epoch 2；
   V5.2 使用 `min_delta=1e-6` 与独立 selection 闭环选择。
7. **异步推理参考 yaw 与结果年龄**：V5.2 在 job/result 中携带观测时刻 yaw，并用
   总观测年龄限制结果有效性。
8. **ARD-MAV 跟踪失锁**：日志中 homography 失败是独立视觉问题；V5.2 保留 ARD-MAV，
   RL 不能自动修复检测器失锁；需单独验证。

---

## 15. 限制、风险与安全边界

1. **SITL ≠ 实飞**：Gym/SITL 通过不代表真机安全；实飞前必须完成 Orin NX 部署、
   相机外参/内参标定、时延/温升/长时间运行、失效保护与人工接管测试。
2. **真机相机契约**：当前节点只接受 `roc_fpv_camera_optical`、1080×1440 与匹配
   CameraInfo；`hikrobot_camera` 目前发布 `hikrobot_camera_optical_frame` 且无
   CameraInfo，真机接入前必须增加适配节点/标定（见部署文档）。
3. **ARD-MAV 可靠性**：目标框质量、homography、跟踪丢失会影响观测；RL 无法修复
   检测器本身。
4. **动力学简化**：Gym 是点质量/一阶模型；PX4 气动、电机延迟、风扰未精确建模。
5. **目标运动模式**：四种模式覆盖 circle/sinusoidal/random walk/hover escape；
   未覆盖所有真实目标机动。
6. **PPO 调优候选与默认模型**：0.5m PPO 调优已完成（Gym final 91.3%，但 SITL
   run5 未通过）；默认交付模型仍是 BC/0.8，不应把 V5.1 PPO 结果当作 V5.2
   结果；PPO 的域差距与限制见 [PPO 架构](V5_2_PPO_ARCHITECTURE.md) §8.4/§9。
7. **安全回退**：默认 `policy_enabled=false`；保持 SVPN fallback、watchdog、限幅、
   PX4 failsafe、地理围栏与人工接管；未通过 SITL/台架/独立安全审查不得实飞。

---

## 16. 文件地图与复现

| 路径 | 职责 |
|---|---|
| `guidance_rl/geometry.py` | 正立 `R_C2B`、投影/反投影、NED 数学 |
| `guidance_rl/features.py` | 26-D 观测、动作编码/解码、相对 yaw |
| `guidance_rl/svpn_ttc.py` | LOS/TTC/FOV 观测器与 SVPN-TTC 教师 |
| `guidance_rl/envs/intercept_env.py` | Gym 环境、SITL 标定目标分布、状态机、奖励 |
| `guidance_rl/envs/dynamics.py` | 加速度/yaw 动力学与 200 Hz limiter |
| `guidance_rl/models/policy.py` | GRU Actor、特权 Critic、checkpoint 契约 |
| `guidance_rl/data_contract.py` | Schema 8 校验 |
| `guidance_rl/train/` | 数据采集、BC、DAgger、PPO、验证 |
| `guidance_rl/eval/` | 固定 seed 评估与 trace |
| `guidance_rl/export.py` | ONNX 导出与 metadata |
| `src/uav_rl_guidance/` | ROS 2 C++ 异步推理/控制节点与部署模型 |
| `src/uav_vision_svpn_ttc/` | 独立 SVPN-TTC 加速度 + yaw 参考基线 |
| `src/uav_ard_mav/` | 检测/跟踪（保留，不改） |
| `configs/svpn_ttc_v5_2.yaml` | 唯一主配置 |
| `configs/svpn_ttc_v5_2_ppo.yaml` | 0.5m PPO 候选配置（HG80 教师 + reward v4.1 + W5） |
| `docs/V5_2_PPO_ARCHITECTURE.md` / `V5_2_PPO_EXPERIMENTS.md` | PPO 架构与实验记录（2026-12-18） |
| `results/v5_2_ppo/` | PPO 分析、实验、selection/final、SITL run5 |
| `scripts/` | 数据采集、训练、评估、导出、构建、校验脚本 |
| `docs/` | 本文档、诊断、训练、部署、验证 |

### 16.1 关键命令

```bash
# 依赖
python3 -m venv .venv && source .venv/bin/activate
pip install -r guidance_rl/requirements.txt

# 校验
./scripts/validate_v5_2.sh

# 重新采集（默认 1800 train + 200 val；seed 120000/220000）
./scripts/collect_v5_2_data.sh

# 从零训练 BC（可选 INIT_CKPT 做 warm-start）
./scripts/train_v5_2_bc.sh

# DAgger 一轮（示例：第 1 轮，300 集）
./scripts/collect_v5_2_dagger.sh 1

# selection / 最终测试
SEED=700000 SPLIT=selection MIXED=100 PER_MODE=30 POLICY=bc \
  CKPT=checkpoints/bc_policy_v5_2.pt OUT_TAG=bc_selection ./scripts/eval_v5_2_suite.sh
SEED=950000 MIXED=200 PER_MODE=100 POLICY=bc \
  CKPT=checkpoints/bc_policy_v5_2.pt OUT_TAG=bc_final_seed950000 ./scripts/eval_v5_2_suite.sh

# 导出 ONNX（要求 ml_dtypes 与 numpy 1.x 兼容，见 requirements-export.txt）
pip install -r guidance_rl/requirements-export.txt
./scripts/export_v5_2_onnx.sh
```

### 16.2 参数速查

见 [数据与训练](V5_2_TRAINING.md) 与 `configs/svpn_ttc_v5_2.yaml`。关键值：
20 Hz 策略 / 200 Hz 控制；`coast=30`/`lost=90`；加速 XY 4.5、Z 2.0、总 6.0；
jerk 25；yaw filter τ=0.12、slew 0.8；GRU 128；β DAgger 0.65→0.10；
`min_delta=1e-6`。

---

## 附录 A：V5.1 → V5.2 契约变更表

| 项目 | V5.1 | V5.2 |
|---|---|---|
| 相机几何 `R_C2B` | 滚转 90°（错） | 正立 `[[0,0,1],[1,0,0],[0,1,0]]` |
| `feature_version` | 4 | 5 |
| `dataset_schema_version` | 6 | 8 |
| `action_contract_version` | 1（yaw rate） | 2（相对 yaw 参考） |
| Actor 第四维 | yaw rate (rad/s) | 相对 yaw 偏差 (rad)，解码为绝对 `yaw_ref` |
| PX4 `yaw` / `yawspeed` | NaN / yaw rate | `yaw_ref` / NaN |
| 策略频率 | 训练 20 Hz，SITL 30 Hz | 20 Hz（节点强制 19.5–20.5） |
| 丢失计数 | 60 Hz 检测消息 | 20 Hz 策略帧 |
| 目标框尺寸 | 0.30×0.50 m | 0.75×0.45 m（SITL 标定，±25%） |
| 目标高度 | 固定约低于无人机 1 m | 相对无人机 −1.5…+4.5 m（15° 仰角上限） |
| Checkpoint 选择 | `min_delta=5e-5`（bug） | `min_delta=1e-6` + selection seed |
| 异步结果年龄 | 两段 0.15 s | 观测提交到消费总年龄 ≤0.15 s |
| 重复观测 | `repeat_latest_observation=true` | 默认 false（只在新检测上推理） |

## 附录 B：术语

- **SVPN-TTC**：Spherical Visual Proportional Navigation with optical TTC adaptation；
- **TTC**：Time-to-Collision，光学尺度膨胀率倒数；
- **FOV risk**：预测完整目标框越出视场的风险 [0,1]；
- **Actor-owned 帧**：`detection_valid=1` 且由 Actor 输出的帧；
- **DAgger**：在 Student 访问状态上查询教师标签的迭代模仿学习；
- **Selection seed**：仅用于模型选择的独立 seed；
- **Final test seed**：模型冻结后仅用于报告的独立 seed；
- **Warm start**：从旧权重初始化后在新数据上训练；V5.2 最终模型权重来自
  校正几何后从零训练的 A2，再在标定数据上微调，不含 V5.1 滚转权重。
