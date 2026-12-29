# SVPN-TTC SITL 抖动/超调调参记录（2026-12-28）

> 范围：独立 SVPN-TTC 节点
> `ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py`。
> 结论来自本地 Gazebo/PX4 SITL，不等于实飞验证；参数已写入
> [`src/uav_vision_svpn_ttc/config/params.yaml`](../src/uav_vision_svpn_ttc/config/params.yaml)。
> **未改动** `uav_rl_guidance` 的参数/模型：该节点的 `los_filter_tau_s`、
> `max_jerk`、`yaw_filter_tau_s` 等同时参与 Actor 观测与动作限幅契约，改动会破坏
> PPO/BC 的既有训练/部署一致性，需单独重新验证。
>
> **2026-12-29 文件现状**：用户已把 `src/uav_vision_svpn_ttc/config/params.yaml`
> 恢复为 HG80；本页记录的平滑调参组合保存在 `params_new.yaml`（C10），
> 纯追击最优保存在 `params_best.yaml`（C2）。纯追击对比见
> [`SVPN_TTC_PURSUIT_BENCHMARK.md`](SVPN_TTC_PURSUIT_BENCHMARK.md)。

## 1. 结论（TL;DR）

问题不是单一“增益太高”，而是三个因素叠加：

1. **HG80 高增益把检测 LOS-rate 噪声放大成 PN 尖峰**。悬停 SITL 中实测 PN 项
   瞬时达到 **13 m/s²**（随后被 4.5 m/s² 横向限幅削平），整个接近段 11% 的
   控制帧处于饱和；横向指令约每秒反向 3 次，形成明显的左右滚转振荡。
2. **末端速度过高导致超调/碰撞反弹**。原参数实际峰值速度 **5.6 m/s**（名义
   巡航 3.0 m/s），命中瞬间仍约 **5.3 m/s**；过靶 0.5 s 后距离已拉开
   **2.4 m**，并伴随目标被撞飞、机体姿态被弹回。`max_jerk` 只削加速度
   变化率，不能降低末端速度，因此单独调低 jerk 解决不了超调。
3. **仅把增益改回旧值 3.5/2.5/4.5 也不够**：指令高频抖动下降约 24%，但末端
   仍有 ~5.35 m/s 的撞击速度与 ~3.4 m 过靶距离，碰撞反弹后滚转 RMS 反而
   升到 17.7°。必须同时做末端速度阻尼。

2026-12-28 的平滑调参组合（现保存在 `params_new.yaml`）采用 **C10 组合**：

| 参数 | 原 HG80 默认 | 调参后 | 作用 |
|---|---:|---:|---|
| `navigation_gain_base/min/max` | 8.0 / 6.0 / 10.0 | **5.0 / 4.0 / 6.5** | 降低远距噪声放大，保留中近距制导裕度 |
| `los_filter_tau_s` | 0.08 | **0.15** | 平滑球面 LOS 角速度估计，直接抑制 PN 高频分量 |
| `max_jerk` | 25.0 | **15.0** | 温和限制加速度变化率，保留响应；不采用 5–10 的“硬压” |
| `yaw_filter_tau_s` | 0.12 | **0.20** | 平滑期望航向，降低检测框中心抖动引起的偏航抖动 |
| `max_yaw_ref_slew_rate` | 0.8 | **0.6** | 限制偏航参考最大变化速率 |
| `velocity_damping_gain_s_inv` | 0.0 | **0.25** | 外环速度阻尼 `a -= 0.25 v`，把末端速度压回名义点并抑制过冲 |

其余参数保持不变（`max_accel_xy=4.5`、`max_accel_z=2.0`、
`max_total_accel=6.0`、`hit_radius=0.6`、FOV/TTC 观测器参数等）。

对比/切换 profile（均在 `configs/` 下，可直接用 `params_file:=` 切换）：

| 版本 | 文件 | 来源/说明 |
|---|---|---|
| **当前默认 HG80** | [`src/uav_vision_svpn_ttc/config/params.yaml`](../src/uav_vision_svpn_ttc/config/params.yaml) | 2026-12-29 恢复为 HG80 8/6/10、LOS τ=0.08、jerk 25、yaw 0.12/0.8、阻尼 0 |
| **平滑稳态 C10** | [`src/uav_vision_svpn_ttc/config/params_new.yaml`](../src/uav_vision_svpn_ttc/config/params_new.yaml) | 2026-12-28 SITL 调参组合；抖动/末端速度更低 |
| **纯追击 C2** | [`src/uav_vision_svpn_ttc/config/params_best.yaml`](../src/uav_vision_svpn_ttc/config/params_best.yaml) | 2026-12-29 在 C10 上仅去掉速度阻尼；详见 [追击基准](SVPN_TTC_PURSUIT_BENCHMARK.md) |
| C4 最大平滑 | [`configs/svpn_ttc_sitl_c4_smooth_params.yaml`](../configs/svpn_ttc_sitl_c4_smooth_params.yaml) | 悬停/低速优先，指令与滚转最平滑；随机游走容忍度略低 |
| C5 更快追击 | [`configs/svpn_ttc_sitl_c5_pursuit_params.yaml`](../configs/svpn_ttc_sitl_c5_pursuit_params.yaml) | 阻尼 0.20，追击更快；悬停末端余量比 C10 小 |

启动时加 `params_file:=$PWD/configs/<profile>.yaml` 即可；不指定时使用默认 C10。
Git 中的原始版本也没有删除：`git show 0dc9896:src/uav_vision_svpn_ttc/config/params.yaml`
（HG80）与 `git show 51e6024:src/uav_vision_svpn_ttc/config/params.yaml`
（3.5/2.5/4.5）；`uav_rl_guidance/config/params.yaml` 仍是 HG80 fallback 口径，未随本次调参改动。

## 2. 诊断：抖动来自哪里

### 2.1 控制律与尺度

\[
a_{\mathrm{PN}} = N\,V_{\mathrm{nom}}\cos\theta\;\bigl(\omega_{\mathrm{LOS}}\times \hat f\bigr),
\qquad
\omega_{\mathrm{LOS}} \approx \frac{\hat n_{k-1}\times \hat n_k}{\Delta t}
\]

`SphericalBearingObserver` 采用相邻 LOS 差分 + 一阶低通（`tau=0.08 s`）。
远距时目标框小，检测中心/框宽的像素噪声经 `atan` 转为 LOS 噪声，再经差分和
PN 增益放大。HG80 在 TTC 无效时使用 `N_base=8.0`，实测 `N_mean=8.2`：
`13 m/s² / (8.2 × 2.9 m/s) ≈ 0.55 rad/s`，即估计角速度噪声已达到真实信号量级。

回放（用录制的 SITL 检测/姿态序列固定轨迹重放）单因素敏感性：

| 改动（仅一项） | 指令高频 RMS | 指令 jerk RMS | 饱和比例 | 结论 |
|---|---:|---:|---:|---|
| 基线 HG80 | 0.467 | 17.4 | 6.3% | — |
| 增益降到 3.5/2.5/4.5 | 0.357 (−24%) | 14.2 | 1.8% | 幅度下降有限 |
| `los_filter_tau=0.20` | 0.356 (−24%) | 14.3 | 6.2% | 削高频，不改变平均加速度 |
| `visibility_gain=0.0` | 0.459 (−2%) | 17.4 | 5.2% | **FOV 风险项不是主因** |
| `max_jerk=10` | 0.239 (−49%) | 8.5 | 0.2% | 只削执行层，平均加速度 −12% |
| `yaw_filter=0.25/0.5` | 不变 | 不变 | 不变 | 仅航向参考抖动明显下降 |

因此本轮的组合是“**增益回调 + LOS 滤波 + 适度 jerk/航向滤波 + 末端速度阻尼**”，
而不是继续抬增益或单纯把 `max_jerk` 压到 5–10。

### 2.2 原参数 SITL 现象（悬停目标 `(5,5,-10)`，拦截机 6 m）

- 接近段横向加速度在 `+4.5` 与 `−4.0 m/s²` 之间来回切换，方向翻转约 3 次/秒；
- 实际滚转 RMS **11.2°**、滚转角速度 RMS **0.90 rad/s**、体角速度高通 RMS
  **1.04 rad/s**；航向角速度 `0.49 rad/s` 量级，末端近距出现快速甩头；
- `PN` 未限幅值最高 13 m/s²，加速度饱和占接近段 11%；
- 命中瞬间速度约 **5.34 m/s**，过靶 0.5 s 后距离 **2.39 m**，命中后制动/碰撞
  反弹造成二次振荡。

### 2.3 旧增益与单独 jerk 的对照

- 旧增益 `3.5/2.5/4.5`：指令高频从 0.481 降到 0.347，但撞击速度仍 5.35 m/s，
  过靶 0.5 s 距离 3.38 m；碰撞反弹后滚转 RMS 17.7°。
- 增益/滤波平滑但**不加阻尼**（`c2`、`c3`）：指令 RMS 已降到 0.20–0.27，
  但末端速度 5.37–5.45 m/s，撞击后目标被撞飞 2.2–2.5 m，仍表现为明显超调。
- 这说明“看起来的抖/超调”有两段：**中段 PN 极限环** + **末端高速碰撞/过冲**；
  两段需要分别治理。

## 3. SITL 调参实验

### 3.1 场景与指标

- 平台：`./run_swarm.sh --headless`（PX4 SITL + Gazebo + `roc_fpv` 相机 +
  `uav_ard_mav` TensorRT 检测，当前 `local_best` 模型）；
- 目标：悬停 `(5,5,-10)`、悬停 `(5,5,-5)`（用户命令）、正弦、随机游走；
- 录制：200 Hz `trajectory_setpoint`、PX4 `vehicle_odometry`/角速度、
  互/目标 local position、`/svpn_ttc_data`、检测框；
- 指标：
  - 指令高频 RMS：0.3 s 滑动平均残差（`cmd_hp_rms`，m/s²）；
  - 指令 jerk RMS、横向限幅饱和比例、横向加速度符号翻转频率；
  - 实际滚转/滚转角速度 RMS、体角速度高通 RMS、航向角速度；
  - 命中（GPS 0.6 m 判据）、GPS/本地最小距离、CPA 处速度、CPA+0.5 s 距离；
  - 随机游走额外记录 `TRACK_LOST` 与丢帧。

> 随机游走目标节点使用 `std::random_device` 随机种子且无 seed 参数，因此不同
> 参数组之间是独立抽样、非配对比较；表中随机游走结果只作方向性证据。

### 3.2 悬停 `(5,5,-10)` 主要候选对比

| 配置 | 命中 | GPS 最小 | 本地最小 | 撞击速度 | 峰值速度 | cmd 高频 | cmd jerk | 饱和 | 滚转 RMS | 体角速度高通 | CPA+0.5s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HG80 原默认 | 是 | 0.550 m | 0.200 m | 5.34 m/s | 5.61 m/s | 0.481 | 10.52 | 11.0% | 11.2° | 1.041 rad/s | 2.39 m |
| C1 旧增益 3.5/2.5/4.5 | 是 | 0.516 m | 0.230 m | 5.35 m/s | 5.69 m/s | 0.347 | 7.68 | 2.8% | 17.7° | 0.788 rad/s | 3.38 m |
| C2 5/4/6.5 + τ.15 + jerk15 + yaw.20/.6，无阻尼 | 是 | 0.576 m | 0.173 m | 5.37 m/s | 5.69 m/s | 0.270 | 5.94 | 0.5% | 14.6° | 1.131 rad/s | 1.76 m |
| C4 4.5/3.5/6 + τ.20 + jerk12 + yaw.25/.5 + 阻尼.25 | 是 | 0.560 m | 0.082 m | 2.97 m/s | 3.42 m/s | **0.155** | **3.69** | 0% | **5.5°** | 0.406 rad/s | 0.66 m |
| C5 5/4/6.5 + τ.15 + jerk15 + yaw.20/.6 + 阻尼.20 | 是 | 0.590 m | 0.361 m | 3.41 m/s | 3.85 m/s | 0.259 | 5.48 | 0% | 6.9° | 0.726 rad/s | 0.67 m |
| **C10 5/4/6.5 + τ.15 + jerk15 + yaw.20/.6 + 阻尼.25** | 是 | 0.578 m | 0.133 m | 3.00 m/s | 3.43 m/s | 0.241 | 5.41 | 0% | 5.9° | **0.352 rad/s** | **0.28 m** |

相对 HG80，C10 的关键改善：

- 指令高频 RMS **−50%**，指令 jerk RMS **−49%**，横向饱和 **11.0% → 0%**；
- 滚转 RMS **−47%**，滚转角速度 RMS **−61%**，体角速度高通 RMS **−66%**；
- 撞击速度 **−44%**（5.34 → 3.00 m/s），CPA+0.5 s 距离 **−88%**（2.39 → 0.28 m）。

C4 的指令/滚转最平滑、悬停最近距离最小（0.082 m），但随机游走 3 次中 1 次
GPS 判据未触发（GPS 0.653 m、本地 0.513 m）；C10 在随机游走 3/3 命中且悬停
指标仅略逊于 C4，故作为默认。若只飞悬停/极低速目标，可优先用 C4 数值。

### 3.3 用户场景 `(5,5,-5)` 悬停

| 配置 | 命中 | GPS 最小 | 本地最小 | 撞击速度 | 峰值速度 | cmd 高频 | 滚转 RMS | CPA+0.5s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HG80 原默认 | **否**（0.626 m 后丢失） | 0.626 m | 0.383 m | 6.07 m/s | 6.20 m/s | 0.491 | 12.9° | 2.46 m |
| **C10 默认** | **是** | 0.555 m | 0.303 m | 3.36 m/s | 3.69 m/s | 0.245 | 7.5° | 0.78 m |

原参数在该场景只差 2.6 cm 未触发 GPS 0.6 m 命中，随后进入 `TRACK_LOST` 并
飞离（`lost=1321`）；C10 命中且过靶距离显著收敛。这也说明 **GPS 命中判据与
本地真值存在 0.2–0.5 m 偏差**：本地 <0.6 m 不等于节点会触发 hit，验收时需
同时看本地最小距离与节点 GPS 命中。

### 3.4 正弦目标（确定性，配对较好）

| 配置 | 命中 | 撞击速度 | cmd 高频 | cmd jerk | 滚转 RMS | 体角速度高通 |
|---|---|---:|---:|---:|---:|---:|
| HG80 原默认 | 是 | 5.89 m/s | 0.427 | 9.13 | 21.8° | 7.15 rad/s* |
| C4 | 是 | 3.54 m/s | 0.179 | 4.13 | 5.7° | 0.088 rad/s |
| C5 | 是 | 3.76 m/s | 0.205 | 5.00 | 7.8° | 0.987 rad/s |
| **C10** | 是 | 3.43 m/s | 0.230 | 5.38 | 7.9° | 0.619 rad/s |

\* 原默认以 5.89 m/s 撞击后 Gazebo 碰撞物理发散（记录到 161 m/s 速度尖峰），
碰撞后的姿态/速度指标不可作为控制性能读数。C10 命中耗时 8.68 s（原默认
8.56 s），末端速度接近名义值；C4 在该场景本地最小 0.498 m、C10 0.332 m。

### 3.5 随机游走（`motion_mode:=random_walk`，独立抽样）

| 配置 | 命中率 | GPS 最小距离（每次） | 备注 |
|---|---:|---|---|
| HG80 原默认 | 2/3 | 0.550 / 0.592 / 1.206 m | 一次 5.5 s 干净命中；一次 31.6 s、丢帧 552；一次未命中并长期 `TRACK_LOST`（本地最小 1.15 m） |
| C4 | 2/3 | 0.504 / 0.591 / 0.653 m | 第三次本地最小 0.513 m、距 GPS 判据仅 5 cm；`TRACK_LOST` 49 次 |
| C5 | 2/2 | 0.451 / 0.520 m | 两次均干净命中（7–11 s） |
| C7 | 0/1 | 0.650 m | 本地 0.629 m，随后丢失目标 |
| **C10** | **3/3** | 0.537 / 0.568 / 0.598 m | 两次干净命中（6.4 s / 14.5 s，丢帧 19–20）；一次目标持续远离的困难路径，39.7 s 后重新捕获命中 |

随机游走目标最大速度 3 m/s、轨迹随机；在 0.6 m 判据下多次出现“本地已进
0.5–0.65 m、GPS 仍 0.62–0.65 m”的边界情况。C10 3/3 是本轮样本中的最好
结果，但样本量不足以做统计结论；若任务允许，将 SITL 验收半径设为 0.8 m
（历史默认）会更稳定地区分“控制脱靶”和“GPS 判据边界”。

### 3.6 写盘后默认 launch 复核

2026-12-28 参数写入当时默认文件后，用默认 launch（不传 `params_file`）复跑用户命令
（该组合现为 `params_new.yaml`）：

- 悬停 `(5,5,−5)`：`hit=true`，GPS 0.593 m，本地最小 0.311 m，撞击 3.31 m/s，
  CPA+0.5 s 距离 1.23 m，`detections=276 lost=25`；
- 随机游走：`hit=true`，GPS 0.553 m，本地最小 0.208 m，撞击 3.78 m/s，
  CPA+0.5 s 距离 2.02 m，`detections=258 lost=16`。
- 重建 C++ 默认值后再次悬停 `(5,5,−5)`：`hit=true`，GPS 0.588 m，本地最小
  0.214 m，峰值速度 3.67 m/s，CPA+0.5 s 距离 0.33 m，
  `detections=276 lost=25`。

三次均命中且无 `TRACK_LOST`。悬停场景 GPS 0.593 m 距 0.6 m 判据仅 7 mm，
说明 0.6 m 判据下 GPS 余量很薄；本地真值 0.311 m 是稳定命中的，若需要更稳的
SITL 验收，建议 0.8 m 判据或改用本地/视觉近距判据。

## 4. 复现方法

### 4.1 仿真与参数

```bash
# 终端 1：仿真（无界面）
./run_swarm.sh --headless

# 终端 2：加载本次 session
source /opt/ros/humble/setup.bash
source install/setup.bash
source "$(ls -dt log/sitl/roc_fpv.* | head -1)/session.env"
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}

# 检测
ros2 launch uav_ard_mav ard_mav.launch.py show:=false

# 目标（任选）
ros2 run uav_target_sim uav_target_sim --ros-args \
  -p motion_mode:=hover -p takeoff_height:=10.0 -p hover_x:=5.0 -p hover_y:=5.0
# 或：ros2 run uav_target_sim uav_target_sim --ros-args -p motion_mode:=hover -p takeoff_height:=5.0 -p hover_x:=5.0 -p hover_y:=5.0
# 或：ros2 launch uav_target_sim target_sim.launch.py motion_mode:=random_walk

# 独立 SVPN-TTC（当前默认即 C10）
ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py
```

### 4.2 回放/指标复核

本轮实验原始 CSV/日志保存在
`/tmp/sitl_runs/<case>/`（临时）与 `log/sitl/roc_fpv.*`（SITL 子进程日志）；
参数候选文件保存在 `/tmp/svpn_params/`。核心指标定义：

- `cmd_hp_rms`：200 Hz `trajectory_setpoint.acceleration` 减去 0.3 s 滑动均值后
  的 RMS；
- `cmd_jerk_rms`：相邻 200 Hz 指令差分 `/dt` 的 RMS；
- `roll_rms_deg` / `body_rate_hp_rms_radps`：PX4 姿态与角速度的接近段统计；
- `dist_plus_0.5s`：最近接近点（CPA）后 0.5 s 的互/目标本地距离；
- CPA 处速度：命中瞬间拦截机速度（本地真值；目标悬停时近似相对速度）。

复现时至少同时记录 `/px4_1/fmu/in/trajectory_setpoint`、
`/px4_1/fmu/out/vehicle_odometry`、`/px4_1/fmu/out/vehicle_local_position`、
`/px4_2/fmu/out/vehicle_local_position`、`/svpn_ttc_data`、`/camera_detect_result`。

## 5. 限制与后续建议

1. **SITL ≠ 实飞**：阻尼 0.25 依赖 SITL 的阻力/延迟特性；实机需系留/低空小速度
   重新辨识，尤其确认巡航速度是否仍接近 3 m/s、末端是否会因阻尼变得过慢。
2. **RL 未联动**：`uav_rl_guidance` 的 fallback 与 BC/PPO 共用 `los_filter_tau_s`、
   `max_jerk`、`yaw_filter_tau_s` 等参数；若要迁移 C10，应另开分支，重新做
   Actor 观测/动作契约、ONNX parity 与 SITL 验证，不能直接覆盖其默认参数。
3. **随机游走样本有限**：目标无固定 seed，3/3 不等于统计显著；建议给
   `uav_target_sim` 增加可选 seed 做配对评估。
4. **GPS 命中边界**：本轮多次本地距离已 <0.6 m 但 GPS 距离 0.62–0.65 m 未触发
   hit；这是感知/统计判据问题，不应靠继续加大控制增益“硬撞”解决。可考虑
   提高 `hit_radius` 到 0.8 m（历史默认）或引入本地/视觉近距判据后再评估。
5. **更高目标速度**：本轮按 3 m/s 目标（V5.2 设定）；若目标速度提高到 4–5 m/s，
   需重新权衡阻尼与增益，C10 的 3.4 m/s 末端速度可能不足以闭合。
