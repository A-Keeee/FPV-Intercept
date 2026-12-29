# uav_rl_guidance — V5.2 / V5.3.2 ROS 2 部署节点

`uav_rl_guidance` 在保留 `uav_ard_mav` 检测/跟踪与 PX4 Offboard 的前提下，将拦截
制导替换为 V5.2/V5.3.2 GRU Actor；SVPN-TTC 作为 teacher、fallback 与 A/B 基线保留在
同一节点中。**任意时刻只能有一个节点向 PX4 发布 setpoint。** 本工作区同时保留
V5.2 默认链路与 **V5.3.2 primary** 部署链路。

- 包版本：`5.2.0`
- 节点可执行文件：`uav_rl_guidance`（源码 `src/rl_guidance_v6_node.cpp`，运行时日志
  标签 `RL-GUIDANCE-V5.2` / `RL-GUIDANCE-V5.3`；启动 ready 日志保留历史前缀
  `RL-GUIDANCE-V6 ready`）
- 启动文件：`launch/rl_guidance_v5_2.launch.py`（V5.2，默认）、
  `launch/rl_guidance_v5_3.launch.py`（V5.3.2 primary）
- V5.2 模型：`models/bc_policy_v5_2.onnx`（默认 BC/0.8）、
  `models/ppo_policy_v5_2.onnx`（W5 PPO/0.5 候选）与
  `models/ppo_policy_v5_2_dr.onnx`（迭代 2 PPO-DR/0.5 候选），后两者均需显式启用；
  见 `models/README.md`
- V5.3.2 primary 模型：`models/ppo_policy_v5_3_2.onnx` + `_meta.json`（R2 failure
  PPO seed632 `last.pt`；50 Hz、recovery 2 s、feature 5 / action 2 / schema 8）
- SVPN-TTC fallback/teacher 参数：`config/params.yaml` 的 `navigation_gain_base/min/max`
  默认已同步为 **HG80 = 8.0/6.0/10.0**（2026-12-21；原为 3.5/2.5/4.5）。
  训练/评估基线 `configs/svpn_ttc_v5_2.yaml` 仍保留原增益；历史 SITL 的 PPO/BC
  主策略不依赖 fallback，HG80 fallback 尚未单独复测。

## 动作与 PX4 接口

```text
action[0:3]  -> NED 期望加速度 [a_N,a_E,a_D] ∈ [-4.5,4.5]×[-4.5,4.5]×[-2,2] m/s²
action[3]    -> 相对 yaw 偏差 Δψ = action[3] * π
yaw_ref      -> wrap(ψ_observation + Δψ)       （观测时刻 yaw）
PX4 yaw      -> yaw_ref
PX4 yawspeed -> NaN
```

- 异步 `PolicyJob` 保存观测时刻 `reference_yaw`，消费结果时用该快照解码，不能用
  推理完成时的最新 yaw；
- 模型输出已过 `tanh`，C++ 不再重复 tanh；
- 结果以“观测提交 → 控制消费”的总年龄 ≤ `max_policy_result_age_s=0.15 s` 校验；
- 加速度经 XY/Z/总加速度限幅与 jerk 限幅；yaw 参考经一阶低通（τ=0.12 s）与
  0.8 rad/s 速率限幅。

## 运行时

| 环节 | 频率 | 说明 |
|---|---:|---|
| `policy_update_hz` | 20 Hz | 节点强制 19.5–20.5 Hz，与训练一致 |
| `control_hz` | 200 Hz | setpoint/limiter 循环 |
| 默认 `repeat_latest_observation` | false | 只在新检测上生成新观测 |
| `coast_thresh` / `lost_thresh` | 30 / 90 | 按 20 Hz 策略帧：1.5 s / 4.5 s |
| `watchdog_latch` | 20 帧 | 推理异常时回退 SVPN 并 reset GRU |

状态机：`TAKE_OFF → SEARCHING → INTERCEPT`；丢失 30 帧后制动、90 帧后进入
`TRACK_LOST` 并搜索/重置 GRU；重捕获后重置滤波器与 GRU。

## 模型契约

加载时校验 ONNX metadata：`feature_version=5`、`action_contract_version=2`、
`dataset_schema_version=8`、`yaw_delta_max_rad=π`、`recurrent_reset_contract_version=2`、
`obs_dim=26`、`act_dim=4`、`gru_hidden=128`、`camera_frame=roc_fpv_camera_optical`、
相机签名与正立 `camera_to_body=[[0,0,1],[1,0,0],[0,1,0]]`。旧 yaw-rate/滚转/schema 7
模型会被拒绝。

## 构建

以下命令从工作空间根目录执行。首次使用请先初始化 [PX4 消息子模块](../../README.md)。

```bash
./scripts/build_v5_2_ros.sh
# 默认 ONNXRUNTIME_ROOT=/usr/local，V6_ENABLE_CUDA_EP=ON
# 若 ORT 在其他位置：ONNXRUNTIME_ROOT=/path ./scripts/build_v5_2_ros.sh
```

本机验证：`colcon build --packages-up-to uav_rl_guidance uav_vision_svpn_ttc`
成功；`test_svpn_ttc_controller` 11/11 通过。

## 启动

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash

# 1) 先验证 SVPN fallback（不加载 ONNX）
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=false fallback_svpn:=true

# 2) 启用 RL
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/bc_policy_v5_2.onnx \
  execution_provider:=cpu require_gpu:=false

# 3) 启用 PPO 候选（0.5 m；默认部署仍为 BC/0.8）
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2.onnx \
  hit_radius:=0.5 execution_provider:=cpu require_gpu:=false

# 4) 启用迭代 2 PPO-DR 候选（0.5 m；使用 SITL 模板 max_jerk=25 + hit_radius=0.5）
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  params_file:=$PWD/configs/deploy_hit05_params.yaml \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx \
  execution_provider:=cpu require_gpu:=false
```

无 GPU/无 CUDA EP 时必须显式 `execution_provider:=cpu require_gpu:=false`。
`model_path` 推荐使用绝对路径；使用包内相对路径时需确认 ONNX 已安装到
`install/uav_rl_guidance/share/uav_rl_guidance/models/`（导出脚本会同步）。

完整参数、SITL 场景、验收与真机适配见 `docs/V5_2_DEPLOYMENT.md`；架构与逻辑见
`docs/V5_2_ARCHITECTURE.md`。

## V5.3 部署（V5.3.2 primary：50 Hz / 拦截机 10 m/s / 丢目标恢复）

V5.2 的 `config/params.yaml`（20 Hz、15/8 m/s、HG80 fallback、`max_jerk: 10`）、
`launch/rl_guidance_v5_2.launch.py` 与 V5.2 ONNX 均保持不变。V5.3.2 新增/扩展：

- **`config/params_v5_3.yaml`**：`policy_update_hz: 50.0`、`repeat_latest_observation: true`、
  `max_policy_result_age_s: 0.08`、`coast_thresh: 75` / `lost_thresh: 225`（50 Hz 下仍为
  1.5 s / 4.5 s）、`max_speed_mps: 10.0`、`max_jerk: 25.0`、导航增益 18/11/22、`policy_recovery_enabled: true`、
  `policy_recovery_window_s: 2.0`、`recovery_accel_z_limit_mps2: 0.0`、
  `recovery_accel_xy_limit_mps2: 1.5`、`hit_radius: 0.5`（验证用 `hit_radius:=0.8` 覆盖）、
  默认模型 `models/ppo_policy_v5_3_2.onnx`。
- **`launch/rl_guidance_v5_3.launch.py`**：默认加载 `params_v5_3.yaml`；支持
  `policy_recovery_enabled`、`policy_recovery_window_s`、`max_speed_mps`、`hit_radius`、
  `navigation_gain_base/min/max` 等覆盖参数。
- **频率**：`policy_update_hz` 接受 20 Hz（19.5–20.5）、50 Hz（49–51）、60 Hz（59–61）；
  50/60 Hz 运行时日志标签为 `RL-GUIDANCE-V5.3`，20 Hz 保持 `RL-GUIDANCE-V5.2`。
- **ONNX metadata**：校验可选 `policy_rate_hz`（缺失按 20 Hz；与节点 `policy_update_hz`
  偏差 > 0.05 Hz 时拒绝加载）与 `loss_recovery_window_s`（启用恢复时须与
  `policy_recovery_window_s` 一致，容差 1e-3 s）；原有 feature/action/schema/camera 校验不变。
  旧 20 Hz ONNX 在 50 Hz 节点上会快速失败：
  `ONNX policy_rate_hz=20.000000 Hz does not match node policy_update_hz=50.000000 Hz`。
- **丢目标恢复**：`INTERCEPT` 且目标丢失时，若 `policy_recovery_enabled` 且策略确实在控制且
  `lost_frames_ <= round(policy_update_hz * policy_recovery_window_s)`，Actor 保持加速度/yaw
  控制权（不置零、不制动、不 reset GRU）；50 Hz / 2.0 s 即 `lost_frames 1..100`，第 101 帧回退
  既有状态机（brake），`lost_frames >= 225` 进入 `TRACK_LOST`。`policy_recovery_enabled=false`
  （V5.2 默认）时行为与 V5.2 完全一致。
- **盲恢复安全包络（V5.3）**：Actor 在丢失帧接管时，解码后的期望加速度在进入
  `AccelerationLimiter` 前限幅：`|a_z| <= recovery_accel_z_limit_mps2`（V5.3 为 `0.0`）、
  `||a_xy|| <= recovery_accel_xy_limit_mps2`（V5.3 为 `1.5`），方向保持、yaw 不受限；同时按
  限幅后的命令更新 `previous_action`。仅作用于 Actor 来源的恢复帧；两个参数默认 `-1.0`（禁用），
  V5.2 不设置即保持原行为。
- **拦截机速度包络**：`max_speed_mps` / `speed_limit_gain` 在 `AccelerationLimiter` 内按当前
  NED 速度对加速度指令限幅；V5.2 默认 15 m/s，V5.3 为 10 m/s。
- **SITL 仿真口径**：`run_swarm.sh --version v5_3` 设置 10/5 m/s 包络、60 Hz 相机与 PX4
  `MPC_XY_VEL_MAX=10/5`；目标机使用 `target_sim_v5_3.launch.py`；
  制导使用 `rl_guidance_v5_3.launch.py` + `models/ppo_policy_v5_3_2.onnx`，
  验收半径 `hit_radius:=0.8`。

V5.3.2 的训练过程代码在 `guidance_rl/`；训练配置、数据与评测证据保留在
`../FPV-Intercept-V5.3.2/`。
