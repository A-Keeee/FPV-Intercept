# uav_rl_guidance — V5.2 ROS 2 部署节点

`uav_rl_guidance` 在保留 `uav_ard_mav` 检测/跟踪与 PX4 Offboard 的前提下，将拦截
制导替换为 V5.2 GRU Actor；SVPN-TTC 作为 teacher、fallback 与 A/B 基线保留在同一
节点中。**任意时刻只能有一个节点向 PX4 发布 setpoint。**

- 包版本：`5.2.0`
- 节点可执行文件：`uav_rl_guidance`（源码 `src/rl_guidance_v6_node.cpp`，运行时日志
  标签 `RL-GUIDANCE-V5.2`；启动 ready 日志保留历史前缀 `RL-GUIDANCE-V6 ready`）
- 启动文件：`launch/rl_guidance_v5_2.launch.py`
- 模型：`models/bc_policy_v5_2.onnx`（默认 BC/0.8）、
  `models/ppo_policy_v5_2.onnx`（W5 PPO/0.5 候选）与
  `models/ppo_policy_v5_2_dr.onnx`（迭代 2 PPO-DR/0.5 候选），后两者均需显式启用；
  见 `models/README.md`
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
