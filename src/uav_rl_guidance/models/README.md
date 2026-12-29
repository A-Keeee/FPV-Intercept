# V5.2 / V5.3.2 部署模型目录

## V5.3.2 primary（当前综合最佳、可部署）

| 文件 | 说明 |
|---|---|
| `ppo_policy_v5_3_2.onnx` | **V5.3.2 primary 部署 ONNX**（R2 failure PPO seed632 `last.pt`，由 `checkpoints/ppo_policy_v5_3_2.pt` 导出；`policy_rate_hz=50`、`loss_recovery_window_s=2.0`、feature 5 / action 2 / schema 8） |
| `ppo_policy_v5_3_2_meta.json` | 导出 sidecar：架构、数据契约、训练摘要、ONNX 张量契约、`source_checkpoint` |

部署（必须使用 V5.3.2 参数与 launch；默认 V5.2 `params.yaml` 仍为 BC/0.8）：

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_3.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_3_2.onnx \
  hit_radius:=0.8 execution_provider:=cpu require_gpu:=false
```

- 训练半径 0.5 m；SITL 验收半径 0.8 m（`hit_radius:=0.8` 覆盖）。
- `config/params_v5_3.yaml` 已包含 50 Hz、10/5 m/s 包络、2 s 恢复窗口与盲恢复安全包络
  （`recovery_accel_z_limit_mps2: 0.0`、`recovery_accel_xy_limit_mps2: 1.5`）。
- 模型契约：feature 5（26-D）、action contract 2、schema 8、GRU hidden 128、50 Hz、
  `loss_recovery_window_s=2.0`、相机 `roc_fpv_camera_optical`（1080×1440，内参与 V5.2 一致）。

> V5.3.2 的训练过程代码在 `guidance_rl/`；训练配置、数据与评测证据保留在
> `../FPV-Intercept-V5.3.2/`。V5.2 模型与链路保持原样，见下文。

## V5.2 模型

| 文件 | 说明 |
|---|---|
| `bc_policy_v5_2.onnx` | **默认部署** ONNX Actor（V5.2 B2，由 `checkpoints/bc_policy_v5_2.pt` 导出；BC/0.8） |
| `bc_policy_v5_2_meta.json` | 导出 sidecar：架构、数据契约、训练摘要、ONNX 张量契约 |
| `ppo_policy_v5_2.onnx` | **PPO 调优候选** ONNX Actor（W5 upd6，由 `checkpoints/ppo_policy_v5_2.pt` 导出；Gym 0.5m final 91.3%）；SITL run5 未通过，默认不启用 |
| `ppo_policy_v5_2_meta.json` | PPO 候选导出 sidecar（`training_pipeline_version=8`；契约与 BC ONNX 相同） |
| `ppo_policy_v5_2_dr.onnx` | **PPO 迭代 2（SITL 域鲁棒化）候选** ONNX Actor（PPO-DR main upd16，由 `checkpoints/ppo_policy_v5_2_dr.pt` 导出；clean final 92.0%/circle 82.0%，r0.8 96.5%/87.5%；SITL @0.5 本地 5/5 <0.5 m、GPS 命中 1/5）；默认不启用 |
| `ppo_policy_v5_2_dr_meta.json` | 迭代 2 候选导出 sidecar（parity `max_abs_diff=8.94e-07`；契约与 BC/PPO ONNX 相同） |
| `README.md` | 本文件 |

训练 checkpoint、训练谱系与 V5.1 历史模型在仓库根 `checkpoints/`：

- `checkpoints/bc_policy_v5_2.pt`：最终 BC checkpoint（与 ONNX 对应）；
- `checkpoints/ppo_policy_v5_2.pt`：PPO 候选 checkpoint（与 PPO ONNX 对应；Stage-A HG80/DAgger + Stage-B PPO）；
- `checkpoints/ppo_policy_v5_2_dr.pt`：PPO 迭代 2 候选 checkpoint（与 PPO-DR ONNX 对应；DR Stage-A + 2 轮 DAgger + DR PPO）；
- `checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt`：迭代 2 Stage-A DR BC（PPO-DR 初始化）；
- `checkpoints/bc_policy_v5_2_hg80_{warm,dagger1}.pt`：Stage-A 预热/DAgger 中间模型；
- `checkpoints/training_history/v5_2/`：A1/A2/标定/DAgger 训练实验；
- `checkpoints/legacy_v5_1/`：V5.1 yaw-rate 模型与 metrics（仅历史对照，不可部署）。

## PPO/0.5 候选的显式启用

默认 `params.yaml` 仍为 **BC / 0.8 m**（SITL 已验证）。在默认切换前，
PPO/0.5 需显式参数启用（launch 已支持 `hit_radius` 覆盖）：

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2.onnx \
  hit_radius:=0.5 execution_provider:=cpu require_gpu:=false
```

若已从 V5.2 工作区复制 results 证据目录，也可用
`params_file:=results/v5_2_ppo/analysis/deploy/templates/hit05_params.yaml`
（仅改 `hit_radius: 0.5`；主仓库默认未包含该模板）。SITL run5 结果：
FAIL_POLICY_MISS（本地最小 0.877 m、GPS 1.299 m），详见
`results/v5_2_ppo/sitl_run5_hit05/README.md`（证据目录未随主仓库提供）。
注意：`ros2 param set /uav_rl_guidance hit_radius 0.5` 无效（启动时读取）。

## PPO 迭代 2（PPO-DR）候选的显式启用

`ppo_policy_v5_2_dr.onnx`（sha256 `b8114545…`）是 2026-12-20 的 SITL 域鲁棒化候选；
默认 `params.yaml` 仍为 **BC / 0.8 m**。SITL 复跑（hover，5 次）中本地最小距离
**5/5 <0.5 m**（0.129–0.365 m），节点 GPS 命中 **1/5**（0.404 PASS；其余
0.539–0.737 为 `FAIL_GPS_HIT_MISSED`），BC@0.5 对照 2/3 PASS、PPO@0.8 PASS。
失败 run 的 `TRACK_LOST` 均在过靶后 ~4 s；GPS−local 差 0.4–0.7 m，反演时延
0.09–0.12 s，EPH 中位 0.9 m。**因此默认不切到 PPO/0.5**，仅作为候选显式启用。

**注意 `max_jerk`**：PPO-DR SITL 复跑使用 `configs/deploy_hit05_params.yaml`
（`max_jerk: 25.0`，与 Gym 训练 `safety.max_jerk=25` 一致；`hit_radius: 0.5`）；
而交付默认 `src/uav_rl_guidance/config/params.yaml` 为 `max_jerk: 10.0`。若要复现
SITL 结果，请用该模板或自行把 `max_jerk` 设为 25；仅用 launch 覆盖 `model_path` +
`hit_radius` 时会保留默认的 `max_jerk=10`。

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  params_file:=$PWD/configs/deploy_hit05_params.yaml \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx \
  execution_provider:=cpu require_gpu:=false
```

若只想快速对比（保留默认 `max_jerk=10`），也可省略 `params_file`，用
`hit_radius:=0.5` + `model_path:=.../ppo_policy_v5_2_dr.onnx`。完整迭代说明见
`docs/V5_2_PPO_SITL_ITERATION.md`、`docs/V5_2_PPO_DR_VS_W5.md`。

本 ONNX 的关键契约（`uav_rl_guidance` 启动时强制校验）：

- `feature_version=5`，26-D 观测；
- `action_contract_version=2`，`ned_acceleration_plus_relative_yaw_reference`；
- `dataset_schema_version=8`；
- `recurrent_reset_contract_version=2`；
- `obs_dim=26`、`act_dim=4`、`gru_hidden=128`；
- `camera_frame=roc_fpv_camera_optical`、1080×1440、`fx=fy=1739.13043`、
  `cx=539.5`、`cy=719.5`；
- `camera_to_body=[[0,0,1],[1,0,0],[0,1,0]]`（正立光学→FRD）。

导出/重新校验（BC 默认；PPO 用 `CONFIG=configs/svpn_ttc_v5_2_ppo.yaml CKPT=... OUT=...`）：

```bash
pip install -r guidance_rl/requirements-export.txt
./scripts/export_v5_2_onnx.sh
CONFIG=configs/svpn_ttc_v5_2_ppo.yaml CKPT=checkpoints/ppo_policy_v5_2.pt \
  OUT=src/uav_rl_guidance/models/ppo_policy_v5_2.onnx ./scripts/export_v5_2_onnx.sh
# PPO 迭代 2（PPO-DR）
CONFIG=configs/svpn_ttc_v5_2_ppo_dr.yaml CKPT=checkpoints/ppo_policy_v5_2_dr.pt \
  OUT=src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx ./scripts/export_v5_2_onnx.sh
```

V5.1 yaw-rate ONNX、90° 滚转 ONNX、schema 7 ONNX 都会被节点拒绝。
