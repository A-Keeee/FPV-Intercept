# V5.2 部署模型目录

| 文件 | 说明 |
|---|---|
| `bc_policy_v5_2.onnx` | **默认部署** ONNX Actor（V5.2 B2，由 `checkpoints/bc_policy_v5_2.pt` 导出；BC/0.8） |
| `bc_policy_v5_2_meta.json` | 导出 sidecar：架构、数据契约、训练摘要、ONNX 张量契约 |
| `ppo_policy_v5_2.onnx` | **PPO 调优候选** ONNX Actor（W5 upd6，由 `checkpoints/ppo_policy_v5_2.pt` 导出；Gym 0.5m final 91.3%）；SITL run5 未通过，默认不启用 |
| `ppo_policy_v5_2_meta.json` | PPO 候选导出 sidecar（`training_pipeline_version=8`；契约与 BC ONNX 相同） |
| `README.md` | 本文件 |

训练 checkpoint、训练谱系与 V5.1 历史模型在仓库根 `checkpoints/`：

- `checkpoints/bc_policy_v5_2.pt`：最终 BC checkpoint（与 ONNX 对应）；
- `checkpoints/ppo_policy_v5_2.pt`：PPO 候选 checkpoint（与 PPO ONNX 对应；Stage-A HG80/DAgger + Stage-B PPO）；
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
```

V5.1 yaw-rate ONNX、90° 滚转 ONNX、schema 7 ONNX 都会被节点拒绝。
