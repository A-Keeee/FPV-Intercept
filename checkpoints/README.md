# Checkpoints

主仓库当前包含以下 V5.2 模型与训练谱系。`data/`、`results/` 及下表中的“可选过程产物”
属于大体积训练/实验过程文件，可按文档重新生成，或从 `../FPV-Intercept-V5.2/` 工作区复制。

## 当前文件

| 路径 | 说明 |
|---|---|
| `bc_policy_v5_2.pt` | **最终部署 BC 模型**（B2，标定分布）；对应 `src/uav_rl_guidance/models/bc_policy_v5_2.onnx` |
| `bc_policy_v5_2.metrics.csv` | 最终模型训练/验证逐 epoch 指标 |
| `bc_policy_v5_2.meta.json` | 模型元信息：契约、数据、训练谱系、选择/测试/SITL 摘要 |
| `training_history/v5_2/` | 实际训练谱系：scratch、标定、DAgger 实验与 metrics |
| `ppo_policy_v5_2.pt` | **PPO 调优候选模型**（W5 upd6，step 49,152；Gym 0.5m final 91.3%）；对应 `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`。**SITL run5 未通过，默认部署仍为 BC/0.8** |
| `ppo_policy_v5_2.meta.json` | PPO 候选元信息：契约、Stage-A/Stage-B 谱系、selection/final/CUDA、SITL 状态 |
| `bc_policy_v5_2_hg80_warm.pt` | Stage-A warm-start BC（HG80 900+150 集数据，18 epochs）；PPO 中间产物，不部署 |
| `bc_policy_v5_2_hg80_dagger1.pt` | Stage-A DAgger R1 BC（PPO 初始化/锚定；final 0.5m 89.2%）；不单独部署 |

最终模型 = `training_history/v5_2/calibration/bc_calib_warm2.pt`，由
`bc_calib_warm` 初始化，后者由从零训练的 `bc_scratch_long` 初始化。完整谱系与
selection 对比见 `training_history/v5_2/README.md`。

## V5.2 工作区中的可选过程产物

以下文件/目录位于 `../FPV-Intercept-V5.2/checkpoints/`，主仓库未纳入；需要完整
实验归档或逐 epoch 对照时可按需复制：

| 路径 | 说明 |
|---|---|
| `bc_policy_v5_2_last.pt` | 最终模型训练最后 epoch；不用于部署 |
| `bc_policy_v5_2_hg80_warm.meta.json` / `.metrics.csv` | Stage-A warm-start 的元信息与训练指标 |
| `bc_policy_v5_2_hg80_dagger1.meta.json` / `.metrics.csv` | Stage-A DAgger R1 的元信息与训练指标 |
| `legacy_v5_1/` | V5.1 发布 BC 与 metrics（滚转几何/yaw-rate，**不可用于 V5.2**） |
| `ppo_v5_2/` | PPO 实验产物归档：`W5/`（选中 run）、`ablations/`（W1–W4 best）、Stage-A metrics、`hg_bc_{warm,dagger1}.pt` |

## PPO 调优候选（2026-12-18）

谱系：`bc_policy_v5_2.pt` →（HG80 0.5m demo 900 集）`bc_policy_v5_2_hg80_warm.pt`
→（DAgger R1 300 集聚合 1200 集）`bc_policy_v5_2_hg80_dagger1.pt`
→（teacher-heavy PPO，reward v4.1，W5 upd6）`ppo_policy_v5_2.pt`。

- final seeds 400 mixed：**PPO@0.5m = 91.3%**（BC 82.0%，+9.3pp，95% CI
  [+6.2,+12.5]）；0.8m = 95.0%（BC 88.2%）；DAgger1 = 89.2%；
  SVPN-HG80 教师 = 92.8%。
- SITL run5（hover，hit_radius=0.5）：**FAIL_POLICY_MISS**（本地最小
  0.877 m、GPS 1.299 m、TRACK_LOST），证据见
  `results/v5_2_ppo/sitl_run5_hit05/README.md`（当前未随主仓库提供）。
- 因此 `src/uav_rl_guidance/config/params.yaml` 默认**保持 BC/0.8**；PPO/0.5
  以显式参数启用（`model_path:=...ppo_policy_v5_2.onnx hit_radius:=0.5`）。
  完整架构与实验说明见 `docs/V5_2_PPO_ARCHITECTURE.md`、
  `docs/V5_2_PPO_EXPERIMENTS.md`。
