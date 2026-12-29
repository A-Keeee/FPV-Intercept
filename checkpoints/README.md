# Checkpoints

主仓库当前包含以下 V5.2 模型与训练谱系，以及 V5.3.2 primary 权重。`data/`、`results/`
及下表中的“可选过程产物”属于大体积训练/实验过程文件，可按文档重新生成，或从
`../FPV-Intercept-V5.2/`、`../FPV-Intercept-V5.3.2/` 工作区复制。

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
| `bc_policy_v5_2_sitl_dr_dagger2.pt` / `.metrics.csv` / `.meta.json` | **迭代 2 Stage-A DR BC**（DR 教师 900+150，2 轮 DAgger 聚合 1500 集；clean 94.0%/circle 90.0%，SITL-like 99.0%）；PPO 迭代 2 初始化，不单独部署 |
| `ppo_policy_v5_2_dr.pt` / `.meta.json` | **迭代 2 PPO 候选（PPO-DR）**（main upd16，step 131,072；clean final 92.0%/circle 82.0%，r0.8 96.5%/87.5%；SITL @0.5 本地 5/5 <0.5 m、GPS 命中 1/5）；对应 `src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx`。**默认部署仍未切换** |
| `ppo_v5_2_dr/` | 迭代 2 归档：`hg_bc_{warm,dagger1,dagger2}.pt` + metrics，`main/` 与 `reward_only/` 的 `run_meta.json`/`train_metrics.csv`/`eval_metrics.csv`（逐 update `updNN.pt` 见 V5.2 工作区） |
| `ppo_policy_v5_3_2.pt` | **V5.3.2 primary**（R2 failure PPO seed632 `last.pt`）；对应 `src/uav_rl_guidance/models/ppo_policy_v5_3_2.onnx`。V5.3.2 训练过程代码在 `guidance_rl/`，完整训练配置/数据/证据在 `../FPV-Intercept-V5.3.2/` |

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
| `ppo_v5_2_dr/{main,reward_only}/updNN.pt`、`best_eval.pt`、`last.pt` | 迭代 2 PPO 两臂逐 update/best/last 权重（约 51 MB） |
| `data/v5_2_sitl_dr/`（V5.2 根） | 迭代 2 DR 教师 900+150 集 + DAgger R1/R2 聚合 1200/1500 集 |
| `results/v5_2_ppo_dr/`（V5.2 根） | 迭代 2 基线矩阵、候选复选、final、深接近、分析报告 |
| `results/v5_2_ppo/sitl_run6_ppo05_repro/`、`sitl_ppo_dr_runs/` | W5 SITL 复测与迭代 2 SITL 10 轮复跑/聚合（含 `run_sitl_eval.sh` 自动化证据） |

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

## PPO 迭代 2：SITL 域鲁棒化（2026-12-20）

谱系：`bc_policy_v5_2_hg80_dagger1.pt` →（DR 教师 900+150 集，0.5 m，含 SITL 感知损伤）
`checkpoints/ppo_v5_2_dr/hg_bc_warm.pt` →（DAgger R1 300 集聚合）`hg_bc_dagger1.pt`
→（DAgger R2 300 集聚合 1500 集 / 227,280 transitions）`hg_bc_dagger2.pt`
= `bc_policy_v5_2_sitl_dr_dagger2.pt` →（teacher-heavy DR PPO，main upd16，step 131,072）
`ppo_policy_v5_2_dr.pt`；对照臂 `reward_only/`（pi=1.0、teacher BC=0）。

- **clean final**（seeds 950000/1700000，400 mixed）：r0.5 **92.0%**（W5 91.3%）、
  circle **82.0%**（W5 79.0%，HG80 教师 83.0%）；r0.8 **96.5%**（W5 95.0%）、
  circle 87.5%（W5 83.5%）。
- **DR 保守评估（200 mixed）**：86.5%（W5 88.5%），但可见命中 45.0% vs 37.0%、
  blind 占比 48.0% vs 58.2%、circle 83.3% vs 73.3%。
- **SITL @0.5 m（5 次）**：本地最小 0.129–0.365 m（**5/5** 达 0.5 m 本地口径；
  冻结 W5 仅 1/4），GPS 命中 **1/5**（0.404 PASS；其余 0.539–0.737 为
  FAIL_GPS_HIT_MISSED，TRACK_LOST 均在过靶后 ~4 s）。BC@0.5 2/3 PASS；
  PPO@0.8 PASS（local 0.490/GPS 0.608）；PPO@0.6 差 2 mm。GPS−local 0.4–0.7 m，
  反演时延 0.09–0.12 s，EPH 中位 0.9 m。
- **代价/未解决**：SITL-like roll 3.90° vs W5 2.93°（横向振荡未改善）；DR 条件总
  hit 86.5% vs 88.5%、minD 0.605 vs 0.579 m 略差（但可见命中 45.0% vs 37.0%）。
  严格配对归因与统计检验见 `docs/V5_2_PPO_DR_VS_W5.md`。
- **默认部署仍为 BC/0.8**；PPO-DR/0.5 以显式参数启用。完整说明见
  `docs/V5_2_PPO_SITL_ITERATION.md`、`docs/V5_2_PPO_DR_VS_W5.md`；
  SITL 原始证据/自动化脚本在 `../FPV-Intercept-V5.2/results/v5_2_ppo/` 与
  `../FPV-Intercept-V5.2/scripts/run_sitl_eval.sh`。
