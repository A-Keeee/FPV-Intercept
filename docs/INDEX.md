# 文档索引

本索引汇总 `FPV-Intercept` 主仓库内的 V5.2 文档、功能包说明、脚本与证据目录。
历史 V4/V5.1 文档与旧数据保留在原 `FPV-Intercept-V5.1` 工作区。

> **V5.3.2 primary（2026-12-29 合入）**：运行所需模型、参数与 launch 见
> [uav_rl_guidance](../src/uav_rl_guidance/README.md)、
> [模型目录](../src/uav_rl_guidance/models/README.md) 与根 [README](../README.md)；
> 训练过程代码在 `guidance_rl/`，完整训练配置/数据/结果/证据保留在
> `../FPV-Intercept-V5.3.2/`（`docs/V5_3_2_RESULTS.md`、`docs/V5_3_2_SITL.md`）。

> **证据目录说明**：`data/` 与 `results/` 是可选的大体积训练/实验过程产物。
> 当前主仓库未纳入这些目录；需要时可用 `scripts/` 下的采集与评估脚本重新生成，
> 或从 `../FPV-Intercept-V5.2/` 工作区复制对应目录。文档中出现的
> `data/...`、`results/...` 路径均指这些可选的生成/证据位置。

## 快速入口

| 文档 | 内容 |
|---|---|
| [主 README](../README.md) | 安装、构建、运行、训练/评估与 PPO 启动命令 |
| [V5.2 架构与控制逻辑](V5_2_ARCHITECTURE.md) | 建议先读：系统边界、相机几何、26-D 观测、动作/期望 yaw、SVPN 教师、GRU/Critic、环境/奖励、部署运行时 |
| [V5.1 Gym→SITL 问题诊断](V5_2_DIAGNOSIS.md) | 相机 90° 滚转探针、目标分布/频率/状态机问题与 V5.2 修复 |
| [数据、BC 训练与 DAgger](V5_2_TRAINING.md) | 数据采集、BC/DAgger 训练、checkpoint 选择、ONNX 导出 |
| [ONNX / ROS 2 / PX4 部署](V5_2_DEPLOYMENT.md) | ONNX 校验、ROS 2 构建、SITL 启动、参数、验收与真机适配 |
| [验证记录与限制](V5_2_VALIDATION.md) | 测试、最终评估、SITL 结果与未验证项 |
| [SVPN-TTC SITL 抖动/超调调参](SVPN_TTC_TUNING.md) | 2026-12-28 独立 SVPN-TTC 节点：抖动诊断、单因素回放、悬停/随机游走 SITL 对比、默认参数与限制 |
| [SVPN-TTC 纯追击效果对比](SVPN_TTC_PURSUIT_BENCHMARK.md) | 2026-12-29 HG80 / params_new / params_best(C2) / C5 / B0：命中率、命中时间、首次接近距离、TRACK_LOST 与选型 |
| [PPO 调优架构与逻辑](V5_2_PPO_ARCHITECTURE.md) | 0.8 m BC → 0.5 m PPO：reward v4.1、logprob 修复、HG80 教师、Stage-A/Stage-B |
| [PPO 实验记录与归因](V5_2_PPO_EXPERIMENTS.md) | Q/T/U 纯 PPO 负结果、Stage-A、W1–W5、消融归因与 SITL run5 |
| [PPO SITL 迭代（迭代 2）](V5_2_PPO_SITL_ITERATION.md) | SITL 域差距标定、可选损伤模型、DR Stage-A/2 轮 DAgger、PPO 两臂、circle/reward 归因、SITL 5+3+2 次复跑与默认切换建议 |
| [PPO-DR vs W5 模型对比](V5_2_PPO_DR_VS_W5.md) | 迭代 2 模型（PPO-DR）与上一版 W5 的权重/行为/clean-final 配对统计/DR/SITL 对比 |
| [ROC FPV 相机验收记录](roc_fpv/validation.md) | 相机旋转/方向标记与 SITL 验收记录 |

## 功能包文档

| 文档 | 内容 |
|---|---|
| [uav_rl_guidance](../src/uav_rl_guidance/README.md) | V5.2 RL 部署节点：动作/PX4 接口、模型契约、构建与启动 |
| [模型目录](../src/uav_rl_guidance/models/README.md) | BC/PPO ONNX、sidecar 元数据与显式启用 PPO 的方式 |
| [checkpoints](../checkpoints/README.md) | BC/PPO checkpoint、训练谱系与 V5.1 对照说明 |
| [训练谱系](../checkpoints/training_history/v5_2/README.md) | A1/A2/B1/B2/B3/C 各阶段训练记录 |
| [uav_vision_svpn_ttc](../src/uav_vision_svpn_ttc/README.md) | 独立 SVPN-TTC 加速度 + 期望 yaw 基线 |
| [uav_ard_mav](../src/uav_ard_mav/README.md) | 视觉检测/跟踪节点接口、参数与离线验证 |
| [hikrobot_camera](../src/hikrobot_camera/README.md) | 实机海康相机节点与图像旋转说明 |

## 关键脚本

| 脚本 | 用途 |
|---|---|
| `scripts/install_system_dependencies.sh` | 安装系统包、Gazebo Harmonic 与 ONNX Runtime C++ 库 |
| `scripts/setup_workspace.sh` | 安装源码依赖、编译工作空间、构建 PX4 并生成 `env.sh` |
| `scripts/build_v5_2_ros.sh` | 构建 V5.2 ROS 包；`FULL_SITL=1` 构建完整 SITL 所需包 |
| `scripts/validate_v5_2.sh` | Python 测试、契约检查、数据验证与可选 ONNX parity |
| `scripts/collect_v5_2_data.sh` | 采集 V5.2 教师训练/验证数据 |
| `scripts/collect_v5_2_dagger.sh` | 采集一轮 DAgger 数据 |
| `scripts/train_v5_2_bc.sh` | 训练 BC 模型 |
| `scripts/build_v5_2_hg80_warmstart.sh` | PPO Stage-A：HG80 数据 + BC 预热 + DAgger R1 |
| `scripts/train_v5_2_ppo.sh` | PPO Stage-B：teacher-heavy PPO |
| `scripts/build_v5_2_dr_warmstart.sh` | 迭代 2 Stage-A DR：SITL 感知损伤数据 + BC 预热 + 2 轮 DAgger |
| `scripts/train_v5_2_ppo_dr.sh` / `run_v5_2_ppo_dr_arms.sh` | 迭代 2 PPO（main / reward-only 两臂） |
| `scripts/eval_v5_2_ppo_dr.sh`、`run_baseline_evals.sh` | 迭代 2 clean/DR/SITL-like 评估与基线矩阵 |
| `scripts/screen_v5_2_ppo_dr_candidates.py`、`analyze_v5_2_ppo_dr.py` | 迭代 2 候选快筛与结果聚合 |
| `scripts/eval_v5_2_suite.sh` | 固定 seed 评估 BC / SVPN / RL |
| `scripts/eval_v5_2_final.sh` | BC 与 SVPN 的最终配对评估 |
| `scripts/eval_v5_2_ppo.sh` | PPO/BC/SVPN 多半径评估 |
| `scripts/eval_v5_2_ppo_final.sh` | PPO 候选最终评估矩阵与汇总 |
| `scripts/export_v5_2_onnx.sh` | 导出 ONNX 并校验 PyTorch/ONNX Runtime parity |
| `configs/deploy_hit05_params.yaml` | 0.5 m SITL 参数模板（`max_jerk=25`、`hit_radius=0.5`、HG80 增益） |
| `scripts/check_v5_contract.py` | 静态检查 V5.2 特征/动作/相机/状态机契约 |
| `scripts/check_v5_2_onnx.py` | 检查 ONNX metadata、形状与推理 parity |

## 关键证据目录（可选生成）

- `results/v5_2_selection/`：模型选择（seed 700000）
- `results/v5_2_final/`：最终测试（seed 950000 / 1700000）
- `results/v5_2_sitl_run1/`、`run2_svpn_control`、`run3_calibrated_bc`、`run4_final_binary/`：SITL 复现
- `results/v5_2_ppo/`：PPO 调优（analysis / experiments / selection / final / final_gpu_check / sitl_run5_hit05 / sitl_run6_ppo05_repro / sitl_ppo_dr_runs）
- `results/v5_2_ppo_dr/`：PPO 迭代 2（baselines / candidates / final_* / deep_r25 / analysis；`README.md`）
- `results/v5_2_ppo/analysis/domain_gap/`：run4/run5 域差距量化、损伤规格与 SITL-like 协议
- `results/v5_2_diagnostics/`：相机几何探针、V5.1 失败诊断、C++ 审计报告
- `results/legacy_v5_1/`：V5.1 历史测试与失败 run 日志
- `data/v5_2/`：BC 教师与 DAgger R1 数据
- `data/v5_2_hg80_05/`：PPO Stage-A 数据
- `data/v5_2_sitl_dr/`：PPO 迭代 2 DR 教师/DAgger 数据（1500 集）
- `data/v5_2_hit03/`：半径探针诊断数据（未用于训练）

## 历史资料

V4/V5.1 的详细文档、旧数据与旧模型保留在原 `FPV-Intercept-V5.1` 工作区；
V5.2 交付数据与完整结果证据保留在 `FPV-Intercept-V5.2` 工作区。
