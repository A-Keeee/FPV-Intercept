# PPO-DR（main upd16）vs W5（upd6）严格对比报告

> 生成：2026-12-21；复现脚本/机器可读结果位于 V5.2 证据目录：`results/v5_2_ppo_dr/analysis/compare_dr_vs_w5.py`、`dr_vs_w5.json`。
> 全部分析基于已有评估/训练/SITL 归档，**未运行任何新 rollout、未修改模型/配置/数据/源码**；只读取并在 `results/v5_2_ppo_dr/analysis/` 写入。
> 工作区：`/home/ake/SJTU/graduation-project/FPV-Intercept-V5.2`。
>
> **对比对象**
> - **W5（旧候选）**：`checkpoints/ppo_policy_v5_2.pt`（= `checkpoints/ppo_v5_2/W5/best_eval_upd6.pt`，sha256 `2aaa3159…`，update 6，global_step 49,152；ONNX `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`，sha256 `7d3930fe…`，export parity 5.96e-7，见 `checkpoints/ppo_policy_v5_2.meta.json`）。
> - **PPO-DR（新候选）**：`checkpoints/ppo_policy_v5_2_dr.pt`（= `checkpoints/ppo_v5_2_dr/main/upd16.pt`，sha256 `1d4658f7…`，update 16，global_step 131,072；ONNX `src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx`，sha256 `b8114545…`，export parity 8.94e-7，见 `checkpoints/ppo_policy_v5_2_dr.meta.json`）。
>
> **一句话结论**：PPO-DR 的增益主要来自 **DR Stage-A 数据/2 轮 DAgger 谱系**（占 W5→DR 动作差异约 99%），而不是 PPO Stage-B 头部微调；在 clean final 上小幅占优（r0.5 mixed +0.75pp 不显著，r0.8 +1.5pp 显著；circle 是主要增益点），在 DR 保守条件下 hit 略降但 **hit_visible +8pp / blind −10pp / circle30 +10pp**，代价是 **minD 略差、roll/横向加速度显著更大**；SITL 本地口径从 W5 0/3（稳定轮）提升到 DR 5/5，但 0.5 m GPS 命中仍只有 1/5。因此“策略到达能力”明显改善，“0.5 m GPS 命中”与“振荡/过冲”仍未解决。


> **主工作区说明**：本报告已并入 `FPV-Intercept` 主仓库作为对比文档；被比较的模型资产
> （`checkpoints/ppo_policy_v5_2{,_dr}.pt` + meta、`checkpoints/ppo_v5_2_dr/{hg_bc_*,main,reward_only}` 指标、
> ONNX/metadata）与配置/脚本已同步到主仓库。报告中的 `results/...`、`data/...`、
> `checkpoints/ppo_v5_2/W5/`、`checkpoints/ppo_v5_2_dr/main/updNN.pt` 等原始证据/逐 update
> 归档仍在 `../FPV-Intercept-V5.2/`；主仓库 `checkpoints/ppo_policy_v5_2_dr.pt` 与
> `main/upd16.pt` sha256 相同（`1d4658f7…`），`ppo_policy_v5_2.pt` 与 W5 选中权重相同。
> 主仓库未纳入 `data/`、`results/` 与 SITL 自动化脚本，需完整复现时请使用 V5.2 工作区。

---

## 0. 核心结论（Top findings）

1. **资产/契约完全兼容，权重差异几乎全部来自 Stage-A 谱系**：两者 state_dict 键与形状完全一致（actor 68,424 + critic 75,265 = 143,689 参数），feature/action/camera/reset 契约逐字段相同；ONNX 结构、opset、metadata 完全一致（均 275,934 B）。PPO 配方冻结 GRU（`gru_lr_mult=0`），实测两者 GRU 相对各自 BC init 的差异均为 **0**；W5→DR 的 actor 权重差 L2=3.90（相对 10.2%，cos 0.9953）中，Stage-A init（clean DAgger1 vs DR DAgger2）贡献 L2=3.90，而 PPO 头部更新仅 W5 0.026 / DR 0.060（相对 0.29% / 0.66%）。动作差异同结论：DR 验证集上 W5→DR 平均 L2=0.0912，clean init→DR init 即 0.0900（≈99%），PPO 头更新仅 0.018/0.033；两策略到教师的 L2 均约 0.34，彼此更接近而非更接近教师。
2. **Clean final（seeds 950000/1700000，1200 回合/半径，可严格配对）**：r0.5 mixed 92.0% vs 91.25%（+0.75pp，McNemar p=0.55，bootstrap 95% CI [−0.75, +2.50]pp，不显著；全 1200 回合 +0.92pp，p=0.090）；r0.8 mixed 96.5% vs 95.0%（+1.5pp，CI [+0.25, +3.00]pp，p=0.070；全 1200 +1.17pp，p=0.0005）。**circle 是稳定增益点**：r0.5 79.0%→82.0%（+3.0pp，p=0.146），r0.8 83.5%→87.5%（+4.0pp，p=0.0078）；随机游走/正弦/悬停基本持平。`min_dist` 显著更小（r0.5 mixed −0.0142 m，p=0.0074；r0.8 −0.0109 m，p=0.0071），visible_rate 略升，blind 比例无显著变化。
3. **Selection（新评估代码、同 seeds 严格配对）**：clean r0.5 hit 94.5%→93.5%（−1.0pp，p=0.73，不显著），hit_visible 91→92%，circle30 86.7% 持平；DR r0.5 hit 88.5%→86.5%（−2.0pp，p=0.52），但 **hit_visible 37.0%→45.0%（+8.0pp，p=0.089，CI [−0.5,+16.5]pp）、blind 51.5%→41.5%（−10.0pp，p=0.040）、circle30 73.3%→83.3%（+10pp）**，同时 **min_dist 0.5795→0.6051 m（+0.026 m，p=0.042，变差）**；SITL-like r0.5 hit 99.0% 持平（hover30 96.7%→100%）；deep r0.25 mixed 93.0%→92.0%（−1.0pp，p=0.81），hover30 90.0%→96.7%（+6.7pp，n=30 不显著）。
4. **DR 的“振荡”没有比 W5 更好，反而更差**（与部分既有叙述不同，需以配对数据为准）：SITL-like mixed `roll_rms_deg` 2.93°→3.90°（+0.97°，p<1e-4），`lateral_accel_rms` +0.282 m/s²，`lateral_action_delta_rms` +0.094，`lateral_turn_gt60_per_s` +0.165；DR selection 同样 +0.23°/+0.088/+0.054（均显著）；clean selection 仅轻微 +0.03°（不显著），但 `lateral_accel_p95` +0.091（p=0.004）。w_smooth 0.05→0.10 并未把滚转/横向抖动压到 W5 以下。相对 DR 自己的 BC init（bc_dr_dag2），PPO 头更新在 deep r0.25 上 roll 略降（4.04°→3.92°，p=0.0028），但 SITL-like 改善不显著。
5. **SITL（hover (5,5,−10)，0.5 m）**：W5 稳定目标 3 次（run5 旧 00:05 二进制 + run6/run6b 当前 19:12 二进制）本地最小 0.877/12.161/0.654 m，**0/3 ≤0.5 m、0/3 节点命中**（3×FAIL_POLICY_MISS）；PPO-DR 5 次本地最小 0.129–0.365 m（均值 0.251，中位 0.235），**5/5 ≤0.5 m**（Fisher 精确 p=0.018，3 vs 5；仅当前二进制 2 vs 5 时 p=0.048），但 **节点 GPS 命中仅 1/5**（0.404 PASS；0.539/0.737/0.575/0.601 均 FAIL_GPS_HIT_MISSED，TL 均在最近点后 +4.01–4.32 s）。DR 失败轮接近速度 5.64–6.49 m/s、GPS−local gap 0.45–0.62 m、隐含时延 0.076–0.102 s；W5 run6 是 12.16 m 离群（早段振荡丢目标），run6b 复现 run5 近失（TL−closest +3.89 s）。W5 全部 4 轮（含目标未稳定的 dry1 local 0.231 m）仍 0/4 节点命中。
6. **内部训练曲线不可直接横比**：W5 内部评估是 clean（`HG80_base.yaml`，无 impairment，`w_smooth=0.05`，100k 预算，13 updates），DR 内部评估是训练配置的 75% impairment 预设（latency 1–3、3.8→2.4 m burst；`w_smooth=0.10`，150k 预算，19 updates）。W5 内部 upd6 93.0%/circle 86.7% 与其 offline clean 前 100 回合（93.0%/86.7%）**完全一致**；DR 内部 upd16 81.0%/circle 76.7% 与 offline conservative DR 前 100 回合（86.0%/83.3%）不一致——因为离线 DR 用的是不同 impairment 预设（`svpn_ttc_v5_2_ppo_dr_eval.yaml`，100%、latency 1–2、3.6→2.6 m），两者不可互换。DR 的“最优”按内部 impaired 指标选在 upd16（81.0% target，baseline0.8 90%，minD 0.592），W5 选在 upd6（93% target，baseline0.8 95%，minD 0.543）。

---

## 1. 证据清单与协议审计

### 1.1 评估矩阵（全部已有归档）

| 证据块 | 路径 | 协议 / 配置 | 回合结构 | 是否可配对 |
|---|---|---|---|---|
| **Clean final（W5）** | `results/v5_2_ppo/final/ppo_hit{05,08}_seed{950000,1700000}/` | CPU batched，`batch_size=6`，`evaluation_split=test`，clean `configs/svpn_ttc_v5_2_ppo.yaml`；**旧 `eval_gym`，无 roll/latA/gps 等新诊断字段** | 每 dir：mixed 200 + 每模式 100（circle/sinusoidal/random_walk/hover_escape），2 seeds × 2 半径 = 1200 回合/半径 | ✅ 与 DR final_clean 同 seed/模式结构 |
| **Clean final（PPO-DR）** | `results/v5_2_ppo_dr/final_clean/ppo_dr_hit{05,08}_seed{950000,1700000}/` | CPU batched，`batch_size=14`，`evaluation_split=test`，clean 配置；新诊断字段齐全 | 同上，1200 回合/半径 | ✅ 1200/1200 键完全重合 |
| **DR final（PPO-DR only）** | `results/v5_2_ppo_dr/final_dr/ppo_dr_hit05_seed{950000,1700000}/` | `configs/svpn_ttc_v5_2_ppo_dr_eval.yaml`（100% conservative impairment），`split=test`，batch=14 | mixed 200 + 每模式 100 × 2 seeds | ❌ W5 未跑该条件/该最终块 |
| **SITL-like final（PPO-DR only）** | `results/v5_2_ppo_dr/final_sitl_like/ppo_dr_hit{05,025}_seed450000/` | `configs/svpn_ttc_v5_2_ppo_dr_sitl_like.yaml`（impairment + 20–26 m hover 几何），seed 450000+，`split=selection` | mixed 200 + hover_escape 30 | ❌ W5 无 seed 450000 运行 |
| **Selection clean** | `results/v5_2_ppo_dr/baselines/selection_clean/{w5,bc08,dag1,svpn_hg}_hit{05,08}_seed700000/`；`.../candidates/main_upd16/selection_clean/main_upd16_hit05_seed700000/` | clean 配置，新评估代码，`split=selection`；W5/基线有 r0.5、r0.8；**DR 候选仅 r0.5** | mixed 200 + 每模式 30（seeds 700000/710000/720000/730000/740000）= 320 | ✅ r0.5 配对；r0.8 仅 W5/基线 |
| **Selection DR** | `results/v5_2_ppo_dr/baselines/selection_dr/...`；`.../candidates/main_upd16/selection_dr/main_upd16_hit05_seed700000/` | `svpn_ttc_v5_2_ppo_dr_eval.yaml`，100% impairment；同上 | 320 | ✅ r0.5；r0.8 仅 W5/基线 |
| **Selection SITL-like** | `results/v5_2_ppo_dr/baselines/selection_sitl_like/{w5,bc08,bc_dr_dag2,dag1,svpn_hg}_hit05_seed400000/`；`.../candidates/main_upd16/selection_sitl_like/main_upd16_hit05_seed400000/` | `svpn_ttc_v5_2_ppo_dr_sitl_like.yaml`，seed 400000+，r0.5 | mixed 200 + hover_escape 30 = 230 | ✅ 230/230 |
| **Selection SITL-clean** | `results/v5_2_ppo_dr/baselines/selection_sitl_clean/...`（bc08/dag1/svpn_hg/w5） | `..._sitl_like_clean.yaml`（clean hover 几何），r0.5 | 230 | ⚠️ 有 W5 数据但**无 DR 候选**，不可比 |
| **Deep 0.25 selection** | `results/v5_2_ppo_dr/deep_r25_selection/{w5,bc_dr_dag2,ppo_dr}_hit025_seed400000/` | SITL-like 配置 + r=0.25，seed 400000+ | mixed 200 + hover 30 = 230 | ✅ 230/230 |
| **SITL（W5）** | `results/v5_2_ppo/sitl_run6_ppo05_repro/`（run5/run6/run6b/dry1）；`results/v5_2_ppo/sitl_run5_hit05/` | hover (5,5,−10)，0.5 m；run5 旧 00:05 二进制；run6/6b/dry1 当前 19:12 二进制；dry1 目标未稳定（0.6 m 松门限、无 settle） | 4 runs | run 级对比（非配对，方差大） |
| **SITL（PPO-DR + 对照）** | `results/v5_2_ppo/sitl_ppo_dr_runs/`；`variance_all.json`/`variance_all_tables.md` | 同上场景，当前 19:12 二进制；PPO 用 `hit05_params.yaml`（`max_jerk=25`）；BC 对照用交付默认（`max_jerk=10`） | PPO@0.5 ×5、BC@0.5 ×3、PPO@0.6 ×1、PPO@0.8 ×1，+BC@0.8 参考 | 分组对比 |
| **训练/模型元数据** | `checkpoints/ppo_v5_2/W5/{run_meta.json,eval_metrics.csv,train_metrics.csv}`；`checkpoints/ppo_v5_2_dr/main/{...}`；`checkpoints/ppo_policy_v5_2{,_dr}.meta.json`；ONNX `*_meta.json`；配置 `results/v5_2_ppo/experiments/configs/HG80_base.yaml`、`configs/svpn_ttc_v5_2_ppo_dr{,_eval,_sitl_like}.yaml` | — | — | 谱系/曲线 |

### 1.2 目录名与内容一致性审计（脚本 `audit`，44 个目录）

- **无命名/内容错配**：所有目录名中的 `hitXX`/`seedXXXXXX` 均与各自 `summary.json` 的 `hit_radius`、`evaluation_seed_ranges.mixed.start` 一致；`checkpoint` 字段与候选/基线身份一致（候选用 `checkpoints/ppo_v5_2_dr/main/upd16.pt`，与 `checkpoints/ppo_policy_v5_2_dr.pt` **sha256 相同**；W5 final 用 `checkpoints/ppo_policy_v5_2.pt`）。
- **易误读点**：
  - `final_sitl_like/ppo_dr_hit025_seed450000` 是 DR **r=0.25** 留出（seed 450000），不是 `deep_r25_selection`（seed 400000）；两者不可混用。
  - `final_dr/` 与 `final_sitl_like/` 只有 PPO-DR，**没有 W5 同 seed 对照**；W5 对比只能用 selection seed 700000/400000（配对），或 SITL 分组对比。`final_sitl_like` 虽命名 final，但 `summary.json` 的 `evaluation_split` 是 `selection`。
  - `selection_sitl_clean` 只有 W5/BC/教师基线，**缺 DR 候选**。
  - W5 candidate 自身只跑了 `selection_clean`/`selection_dr` 的 r=0.5；r=0.8 的 selection 只有 W5/基线（无 DR 候选）；`selection_dr` 在 r=0.8 有 W5 95.5% 但无 DR。
  - 旧 `results/v5_2_ppo/final/ppo_*` 是 **W5**（不是 DR）；DR 的 clean final 在 `results/v5_2_ppo_dr/final_clean/`。
  - `analysis/summary.md`/`summary.json`（本目录既有自动扫描，52 runs）用于速览；其 `final_*` 行把两个 seed 合并后仍标 n=200、且 `rollRMS` 等诊断按 320 回合（含 30 回合/模式）平均，与 mixed 200 的 hit 不同分母；**本报告所有数值均按 mixed/per-mode 明确分组重算**，与 summary.md 有差异处以本报告为准。
- **协议差异处理**：
  - W5 final `batch_size=6` vs DR final `batch_size=14`。两者均为 CPU batched，实现是**多进程 worker 各自 batch=1 精确路径**（`results/v5_2_ppo/analysis/eval_batch/benchmark.md`：100/100 回合逐字段一致、`min_dist` 差 0.0）；batch 只影响并发度，不构成指标混淆。
  - W5 final 运行早于新诊断字段（无 `roll_rms_deg`/`lateral_accel_rms`/`gps_proxy_min` 等），**配对 final 只比较共有字段**；诊断只在新增 selection/final_holdout 中比较（均为新代码）。
  - 旧 W5 final 与 DR final_clean 使用同一 clean 评估配置与相同 seed 块（已核 `evaluation_seed_ranges`、`evaluation_split=test`、`evaluation_device=cpu`）。

---

## 2. 模型、资产与动作差异

### 2.1 架构 / 契约 / 资产

| 项 | W5 | PPO-DR | 一致性 |
|---|---|---|---|
| 架构 | GRU Actor（obs 26 → hidden 128 → head 64 → 4-D tanh） | 同 | 参数键/形状完全相同 |
| Actor / Critic 参数 | 68,424 / 75,265（总 143,689） | 68,424 / 75,265（总 143,689） | ✅ |
| 契约 | feature_version 5、action_contract_version 2（`ned_acceleration_plus_relative_yaw_reference`）、dataset_schema_version 8、recurrent_reset_contract_version 2、camera `roc_fpv_camera_optical` + `camera_signature` + `camera_to_body`、yaw_delta_max_rad=π、feature_names 26 维 | 同 | ✅ 逐字段一致（`assets.contract.identical=true`） |
| Checkpoint sha256 | `2aaa31598b0e0ba1…c22ace29` | `1d4658f7ff8b82bf…d33f354e` | — |
| ONNX 大小 / sha256 | 275,934 B / `7d3930fe…` | 275,934 B / `b8114545…` | 结构/opset(17)/metadata 完全一致（`metadata_identical=true`，15 nodes） |
| ONNX parity（meta 记录） | 5.96e-7 | 8.94e-7 | 本次 100 步 torch-vs-ORT 重放误差 W5 1.37e-6 / DR 1.51e-6（逐 step batch=1，无 reset） |
| 选中 update / step | upd6 / 49,152 | upd16 / 131,072 | 两者均为各自 `best_summary` |
| 数据谱系 | clean Stage-A `data/v5_2_hg80_05`：teacher 900（320000+，hit 92.3%）+ val 150（420000+，93.3%）+ DAgger R1 +300（aggregate 1200，92.8%）；PPO init `bc_policy_v5_2_hg80_dagger1.pt`（`5af2c3e3…`） | DR Stage-A `data/v5_2_sitl_dr`：teacher 900（820000+，hit 81.2%）+ val 150（830000+，81.3%）+ DAgger R1 +300（aggregate 1200，80.8%）+ R2 +300（aggregate 1500，81.1%）；impairment episode_prob=0.75；PPO init `bc_policy_v5_2_sitl_dr_dagger2.pt`（`a84d2048…`） | 训练数据/种子块完全不重叠 |
| 训练配方 | clean（无 impairment），`w_smooth=0.05`，100k steps，13 updates，seed 43，`lr=3e-5`，`pi_weight=0.2`，`bc_reg=2.0`，`anchor=0.2`，GRU frozen | 75% impairment（latency 1–3 帧、近距 3.8→2.4 m burst 等），`w_smooth=0.10`，150k steps，19 updates，seed 43，其余同 W5 recipe（`pi_weight=0.2`、`bc_reg=2.0`、`anchor=0.2`、GRU frozen） | 仅感知条件/预算/w_smooth/init 不同 |

### 2.2 权重差异（`assets.weights`）

| 比较 | GRU L2 (rel / cos) | Head L2 (rel / cos) | log_std L2 | 全 actor L2 (rel / cos) |
|---|---|---|---|---|
| **W5 PPO → DR PPO** | 3.895 (10.5% / 0.9950) | 0.207 (2.27% / 0.9998) | 0.0018 | **3.900 (10.2% / 0.9953)** |
| W5 PPO vs W5 BC init | **0.000** | 0.026 (0.29% / 1.0000) | 2.321* | 2.322 (6.1% / 0.9982) |
| DR PPO vs DR BC init | **0.000** | 0.060 (0.66% / 1.0000) | 2.320* | 2.321 (5.9% / 0.9983) |
| W5 BC init vs DR BC init | 3.895 (10.5% / 0.9950) | 0.205 (2.24% / 0.9998) | 0 | 3.900 (10.2% / 0.9953) |

\* `log_std` 的 2.32 L2 是初始化差异而非学习结果：BC init 的 `log_std=[-1,-1,-1,-1]`，PPO 载入时按 `init_log_std=[-1.9,-1.9,-2.1,-2.6]` 重置为 anchor；训练后仅变化 ~0.001（W5 `[-1.9006,-1.8998,-2.0997,-2.5998]`，DR `[-1.8994,-1.8999,-2.0991,-2.5985]`）。两模型 `anchor_actor` 的 GRU/head 与各自 BC init 逐位相同。

**结论**：两模型的差异几乎完全由 Stage-A 数据/DAgger 初始化（GRU+head 差 10.2%）决定；PPO 阶段只微调输出头（W5 0.29%、DR 0.66%）。这也是理解后续“clean 上接近、DR/circle 上拉开、振荡差异”的关键：**DR 的域适应主要在 Stage-A 完成**。

### 2.3 固定观测集上的动作差异（确定性前向，完整 GRU 序列 + 逐 episode/`recurrent_reset` 重放）

数据集与协议：`data/v5_2_sitl_dr/teacher/validation/teacher_dataset.npz`（150 eps / 22,236 transitions，DR 验证）、`data/v5_2/teacher/validation/teacher_dataset.npz`（200 / 24,878，clean 验证）、`data/v5_2_hg80_05/teacher/validation/teacher_dataset.npz`（150 / 18,497，W5 教师验证）。`action` 列为 SVPN-HG 教师动作；动作物理量纲：ax/ay ×4.5 m/s²、az ×2.0 m/s²、yaw ×π rad。

| 数据集 | 比较 | 平均 L2 | 中位 / p95 | 各维平均 \|Δ\|（归一化） | 物理平均 \|Δ\|（m/s², m/s², m/s², rad） | L2>0.1 占比 | 饱和率 a/b |
|---|---|---:|---|---|---|---|---|
| **DR val** | **W5→DR PPO** | **0.0912** | 0.0667 / 0.2638 | [0.0401, 0.0240, 0.0640, 0.0048] | [0.180, 0.108, 0.128, 0.015] | 30.2% | 0.52% / 0.56% |
| DR val | clean init→DR init | 0.0900 | 0.0672 / 0.2384 | [0.0416, 0.0276, 0.0594, 0.0023] | [0.187, 0.124, 0.119, 0.007] | 32.3% | 0.53% / 0.58% |
| DR val | W5 init→W5 PPO | 0.0180 | 0.0171 / 0.0329 | [0.0111, 0.0056, 0.0093, 0.0019] | [0.050, 0.025, 0.019, 0.006] | 0% | — |
| DR val | DR init→DR PPO | 0.0331 | 0.0290 / 0.0747 | [0.0141, 0.0117, 0.0210, 0.0050] | [0.064, 0.053, 0.042, 0.016] | 1.0% | — |
| Clean val | W5→DR PPO | 0.0578 | 0.0406 / 0.1659 | [0.0235, 0.0177, 0.0400, 0.0041] | [0.106, 0.080, 0.080, 0.013] | 13.5% | 0.97% / 1.05% |
| Clean val | clean init→DR init | 0.0586 | 0.0421 / 0.1758 | [0.0237, 0.0197, 0.0403, 0.0019] | [0.107, 0.089, 0.081, 0.006] | 13.9% | — |
| HG80 val | W5→DR PPO | 0.0587 | 0.0429 / 0.1611 | [0.0202, 0.0171, 0.0434, 0.0042] | [0.091, 0.077, 0.087, 0.013] | 11.5% | 1.62% / 1.70% |

- 动作差异最大的是 **a_z（第 3 维）**，其次 a_x；yaw 维几乎不变（平均 0.005 归一化 ≈ 0.015 rad）。DR val 上 W5→DR 的逐维相关系数 [0.990, 0.997, 0.983, 0.998]。
- 对教师动作的平均 L2：DR val 上 W5 0.3396 / DR 0.3366（clean val 0.3403/0.3450；HG80 val 0.2411/0.2351）——两策略离教师都远大于彼此差异（0.091），说明 **PPO 相对 BC 教师有实质偏移，且 W5/DR 的差异主要是“另一种偏移方向”**。
- 动作差异按真实模式（DR val）：circle 0.0950、hover_escape 0.1017、random_walk 0.0884、sinusoidal 0.0773。

---

## 3. Clean final 严格配对（旧 W5 `results/v5_2_ppo/final/ppo_*` vs `final_clean/ppo_dr_*`）

配对键 = `(suite_mode, mode, episode_seed)`；每个半径 1200 个完全重合回合（mixed 400 + 每模式 200）。统计：McNemar 精确双侧检验（二元）、配对 bootstrap 10,000 次 95% CI、配对 t 检验（连续）。差值为 **DR − W5**；二元“DR win/loss”= W5 miss→DR hit / W5 hit→DR miss。

### 3.1 Mixed 400（各 2 seeds × 200）

| 指标（r=0.5） | W5 | PPO-DR | Δ (DR−W5) | 95% CI | 检验 p | DR win/loss/tie |
|---|---:|---:|---:|---|---:|---|
| hit | 91.25% | 92.00% | **+0.75 pp** | [−0.75, +2.50] | McNemar 0.549 | 7 / 4 / 389 |
| hit_visible | 89.25% | 90.50% | +1.25 pp | [−1.00, +3.50] | 0.405 | 14 / 9 / 377 |
| blind hit | 2.00% | 1.50% | −0.50 pp | [−2.25, +1.25] | 0.774 | 5 / 7 / 388 |
| fov_lost | 8.75% | 8.00% | −0.75 pp | [−2.50, +0.75] | 0.549 | — |
| min_dist (m) | 0.5352 | 0.5210 | **−0.0142** | [−0.0252, −0.0046] | t 0.0074 | — |
| visible_rate | 0.9047 | 0.9082 | +0.0035 | [−0.0064, +0.0136] | 0.497 | — |
| steps | 122.78 | 121.29 | −1.49 | [−4.79, +1.74] | 0.379 | — |
| action_override_rate | 0.0953 | 0.0919 | −0.0034 | [−0.0137, +0.0065] | 0.509 | — |
| teacher-student action L2 | 0.1789 | 0.1532 | −0.0257 | [−0.0301, −0.0215] | <1e-4 | — |

| 指标（r=0.8） | W5 | PPO-DR | Δ (DR−W5) | 95% CI | 检验 p | DR win/loss/tie |
|---|---:|---:|---:|---|---:|---|
| hit | 95.00% | 96.50% | **+1.50 pp** | [+0.25, +3.00] | McNemar 0.070 | 7 / 1 / 392 |
| hit_visible | 90.00% | 91.75% | +1.75 pp | [−0.75, +4.25] | 0.248 | 17 / 10 / 373 |
| blind hit | 5.00% | 4.75% | −0.25 pp | [−3.00, +2.50] | 1.000 | 14 / 15 / 371 |
| fov_lost | 5.00% | 3.50% | −1.50 pp | [−3.00, −0.25] | 0.070 | — |
| min_dist (m) | 0.8139 | 0.8030 | **−0.0109** | [−0.0192, −0.0036] | t 0.0071 | — |
| visible_rate | 0.9277 | 0.9360 | +0.0083 | [+0.0005, +0.0170] | 0.049 | — |
| steps | 114.00 | 110.93 | −3.07 | [−6.04, −0.41] | 0.035 | — |
| action_override_rate | 0.0725 | 0.0643 | −0.0082 | [−0.0171, −0.0005] | 0.052 | — |
| teacher-student action L2 | 0.1783 | 0.1523 | −0.0260 | [−0.0304, −0.0217] | <1e-4 | — |

**解读**：clean final 上 DR 的 hit 优势在 r0.5 mixed 不显著（+0.75pp，CI 跨 0），r0.8 mixed 边际显著（+1.5pp，CI 不跨 0，McNemar p=0.070）；但 `min_dist` 在两个半径均显著更小（−1.1~−1.4 cm），visible_rate 与 steps 在 r0.8 显著更好，`hit_visible`/blind 无显著差异。旧评估无 roll/latA 诊断字段，**clean final 无法比较振荡诊断**（见 §4）。

### 3.2 按模式（每模式 200 回合，2 seeds × 100）

| 模式 / 半径 | W5 hit | PPO-DR hit | Δ | McNemar p | W5 minD | DR minD | Δ minD |
|---|---:|---:|---:|---:|---:|---:|---:|
| circle r0.5 | 79.0% | **82.0%** | +3.0 pp | 0.146 | 0.6362 | 0.5961 | −0.0402 (p=0.005) |
| sinusoidal r0.5 | 95.5% | 95.0% | −0.5 pp | 1.000 | 0.5416 | 0.5400 | −0.0016 |
| random_walk r0.5 | 93.0% | 95.0% | +2.0 pp | 0.289 | 0.5126 | 0.5066 | −0.0060 |
| hover_escape r0.5 | 99.5% | 99.0% | −0.5 pp | 1.000 | 0.4905 | 0.4910 | +0.0005 |
| circle r0.8 | 83.5% | **87.5%** | **+4.0 pp** | **0.0078** | 0.8804 | 0.8495 | −0.0309 (p=0.013) |
| sinusoidal r0.8 | 96.5% | 96.5% | 0.0 | 1.000 | 0.8287 | 0.8267 | −0.0020 |
| random_walk r0.8 | 98.5% | 98.5% | 0.0 | 1.000 | 0.7989 | 0.7986 | −0.0002 |
| hover_escape r0.8 | 100.0% | 100.0% | 0.0 | 1.000 | 0.7887 | 0.7891 | +0.0004 |

- 全部 1200 回合（mixed + 4 模式）：r0.5 hit 91.58%→92.50%（+0.92pp，p=0.090，CI [0.00, +1.92]）；r0.8 94.75%→95.92%（+1.17pp，p=0.0005，CI [+0.58, +1.83]）。
- 分 seed（mixed 200）：r0.5 seed 950000 91.0→93.0（+2.0pp，p=0.219）、seed 1700000 91.5→91.0（−0.5pp，p=1.0）；r0.8 分别 95.5→97.0（+1.5pp，p=0.25）与 94.5→96.0（+1.5pp，p=0.375）。**r0.5 的 +0.75pp 完全由 seed 950000 驱动**。
- **结论**：clean 上 PPO-DR 的提升是“小步、方向一致但多数不显著；circle 与 r0.8 更明显”。文档中“clean final 92.0% vs 91.3%（+0.7pp）”与本文一致；但配对 CI 显示不能称“显著优于 W5”。

### 3.3 旧 final 中的基线上下文（同 seeds/协议，供定位；来源 `results/v5_2_ppo/final/{bc,bc_hg_dagger1,svpn_hg}_*`）

| 模型（clean final, 400 mixed） | r0.5 hit | r0.5 circle | r0.5 minD | r0.8 hit | r0.8 circle | r0.8 minD |
|---|---:|---:|---:|---:|---:|---:|
| BC 交付基线（0.8 m） | 82.0% | 55.0% | 0.629 | 88.25% | 71.5% | 0.885 |
| Clean DAgger1（W5 Stage-A init） | 89.25% | 80.0% | 0.537 | 95.0% | 84.5% | 0.813 |
| SVPN-HG80 教师 | 92.75% | 83.0% | 0.516 | 96.75% | 91.0% | 0.800 |
| W5（旧候选） | 91.25% | 79.0% | 0.535 | 95.0% | 83.5% | 0.814 |
| **PPO-DR（新候选）** | **92.0%** | **82.0%** | **0.521** | **96.5%** | **87.5%** | **0.803** |

PPO-DR 在 clean 上已基本追平 HG80 教师（mixed 差 0.75pp，circle 差 1.0pp），而 W5 相对教师低 1.5pp/4.0pp。

---

## 4. Selection 配对（新评估代码；含振荡/横向诊断）

配对键同上；差值 DR−W5。**诊断字段仅在新的 selection/final_holdout 运行中存在**，旧 W5 final 无。

### 4.1 Clean selection r0.5（seeds 700000+，mixed 200；`baselines/selection_clean/w5_hit05_seed700000` vs `candidates/main_upd16/...`）

| 指标 | W5 | PPO-DR | Δ | 95% CI | p |
|---|---:|---:|---:|---|---:|
| hit (mixed 200) | 94.5% | 93.5% | −1.0 pp | [−4.0, +1.5] | McNemar 0.727 |
| hit_visible | 91.0% | 92.0% | +1.0 pp | [−2.5, +4.5] | 0.791 |
| blind hit | 3.5% | 1.5% | −2.0 pp | [−5.0, +1.0] | 0.344 |
| min_dist (m) | 0.5306 | 0.5292 | −0.0014 | [−0.0091, +0.0073] | 0.741 |
| visible_rate | 0.9272 | 0.9200 | −0.0073 | [−0.0250, +0.0097] | 0.411 |
| roll_rms_deg | 5.039° | 5.068° | +0.029° | [−0.084, +0.144] | 0.621 |
| lateral_accel_rms | 2.085 | 2.103 | +0.018 | [−0.000, +0.035] | 0.056 |
| lateral_accel_p95 | 3.400 | 3.490 | **+0.091** | [+0.030, +0.153] | 0.004 |
| lateral_action_delta_rms | 1.556 | 1.591 | **+0.034** | [+0.002, +0.067] | 0.042 |
| lateral_turn_gt60_per_s | 2.039 | 2.105 | +0.066 | [−0.023, +0.151] | 0.144 |
| gps_proxy_min | 0.8603 | 0.8381 | −0.0222 | [−0.0570, +0.0126] | 0.206 |
| circle30 hit | 86.67% | 86.67% | 0.0 | — | 1.0 |
| all 320 hit | 95.0% | 94.38% | −0.62 pp | [−2.50, +0.94] | 0.727 |

### 4.2 DR selection r0.5（seeds 700000+，`selection_dr/{w5,candidates}`）

| 指标 | W5 | PPO-DR | Δ | 95% CI | p |
|---|---:|---:|---:|---|---:|
| hit (mixed 200) | 88.5% | 86.5% | −2.0 pp | [−6.5, +2.5] | McNemar 0.524 |
| **hit_visible** | 37.0% | **45.0%** | **+8.0 pp** | [−0.5, +16.5] | 0.089 |
| **blind hit** | 51.5% | **41.5%** | **−10.0 pp** | [−19.0, −1.0] | 0.040 |
| fov_lost | 11.5% | 13.5% | +2.0 pp | [−2.5, +6.5] | 0.524 |
| min_dist (m) | 0.5795 | 0.6051 | **+0.0256** | [+0.0035, +0.0521] | 0.042 |
| visible_rate | 0.8523 | 0.8451 | −0.0072 | [−0.0356, +0.0217] | 0.632 |
| roll_rms_deg | 5.775° | 6.003° | **+0.228°** | [+0.074, +0.384] | 0.0045 |
| lateral_accel_rms | 2.142 | 2.230 | **+0.088** | [+0.059, +0.116] | <1e-4 |
| lateral_accel_p95 | 3.343 | 3.499 | **+0.156** | [+0.068, +0.245] | 0.0007 |
| lateral_action_delta_rms | 0.797 | 0.851 | **+0.054** | [+0.026, +0.083] | 0.0003 |
| lateral_turn_gt60_per_s | 0.369 | 0.422 | +0.052 | [−0.005, +0.109] | 0.074 |
| gps_proxy_min | 0.8588 | 0.8934 | +0.0346 | [−0.0032, +0.0717] | 0.075 |
| impairment_bursts | 0.840 | 0.845 | +0.005 | [−0.10, +0.11] | 0.927 |
| reacquire_count | 0.590 | 0.625 | +0.035 | [−0.055, +0.145] | 0.492 |
| circle30 hit | 73.33% | **83.33%** | +10.0 pp (3 vs 0 flips) | — | 0.25 |
| all 320 hit | 88.44% | 87.81% | −0.62 pp | [−4.06, +2.81] | 0.856 |

**解读**：DR 条件下 DR 候选把“可见命中”从 37% 提到 45%（+8pp，边际），把盲命中和 fov_lost 转移；但总 hit 略降（−2pp，不显著），且 **min_dist 更差**（+2.6cm）、**roll/横向加速度/横向动作抖动显著更大**。也就是：**DR 候选在受损感知下更倾向于“看得见地命中”，但代价是更激进的横向机动与稍差的近距几何**；circle30 是明确赢点（73.3→83.3）。

### 4.3 SITL-like selection r0.5（seeds 400000+；`selection_sitl_like`，mixed 200 + hover 30）

| 指标（mixed 200） | W5 | PPO-DR | Δ | 95% CI | p |
|---|---:|---:|---:|---|---:|
| hit | 99.0% | 99.0% | 0.0 pp | [−1.5, +1.5] | 1.0 |
| hit_visible | 50.5% | 50.0% | −0.5 pp | [−10.0, +8.5] | 1.0 |
| blind hit | 48.5% | 49.0% | +0.5 pp | [−8.5, +9.5] | 1.0 |
| min_dist (m) | 0.6116 | 0.6124 | +0.0009 | [−0.0021, +0.0042] | 0.598 |
| roll_rms_deg | **2.929°** | **3.902°** | **+0.974°** | [+0.837, +1.107] | <1e-4 |
| lateral_accel_rms | **1.723** | **2.005** | **+0.282** | [+0.241, +0.325] | <1e-4 |
| lateral_accel_p95 | 2.528 | 2.998 | +0.470 | [+0.397, +0.546] | <1e-4 |
| lateral_action_delta_rms | 0.690 | 0.784 | +0.094 | [+0.072, +0.117] | <1e-4 |
| lateral_turn_gt60_per_s | 0.324 | 0.489 | +0.165 | [+0.120, +0.210] | <1e-4 |
| gps_proxy_min | 1.0182 | 1.0148 | −0.0034 | [−0.0421, +0.0355] | 0.865 |
| impairment_bursts | 0.745 | 0.680 | −0.065 | [−0.155, +0.030] | 0.174 |
| hover30 hit | 96.67% | 100.0% | +3.33 pp | [0, +10] | 1.0 |
| all 230 hit | 98.70% | 99.13% | +0.43 pp | [−0.87, +2.17] | 1.0 |

**解读**：在 SITL 几何（远距 hover + 保守损伤）下两者 hit 天花板、minD 完全持平；但 **DR 的 roll/横向振荡显著比 W5 大**（+0.97°、+0.28 m/s²）。这与 SITL 中 DR 接近速度更快（5.6–6.5 m/s vs W5 4.3–5.0 m/s）一致：DR 策略更“猛”。对照 BC-DR init（`selection_sitl_like/bc_dr_dag2`）：init roll 4.03°、latA 2.03、hit 99.0%；PPO 头更新把 roll 降到 3.90°（相对 init −0.13°，较 deep 中显著）、hit_vis 46→50%，但整体仍高于 W5/BC0.8（1.58°/1.36）。

### 4.4 Deep 0.25 m selection（seeds 400000+；`deep_r25_selection`，mixed 200 + hover 30）

| 指标（mixed 200） | W5 | PPO-DR | Δ | 95% CI | p |
|---|---:|---:|---:|---|---:|
| hit | 93.0% | 92.0% | −1.0 pp | [−5.0, +3.0] | 0.815 |
| hit_visible | 43.0% | 45.5% | +2.5 pp | [−7.0, +12.0] | 0.675 |
| blind hit | 50.0% | 46.5% | −3.5 pp | [−12.5, +5.5] | 0.525 |
| min_dist (m) | 0.3708 | 0.3732 | +0.0024 | [−0.0029, +0.0085] | 0.411 |
| gps_proxy_min | 0.7252 | 0.7245 | −0.0007 | [−0.0376, +0.0351] | 0.968 |
| roll_rms_deg | 2.940° | 3.916° | +0.976° | [+0.842, +1.115] | <1e-4 |
| lateral_accel_rms | 1.724 | 2.006 | +0.282 | [+0.240, +0.323] | <1e-4 |
| lateral_action_delta_rms | 0.706 | 0.801 | +0.095 | [+0.071, +0.120] | <1e-4 |
| hover30 hit | 90.0% | 96.67% | +6.67 pp (3 vs 1 flips) | [−6.7, +20.0] | 0.625 |
| all 230 hit | 92.61% | 92.61% | 0.0 | [−3.91, +3.91] | 1.0 |

对照 `bc_dr_dag2`（`deep_r25_selection/bc_dr_dag2_hit025_seed400000`）：mixed hit 91.5%、hit_visible 37.0%、blind 54.5%、hover30 hit 90.0%、roll 4.04°、latA 2.03。PPO-DR 相对 DR init：hit +0.5pp（p=1.0）、hit_vis +8.5pp（p=0.100）、blind −8.0pp（p=0.133）、roll −0.127°（p=0.0028）、turn_gt60 +0.071（p=0.0085）。即 **PPO 头更新在 deep 0.25 上带来可见命中比例提升与 roll 小幅下降，但横向换向更频繁**。

### 4.5 Selection 基线上下文（mixed 200；新评估代码，供定位）

| 条件 / 模型 | hit | hit_visible | blind | fov_lost | minD | roll° | latA | dA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| clean r0.5 · BC0.8 | 80.5% | 77.0% | 3.5% | 19.5% | 0.632 | 4.15 | 1.75 | 0.95 |
| clean r0.5 · clean DAgger1 | 93.0% | 91.0% | 2.0% | 7.0% | 0.534 | 5.04 | 2.03 | 1.58 |
| clean r0.5 · SVPN-HG80 | 93.5% | 92.0% | 1.5% | 6.5% | 0.525 | 5.05 | 2.06 | 1.68 |
| clean r0.5 · W5 | 94.5% | 91.0% | 3.5% | 5.5% | 0.531 | 5.04 | 2.09 | 1.56 |
| clean r0.5 · **PPO-DR** | 93.5% | 92.0% | 1.5% | 6.5% | 0.529 | 5.07 | 2.10 | 1.59 |
| clean r0.8 · W5 | 96.5% | 95.5% | 1.0% | 3.5% | 0.816 | 4.98 | 2.08 | 1.52 |
| DR r0.5 · BC0.8 | 76.5% | 28.5% | 48.0% | 23.5% | 0.693 | 4.27 | 1.72 | 0.46 |
| DR r0.5 · clean DAgger1 | 84.0% | 34.0% | 50.0% | 16.0% | 0.638 | 5.85 | 2.07 | 0.81 |
| DR r0.5 · BC-DR dagger2（DR init） | 86.0% | 38.0% | 48.0% | 14.0% | 0.608 | 6.19 | 2.25 | 0.84 |
| DR r0.5 · SVPN-HG80 | 83.5% | 37.0% | 46.5% | 16.5% | 0.632 | 6.19 | 2.26 | 0.93 |
| DR r0.5 · W5 | 88.5% | 37.0% | 51.5% | 11.5% | 0.579 | 5.77 | 2.14 | 0.80 |
| DR r0.5 · **PPO-DR** | 86.5% | 45.0% | 41.5% | 13.5% | 0.605 | 6.00 | 2.23 | 0.85 |
| DR r0.8 · W5 | 95.5% | 43.0% | 52.5% | 4.5% | 0.856 | 5.74 | 2.14 | 0.78 |
| SITL-like r0.5 · BC0.8 | 99.5% | 54.0% | 45.5% | 0.5% | 0.610 | 1.58 | 1.36 | 0.37 |
| SITL-like r0.5 · BC-DR dagger2 | 99.0% | 46.0% | 53.0% | 1.0% | 0.624 | 4.03 | 2.03 | 0.77 |
| SITL-like r0.5 · W5 | 99.0% | 50.5% | 48.5% | 1.0% | 0.612 | 2.93 | 1.72 | 0.69 |
| SITL-like r0.5 · **PPO-DR** | 99.0% | 50.0% | 49.0% | 1.0% | 0.612 | 3.90 | 2.00 | 0.78 |
| Deep r0.25 · BC-DR dagger2 | 91.5% | 37.0% | 54.5% | 8.5% | 0.383 | 4.04 | 2.03 | 0.78 |
| Deep r0.25 · W5 | 93.0% | 43.0% | 50.0% | 7.0% | 0.371 | 2.94 | 1.72 | 0.71 |
| Deep r0.25 · **PPO-DR** | 92.0% | 45.5% | 46.5% | 8.0% | 0.373 | 3.92 | 2.01 | 0.80 |

（注：clean/DR selection 的 `roll`/`latA`/`dA` 为 **mixed 200** 的 nanmean；既有 `analysis/summary.md` 中这两列按 320 回合计，数值略低，例如 PPO-DR DR 条件 roll 5.84° vs 本文 mixed 6.00°。）

### 4.6 PPO 头部更新的独立贡献（配对，mixed 200；Stage-A init 作为参照）

| 对比 | hit | hit_visible | blind | minD | roll° | 说明 |
|---|---|---|---|---|---|---|
| **clean**：clean DAgger1 → W5 PPO | 93.0→94.5%（+1.5pp，p=0.51） | 91.0→91.0% | 2.0→3.5% | 0.5344→0.5306（p=0.68） | 5.04→5.04° | W5 PPO 头更新主要提 hit，不改善振荡 |
| **DR**：clean DAgger1 → W5 PPO | 84.0→88.5%（+4.5pp，p=0.078） | 34.0→37.0% | 50.0→51.5% | 0.6378→0.5795（p=0.025） | 5.85→5.77° | W5 PPO 在 DR 上提升 hit/minD |
| **DR**：BC-DR dagger2（DR init）→ PPO-DR | 86.0→86.5%（+0.5pp，p=1.0） | 38.0→45.0%（+7.0pp，p=0.125） | 48.0→41.5% | 0.6080→0.6051（p=0.86） | 6.19→6.00° | DR PPO 头更新主要把命中从盲命中转为可见命中 |
| **SITL-like**：BC-DR dagger2 → PPO-DR | 99.0→99.0% | 46.0→50.0% | 53.0→49.0% | 0.6245→0.6124（p=0.33） | 4.03→3.90° | 轻微改善 |
| **DR**：BC-DR dagger2 → W5 PPO | 86.0→88.5%（+2.5pp，p=0.38） | 38.0→37.0% | 48.0→51.5% | 0.6080→0.5795（p=0.11） | 6.19→5.77° | W5 仍略占 hit/minD，但可见命中低 |

**归因**：W5 vs PPO-DR 的差异 ≈“Stage-A init 差异”+“各自 PPO 头微调”。DR 的 hit_visible/blind 优势在 **DR init 已经存在**（38% vs clean DAgger1 34%），PPO 头在 DR 上再 +7pp；W5 的 hit/minD 优势则部分来自其 PPO 头在 DR 上的 +4.5pp/+0.058m。clean 上两者几乎同源，PPO-DR 的 circle 优势来自 DR init（BC-DR dagger2 clean circle30 90.0% vs clean DAgger1 90.0%？两者相同；PPO 头在 clean 上 W5 86.7%、DR 86.7% 也相同）——注意 clean selection 的 circle30 仅 30 回合，噪声大；**clean final circle 200 回合的 +3/+4pp 才是可靠证据**。

---

## 5. 仅 PPO-DR 的留出块（不可与 W5 配对，仅报告绝对表现）

### 5.1 DR final（seeds 950000/1700000，`final_dr/ppo_dr_hit05_seed*`，r0.5，100% conservative impairment）

| 指标（mixed） | 合并 400 | seed 950000（200） | seed 1700000（200） |
|---|---:|---:|---:|
| hit | **86.5%** | 84.0% | 89.0% |
| hit_visible | 35.25% | 33.5% | 37.0% |
| blind hit | 51.25% | 50.5% | 52.0% |
| min_dist (m) | 0.667 | 0.730 | 0.604 |
| roll_rms_deg | 5.65° | 5.66° | 5.65° |
| lateral_accel_rms | 2.16 | 2.15 | 2.17 |

对照**不可配对**的 W5 DR selection（seed 700000，200 回合）：W5 88.5% / visible 37.0% / blind 51.5% / minD 0.579 / roll 5.77°。DR final 86.5%（84.0–89.0）与 DR selection 86.5% 一致，说明其 DR 表现在独立最终种子上稳定；但 W5 未在 final_dr 上运行，**不能据此下“DR 在 DR 条件下落后 W5 2pp”的最终结论**（仅 selection 配对支持 −2pp，不显著）。

### 5.2 SITL-like final holdout（seed 450000，`final_sitl_like/ppo_dr_hit{05,025}_seed450000`，`split=selection`）

| 条件（PPO-DR only） | mixed hit | mixed hit_visible | mixed minD | mixed roll° | hover30 hit | hover30 minD |
|---|---:|---:|---:|---:|---:|---:|
| r0.5（seed 450000） | 96.5% | 47.0% | 1.282* | 3.84° | 100.0% | 0.481 |
| r0.25（seed 450000） | 91.0% | 41.0% | 1.046* | 3.86° | 96.7% | **0.234** |

\* mixed mean minD 被 ~7/200 个“初始即在画面外、从未检测”的 az-edge 回合抬高（`meta` 注释；所有策略相同）。W5 在相同 SITL-like 几何（seed 400000）为：r0.5 mixed 99.0%/hover90.0%（`selection_sitl_like`）、r0.25 mixed 93.0%/hover90.0%（`deep_r25_selection`）。**由于 seed 块不同（450000 vs 400000），不构成配对对比**；只能说明 DR 在独立 holdout 上 r0.25 hover 命中 96.7%、minD 0.234 m 与 selection 一致。

---

## 6. SITL 证据（hover (5,5,−10)，hit_radius=0.5 m，`results/v5_2_ppo/sitl_*`）

数据源：`results/v5_2_ppo/sitl_ppo_dr_runs/variance_all.json` / `variance_all_tables.md`（15 runs，含 W5 4 轮、DR 10 轮、BC@0.8 参考）；W5 细节见 `results/v5_2_ppo/sitl_run6_ppo05_repro/README.md`。

### 6.1 逐 run 结果

| run | 模型/设置 | 二进制 | 目标@RL ready err | 判定 | local min (m) | GPS min (m) | node hit | TL RL+s | TL−closest (s) | 峰值接近 (m/s) | gap@峰值 (m) | 隐含时延 (s) | target knock (m) | deadline misses |
|---|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| W5 run5 | W5@0.5 | 旧 00:05 | 0.147 | FAIL_POLICY_MISS | 0.877 | 1.299 | no | 19.96 | +3.76 | 4.27 | 0.475 | 0.111 | 0.032 | 0 |
| W5 run6 | W5@0.5 | 19:12 | 0.137 | FAIL_POLICY_MISS | **12.161** | 12.236 | no | 23.63 | +7.96 | 0.95 | 0.153 | 0.161 | 0.030 | 0 |
| W5 run6b | W5@0.5 | 19:12 | 0.107 | FAIL_POLICY_MISS | 0.654 | 0.891 | no | 21.45 | +3.89 | 4.98 | 0.467 | 0.094 | 0.044 | 1 |
| W5 dry1 | W5@0.5（目标未稳定） | 19:12 | 0.492 | FAIL_GPS_HIT_MISSED | 0.231 | 0.513 | no | 29.47 | +11.85 | 4.16 | 0.526 | 0.126 | 5.031 | 0 |
| PPO-DR run1 | DR@0.5 | 19:12 | 0.122 | **PASS** | 0.174 | 0.404 | yes | — | — | 5.64 | 0.491 | 0.087 | 1.292 | 0 |
| PPO-DR run2 | DR@0.5 | 19:12 | 0.096 | FAIL_GPS_HIT_MISSED | 0.235 | 0.539 | no | 19.72 | +4.01 | 5.76 | 0.584 | 0.101 | 0.731 | 0 |
| PPO-DR run3 | DR@0.5 | 19:12 | 0.107 | FAIL_GPS_HIT_MISSED | 0.365 | 0.737 | no | 19.64 | +4.08 | 5.87 | 0.598 | 0.102 | 0.216 | 1 |
| PPO-DR run4 | DR@0.5 | 19:12 | 0.150 | FAIL_GPS_HIT_MISSED | **0.129** | 0.575 | no | 19.04 | +4.15 | 6.49 | 0.622 | 0.096 | 3.107 | 1 |
| PPO-DR run5 | DR@0.5 | 19:12 | 0.127 | FAIL_GPS_HIT_MISSED | 0.353 | 0.601 | no | 18.85 | +4.32 | 5.85 | 0.445 | 0.076 | 0.393 | 0 |
| PPO-DR @0.6 | DR@0.6 | 19:12 | 0.133 | FAIL_GPS_HIT_MISSED | 0.405 | 0.602 | no | 18.41 | +4.05 | 5.75 | 0.633 | 0.110 | 0.032 | 0 |
| PPO-DR @0.8 | DR@0.8 | 19:12 | 0.135 | **PASS** | 0.490 | 0.608 | yes | — | — | 5.34 | 0.597 | 0.112 | 0.020 | 0 |
| BC@0.5 #1 | BC@0.5（默认 max_jerk=10） | 19:12 | 0.102 | **PASS** | 0.215 | 0.398 | yes | — | — | 5.95 | 0.552 | 0.093 | 3.753 | 0 |
| BC@0.5 #2 | BC@0.5 | 19:12 | 0.090 | FAIL_GPS_HIT_MISSED | 0.236 | 0.552 | no | 18.97 | +4.11 | 6.08 | 0.639 | 0.105 | 0.682 | 1 |
| BC@0.5 #3 | BC@0.5 | 19:12 | 0.055 | **PASS** | 0.126 | 0.440 | yes | — | — | 5.63 | 0.547 | 0.097 | 7.311 | 0 |
| BC@0.8 参考 run4 | BC@0.8 | pre-harness | 0.981（未稳定） | PASS | 0.229 | — | yes | — | — | — | — | — | 6.784 | 0 |

### 6.2 分组统计（来源 `sitl` 节点）

| 组 | n | 判定分布 | local min 均值/范围 | local≤0.5 | GPS min 均值/范围 | node hit | TL RL+s | TL−closest | 峰值接近均值 | 隐含时延均值 | knock 均值 | dm=1 轮数 |
|---|---:|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| **PPO-DR @0.5** | 5 | 1 PASS + 4 FAIL_GPS_HIT_MISSED | 0.251 / 0.129–0.365 | **5/5** | 0.571 / 0.404–0.737 | **1/5** | 18.85–19.72（失败轮） | +4.01–+4.32 | 5.92 | 0.092 | 1.15 | 2/5 |
| W5 @0.5 稳定 3 轮（run5/6/6b） | 3 | 3 FAIL_POLICY_MISS | 4.564* / 0.654–12.161（中位 0.877） | **0/3** | 4.809* / 0.891–12.236（中位 1.299） | 0/3 | 19.96/23.63/21.45 | +3.76/+7.96/+3.89 | 3.40 | 0.122 | 0.035 | 1/3 |
| W5 @0.5 当前二进制稳定 2 轮（run6/6b） | 2 | 2 FAIL_POLICY_MISS | 6.408* / 0.654–12.161 | 0/2 | 6.564* | 0/2 | 23.63/21.45 | +7.96/+3.89 | 2.97 | 0.128 | 0.037 | 1/2 |
| W5 @0.5 全部 4 轮（含 dry1） | 4 | 3 FAIL_POLICY_MISS + 1 FAIL_GPS_HIT_MISSED | 中位 0.765 / 0.231–12.161 | 1/4（仅 dry1） | 0.513–12.236 | 0/4 | 19.96–29.47 | +3.76–+11.85 | — | — | — | 1/4 |
| BC @0.5 | 3 | 2 PASS + 1 FAIL_GPS_HIT_MISSED | 0.192 / 0.126–0.236 | 3/3 | 0.463 / 0.398–0.552 | 2/3 | 18.97 | +4.11 | 5.88 | 0.098 | 3.92 | 1/3 |
| PPO-DR @0.6 | 1 | FAIL_GPS_HIT_MISSED（差 2.0 mm） | 0.405 | 1/1 | 0.602 | 0/1 | 18.41 | +4.05 | 5.75 | 0.110 | 0.032 | 0/1 |
| PPO-DR @0.8 | 1 | PASS（余量 3.1 mm） | 0.490 | 1/1 | 0.608 | 1/1 | — | — | 5.34 | 0.112 | 0.020 | 0/1 |

\* 均值被 run6 的 12.16 m 离群强烈拉高；W5 稳定轮中位数 0.877 m 更代表性。

统计检验（Fisher 精确）：
- local≤0.5：W5 稳定 3 轮 0/3 vs DR 5/5 → **p=0.018**；仅当前二进制 W5 0/2 vs DR 5/5 → **p=0.048**；含 dry1 的 W5 1/4 vs DR 5/5 → p=1.0（dry1 非等价配置：目标未稳定、0.6 m 松门限/null settle）。
- node GPS hit：W5 全部 0/4 vs DR 1/5 → p=1.0（样本量太小，无法宣称差异）。

### 6.3 SITL 结论与前提

1. **策略到达能力**：W5 稳定 3 轮全部 >0.5 m（0.654–12.161 m），且 run6 在 ~12 m 处因早段 TTC/特征抖动→振荡→丢目标；DR 5/5 到达 0.129–0.365 m，失败轮 TL 均在最近点后 +4.01–4.32 s（ARD 近距失锁 → coast → 4.1 s 后 TRACK_LOST），说明“到不了/远距发散”问题已消除。
2. **0.5 m GPS 命中仍不可靠**：DR 1/5 PASS；4 个失败轮 local 0.129–0.365 m 但 GPS min 0.539–0.737 m；DR@0.6 差 2.0 mm、DR@0.8 仅余 3.1 mm（单次）。GPS−local gap 与 0.08–0.11 s 时延、~0.9 m EPH 量级一致；BC@0.5 2/3 PASS 也伴随大 knock（3.75/7.31 m）。
3. **碰撞/过冲风险**：DR@0.5 的 PASS 轮 knock 1.29 m，run4 local 0.129 m knock 3.11 m；W5 稳定轮 knock 0.03–0.04 m（未接触）。DR@0.8 干净掠过（knock 0.02 m）。若要求“命中且不撞”，0.5 m 口径本身不安全。
4. **必须保留的 caveat**：W5 run5 用旧 00:05 二进制（源码 `bfc7b052…`），run6/6b/dry1 与所有 DR run 用当前 19:12 二进制（`e6a245cc…`，差异主要在 `handleTrackLost` 搜索方向）；W5 与 DR PPO 使用同一 `hit05_params.yaml`（`max_jerk=25`），BC 对照用交付默认 `max_jerk=10`，故 BC 与 PPO 非完全同参数；dry1 目标未稳定（err 0.492 m）不应当作 W5 等价稳定样本；单场景 hover、run 数少、方差大；`control_deadline_misses=1` 在 DR 2/5、W5 1/4、BC 1/3 出现，均在启动/起飞阶段，无推理错误。

---

## 7. 训练曲线、谱系与选择

### 7.1 谱系与配置（`checkpoints/ppo_v5_2/W5/run_meta.json`、`checkpoints/ppo_v5_2_dr/main/run_meta.json`；数据计数由 `compare_dr_vs_w5.py` 从 npz 读取）

| 项 | W5 | PPO-DR main |
|---|---|---|
| 训练配置 | `results/v5_2_ppo/experiments/configs/HG80_base.yaml`（clean，无 impairment） | `configs/svpn_ttc_v5_2_ppo_dr.yaml`（75% impairment，`w_smooth=0.10`，target_mode_probs [0.25,0.25,0.35,0.15]） |
| Stage-A 数据 | `data/v5_2_hg80_05`：teacher 900（320000–320899，hit 92.3%）+ val 150（420000–420149，93.3%）+ DAgger R1 增 300（aggregate 1200，92.8%，seeds 520000+） | `data/v5_2_sitl_dr`：teacher 900（820000–820899，hit 81.2%，impairment 0.75）+ val 150（830000–830149，81.3%）+ DAgger R1 增 300（aggregate 1200，80.8%）+ R2 增 300（aggregate 1500，81.1%，seeds 840300–840599） |
| Stage-A BC init | `bc_policy_v5_2_hg80_dagger1.pt`（`5af2c3e3…`，val loss 0.00353，bc_epoch 12） | `bc_policy_v5_2_sitl_dr_dagger2.pt`（`a84d2048…`，val loss 0.00377，bc_epoch 6） |
| PPO init / anchor | `checkpoints/ppo_v5_2/hg_bc_dagger1.pt`（与 Stage-A BC 同 hash） | `checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt` |
| 超参（共同） | num_envs 32、rollout 256、epochs 4、minibatch 4、γ 0.995、GAE 0.95、clip 0.15、target_kl 0.01、lr 3e-5（GRU frozen）、pi_weight 0.2、bc_reg 2.0、anchor 0.2、close_band 1.5 m、boost 2.0、anchor_scale 0.25、seed 43 | 同 |
| 差异 | total_steps 100k；`w_smooth=0.05`；无 impairment；13 updates / 106,496 steps | total_steps 150k；`w_smooth=0.10`；impairment 0.75（latency 1–3 帧、近距 3.8→2.4 m burst、pixel noise 等）；19 updates / 155,648 steps |
| 内部评估 | clean，seeds 700000/710000，mixed 100 + circle 30 + baseline@0.8 100 | 训练配置的 75% impairment 预设，同 seeds/回合数 |
| BC baseline 内部评估（target 0.5 / circle / baseline 0.8） | 91.0% / 90.0% / 93.0% | 79.0% / 70.0% / 86.0% |
| 选中 update | **upd6**（step 49,152；best_summary，eval 中 upd4/upd6 均 improved） | **upd16**（step 131,072；upd4/upd10/upd16 均 improved） |
| 训练耗时 | 420.3 s（2026-12-18 01:54–02:01） | 498.3 s（2026-12-20 22:32–22:40） |

### 7.2 内部评估曲线（`eval_metrics.csv`）

| update | step | W5 target hit | W5 minD | W5 circle30 | W5 baseline08 hit | DR target hit* | DR minD* | DR circle30* | DR baseline08 hit* |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 16,384 | 91% | 0.558 | 90.0% | 93% | 79% | 0.644 | 70.0% | 86% |
| 4 | 32,768 | 91% | 0.550 | 86.7% | 93% | 80% | 0.663 | 80.0% | 89% |
| 6 | 49,152 | **93%** | **0.543** | 86.7% | 95% | 79% | 0.598 | 66.7% | 89% |
| 8 | 65,536 | 91% | 0.548 | 80.0% | 95% | 73% | 0.621 | 80.0% | 85% |
| 10 | 81,920 | 91% | 0.546 | 83.3% | 95% | 81% | 0.703 | 76.7% | 88% |
| 12 | 98,304 | 93% | 0.546 | 76.7% | 95% | 80% | 0.648 | 76.7% | 90% |
| 13 | 106,496 | 91% | 0.559 | 76.7% | 95% | — | — | — | — |
| 14 | 114,688 | — | — | — | — | 80% | 0.665 | 76.7% | 92% |
| 16 | 131,072 | — | — | — | — | **81%** | **0.592** | 76.7% | 90% |
| 18 | 147,456 | — | — | — | — | 78% | 0.623 | 70.0% | 88% |
| 19 | 155,648 | — | — | — | — | 77% | 0.633 | 83.3% | 90% |

\* DR 列为内部 75% impairment 预设，**不能与 W5 的 clean 列直接横比**（W5 93% vs DR 81% 不是同一环境）。W5 曲线在 upd6 达到 best（target 93%、baseline 95%、minD 0.543）；DR 曲线在 impaired 环境波动大（73–81%），upd16 因 target 81% + baseline 90% + minD 0.592 成为 best。DR 的 150k 预算下 upd16 之后（18/19）内部 target 回落到 78/77%，说明最终 upd16 选择合理。

**协议对账**：
- W5 内部 eval（clean；seeds 700000–700099；mixed 100 / circle 30）与 offline clean selection 的前 100 回合**逐项一致**：93.0% / 86.7% / minD 0.5433；说明 W5 内部曲线与 offline clean selection 同协议，可用作 clean 参照。
- DR 内部 eval（training config，75% impairment + 其参数）与 offline `selection_dr`（`svpn_ttc_v5_2_ppo_dr_eval.yaml`，100% impairment + 不同 latency/burst 参数）**不是同一协议**：同一 upd16/前 100 seeds，内部 81.0%/circle 76.7% vs offline 86.0%/83.3%。因 impairment 逐 episode 随机且参数不同，不能混用；offline conservative DR 才是报告口径。
- 训练动态（`train_metrics.csv`）：W5 recent hit 从 upd1 97.6% 到 upd13 90.0%，recent minD 0.937→0.558 m；DR recent hit 96.97%→61.5%（upd19），recent minD 0.649→1.072 m；两者 entropy 均约 −2.82（log_std 有下界/init 设定），KL 均很小（~0.003），bc_loss 30–48e-3 → 24–30e-3。DR 后期（upd18/19）内部 rollout 指标明显下滑，与选中 upd16 一致。

---

## 8. 分项结论：DR 相对 W5 的赢点、输点与边界

### 8.1 DR 赢（证据强度从高到低）

1. **SITL 本地到达能力**（强）：0.5 m 稳定轮 0/3 → 5/5（Fisher p=0.018），local min 0.877/12.16/0.654 → 0.129–0.365 m；失败模式从“远距发散/近失>0.5 m”变为“已到最近点后 GPS 门槛错过”。
2. **Clean final circle 残差**（中强）：r0.8 83.5→87.5%（+4.0pp，p=0.0078）；r0.5 79.0→82.0%（+3.0pp，p=0.146）；clean final r0.8 mixed +1.5pp（CI [+0.25,+3.00]）与全部 1200 回合 +1.17pp（p=0.0005）。
3. **Clean final 近距几何/效率**（中）：minD 显著更小（r0.5 −1.4 cm，r0.8 −1.1 cm），r0.8 visible_rate +0.8pp、steps −3.1；`teacher-student action L2` 更小（0.153 vs 0.179）。
4. **DR 保守条件下可见命中/盲命中结构**（中）：selection_dr hit_visible 37→45%（+8pp，p=0.089），blind 51.5→41.5%（p=0.040），circle30 73.3→83.3%（+10pp）；相对其 DR init（bc_dr_dag2）PPO 头带来 +7pp 可见命中。
5. **Deep 0.25 hover 命中与 roll（相对 DR init）**（弱-中）：hover30 90→96.7%（n=30，不显著），相对 bc_dr_dag2 roll 4.04→3.92°（p=0.0028）。

### 8.2 DR 输 / 未改善

1. **振荡/横向激进性未解决且比 W5 更差**（强）：SITL-like / deep r0.25 roll 2.93/2.94° → 3.90/3.92°（+0.97°，p<1e-4），latA +0.28，lateral Δa +0.09，turn>60 +0.15–0.17；DR selection roll +0.23°、latA +0.088、Δa +0.054（均显著）；clean selection 也略高（latA_p95 +0.091，p=0.004）。w_smooth 0.05→0.10 没有让 DR 的闭环滚转/横向抖动低于 W5，反而更高；SITL 中 DR 接近速度 5.6–6.5 m/s 明显高于 W5 4.3–5.0 m/s，与更高过冲/碰撞能量一致。
2. **DR 保守条件下总 hit 与 minD 略差**（中）：selection_dr hit 88.5→86.5%（−2.0pp，不显著）、minD 0.579→0.605 m（+2.6 cm，p=0.042）；DR final 86.5% 与此一致，但 W5 无 final_dr 对照。
3. **0.5 m GPS 节点命中仍不可靠**（强）：DR 1/5（W5 0/4；BC 2/3），@0.6 差 2mm、@0.8 余量 3.1mm；瓶颈已转为 GPS 时延/误差与判据口径，模型侧未解决。
4. **clean r0.5 hit 无显著提升**（中）：mixed +0.75pp（CI 跨 0，p=0.55），且完全由 seed 950000 驱动；clean selection hit −1.0pp（p=0.73）。
5. **训练成本更高、内部曲线波动更大**：150k vs 100k steps；DR 内部 impaired target 73–81%，后期（upd18/19）下滑；clean 上相对 W5 的优势幅度远小于 SITL 改善幅度。
6. **未做的对照**（证据缺口）：DR 候选未在 `selection_clean`/`selection_dr` r0.8、`selection_sitl_clean` 上评估；W5 未在 `final_dr`、`final_sitl_like`（seed 450000）上评估；BC-DR init 未在 clean selection 上评估；clean final 无 roll/latA 诊断字段；SITL 为单场景且 run 数少。

---

## 9. 建议（基于证据）

1. **可交付性口径**：若以“策略侧到达 0.5 m”为准，PPO-DR 明显优于 W5；若以现有节点 0.5 m GPS 命中为准，两者都不应直接切换默认（DR 1/5，且 0.5 m 过冲/碰撞风险高）。建议在 0.8 m 口径做 ≥3 次 SITL repeat（当前仅 1/1 PASS、余量 3.1 mm）并在部署侧引入时延补偿或本地 EKF 判距。
2. **振荡仍是主残差**：DR 的 roll/横向加速度显著高于 W5（SITL-like +0.97°/+0.28 m/s²）。若部署关注滚转与过冲，需要显式约束（更强 w_smooth 或横向 jerk/roll 惩罚、或在 reward/训练中直接惩罚 roll/横向 turn）后再评，不能以 w_smooth 0.10 宣称已解决。
3. **报告与选型**：clean final 应同时报告 mixed（400）与 per-mode（200/模式）；DR 条件优先用 conservative `selection_dr`（配对可比），`final_dr`/`final_sitl_like` 只能作为 DR 自身留出稳定性证据，不能与 W5 配对；训练曲线不可跨 clean/impaired 配置直接比较。
4. **后续可补的最小实验**：DR 候选在 r0.8 clean/DR selection 与 SITL-clean；W5 在 final_dr/final_sitl_like seed 450000；BC-DR init 在 clean selection；clean final 重跑带新诊断字段（用于 roll/latA 的 clean final 配对）。

---

## 10. 复现与文件索引

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept-V5.2
PYTHONPATH=. python3 results/v5_2_ppo_dr/analysis/compare_dr_vs_w5.py
# 输出:
#   results/v5_2_ppo_dr/analysis/dr_vs_w5.json   (~2.0 MB, 全部分组/配对/逐参数/逐 run 数据)
#   results/v5_2_ppo_dr/analysis/dr_vs_w5.md     (本报告, 数字由人工依据 JSON 整理)
```

脚本只读、确定性（bootstrap seed 20261220、10,000 次、CPU）；包含：模型/权重/ONNX/动作差异、final clean 配对、selection 配对（含诊断）、deep 0.25、归因、holdout、SITL 分组与 Fisher 检验、训练曲线/谱系、目录审计。

**关键原始证据路径**
- 模型/元数据：`checkpoints/ppo_policy_v5_2.pt`、`checkpoints/ppo_policy_v5_2_dr.pt`、`checkpoints/ppo_policy_v5_2{,_dr}.meta.json`、`src/uav_rl_guidance/models/ppo_policy_v5_2{,_dr}{.onnx,_meta.json}`、`checkpoints/ppo_v5_2/W5/`、`checkpoints/ppo_v5_2_dr/main/`。
- Clean final：`results/v5_2_ppo/final/ppo_hit*_seed*/`（W5）；`results/v5_2_ppo_dr/final_clean/ppo_dr_hit*_seed*/`（DR）；其余基线 `results/v5_2_ppo/final/{bc,bc_hg_dagger1,svpn_hg}_hit*_seed*/`。
- Selection/DR/SITL-like/deep：`results/v5_2_ppo_dr/baselines/`、`results/v5_2_ppo_dr/candidates/main_upd16/`、`results/v5_2_ppo_dr/deep_r25_selection/`、`results/v5_2_ppo_dr/final_dr/`、`results/v5_2_ppo_dr/final_sitl_like/`。
- SITL：`results/v5_2_ppo/sitl_run6_ppo05_repro/`、`results/v5_2_ppo/sitl_ppo_dr_runs/`（`variance_all_tables.md`、`variance_all.json`）。
- 训练/数据：`data/v5_2_hg80_05/`、`data/v5_2_sitl_dr/`、`data/v5_2/`、`configs/svpn_ttc_v5_2_ppo{,_dr,_dr_eval,_dr_sitl_like}.yaml`。
- 相关既有文档：`docs/V5_2_PPO_SITL_ITERATION.md`、`results/v5_2_ppo/sitl_run6_ppo05_repro/README.md`、`results/v5_2_ppo/sitl_ppo_dr_runs/README.md`、`results/v5_2_ppo/analysis/eval_batch/benchmark.md`。

**与既有文档的差异说明**：本文对既有 `results/v5_2_ppo_dr/analysis/summary.md` 只作速览参考；该自动扫描对 `final_*` 的 seed 合并计数与 `roll` 等诊断分母（320 vs mixed 200）与报告口径不同。另，既有叙述中 “DR roll 5.84° vs W5 5.65°” 系 320 回合平均，本文按 mixed 200 配对重算为 6.00° vs 5.78°（+0.23°，p=0.0045），方向一致但幅度更大；以配对结果为准。
