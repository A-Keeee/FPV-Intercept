# FPV-Intercept V5.2 PPO 微调架构与逻辑（0.8 m BC → 0.5 m 命中）

> 说明：主仓库当前包含 V5.2 代码、配置、模型与文档；`data/`、`results/` 以及
> `checkpoints/ppo_v5_2/` 中的中间产物属于可选的大体积过程产物，当前未纳入。
> 文中这些路径表示 V5.2 实验/证据位置；需要时从 `../FPV-Intercept-V5.2/` 复制，
> 或按文中命令重新生成。

> **2026-12-21 部署参数更新**：主工作区部署 fallback（`uav_vision_svpn_ttc` 与
> `uav_rl_guidance`）的 SVPN-TTC 导航增益已同步为 **HG80（8.0/6.0/10.0）**。
> 本文历史实验、训练配置与“部署 fallback 仍为原参数”的陈述描述的是 2026-12-18
> 当时状态；`configs/svpn_ttc_v5_2.yaml` 训练/评估基线仍保留 3.5/2.5/4.5，
> HG80 fallback 尚未单独做 SITL 复测。
>
> **迭代 2（2026-12-20）**：在本文 W5/clean Stage-A 基础上，新增 SITL 感知损伤、
> DR Stage-A（2 轮 DAgger）与 PPO-DR 候选（`checkpoints/ppo_policy_v5_2_dr.pt`）；
> 说明与对比见 [V5_2_PPO_SITL_ITERATION.md](V5_2_PPO_SITL_ITERATION.md)、
> [V5_2_PPO_DR_VS_W5.md](V5_2_PPO_DR_VS_W5.md)。本文历史内容保持不变。
>
> **文档状态**：**终稿（v1.0，2026-12-18）**。Q1–Q4、T1–T4/U1–U2、Stage-A（BC 预热/DAgger）、W1–W5、最终选择、final test（950000/1700000）、CUDA 交叉校验与 SITL run5 均已写入；无待补占位。最终模型 `checkpoints/ppo_policy_v5_2.pt`（W5 upd6）：final @0.5m **91.3%**（vs BC 82.0%），@0.8m **95.0%**；SITL run5 未通过（本地最小 0.877m），默认部署保持 BC/0.8。
> **适用范围**：FPV-Intercept V5.2 的 **BC → PPO 命中半径压缩** 工作流（目标 `hit_radius=0.5 m`，基线 `hit_radius=0.8 m`）。本文不替代 [V5_2_ARCHITECTURE.md](V5_2_ARCHITECTURE.md)：后者描述已交付的 V5.2 系统与 0.8 m BC 基线，本文只描述在其之上新增的 PPO 微调设计、奖励 v4.1、教师增益发现、Stage-A（0.5 m 近距数据 + BC 预热 + DAgger）、评估协议与部署衔接。
> **代码与配置快照（终稿）**：`guidance_rl/envs/intercept_env.py`、`guidance_rl/models/policy.py`（含 logprob 一致性修复）、`guidance_rl/eval/eval_gym.py`（可见/盲命中与并行评估）、`guidance_rl/train/ppo_v52.py` 与 `train_ppo_v52.py`（分层 LR/`--gru-lr-mult`、resume 修复）、`configs/svpn_ttc_v5_2_ppo.yaml`（**已更新为最终 W5 配方**：HG80 gains + W5 超参）、`results/v5_2_ppo/experiments/configs/HG80_*.yaml`、`data/v5_2_hg80_05/`、`checkpoints/bc_policy_v5_2_hg80_{warm,dagger1}.pt`、`checkpoints/ppo_policy_v5_2.pt`、`src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`、`scripts/build_v5_2_hg80_warmstart.sh`、`eval_v5_2_ppo_final.sh`、`analyze_v5_2_ppo_final.py`。若之后改动代码，请以文中核对命令重新确认。

---

## 0. 文档定位、与 V5.2 交付基线的关系与术语

### 0.1 本文回答的问题

V5.2 已交付一个以 `hit_radius=0.8 m` 采集、训练并验证的 BC 策略（`checkpoints/bc_policy_v5_2.pt`，selection mixed **90.0%**）。本工作要回答并落地的问题是：

1. 把命中判定收紧到 **0.5 m** 后，0.8 m BC 基线会掉多少、为什么掉、失败发生在哪里？
2. 在不破坏 V5.2 已冻结的观测/动作/相机/状态机/ONNX 部署契约的前提下，如何用 **强化学习（PPO）** 在 BC 基础上做面向 0.5 m 的微调？
3. 奖励、策略优化、模型选择与评估协议需要如何改造，才能让“PPO 微调”可诊断、可复现、不回归 0.8 m 能力、且不污染最终测试集？
4. 新策略如何导出 ONNX、与 C++/PX4 部署链衔接，以及 `hit_radius=0.5 m` 在 Gym 与部署端的语义差异是什么？

### 0.2 与 V5.2 交付基线的关系

| 维度 | V5.2 交付基线 | V5.2-PPO 微调 | 是否改变交付契约 |
|---|---|---|---|
| 目标命中半径 | 0.8 m（`configs/svpn_ttc_v5_2.yaml`） | **0.5 m**（`configs/svpn_ttc_v5_2_ppo.yaml`） | 仅训练/评估目标，不改 C++ 代码 |
| 观测 | 26-D（`feature_version=5`） | 不变 | 否 |
| 动作 | 4-D NED 加速度 + 相对 yaw 参考（`action_contract_version=2`） | 不变 | 否 |
| 相机/几何 | 正立 `R_C2B=[[0,0,1],[1,0,0],[0,1,0]]`，1080×1440 | 不变 | 否 |
| 状态机/丢失阈值 | coast 30 / lost 90 / search 120，GRU reset 契约 v2 | 不变（不改 `loss` 与终止） | 否 |
| 初始策略 | BC（1800 集教师数据 + 2 轮标定 warm-start，0.8 m） | **原 BC 初始化**：Q/T/U 直接微调（负结果）；**Stage-A** 用 HG80 0.5 m 数据做 BC 预热 + DAgger R1 得到 `hg_bc_dagger1`；**W** 从 `hg_bc_dagger1` 初始化；Critic 始终独立初始化 | 否（原 BC 资产保留；新增 Stage-A checkpoint） |
| 训练数据 | 教师 1800 集 + DAgger R1（0.8 m；seeds 120k/220k/620k） | Q/T/U 复用旧数据；**Stage-A 新采 `data/v5_2_hg80_05/`**：HG80 教师、0.5 m，train 900 集（320000–320899）、val 150 集（420000–420149）、DAgger R1 300 集（520000–520299，聚合 1200 集/146,336 transitions） | 新增数据目录；schema 8 / feature 5 / action 2 / reset 2 不变 |
| 教师 | SVPN-TTC 原参数（`navigation_gain=3.5/2.5/4.5`） | 训练/对照教师：Q 用原 SVPN；T/U/W/Stage-A 用 **SVPN-HG80**（8.0/6.0/10.0）；部署 fallback 默认仍原参数 | 仅训练配置；Actor 观测/动作/ONNX 契约不变 |
| 奖励 | baseline reward（`env.reward` 旧键） | **reward v4.1**（全部新键 opt-in，旧键缺省时逐位兼容基线） | 仅 Gym 训练/诊断 |
| 学习算法 | BC + DAgger（V5.2 基线未含 PPO） | **Stage-A**：HG80 0.5 m 数据 BC 预热 + DAgger R1；**Q/T/U**：从原 BC 的纯 PPO/教师正则（负结果）；**W**：从 `hg_bc_dagger1` 的 HG80 教师 + reward v4.1 + PPO 微调 | 新增训练器与 Stage-A 数据；契约不变 |
| 模型选择 | selection seed 700000，mixed 90% / circle 73.3% @0.8 m | **多半径选择**：0.5 m target + 0.8 m no-regression gate；Q/T/U 的 baseline=原 BC（77/53.3/90），W 的 baseline=`hg_bc_dagger1`（91/90/93） | 选择口径新增，final seeds 仍冻结 |
| 评估 | 顺序评估（基线诊断 sweep 用 GPU 顺序；另有 `analysis/cpu_protocol/` CPU 复核） | **CPU 多进程 fork、每回合 batch=1 精确前向**；统一 CPU 口径 | 评估实现新增，默认行为不变 |
| 最终测试 seeds | 950000 / 1700000 | 同起点，未参与选择 | 否（冻结） |

**关键兼容设计**：reward v4.1 的所有新项都通过 `env.reward` 的可选键启用；`configs/svpn_ttc_v5_2.yaml` 不包含这些键时，`intercept_env.py` 的行为与 V5.2 交付版逐位一致（`test_baseline_config_reward_has_no_optin_components` 覆盖）。`intercept_env.py` 还新增了 `set_hit_radius()` 与 `VecInterceptEnv.set_hit_radius()`，仅用于 PPO 课程/评估，不改变状态机。

### 0.3 术语速查（完整见附录 E）

| 术语 | 含义 |
|---|---|
| BC | Behavior Cloning：以 SVPN-TTC 教师动作做监督学习的 Actor（V5.2 基线为 0.8 m） |
| SVPN-TTC | 基于视觉 LOS/TTC/FOV 预测的解析制导教师（同时是 fallback 与训练基线） |
| `hit_radius` | 命中半径。Gym 中为 5 ms 子步的**线段最小距离**；C++ 节点中为两机 **GPS 距离**（语义差异见 §8.2） |
| blind hit / visible hit | 命中回合中，命中前目标是否仍被检测到。基线报告按“命中前一帧 `valid_pre`”计；reward v4.1 的 `w_visible_hit` 按“命中转移后 `det is not None`（post-step valid）”计（§3.3、§6.2） |
| selection seeds | 模型选择用固定种子：mixed `700000–700099`，circle `710000–710029`（以及 per-mode 30 的 720000/730000/740000） |
| final seeds | 最终测试种子：`950000` 与 `1700000`（mixed 200 + 每模式 100），**不参与训练与选择** |
| rollout | 每轮 PPO 用 32 个并行环境各采 256 步，共 8192 个 transition 的轨迹段 |
| burn-in | 更新时用当前 Actor 从最近 reset 之后的历史重放 GRU 隐状态（最多 1200 步） |
| GAE(λ) | 广义优势估计，`gamma=0.995`、`gae_lambda=0.95`；超时截断 bootstrap 但不跨 reset 传播 |
| BC anchor | 冻结的 BC Actor 副本；对当前策略的确定性动作均值做 MSE 正则，防止策略漂移过远 |
| on-policy teacher BC | 在当前策略采样状态上用 SVPN-TTC 教师动作做 MSE 正则（`bc_reg_coef`） |
| reward v4.1 | 本文所述 PPO 奖励配置（terminal-band PBRS、gated FOV/trunc、cx/cy 分离、loss commit、visible-hit 等） |
| no-regression gate | 候选模型必须满足 `hit@0.8 m >= BC@0.8 m − 5 pp` 才有资格进入 best |
| EV | Explained Variance，`1 − Var(ret−V)/Var(ret)`，衡量 Critic 拟合质量 |

### 0.4 证据与写作原则

- **数字来源**：基线诊断数字取自 `results/v5_2_ppo/analysis/baseline/`；预实验数字取自 `results/v5_2_ppo/experiments/logs/P*.log` 与 `/tmp/ppo_pilot/P*/`（已落盘训练日志/指标）；评估加速数字取自 `results/v5_2_ppo/analysis/eval_batch/benchmark.md`；部署结论取自 `results/v5_2_ppo/analysis/deploy/deployment_audit.md`。所有结果均由真实日志/CSV 读取，未编造。
- **静态重打分**：§3.5 的 reward v4.1 前后对比，是在**固定 BC 0.5 m 轨迹**上只替换奖励函数得到的静态预算（counterfactual re-scoring），用于验证奖励量级与信用分配方向，**不是**新策略的预测；其轨迹来自基线分析的 `data/traces/bc_hit05_mixed_seed700000/`，复算脚本见附录 D。该方法已核对：用旧奖励分项重建的每回合回报与 `steps.csv` 的 `reward` 逐位一致（最大误差 0.0）。
- **实验状态（冻结）**：P0–P3（logprob 修复前预实验）；Q1–Q4（原教师，纯 PPO 负结果）；T1–T4/U1–U2（HG80 教师，纯 PPO 负结果/手动中止）；**Stage-A**（`data/v5_2_hg80_05/`、`hg_bc_warm`、`hg_bc_dagger1`）；**W1–W5**（从 `hg_bc_dagger1` 的 PPO 微调；W5 选中）；最终选择、final test、CUDA 复核、SITL run5 均已写入 §7.7/§7.8/§8.4。日志/产物归档在 `results/v5_2_ppo/experiments/` 与 `checkpoints/ppo_v5_2/`。
- **不改交付资产**：本工作不改 `configs/svpn_ttc_v5_2.yaml`、`checkpoints/bc_policy_v5_2.*`、`src/uav_rl_guidance/models/bc_policy_v5_2.*`、C++ 源码；PPO/Stage-A 产物单独命名（`checkpoints/ppo_v5_2/`）。
- **本轮关键结论（终稿）**：① 原 SVPN 教师 `navigation_gain` 偏低是 0.5 m 的主要瓶颈之一；HG60/65/80 把教师 0.5 m 从 81.5% 提升到 89.0/91.0/**93.5%**（200 回合；HG80 官方结果 §1.5）；② **纯 PPO（从原 BC 初始化）无稳定收益**：Q1–Q4（原教师）best 78%、T1–T4（HG80）best 78/78/81/79%（T3 纯教师正则最高）、U1–U2（head-only 高 lr）峰值 77/80% 后退化；`bc_loss` 诊断（HG 教师 ~0.05、各维 MSE 0.10–0.30；每 update 16 步）说明 on-policy 状态离教师太远、短程 PPO 无法迁移（§7.4/§7.5）；③ **Stage-A 是最大正向贡献**：HG80 0.5 m 新数据（900+150 集）+ BC 预热 89.0%（`hg_bc_warm`）→ DAgger R1 → `hg_bc_dagger1` **91.0%**（100 回合）/93.0%（200 回合）（§7.1）；④ **W5 teacher-heavy PPO** 在 warm-start 上进一步提升到 selection 94.5%/200、final **91.3%**/400（vs DAgger1 89.2%，+2.0pp）；⑤ **SITL run5 未通过**（本地最小 0.877m、GPS 1.299m、TRACK_LOST），默认部署保持 BC/0.8；⑥ 归因必须区分 HG 教师增益、Stage-A 数据/初始化/DAgger、PPO/reward 的贡献，不得把 Stage-A/教师增益写成“纯 PPO 算法”收益。

---

## 1. 问题定义：0.8 m 基准与 0.5 m 压缩目标

### 1.1 基线能力与目标

V5.2 交付的 BC（`checkpoints/bc_policy_v5_2.pt`）在 selection seed 700000 上：mixed hit **90.0%**、fov_lost 10.0%、mean min_dist 0.891 m、circle hit 73.3%。最终测试（950000 / 1700000，各 600 回合）BC 合并 89.9%（1079/1200），SVPN 88.8%（1066/1200）。这是 0.8 m 口径下的交付基线。

把 `hit_radius` 收紧到 0.5 m 后，**同一个 BC 在 selection CPU 口径下为 mixed hit 77.0%、fov_lost 23.0%、mean min_dist 0.648 m、circle 53.3%**（GPU 口径为 76.0%，见 §6.4）。目标是在不降低 0.8 m 能力的前提下，把 0.5 m hit 率尽量推向教师（SVPN 在 0.5 m 的 GPU sweep 为 81.0%；CPU 口径以最终测试同设备评估为准）和 0.8 m 基线的可见命中水平（BC@0.8 m 为 78/100 回合的可见命中；BC@0.5 m 已有 73/100 可见命中）。

> 扩展 200 回合 selection 块（seeds 700000–700199，`/tmp/sel_BC200`、`/tmp/sel_SVPN200`）：BC@0.5 m = **80.5%**、原 SVPN = **81.5%**（均按新 `eval_gym` 可见/盲命中字段）；高增益 SVPN-HG 在 0.5 m 达 **89–93.5%**（HG80 为 93.5%；§1.5）。100 回合协议（700000–700099）与 200 回合扩展块不是同一批样本，比较时须同块/同回合数。

> **Stage-A 结果**：用 HG80 教师在 0.5 m 采集 900+150 集做 BC 预热（`hg_bc_warm`）→ selection 100 mixed@0.5 **89.0%**；DAgger R1（300 集，聚合 1200 集/146,336 transitions）→ `hg_bc_dagger1` **91.0%**（100 回合）/93.0%（200 回合）、circle 90.0%，接近 HG80 教师（93.5% 200 回合）（§7.1）。这证明 0.5 m 近距专家数据/初始化是核心瓶颈；纯 PPO（Q/T/U）为负结果（§7.4/§7.5）；W 系列在 warm-start 上进一步取得 +2pp（final 89.2→91.3%）（§7.6–§7.8）。

> 注：基线诊断报告 `baseline_radius_sweep.md` 的 sweep 在 GPU 顺序评估下完成，因此 0.5 m BC 报告为 76.0%；PPO trainer 与最终评估统一使用 CPU batched，BC 基线为 77.0%。两者相差 1 个边界回合（见 §6.4），**不可混用**。本文凡比较 0.5 m 的 BC 与 PPO，一律使用 CPU batched 口径（BC=77.0%）；引用 sweep 表时保留其 GPU 口径并明确标注。

### 1.2 基线诊断结论（0.5 m 视角）

以下数字来自 `results/v5_2_ppo/analysis/baseline/`（sweep、failure_modes、reward_budget），除特别说明均为 BC 在 selection seeds 上的 GPU 顺序评估；CPU 协议复核见 `results/v5_2_ppo/analysis/cpu_protocol/` 与 §6.4。

**（1）半径 sweep：损失集中在 0.8 → 0.6 m，0.5 m 处 BC 略低于教师**

| policy | 0.8 m hit | 0.6 m hit | 0.5 m hit | 0.3 m hit | 0.5 m fov_lost | 0.5 m mean min_d |
|---|---:|---:|---:|---:|---:|---:|
| BC | 90.0% | 79.0% | 76.0% | 63.0% | 24.0% | 0.648 m |
| SVPN | 89.0% | 85.0% | 81.0% | 60.0% | 19.0% | 0.623 m |

- 边际变化：BC 0.8→0.6 m **−11.0 pp**，0.6→0.5 m 仅 −3.0 pp，0.5→0.3 m −13.0 pp；SVPN 对应 −4.0 / −4.0 / −21.0 pp。**0.8→0.6 m 是主要断崖**，且其中大部分是“盲命中”消失（见下）。
- 分模式（mixed-100 子集，0.5 m）：BC circle **45.2%**（14/31）、random_walk 80.0%、sinusoidal 95.8%、hover_escape 100%；SVPN circle 58.1%。**circle 是唯一明显瓶颈**。
- 专用 circle 30（710000–710029）：BC 53.3%、SVPN 56.7%；专用 random_walk 30：BC 93.3%。0.5 m 处 BC 与教师的差距主要是 7 个 BC-only 近失（0.50–0.74 m，SVPN 命中），以及远/中距 circle 出视场（教师也失败）。
- **CPU 协议复核**（`results/v5_2_ppo/analysis/cpu_protocol/summary_tables.md`，CPU batched，batch=8，seeds 700000/710000/720000/730000/740000）：BC hit@0.3/0.5/0.6/0.8 = 64.0/77.0/79.0/90.0%，SVPN = 60.0/81.0/85.0/89.0%，circle 等 per-mode 与 GPU sweep 一致；与 GPU sweep 的差异只在 BC@0.5（76→77）与 BC@0.3（63→64）的边界回合。**正式比较统一采用 CPU 口径**（§6.4）。

**（2）盲命中：0.8 m 基线的“虚高”部分**

`hit` 是纯几何线段距离判定，即使目标已丢失、状态机在 coast/brake，飞过 0.8 m 也算命中。BC mixed 100 的盲命中（按命中前 `valid_pre=0` 计）：

| 半径 | hits | visible-at-hit | blind-at-hit | 盲命中占比 | failures with min_dist<0.8 m |
|---|---:|---:|---:|---:|---:|
| 0.8 m | 90 | 78 | 12 | 13.3% | 0/10 |
| 0.6 m | 79 | 77 | 2 | 2.5% | 11/21 |
| 0.5 m | 76 | 73 | 3 | 3.9% | 14/24 |
| 0.3 m | 63 | 62 | 1 | 1.6% | 27/37 |

0.8→0.6 m 丢掉 10 个盲命中、只丢 1 个可见命中。因此 0.5 m 阶段的主要目标其实不是“再压缩多少厘米”，而是 **把可见跟踪的末端保持住**：14/24 个 0.5 m 失败已经进过 0.8 m（3/24 进过 0.6 m）。

**（3）失败分类（BC mixed 0.5 m 的 24 个失败）**

| 类别 | 定义 | 数量（占比） | 含义 |
|---|---|---:|---|
| `tracking_close` | `min_dist_valid <= 1.0 m` | 7（29%） | 跟踪进 1 m 后丢失（末端跟踪） |
| `blind_close` | `min_dist_valid > 1.0` 且 `min_dist < 0.8` | 7（29%） | 丢在 1–2.6 m，惯性盲飞穿过 0.5–0.8 m |
| `far` | `min_dist >= 0.8 m` | 10（42%） | 从未进入 0.8 m（circle 远距出视场为主） |

circle 失败 17/31 中：9 个远/中距（>1.5 m）、8 个进入过 <0.8 m；random_walk 6 个失败全部是末端类（0.90–1.64 m 丢失，5/6 进过 <0.8 m）。

**（4）致命丢失的原因：几何出视场，不是随机漏检**

| group | 水平出框 | 垂直出框 | 目标到相机后方 | 框内随机 miss |
|---|---:|---:|---:|---:|
| BC mixed r=0.5（24） | **17（71%）** | 6（25%） | 1（4%） | 0 |
| BC circle30 r=0.5（14） | 10（71%） | 3（21%） | 0 | 1（7%） |
| SVPN mixed r=0.5（19） | 15（79%） | 3（16%） | 0 | 1（5%） |

最后一个有效帧上：`|yaw_error|` 中位 **17.29°**，`|cx|` 中位 0.83，`fov_risk=1` 与 `bbox_truncated=1` 均为 24/24，TTC 24/24 无效。yaw 指令方向 24/24 正确，但目标方位角速度中位 **3.12 rad/s（179°/s）**，实际 yaw 速率仅约 **0.20 rad/s（11°/s）**；受 `max_yaw_rate=0.8 rad/s`、`yaw_track_gain=1.2` 以及纯追踪（pure-pursuit）yaw 参考限制。这解释了 far circle 丢失的机制，也说明**纯奖励无法改变 plant 上限**：PPO 的杠杆是“提前转 yaw / 学习导前（lead）”，但若被 BC anchor 钉死则学不到。

**（5）末端特征与惩罚饱和**

- `d < 1.0 m`：`fov_risk == 1`、`bbox_truncated == 1` 均为 **100%**（224 个有效帧）；`d < 1.5 m`：99.7% / 96.4%；`d < 0.8 m`：100% / 100%。
- 机制：目标框宽度超过 1080 px（约 d < 1.21 m）后被裁剪到 1080 px，`beta_x=17.25°`，即使完美居中算出的 margin 也 ≤ −2°，`fov_risk` 必为 1；框截断时 `risk=1`；`log_bbox_area_norm` 在 d<5 m 的 ≥99% 有效帧被 clip 到 +2.0（d<3 m 为 100%）。
- 因此 `fov_risk`（−0.2/帧）与 `bbox_truncated`（−0.15/帧）在末端退化为**常数 −0.35/帧**；命中与失败在末端能区分的信息只剩 **bbox 居中/边缘**（`|cx|` 中位 0.022 vs 0.771；`|yaw_error|` 2.39° vs 14.72°）和 TTC 有效性（42% vs 10%）。
- `fov_risk` 在 2–7 m 仍是有信息的：它惩罚的是“远/中距把目标放到视场边缘”，所以不能整体删掉，只能**在饱和区门控掉**。

**（6）210 帧丢失尾部的信用分配问题**

失败 episode 在 `lost_steps=90 + search_timeout_steps=120 = 210` 个连续无效策略帧（10.5 s）后才以 `fov_lost` 终止。以 `gamma=0.995, gae_lambda=0.95` 计算：

| 量 | 值 |
|---|---:|
| 名义致命尾部（从最后有效动作起） | **−66.48**（invalid −42.0、terminal −20、time −2.1、distance −2.4、CPA +0.23、smooth −0.18） |
| γ 折扣尾部（γ=0.995） | **−37.53** |
| GAE(λ=0.95) 直接传播到“最后有效动作”的尾部 | **−5.34** |
| (γλ)^210 | 7.5×10⁻⁶（−20 终端项基本不可见） |
| 有效动作的命中/丢失摆动 | +50 vs −37.5 ≈ **87.5**（名义 114–119） |

且无效帧的 `policy_mask=0`，不进 Actor 损失。于是：**真正导致丢失的那个动作只看到很弱的、经 Critic 中介的信号**；尾部主要制造离群回报（失败 −75.40 ± 6.94 vs 命中 +43.84 ± 5.08，结果解释了 **99.4%** 的回报方差）。

**（7）密集塑形在最后 1 m 几乎为零**

BC mixed 0.5 m 命中回合最后 1 m（平均 2.99 步）：`distance_progress` +0.118、`cpa_progress` +0.002、`ttc_progress` +0.01，**合计 +0.128，仅为 hit_bonus 50 的 0.26%**；末端惩罚 −1.286 约是塑形的 10 倍且多为常数。全程 CPA 命中 +4.13 vs 失败 +4.40（**不区分结果，还给失败发正奖励**）；`distance_progress` 全程 +2.94 vs +0.30，是唯一有区分度的 baseline 塑形，但 0.8→0.5 m 只值 +0.0525。

**（8）瞬态丢帧很常见，不能按“每次丢帧”重罚**

命中的 76 个回合里共有 164 次 1 帧 invalid bout、3 次 2 帧；失败回合也有 43 次 1 帧、4 次 2 帧。若在 `lost_count=1` 就重罚，会惩罚正常检测闪烁。`lost_count=10`（0.5 s）能干净区分：100 回合中只有 26 次触发（24 个致命失败 + 1 个 120 帧后重捕获并命中的回合 + 1 个 26 帧后重捕获最终失败的回合）。

### 1.3 从诊断到设计需求

| 诊断 | 设计需求 | 对应实现 |
|---|---|---|
| 最后 1 m 密集信号≈0，BC 数据无 0.5–0.8 m 覆盖 | 在 1.5 m 内提供强、平滑、单调的接近奖励；在近距减弱 BC anchor、加强教师正则 | ① terminal-band PBRS（§3.3）；② `close_bc_band_m=1.2`、`close_bc_boost=2.0`、`close_anchor_scale=0.25`（§5.6） |
| `fov_risk`/`trunc` 末端饱和成常数 | 在 d<1.5 m 门控掉，保留 2–7 m 的 FOV 安全约束 | 距离门控 ramp 1.5–2.5 m（§3.3） |
| 末端命中/失败差异在 cx 绝对值与 yaw 误差（`abs(cx)`、`abs(yaw_error)`）；失败是水平边缘退出；成功轨迹有系统 +cy 偏置 | cx 重、cy 轻；加边缘二次项 | `w_fov_cx=0.6, w_fov_cy=0.05, w_fov_edge=0.3 @ 0.7`（§3.3） |
| 210 帧尾部信用分配差、方差大；瞬态丢帧多 | 把丢失惩罚前移到 `lost_count=10`；降低逐帧 invalid 惩罚；保留 terminal −20/state machine | `loss_commit_steps=10, loss_commit_penalty=25, invalid_penalty=0.05`（§3.3） |
| 0.8 m 盲命中虚高 | 可见命中额外奖励，不鼓励“丢跟踪碰运气” | `w_visible_hit=10`（§3.3） |
| CPA 不区分结果、最后 1 m≈0 | 降权，减少对失败的误导性正信用 | `w_cpa 1.0→0.5`（§3.3） |
| 0.5 m 越训越差 / 破坏 0.8 m 能力；选了坏 checkpoint | 保守 PPO（小 lr、KL 早停、clip、BC anchor/teacher）、多半径 no-regression gate、BC 基线最佳保护、早停 | §5 全部；§5.7 |
| 评估太慢（100 回合 ~20–50 s）；CPU/GPU 数值差异 | 精确可复现的并行评估、统一设备口径、100+ 回合选择统计功效 | §6 |
| logprob 采样/回放不一致会被误诊为 PPO 不稳定 | 修复饱和动作 logprob 并单测 | §4.3 |
| far circle 的根因之一在教师侧：`navigation_gain` 偏低，限制了 LOS 角速度抑制 | 提高训练教师的 PN 导航增益（SVPN-HG），作为 on-policy 专家；不改变 Actor 契约 | §1.5、§5.6、§7.0 |

> 01:45 补充：表中“far”类失败的另一半根因是**教师 navigation_gain 偏低**（§1.5）；其改进（SVPN-HG）比奖励/PPO 调整更直接。原教师下的 PPO 负结果与 HG 教师下的 T 系列正是围绕这一点展开（§7.0）。

### 1.4 目标与验收标准

1. **主目标**：在 Stage-A warm-start（`hg_bc_dagger1`，0.5 m 91.0%）之上，尽量提升/保持 0.5 m mixed hit，且 mean min_dist / visible rate 不退化；对照原 BC（77.0%）、SVPN 原教师（81.5%，200 回合）与 SVPN-HG80（93.5%，200 回合）。
2. **不回归**：Q/T/U 的 0.8 m 门槛为原 BC 90.0%−5 pp=85.0%；**W 系列的 selection baseline 为 `hg_bc_dagger1`**（0.5 m target 91.0%、circle 90.0%、baseline@0.8 93.0%），baseline 门控下限 88.0%、target 早停下限 86.0%；候选必须同时报告 0.5 m、0.5 m circle、0.8 m 三组结果。
3. **选择规则**：字典序 `(target hit, −mean_min_dist, circle hit, visible, −fov_lost, baseline hit)`，见 §5.7。
4. **不做坏更新**：`best_eval.pt` 初始为 `bc_init` 对应的基线（Q/T/U 为原 BC；Stage-A BC 为原 BC；W 为 `hg_bc_dagger1`），只有满足门槛且字典序更优的候选才能替换；target hit 连续 3 次低于 baseline−5 pp 时早停并保留 best。
5. **泛化与公平**：selection 用 700000 系列；Stage-A 数据用 320000/420000/520000 系列；最终测试用 950000 / 1700000，且从未参与选择；最终结果用统一 CPU 口径并做 CUDA 交叉校验。
6. **可部署**：最终 Actor 符合 V5.2 ONNX/metadata 契约，C++ 无需改代码即可通过 `hit_radius=0.5` 参数加载；部署 fallback 默认仍为原 SVPN，是否同步 HG 单独说明（见 §8）。
7. **归因要求**：最终报告必须分层对照“原 BC / 原 SVPN / SVPN-HG80 / `hg_bc_warm` / `hg_bc_dagger1` / W PPO”，分别说明教师增益、Stage-A（数据+初始化+DAgger）、PPO/reward v4.1 的贡献；**纯 PPO 负结果（Q/T/U）必须保留**，不得用 Stage-A/教师增益冒充 PPO 收益。

### 1.5 关键新发现（01:38–01:45）：原 SVPN 教师的 navigation_gain 瓶颈与 SVPN-HG 辅助专家

> 这一发现改变了本轮 PPO 的定位：**原教师本身就是 0.5 m 的主要瓶颈之一**；提升教师增益后，0.5 m 能力大幅提高，PPO 的 on-policy teacher 正则项也因此有了更强的“专家”。因此最终结论必须区分“教师增益的贡献”与“纯 PPO 策略梯度的贡献”。

**问题**：原 SVPN-TTC 的导航增益 `navigation_gain_base=3.5 / min=2.5 / max=4.5` 偏低；在 far/mid circle 中，PN 项

\[
a_{\mathrm{PN}} = n_{\mathrm{gain}}\,v_{\mathrm{closing,nom}}\,(\omega\times f)_{\perp}
\]

不足以抑制 LOS 角速度，目标以 ~3.12 rad/s 的方位角速度扫向视场边缘，而 yaw 参考仍是纯追踪 `atan2(LOS_E, LOS_N)`，受 `max_yaw_rate=0.8`、`yaw_track_gain=1.2` 限制只跟随 ~0.2 rad/s（§1.2(4)）。奖励/PPO 无法改变 plant 与教师控制律；原教师 + BC anchor 下的 PPO 上限被教师能力限制。

**发现**：提高 `svpn_ttc.navigation_gain_*`（只改 PN 增益；不改 yaw 参考、观测特征公式、动作契约、状态机）后，教师 0.5 m 能力大幅提升。以下为扩展 selection 200 回合块（seeds 700000–700199；HG80 官方目录 `results/v5_2_ppo/analysis/teacher_hg80/`，HG60/HG65 在 `/tmp/sel_hg*`；新 eval summary 口径）：

| 教师/策略 | gains (base/min/max) | mixed200@0.5 hit | circle30@0.5 | mean minD | visible | blind_share | action saturation | override | @0.8 mixed / circle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 原 SVPN 教师 | 3.5 / 2.5 / 4.5 | 81.5% | 56.7% | 0.609 | 84.5% | 3.7% | 1.30% | 15.5% | 89.5% / 65.0% |
| BC（对照） | — | 80.5% | 50.0% | 0.632 | 83.8% | 4.35% | 0.37% | 16.2% | 89.5% / 67.0% |
| SVPN-HG60 | 6.0 / 4.5 / 8.0 | 89.0% | 76.7% | 0.540 | 89.2% | 0% | 2.46% | 10.8% | 96.0% / 93.3% |
| **SVPN-HG65** | 6.5 / 5.0 / 8.5 | **91.0%** | **90.0%** | 0.535 | 90.5% | 0% | 2.75% | 9.49% | **96.0% / 93.3%** |
| **SVPN-HG80**（T 系列教师） | 8.0 / 6.0 / 10.0 | **93.5%** | **90.0%** | **0.525** | 92.2% | 1.6% | 3.5% | 7.8% | **96.5% / 93.3%** |

- 证据：HG80 官方记录 `results/v5_2_ppo/analysis/teacher_hg80/`（`teacher_hg80_sweep.log`、`summary_tables.md`）（CPU batched=8；200 mixed seeds 700000–700199 + per-mode 30；0.5 m **93.5%** / circle 90.0% / minD 0.525 / visible 92.2% / hit_visible 92.0% / blind_share 1.6% / sat 3.5% / override 7.8%；0.6 m 95.5%；0.8 m **96.5%** / circle 93.3%）。HG65、HG60 来自 `/tmp/sel_hg65/`（`/tmp/svpn_hg65.yaml`）与 `/tmp/sel_hg60/`（`/tmp/svpn_hg60.yaml`）；原教师/BC 来自 `/tmp/sel_SVPN200/`、`/tmp/sel_BC200/`。
  > 口径说明：官方记录以 `results/v5_2_ppo/analysis/teacher_hg80/` 为准（HG80 93.5% / circle 90.0%）；HG60/HG65 数值见 200 回合对照（`/tmp/sel_hg60`、`/tmp/sel_hg65` 为早期临时目录；结论已固化在 §1.5/§5）。本表已按 200 回合同口径对齐。
- **不是靠饱和硬冲**：高增益教师整体 `action_saturation_rate` 仅 **2.5–4.4%**（HG80 mixed 3.5%；原教师 1.30%、BC 0.37%），整体 `action_override_rate` 从原教师 15.5% 降到 **7.8–10.8%**（HG80 7.8%、HG65 9.5%、HG60 10.8%）。提高的是加速度的 PN 项（`a_pn`）；`yaw_ref` 仍是纯追踪 `atan2(LOS_E, LOS_N)`，FOV/TTC/LOS 特征由固定观测器计算、不随 `navigation_gain` 改变（`guidance_rl/svpn_ttc.py`）。因此机制是：更强的横向 PN 加速度更早抑制 LOS 角速度、让目标不易扫出视场，而不是靠饱和动作或放弃跟踪。
- **对 PPO 的意义**：原教师下 on-policy teacher 正则的“专家上限”只有 ~81.5%（200 回合）；把教师换成 HG 后专家上限抬到 **89.0–93.5%**（HG60/65/80；HG80 200 回合 93.5%），PPO/蒸馏才有机会逼近/超过 0.8 m 基线。T1–T4/U1–U2（§7.5）验证了“从原 BC 出发的纯 PPO/教师正则”是负结果；Stage-A（§7.1）用 HG80 0.5 m 数据做 BC 预热+DAgger 才是主要正向贡献；W1–W5（§7.6）在 warm-start 上检验 PPO/reward 的边际贡献。
- **归因与部署**：HG 只作为**训练用教师**（on-policy teacher 标签、Stage-A 数据生成与教师对照）；Q/T/U 的 BC anchor 仍是原 0.8 m BC，W 的 anchor 是 Stage-A 的 `hg_bc_dagger1`。部署端 fallback 目前仍为原教师参数（`uav_rl_guidance`/`uav_vision_svpn_ttc` 未改）；若最终决定同步 HG 为 fallback，需要单独改 C++/params 并重跑 SITL（§8.3、§9）。无论最终是否采用 HG 教师，**最终收益中必须单列“教师增益”与“Stage-A 数据/初始化/DAgger”的贡献**，不能把全部提升归因于 PPO 算法（§7.9、§7.12、§9）。

### 1.6 Stage-A 与最终技术路线（01:56 更新）

纯 PPO（Q1–Q4 原教师、T1–T4/U1–U2 HG 教师）从**原 BC 初始化**出发无法迁移 HG 教师能力（§7.4/§7.5）；核心瓶颈是 **0.5 m 近距专家数据/初始化**（原 BC 训练数据只有 0.8 m 教师标签）。Stage-A 用 HG80 教师在 `hit_radius=0.5` 下采集新数据并做 BC 预热 + DAgger R1（§7.1）：

- `hg_bc_warm`：原 BC 初始化 + 900 集 HG80 0.5 m 数据（111,239 transitions）18 epochs → selection 100 mixed@0.5 **89.0%**、circle 80.0%、minD 0.575、@0.8 94.0%；
- `hg_bc_dagger1`：warm 初始化 + DAgger R1（300 集 → 聚合 1200 集/146,336 transitions）12 epochs → 0.5 m **91.0%**、circle **90.0%**、minD 0.558、visible 91.1%、@0.8 93.0%；接近 HG80 教师（93.5%，200 回合）。

**最终技术路线**：`原 BC → (HG80, 0.5 m) BC 预热 → DAgger R1 → W5 teacher-heavy PPO（HG80 教师 + reward v4.1 + 锚定 warm-start）`。W5 在 selection 200 上 94.5%、final 400 上 **91.3%**，0.8m 96.5%/95.0%；相对 DAgger1 的 final 0.5m +2.0pp，SITL run5 未通过。**归因上：HG 教师增益是前提，Stage-A/DAgger 是最大增益来源，PPO 阶段贡献约 +2pp，纯 PPO 为负结果；SITL 暴露 Gym 训练分布与真实检测/延迟之间的域差距，默认部署仍为 BC/0.8。**

---

## 2. MDP 建模（V5.2-PPO 视角）

V5.2-PPO 不改变任务本身，只把“BC 监督”替换为“带 BC/教师正则的 on-policy 策略梯度”。MDP 与 [V5_2_ARCHITECTURE.md](V5_2_ARCHITECTURE.md) §4–§6 完全一致；这里只列出训练器依赖的要点。

### 2.1 时序、状态机与动作掩码

- **策略周期**：`dt=0.05 s`（20 Hz）；每步执行 10 个 5 ms 内环子步（`control_dt=0.005`，200 Hz）。Actor 动作在 10 个子步内零阶保持，交给 `AccelerationLimiter`（限幅 + jerk 25 m/s³ + yaw 低通 τ=0.12 s + yaw  slew 0.8 rad/s）与点质量动力学。
- **状态机**（与 ROS 节点一致，不改）：
  - 目标可见：Actor 动作生效；
  - 连续无效 1–29 帧：coast（零加速度、保持 yaw）；
  - 30–89 帧：brake（`−1.8·v`、保持 yaw）；
  - ≥90 帧：TRACK_LOST（brake + 搜索 yaw 0.2 rad/s）；Gym 在 `lost_count >= 90+120 = 210` 时终止为 `fov_lost`。
- **两级掩码**：
  - `policy_action_mask`（采集状态是否可见）→ 决定 Actor 是否有权决定该转移、BC/teacher/anchor 权重、advantage 归一化范围；
  - `transition_policy_mask`（决策时是否可见）→ 存进 `RolloutBuffer.policy_mask`，决定 PPO policy/entropy 损失与 approx_kl 的统计范围。
  - 在 V5.2 环境里二者对应同一状态（`lost_count==0` 且检测有效），`VecInterceptEnv` 在 auto-reset 时把终止转移的 `transition_policy_mask` 从 `final_info` 带回新 `info`，保证终止转移仍按“决策时可见性”计入 Actor 损失——**这一步对“丢失前最后一个有效动作”的信用分配至关重要**：如果它在 Actor 损失里被 mask 掉，丢失事件就无法直接归因于该动作。
- **为什么无效帧不进 Actor 损失**：coast/brake/search 是状态机动作，不是策略动作；若把它们的 value/advantage 用于策略梯度，会引入不可学习的状态-动作对。Critic 仍在全部 transition 上训练（价值需要解释无效帧的回报），但 policy/entropy/KL 只统计 `policy_mask=1`。
- **GRU reset 契约（`recurrent_reset_contract_version=2`）**：episode 开始、进入 TRACK_LOST（`lost_count==90`）、重新捕获（reacquired）、相机契约变化时重置 GRU 隐状态；重新捕获还会清空上一动作与特征时序。训练时 buffer 记录 `reset_before`，rollout 时 `h = h*(1-reset_before)`，更新时 `forward_sequence` 在 reset 位置清零 hidden，`encode_context` 从历史重放构造初始 hidden。

### 2.2 观测（26-D，`feature_version=5`）

Actor 只看到 26-D 可部署特征；顺序与 V5.2 交付一致（`guidance_rl/features.py`）：

| 索引 | 名称 | 与 PPO 奖励的关系 |
|---:|---|---|
| 0, 1 | `bbox_cx_norm`, `bbox_cy_norm` | reward 的 `bbox_center` / `bbox_edge` 直接读这两个量（clip ±2） |
| 2, 3 | `log_bbox_area_norm`, `log_bbox_aspect_norm` | 目标尺度代理；d<3 m 时面积特征被 clip 到 +2（饱和） |
| 4–6 | `ttc_norm`, `ttc_valid`, `ttc_confidence` | TTC 进度项只在相邻有效估计间计算 |
| 7, 8 | `fov_margin_x_norm`, `fov_margin_y_norm` | FOV 风险的输入 |
| 9 | `fov_risk` | **注意：是索引 9，不是 11**；reward 通过 `OBS_INDEX["fov_risk"]` 读取 |
| 10, 11 | `detection_valid`, `detection_age_norm` | 区分有效/丢失帧 |
| 12–14 | `los_n/e/d` | NED LOS 单位向量 |
| 15–17 | `los_omega_n/e/d_norm` | LOS 角速度 /2 rad/s（yaw 导前的可用输入） |
| 18–20 | `velocity_n/e/d_norm` | 自机速度 /8 m/s |
| 21, 22 | `sin_yaw_error`, `cos_yaw_error` | 相对 yaw 偏差的精确表示 |
| 23–25 | `previous_accel_n/e/d_norm` | 上一动作（训练/部署一致性的一部分） |

- 观测**不含** GPS 距离、真实目标位置/速度、`hit_radius`；这些只出现在 reward/Critic 特权状态中（见 §3.6 的说明）。
- `obs[0]`、`obs[1]` 在无效帧保持上次值；reward 只在 `det is not None` 时使用它们。

### 2.3 特权 Critic 状态（9-D）

Critic 输入 `[o_t, p_t]`，其中

\[
p_t=\left[\frac{r_{N,E,D}}{30},\ \frac{v_{\mathrm{rel},N,E,D}}{10},\ \frac{v_{\mathrm{target},N,E,D}}{5}\right]\in\mathbb{R}^9,
\]

由仿真真值计算（`SVPNTTCInterceptEnv._privileged()`）。Critic 不导出 ONNX，不进入部署链。BC 不使用 Critic；PPO 的 Critic 从随机初始化独立训练（**不加载 BC critic**：BC checkpoint 没有可用 Critic，V5.2 也未训练过 Critic；且 V5.1 的旧 critic 与当前特征/奖励不匹配）。

### 2.4 动作空间与动力学

- Actor 输出 \(u\in[-1,1]^4\)（tanh 压缩）：
  \[
  a_N=4.5u_N,\quad a_E=4.5u_E,\quad a_D=2.0u_D\ (\mathrm{m/s^2}),\qquad
  \psi_{\mathrm{ref}}=\operatorname{wrap}(\psi_{\mathrm{obs}}+\pi u_{\Delta\psi}).
  \]
- 加速度先做 Z / XY / 总范数限幅（2.0 / 4.5 / 6.0 m/s²），再经 `AccelerationLimiter`（jerk 25 m/s³、yaw 低通与速率限幅）；动力学为点质量 + 一阶加速度滞后 τ=0.12 s、yaw 角速率一阶滞后 τ=0.15 s、`max_yaw_rate=0.8 rad/s`、`yaw_track_gain=1.2`。
- 训练时动作在 `[-1,1]` 内裁剪（`env.step` 第一行），但 **PPO 采样/回放使用未裁剪的 tanh 输出**，logprob 计算见 §4.3；reward 的 `action_smoothness` 用**实际应用动作**（`action_applied`），无效帧的 override 动作也会计入平滑项（与基线一致）。

### 2.5 终止、截断与 GAE 语义

| 事件 | Gym 判定 | 终止/截断 | buffer 语义 |
|---|---|---|---|
| `hit` | 任一 5 ms 子步线段最小距离 `< hit_radius` | terminated | `terminated=1`；不 bootstrap；`episode_end=1` |
| `fov_lost` | `lost_count >= 210` | terminated | 同上；`terminal_fov_lost=-20` |
| `ground` | `p_z > ground_z`（−0.5） | terminated | 同上；`−20` |
| `timeout` | `steps >= 1200`（60 s） | **truncated** | `terminated=0`、`episode_end=1`；用 `final_observation` 的 Critic 值 bootstrap；`−10` |

GAE 计算（`RolloutBuffer.compute_gae`）：

\[
\delta_t = r_t + \gamma V(s_{t+1})(1-\mathbb{1}_{\mathrm{term},t}) - V(s_t),\qquad
A_t=\delta_t+\gamma\lambda(1-\mathbb{1}_{\mathrm{end},t})A_{t+1},
\]

其中 \(r_t\) 是 **乘过 `reward_scale=0.1`** 的奖励，`next_value` 由当前 Critic 对下一观测（截断时用 reset 前终观测）估计。`episode_end` 同时包含 terminated 与 truncated：**超时要 bootstrap，但不把 GAE 传播跨过 reset 到下一个 episode**；终止不 bootstrap。这是 recurrent PPO 处理定长截断的标准做法，避免“超时=失败”的虚假信号和跨 episode 泄漏。

### 2.6 状态与回报的定义边界

- 策略状态严格说是 \((o_t, h_t)\)：26-D 观测 + GRU 隐状态；\(h_t\) 由最近一次 reset 之后的观测历史决定，PPO 用 burn-in 重放近似“当前策略下的隐状态”。
- 回报 \(G_t=\sum_{k\ge0}\gamma^k r_{t+k}\)（截断处用 bootstrap 补全），优化目标为带 KL/裁剪约束的 \(\mathbb{E}[\sum_t \gamma^t A_t \log \pi_\theta(a_t|s_t)]\) 加 BC/教师正则。
- 奖励中使用了 simulator 真值（距离、CPA、目标速度），属于**特权奖励塑形**；Actor 观测和部署链路不含这些量，reward 只在训练/诊断时计算。这是 V5.2 基线就存在的约定，PPO 沿用它并在 §9 讨论其边界。

---

## 3. 奖励设计：baseline → reward v4.1

### 3.1 基线奖励及其预算问题

V5.2 交付奖励（`configs/svpn_ttc_v5_2.yaml`，`intercept_env.py` 旧分支）：

\[
\begin{aligned}
r_t =&\; 0.35\frac{d_{t-1}-d_t}{2.0}
+ 1.0\big(\gamma\Phi_{\mathrm{CPA},t}-\Phi_{\mathrm{CPA},t-1}\big)
-0.01
-0.05\|a^{\mathrm{app}}_t-a^{\mathrm{app}}_{t-1}\|^2\\
&-0.1(c_x^2+c_y^2)
-0.2\rho_{\mathrm{FOV}}^2
-0.15\mathbb{1}_{\mathrm{trunc}}
-0.2\mathbb{1}_{\mathrm{invalid}}
+0.02\operatorname{clip}(\Delta \mathrm{TTC}/\Delta t,-2,2)\\
&+50\mathbb{1}_{\mathrm{hit}}-20\mathbb{1}_{\mathrm{fov\_lost}}-20\mathbb{1}_{\mathrm{ground}}-10\mathbb{1}_{\mathrm{timeout}},
\end{aligned}
\]

其中 \(\Phi_{\mathrm{CPA}}=-\min(d_{\mathrm{CPA}},30)/5\)，\(d_{\mathrm{CPA}}\) 为 3 s 视界内最近接近距离。0.5 m 下 BC mixed 100 的预算（`reward_budget.md`）：

| 指标 / 分项 | 命中（n=76） | 失败（n=24） | 差值 |
|---|---:|---:|---:|
| `terminal_hit` / `terminal_fov_lost` | +50.00 / 0 | 0 / −20.00 | +50 / +20 |
| `detection_lost` | −0.77 | −42.74 | +41.97 |
| `distance_progress` | +2.94 | +0.30 | +2.64 |
| `cpa_progress` | +4.13 | +4.40 | **−0.27** |
| `fov_risk` | −6.12 | −7.33 | +1.21 |
| `bbox_center` | −3.12 | −4.61 | +1.49 |
| `bbox_truncated` | −0.92 | −1.31 | +0.39 |
| 其他（time/smooth/ttc） | −2.31 | −4.12 | +1.81 |
| **总回报** | **+43.84 ± 5.08** | **−75.40 ± 6.94** | **+119.24** |
| 密集非丢失项合计 | −5.39 | −12.66 | +7.27 |
| 终端 + detection_lost | +49.23 | −62.74 | +111.97 |

要点：高回报差（~119）几乎全部由终端/尾部决定（结果解释 99.4% 方差）；密集项对命中和失败都是净负；CPA 给失败更多正奖励；末端 FOV/trunc 项退化为常数；最后 1 m 的塑形只有 +0.13。**baseline 奖励无法教会策略“如何把最后 0.3–1.0 m 飞好”**。

### 3.2 reward v4.1 的设计原则

1. **不改终止/状态机**：coast 30 / lost 90 / search 120 是 ROS 部署契约，必须保持；只重塑奖励。
2. **保留终端量级**：`hit_bonus=50`、`fov_lost=-20` 不动，避免改变任务语义；新增项只做“方向性纠偏”，总量级不超过终端项（在 `reward_scale=0.1` 之前）。
3. **把梯度放到真正做决策的 1.5 m 内**：terminal-band PBRS 提供强、平滑的末端接近信号；FOV/trunc 在饱和区门控掉，把“居中/边缘”交给 cx/cy/edge 项。
4. **把丢失信用前移**：`lost_count=10`（0.5 s）一次性 −25，替代逐帧 −0.2×210；逐帧 invalid 降至 −0.05，避免过度惩罚成功回合常见的 1–2 帧闪烁。
5. **不奖励“丢跟踪碰运气”**：命中时若当帧（post-step）仍可见，额外 +10；盲飞命中不再享受满额“可见跟踪”信用。注意：**评估统计中的“可见命中”按命中前一帧（pre-step）`valid` 计**，与 reward 的 post-step 判定相差 2 个边界回合（§3.5、§6.2）；两者均保留，不修改 env。
6. **减少误导性正信用**：CPA 权重减半（1.0→0.5）；`loss_entry`、`fov_risk_guard`、`hit_quality` 预留但当前禁用，保持实现最小化。
7. **状态条件化正则**（§5.6）：近距（<1.2 m）BC 数据无覆盖，故减弱 BC anchor、加强 on-policy teacher 监督。
8. **可开关、可回退**：所有新项由 `env.reward` 键控制；`w_close_terminal=0`、`loss_commit_steps=0` 等使行为退回基线，便于消融（`E_baseline_reward.yaml` 即该消融）。

### 3.3 reward v4.1 逐项定义

实现位于 `guidance_rl/envs/intercept_env.py::SVPNTTCInterceptEnv.step()`（行号以 01:14 快照为准），权重见 `configs/svpn_ttc_v5_2_ppo.yaml` `env.reward`。记 \(d_t\) 为步后真值距离，\(d_{t-1}\) 为步前距离；\(c_x,c_y\) 为步后 obs 的归一化框中心；\(\rho=\mathrm{clip}(\text{obs}[9],0,1)\)；\(\mathrm{trunc}_t\) 为步后框截断标志；\(\mathrm{valid}_t\) 为步后检测有效；\(h_t\) 为步后 `lost_count`。

#### （1）距离进度（保留，权重不变）

\[
r_{\text{dist},t}=0.35\cdot\frac{d_{t-1}-d_t}{2.0}
\]

全程（含无效帧）计算，与基线一致；它仍是唯一的全程接近信号，但 0.8→0.5 m 只贡献 +0.0525。

#### （2）Terminal-band 势函数（新增，核心）

\[
\Phi_T(d)=w_T\cdot \operatorname{clip}\!\left(\frac{d_{\mathrm{band}}-d}{d_{\mathrm{band}}-r_{\mathrm{hit}}},0,1\right)^{p},
\qquad
r_{\text{band},t}=\big(\gamma\Phi_T(d_t)-\Phi_T(d_{t-1})\big)\cdot\mathbb{1}\big[\mathrm{valid}_t\lor \mathrm{hit}_t\big],
\]

其中 \(w_T=15\)（`w_close_terminal`）、\(d_{\mathrm{band}}=1.5\) m（`terminal_band_m`）、\(r_{\mathrm{hit}}=0.5\) m、\(p=2\)（`terminal_close_power`）、\(\gamma=0.995\)（`potential_gamma`，与 PPO `gamma` 强制一致）。在 0.5 m 配置下：

\[
\Phi_T(d)=15\cdot\operatorname{clip}(1.5-d,\ 0,\ 1)^2,\qquad
\Phi_T(1.5)=0,\ \Phi_T(1.0)=3.75,\ \Phi_T(0.75)=8.44,\ \Phi_T(0.5)=15.
\]

- 设计意图：把 1.5 m→0.5 m 的接近从“距离项 +0.175/m 的固定小梯度”提升到最多 ~15 的势能变化；当 `d` 从 1.5 m 降到 0.5 m，理论势能差 +15（0.5 m 以下封顶），对应 0.8→1.0 m 每步约 +3.4（静态重打分实测，§3.5）。
- **可见性 gating**（`terminal_close_requires_valid=true`）：若步后检测无效且未命中，该步 `terminal_close_progress` 置 0，避免给“盲冲导致距离变小”发正奖励。势函数状态仍然随步后距离更新（即使该步被 gate），与实现一致。
- **边界说明（PBRS 一致性）**：该项使用 \(\gamma\Phi(s')-\Phi(s)\) 的形式，势函数只依赖距离，因此“原地盘旋”不会获得正奖励（\(\gamma<1\) 时略负）；在全程可见时近似望远镜求和。但有两个**有意的偏离**：
  1. 可见性 gating 使无效转移不支付势能差，故不严格满足 policy invariance；这是为阻止盲冲而做的选择（基线报告 R1 也建议 gated 版本）。
  2. 命中时势函数在终端不为 0：若在 band 内命中，终端步会拿到约 +15 的势能落点（静态重打分中命中回合平均 band 收入 +14.44，其中一部分来自最后一步）。这相当于给终端带内命中额外奖励，是设计目标之一，但答辩时不应把它说成“严格 PBRS”；准确表述是 **“PBRS 形式的 terminal-band 势能 + 可见性门控 + 终端边界奖励”**。

#### （3）CPA 势（降权）

\[
\Phi_{\mathrm{CPA}}=-\frac{\min(d_{\mathrm{CPA}},30)}{5},\qquad
r_{\text{CPA},t}=0.5\big(\gamma\Phi_{\mathrm{CPA},t}-\Phi_{\mathrm{CPA},t-1}\big)
\]

`w_cpa` 从 1.0 降为 0.5。理由：全程 +4.13（命中）vs +4.40（失败），不区分结果；最后 1 m ≈ 0；保留 0.5 仅作为远距“避免绕飞”的弱引导。

#### （4）居中与边缘（拆分 cx/cy + 边缘项）

\[
r_{\text{center},t}= -\big(0.6\,c_x^2+0.05\,c_y^2\big)\cdot\mathbb{1}[\mathrm{valid}_t],
\qquad
r_{\text{edge},t}= -0.3\big(\max(0,|c_x|-0.7)^2+\max(0,|c_y|-0.7)^2\big)\cdot\mathbb{1}[\mathrm{valid}_t].
\]

- 旧配置是 `w_fov=0.1` 对 `cx²+cy²` 同权；v4.1 读 `w_fov_cx=0.6`、`w_fov_cy=0.05`、`w_fov_edge=0.3`、`fov_edge_threshold=0.7`，缺省时回退到 `w_fov`。
- 依据：末端失败是水平边缘退出（`|cx|` 中位 0.771），而成功轨迹保留系统 +cy 偏置（命中末端 +cy 分布、`|yaw_error|` 2.4°）；同权惩罚 cy 主要在惩罚好轨迹。cx 权重升到 0.6，使失败末端帧约 −0.34/帧，而命中末端接近 0；边缘项只在 `|c|>0.7` 后二次增长，进一步区分“贴边”与“居中”。
- 无效帧两项均为 0（与基线一致）。

#### （5）门控 FOV 风险与截断（保留中远距安全约束）

\[
g(d)=\operatorname{clip}\!\left(\frac{d-1.5}{2.5-1.5},0,1\right),
\]

\[
r_{\text{fov},t}= -g(d_t)\cdot 0.2\,\rho_t^2\cdot\mathbb{1}[\mathrm{valid}_t],\qquad
r_{\text{trunc},t}= -g(d_t)\cdot 0.15\,\mathrm{trunc}_t.
\]

- 1.5 m 以内 `g=0`（饱和区不惩罚）；1.5–2.5 m 线性恢复；≥2.5 m 完全保留。
- 为什么用 ramp 而不是硬门：避免在 1.5 m 处奖励函数不连续（一步跨越门限会产生跳变），且 1.5–2.0 m 的 `fov_risk` 仍有部分区分度（94.2% 饱和但非 100%）。`fov_risk_guard` 已实现但权重为 0（禁用）。
- 注意：`fov_risk` 通过命名索引 `OBS_INDEX["fov_risk"]=9` 读取，修复了 V4/V5.1 把 `obs[11]`（detection_age）误当 FOV risk 的历史问题。

#### （6）逐帧 invalid 与 committed-loss

\[
r_{\text{inv},t}=-0.05\cdot\mathbb{1}[\mathrm{valid}_t=0],\qquad
r_{\text{commit},t}=-25\cdot\mathbb{1}[h_t=10].
\]

- `invalid_penalty` 0.2→0.05：210 帧名义尾部从 −42 降到 −10.5；同时降低“丢帧多 = 失败”的方差来源（circle 失败平均 238 个无效帧）。
- `loss_commit` 在连续无效第 10 帧（0.5 s）一次性 −25；同一次丢失 bout 内不重复触发（进入 coast/brake 后 `lost_count` 继续增大，不等于 10；若重捕获后再次连续丢失 10 帧会再次触发）。它只惩罚“真的丢了”的运行，不惩罚 1–2 帧闪烁：静态重打分 100 回合中触发 26 次（24 致命 + 1 个 120 帧后重捕获命中回合 + 1 个 26 帧重捕获失败回合），与基线报告“阈值 10 可干净分离噪声”的结论一致。
- `loss_entry_penalty`（瞬时丢失入场惩罚）保留字段但为 0；原因：−25 的 commit 已经提供足够强的前移信号，且“丢失入场”本身常是几何边缘的必然结果，额外入场惩罚可能鼓励早转/放弃跟踪。`loss_commit` 触发的 `lost_count_post=10` 与 `policy_mask=0`（Actor 在该帧不更新），但它距离最后有效动作仅 10 帧，GAE(λ=0.95) 仍有显著权重（见 §3.5：GAE 有效尾部从 −5.34 → −17.27）。

#### （7）TTC 进度（保留）

\[
r_{\text{ttc},t}=0.02\cdot\operatorname{clip}\!\left(\frac{\mathrm{TTC}_{t-1}-\mathrm{TTC}_t}{\Delta t},-2,2\right)
\]

仅在相邻两帧都有效、TTC 有效且非重捕获时计算；对结果区分度很弱，保留作弱引导。

#### （8）终端项

| 事件 | 奖励 | 说明 |
|---|---:|---|
| `hit` | `+50`（`hit_bonus`） | 与基线相同 |
| `hit` 且步后检测有效 | 额外 `+10`（`w_visible_hit`） | **判定口径**：`det is not None`（post-step），不是“命中前一帧 valid” |
| `fov_lost` | `−20`（`fov_lost_penalty`） | 在 `lost_count>=210` 时；与基线相同 |
| `ground` | `−20`（`ground_penalty`） | 与基线相同 |
| `timeout` | `−10`（`timeout_penalty`） | 截断，GAE 会 bootstrap；与基线相同 |

`w_hit_quality` 字段存在但为 0（不按 `hit_radius−step_min` 做质量奖励）：0.5 m 已经很难，再奖励“更深”可能诱导过冲/撞机风险，暂不启用。

#### （9）其他

- `action_smoothness`：\(-0.05\sum_{j=1}^4(a^{\mathrm{app}}_{t,j}-a^{\mathrm{app}}_{t-1,j})^2\)，与基线相同（含 yaw 维）；注意无效帧的 override 动作与上一有效动作的切换会被计入（coast/brake 的 `action_applied` 变化）。这是基线行为，v4.1 未改。
- `time_penalty`：−0.01/步，与基线相同。
- 所有分项在 `env.step` 累加为原始奖励；训练器在写入 buffer 前乘 `ppo.reward_scale=0.1`（§3.6）。

### 3.4 权重总表（baseline vs v4.1 vs 建议 R1–R4）

| 键 | baseline（V5.2） | reward v4.1（PPO） | 说明 / 建议值来源 |
|---|---:|---:|---|
| `hit_radius` | 0.8 | **0.5** | 压缩目标 |
| `w_close`, `distance_scale_m` | 0.35, 2.0 | 同左 | 保留 |
| `w_cpa` | 1.0 | **0.5** | R4；CPA 不区分结果 |
| `potential_gamma` | 0.995 | 同左 | 与 PPO `gamma` 一致（`config.py` 强制） |
| `hit_bonus` | 50 | 50 | 保留终端量级 |
| `w_fov` | 0.1 | 0.2（回退用） | 被 `w_fov_cx/cy` 覆盖 |
| `w_fov_risk` | 0.2 | 0.2（门控后） | R3 |
| `w_truncated` | 0.15 | 0.15（门控后） | R3 |
| `invalid_penalty` | 0.2 | **0.05** | R2 |
| `loss_entry_penalty` | — | 0.0（禁用） | 由 `loss_commit` 取代 |
| `loss_commit_steps` | — | **10**（0.5 s） | R2 阈值；避免惩罚瞬态闪烁 |
| `loss_commit_penalty` | — | **25** | 实际实现值（基线建议 −12，PPO 采用更强前移） |
| `w_close_terminal` | — | **15** | R1；基线建议 15–25 |
| `terminal_band_m` | — | **1.5** | R1 |
| `terminal_close_power` | — | **2** | R1 二次势能 |
| `terminal_close_requires_valid` | — | **true** | R1 可见性 gating |
| `w_fov_cx`, `w_fov_cy` | — | **0.6, 0.05** | R3 |
| `w_fov_edge`, `fov_edge_threshold` | — | **0.3, 0.7** | R3 可选边缘项，PPO 启用 |
| `fov_risk_gate_min/max_dist_m` | — | **1.5 / 2.5** | R3 的平滑 ramp 版（硬门 1.5 的改良） |
| `truncated_gate_min/max_dist_m` | — | **1.5 / 2.5** | 同上 |
| `w_visible_hit` | — | **10** | R1b；盲命中不给额外 +10 |
| `w_hit_quality` | — | 0（禁用） | 防止过度鼓励贴脸/过冲 |
| `w_fov_risk_guard` | — | 0（禁用） | 预留 |
| `fov_lost_penalty`, `ground_penalty`, `timeout_penalty` | 20, 20, 10 | 同左 | 不改终端 |
| `time_penalty`, `w_smooth`, `w_ttc_progress`, `ttc_rate_clip` | 0.01, 0.05, 0.02, 2.0 | 同左 | 保留 |
| `reward_scale`（PPO） | —（旧 PPO 未用） | **0.1** | 仅训练器乘到 buffer reward |

### 3.5 静态预算对比（同一 BC 0.5 m mixed 100 轨迹，只换奖励）

方法：读取 `results/v5_2_ppo/analysis/baseline/data/traces/bc_hit05_mixed_seed700000/` 的 100 回合逐帧 trace（动作与轨迹固定），按 `intercept_env.py` 的 reward v4.1 逐项重算；用旧奖励分项重建的回合回报与 trace `reward` 完全一致（最大误差 0.0），保证重算可信。表中“提案 R1–R4”来自 `reward_budget.md` §6.2（`w_band=20`、loss-entry −12、硬门 1.5、无 edge/visible、`r_band=Φ'−Φ` 无 γ），与最终 reward v4.1 参数不同，列出仅供对照；**最终配置以 v4.1 列为准**。静态重打分不是新策略的预测，只验证奖励量级与信用分配方向。

| 指标 | baseline | 提案 R1–R4（静态） | **reward v4.1（静态）** |
|---|---:|---:|---:|
| hit 回报（n=76） | 43.84 ± 5.08 | 62.00 ± 5.23 | **66.57 ± 6.32** |
| fov_lost 回报（n=24） | −75.40 ± 6.94 | −59.01 ± 9.50 | **−72.98 ± 10.46** |
| hit − fail 摆动 | 119.24 | 121.02 | **139.55** |
| 整体回报（100） | 15.22 ± 51.48 | — | **33.08 ± 60.36**（std） |
| 结果方差占比 | 99.36% | 98.92% | **99.0%** |
| 命中最后 1 m 累计奖励 | 48.81 | 66.86 | **71.78** |
| 0.8–1.0 m 每 valid 帧 | −0.400 | +4.657 | **+3.444** |
| 1.0–1.5 m 每 valid 帧 | −0.384 | +1.234 | **+0.893** |
| 1.5–2.0 m 每 valid 帧 | −0.319 | −0.375 | **−0.171** |
| 致命尾部名义（从最后有效动作） | −66.48 | −47.10 | **−60.10** |
| 致命尾部 γ 折扣 | −37.53 | −29.08 | **−41.51** |
| 致命尾部 GAE(λ=0.95) 有效 | −5.34 | −9.44 | **−17.27** |

**如何读这张表**：

- **命中回报上升、末端梯度由负转正**：0.8–1.0 m 每帧从 −0.400 变为 +3.444，1.0–1.5 m 从 −0.384 变为 +0.893；最后 1 m 从 48.81 升到 71.78。这说明 0.5 m 决策区第一次有了显著的密集信号。
- **失败名义尾部只降了 6.4，但信用分配大幅前移**：v4.1 的 nominal tail 是 −60.10（−25 commit −20 terminal −10.5 invalid −2.1 time −2.4 distance +其余）；γ 折扣尾部从 −37.5 变到 −41.5（因为 −25 在 lost_count=10 就到账，比均匀 210 帧更“重”），**GAE 有效尾部从 −5.34 提升到 −17.27（约 3.2 倍）**。这正是设计目标：让导致丢失的最后有效动作在 GAE 里看到更有意义的负信号；代价是失败回报方差增大（±6.94 → ±10.46），因为“曾进过带内”的失败比“远距早丢”的失败多拿了 band 收入。
- **为什么 v4.1 的 hit 比提案高、fail 比提案低（更负）**：v4.1 的 `loss_commit=−25`（提案 −12）拉低失败；`w_band=15`（提案 20）降低 band 总量但叠加 `+10 visible`（71/76 命中拿到，均值 +9.34）后命中更高；`terminal_close_progress` 用 γ 折扣与 `dist_post`（提案用无 γ 与命中 `min_dist_post`），数值略有差异。
- **盲命中口径细节**：按 trace 的命中前一帧 `valid_pre`，76 个命中里 3 个盲命中（73 可见）；按 env 的命中后 `det`（reward v4.1 的 `w_visible_hit` 判定），5 个命中拿不到 +10（71 可见）——多出的 2 个是“命中前可见、但命中转移后检测丢失”。因此 `terminal_visible_hit` 静态均值为 9.34（71×10/76）。若希望“命中前 1–2 帧可见”也给奖励，需要修改 env 的判定；当前实现是严格“命中当帧仍可见”。

**静态重打分下的分项预算（v4.1，均值/回合）**：

| 分项 | hit（76） | fov_lost（24） | 差值 |
|---|---:|---:|---:|
| `terminal_hit` | +50.00 | 0.00 | +50.00 |
| `terminal_visible_hit` | +9.34 | 0.00 | +9.34 |
| `terminal_fov_lost` | 0.00 | −20.00 | +20.00 |
| `detection_lost` | −0.19 | −10.69 | +10.49 |
| `loss_commit` | −0.33 | −26.04 | +25.71 |
| `distance_progress` | +2.94 | +0.30 | +2.65 |
| `terminal_close_progress` | +14.44 | +2.02 | +12.42 |
| `cpa_progress` | +2.07 | +2.20 | −0.13 |
| `ttc_progress` | +0.09 | +0.10 | −0.01 |
| `time_penalty` | −1.07 | −3.13 | +2.06 |
| `action_smoothness` | −1.33 | −1.09 | −0.24 |
| `bbox_center` | −4.40 | −8.71 | +4.31 |
| `bbox_edge` | −0.03 | −0.15 | +0.12 |
| `fov_risk` | −4.82 | −6.84 | +2.02 |
| `bbox_truncated` | −0.14 | −0.95 | +0.81 |
| **合计** | **66.57** | **−72.98** | **139.55** |

注意 `terminal_close_progress` 在失败回合仍有 +2.02：它们进入过 band 且可见帧拿到了接近奖励，只是最后丢失的转移被 gate。`loss_commit` 在命中回合 −0.33 = 1 个 120 帧 invalid 后重捕获并命中的回合约 −25/76。

### 3.6 奖励尺度、数值范围与训练影响

- PPO 训练器把环境原始奖励乘以 `reward_scale=0.1` 后存入 buffer（`reward_np * reward_scale`）。因此 v4.1 下：命中回报约 +6.66（±0.63），失败约 −7.30（±1.05），hit−fail 摆动约 13.96；加上 γ 折扣后的 value 目标在 O(1–10) 量级，适合 `vf_coef=0.5`、`critic_lr=1e-3` 的 Critic 学习。
- 环境返回给 `eval_gym`/诊断的仍是**未缩放**奖励（`episode_returns` 直接累加 `reward_np`），所以 `recent_mean_return≈56` 是原始奖励量级，不要与 buffer 内的 scaled 值混淆。
- 缩放不改变最优策略，只改变 Critic 拟合尺度与梯度量级；`reward_scale` 在 `run_meta.json` 中记录，改变它必须重新评估 `vf_loss` / `critic_lr` / `target_kl` 的相对关系。
- `potential_gamma` 必须等于 PPO `gamma`（`guidance_rl/config.py` 校验）；若改 `gamma`，势函数项需同步，否则 PBRS 形式不再一致。

### 3.7 奖励项 → 失败模式的逐项映射

| 失败模式（§1.2） | 作用项 | 期望机制 |
|---|---|---|
| `tracking_close`（末端丢跟踪，7/24） | `w_fov_cx=0.6/cy=0.05`、`bbox_edge`（>0.7） | 惩罚把目标放到水平边缘/角落，不再因 +cy 偏置误伤好轨迹 |
| `blind_close`（盲飞穿越 0.5–0.8 m，7/24） | `terminal_close_requires_valid`、`w_visible_hit=10` | 盲冲拿不到 band 正奖励、盲命中少 +10；鼓励在 1–1.5 m 保持可见 |
| `far`（circle 远/中距出视场，10/24） | 保留 2–7 m 的 `fov_risk/trunc` 门控；BC anchor 在远端仍强（近距才减弱）；探索由 `init_log_std`/小 lr 提供；**01:45 补充：提高训练教师 PN 导航增益（SVPN-HG，§1.5）** | 远端稳定性由 anchor/教师保持；yaw lead 受 plant/探索限制；教师增益是 far circle 的更直接杠杆（§1.5、§7.0） |
| 末端奖励信号弱（最后 1 m +0.13） | `terminal_close_progress`（w=15，二次，γ） | 0.8–1.0 m 每帧从 −0.40 → +3.44，最后 1 m 从 48.8 → 71.8 |
| 末端 FOV/trunc 饱和成常数 | `fov_risk_gate`/`truncated_gate`（1.5–2.5 m ramp） | 饱和区不再支付常数惩罚；2–7 m 保留安全约束 |
| 210 帧尾部信用差 | `loss_commit` at 10（−25）、`invalid_penalty 0.2→0.05` | GAE 有效尾部 −5.34→−17.27；瞬态闪烁不受重罚 |
| CPA 不区分结果 | `w_cpa 1.0→0.5` | 减少失败回合的正信用与量化噪声 |
| 0.8 m 盲命中虚高 | `w_visible_hit=10` | 盲命中总奖励 50 vs 可见 60；0.5 m 下仅有 3–5 个盲命中，风险低 |

### 3.8 未被采纳的基线建议与原因

| 建议（`reward_budget.md` / `failure_modes.md`） | 本次处理 | 原因 |
|---|---|---|
| R1 `w_band=20`、`r=Φ'−Φ`（无 γ） | 采用 `w=15`、`γΦ'−Φ` | 15 更保守，避免 band 收入超过终端；与 PPO `gamma` 一致；静态重打分显示 15 已使末端梯度显著为正 |
| R2 `loss_entry=-12` at `lost_count=10` | 采用 `loss_commit=-25` at 10；`loss_entry` 禁用 | 单次 −25 信用更集中；−12 时可配合 CPO/其他约束，当前先保证足够丢失信号；GAE 有效尾部从 −5.34→−17.27 |
| R3 硬门 `d>1.5 m` | 采用 1.5–2.5 m 线性 ramp | 避免奖励不连续；1.5–2 m 仍有部分非饱和风险 |
| R1b 盲命中只给 25–35 | 采用 `hit_bonus=50` + `visible_hit=+10`（盲命中仍 50） | 保持终端量级；0.5 m 下盲命中仅 3–5/76，额外降低盲命中奖励的边际风险大于收益；向后兼容更好 |
| R5 降低/门控 BC anchor、增加 100+ mixed 与 circle 选择 | **完全采纳** | `bc_reg_coef=0.3`、`anchor=0.5`（P/Q 实验值）、close-band 双向条件权重、selection 100 mixed + 30 circle + 100 baseline@0.8 |
| R6 放宽 `log_bbox_area_norm` clip（±2 → ±3） | **未采用** | 改观测特征需重训并重新审计 ONNX/C++ 契约；先验证奖励改造是否足够（列入后续工作 §9） |
| CPO/Lagrangian 约束 | **未采用** | 末端 `fov_risk` 饱和不可作约束；先修复奖励信用分配；如需可在后续对“可持续丢失/盲命中率”加约束 |
| yaw-lead / 高 LOS 角速度奖励项 | **未加入奖励** | yaw 能力受 plant/yaw rate 限制，奖励项收益不确定；主要依靠小 lr + 低 anchor + 探索学导前；若 far circle 仍无改善，需改教师/plant 或特征（§9） |
| 不改 `lost_steps=90/search_timeout=120` | **遵守** | 与 ROS 节点一致；只 reshape reward |

---

## 4. 网络与策略：GRU Actor、特权 Critic 与 logprob 一致性修复

### 4.1 Actor / Critic 结构

网络与 V5.2 交付完全一致（`guidance_rl/models/policy.py`），只是 PPO 同时使用可训练的 Actor 与 Critic：

```text
Actor:  obs [B,26] ──► GRU(hidden=128, 1 layer, batch_first) ──► Linear(128→64)+Tanh ──► Linear(64→4) ──► raw μ
        action = tanh(μ)（评估/部署为确定性 tanh(mean)；训练为 tanh-Gaussian 采样）
        log_std ∈ R^4：可学习参数（与状态无关），使用时 clamp[-3.0,-0.7]

Critic: [obs(26), priv(9)] ──► Linear(35→256)+Tanh ──► Linear(256→256)+Tanh ──► Linear(256→1) ──► V(s)
```

- Actor 参数量约 **68.4k**（GRU 59,904 + head 8,516 + log_std 4）；Critic 约 **75.3k**；两者合计约 143.7k。模型很小，这也是“CPU 评估可行、GPU 收益有限”的原因（§6.3）。
- `head[-1].weight ~ U(−0.01,0.01)`、`bias=0`；`log_std` 初始化为 `cfg.model.init_log_std`（config 默认 −1.0），PPO 启动时用 `--init-log-std` 覆盖（Q 实验为 `[-1.9,-1.9,-2.1,-2.6]`，Q4 为 `[-2.2,-2.2,-2.4,-2.8]`）。
- BC 初始化只加载 **Actor**（`load_actor_checkpoint`，严格校验 feature/action/camera/reset/schema 契约后 `strict=True` 加载 `actor.*`）；Critic 随机初始化并独立训练。`anchor_actor` 是初始化时对 Actor 的 `deepcopy`，全程 `eval()` + `requires_grad=False`。
- GRU 是单层、无 dropout；`forward_sequence` 逐时间步展开并在 `reset_before` 位置清零 hidden；`encode_context` 用 `pack_padded_sequence` 从 burn-in 历史重建 `h0`（含 reset 重放）。

### 4.2 tanh-Gaussian 策略与 `log_std`

训练时（`RecurrentActor.sample_step`）：

\[
z_d = \mu_d + \sigma_d \epsilon_d,\quad \epsilon_d\sim\mathcal{N}(0,1),\qquad
a_d=\tanh(z_d),\qquad \sigma_d=\exp(\operatorname{clamp}(\log\sigma_d,-3.0,-0.7)).
\]

评估/部署时用确定性均值 \(a=\tanh(\mu)\)（`act(deterministic=True)` 与 ONNX `ActorStep`）。`log_std` 的初值选择很关键：

- BC checkpoint 的 `log_std` 是 −1.0（σ≈0.37），对 0.5 m 微调过大：采样噪声会立刻破坏 BC 末端行为；
- Q 实验用 `[-1.9,-1.9,-2.1,-2.6]` → σ≈(0.150, 0.150, 0.122, 0.074)；Q4 用更小 `[-2.2,-2.2,-2.4,-2.8]` → σ≈(0.111, 0.111, 0.091, 0.061)；
- 第 4 维（yaw 偏差）σ 最小：yaw 通道的饱和/敏感度高，且大噪声会直接导致出视场；四维裁剪到 `[log_std_min, log_std_max]=[-3.0,-0.7]`。
- 熵项在 `evaluate_actions` 中取 **未经过 tanh 压缩的 Gaussian 熵** \(\sum_d \log(\sqrt{2\pi e}\,\sigma_d)\)，这是一个近似（未做 tanh 变换的熵修正）；与旧 PPO 实现一致，仅作弱探索正则（`ent_coef=3e-4`），对结果影响很小。

### 4.3 饱和动作的 logprob 一致性修复（关键 bug，单列）

> **结论先行**：BC Actor 的 `a_D`（第三维，向下加速度）原始输出 μ 在部分状态可达 **+6…+9**；经 `tanh` 与 float32/`atanh` clamp 后，**采样时记录的 logprob 与 PPO 更新时回放 `evaluate_actions` 的 logprob 不一致**。这会让冻结 Actor 的 `approx_kl` 非零、`clip_frac` 虚高、KL 早停被误触发。修复方式是让采样与回放使用**同一套 clamp 后再反演**的 z 计算 logprob。

#### 4.3.1 数学定义

对 tanh 压缩的高斯策略，动作 \(a=\tanh(z)\) 的 log 概率为

\[
\log\pi(a\mid s)=\sum_{d=1}^{4}\Big[\log\mathcal{N}\big(z_d;\mu_d,\sigma_d\big)-\log\big(1-a_d^2+\epsilon\big)\Big],
\qquad z_d=\operatorname{atanh}(a_d),\ \epsilon=10^{-6}.
\]

代码中的 `_atanh(x)` 先把输入 clamp 到 \([-(1-10^{-6}),\,1-10^{-6}]\)，于是任何 |a|≥1−1e−6 的动作回放时都只能反演到

\[
z_{\max}=\operatorname{atanh}(1-10^{-6})
=\tfrac12\ln\frac{2-10^{-6}}{10^{-6}}\approx 7.254.
\]

#### 4.3.2 修复前的机制

修复前 `sample_step` 先用原始采样值 `z` 算 `logprob`（并把 `tanh(z)` 存成 action），而 PPO 更新时 `evaluate_actions` 从存储的 action 经 `_atanh` 反演得到 \(\hat z\)。只要采样值落入饱和区（\(|z|\gtrsim 7.25\)；BC 的 `a_D` raw μ 可达 +6…+9，其 σ_D=0.122（Q4 为 0.091）；yaw 维 σ≈0.074 更小，更容易触发）：

1. `tanh(z)` 在 float32 下接近 1，位精度不足以区分；
2. 回放 `_atanh` 把动作 clamp 回 ±(1−1e−6)，得到 \(\hat z=7.254\)，而采样用的是原始 \(z\)（例如 7.98），两者不等；
3. Jacobian 项 `log(1−a²+1e−6)` 也因动作被替换而变化；
4. 于是同一观测、同一动作、**同一组网络权重**下，采样 logprob 与回放 logprob 差出 O(1) 甚至 O(50)；`exp(logprob_new − old_logprob)` 爆炸，产生巨大的 `approx_kl` / `clip_frac`，并可能触发 `target_kl` 提前结束本 rollout 的 epochs。

反过来，在没有饱和的维度（a_N/a_E/yaw 的中等幅值区），采样与回放一致；所以这个问题只在部分状态/部分 rollout 上“间歇性”出现，很容易被误判为 PPO 学习率过大或 Critic 不稳。

#### 4.3.3 修复实现

`guidance_rl/models/policy.py::RecurrentActor.sample_step`（01:24 修复版）：

```python
raw, h_new = self.forward_raw(obs.unsqueeze(1), h)
mean = raw[:, 0, :]
log_std = self.log_std.clamp(log_std_min, log_std_max)
std = log_std.exp().expand_as(mean)
dist = torch.distributions.Normal(mean, std)
z = dist.rsample()
# 关键修复：先 clamp 到与 _atanh 相同的开区间，再用同一 _atanh(action) 计算 logprob
action = torch.tanh(z).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
z_eval = _atanh(action)
logprob = (dist.log_prob(z_eval) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(-1)
```

`evaluate_actions` 侧保持：

```python
z = _atanh(act_seq)
logprob = (dist.log_prob(z) - torch.log(1.0 - act_seq.pow(2) + 1e-6)).sum(-1)
```

因为 `action` 已被 clamp 在 `_atanh` 的有效区间内，`_atanh(action)` 在采样与回放两侧是**同一个确定函数**，即使原始 z 远大于 7.254 或在 float32 下饱和，两侧都使用 clamp 后的 \(z_{\mathrm{eval}}\) 与对应 Jacobian，因此 logprob 逐位一致；代价是饱和区间的梯度被截断（这也是 `log_std` 与动作分布在该区间本就近似饱和的自然结果）。

#### 4.3.4 验证证据

| 验证 | 结果 | 证据 |
|---|---|---|
| 单元测试（强制 `a_D` raw bias=+9，log_std `[-1.9,-1.9,-2.1,-2.6]`） | 采样 logprob 与 `evaluate_actions` 回放一致（atol 2e-3） | `guidance_rl/tests/test_ppo_v52.py::test_sampled_action_logprob_matches_replay_for_saturated_outputs` |
| 本次合成复现（CPU，32×8=256 样本，raw a_D bias=+8，σ_D=0.122） | 修复后 max\|Δlogprob\|=**0.0**；25% 动作落在 clamp 边界 | 见附录 D 的可复现片段 |
| 同一复现按旧逻辑（用原始 z 记 logprob、回放 atanh） | max\|Δlogprob\|≈**18.9**（最坏样本：旧 logprob≈17.88、回放≈−0.99；z≈7.68–8.36，σ_D=0.122）；若 σ 更小/更饱和（如 yaw 维 σ=0.074 的随机权重对照）可达 50+ | 同上 |
| **P0/P1 冻结期反例（修复前）**：critic warmup（`actor_lr=0`，Actor 权重不变）update 3 | P0/P1 均出现 `approx_kl=0.005147`（P0 `target_kl=0.003`、P1 `target_kl=0.002`），**在 Actor 未更新时触发 KL 早停**；clip_frac=0.000628 | `/tmp/ppo_pilot/P0`、`P1` 的 `train_metrics.csv`；`experiments/logs/P0.log`、`P1.log` |
| P2（teacher-only，`pi_weight=0`，lr=3e-5）update 3 | `approx_kl=0.0460`、`clip_frac=0.565`；后续 0.0075–0.0265 | `/tmp/ppo_pilot/P2/train_metrics.csv`；lead 确认属于饱和 action 放大，不能作为正常收敛证据 |
| 修复后 Q1–Q4 warmup（updates 1–4，actor 冻结） | `approx_kl=1.87e-11`~`3.92e-11`、`clip_frac=0.0` | `/tmp/ppo_q/Q1–Q4/train_metrics.csv` |
| 修复后 Q1–Q4 update 5（actor 解冻、lr 3e-6~1.5e-5） | `approx_kl=0.00093~0.00132`、`clip_frac=0.040~0.064`（均远低于 target_kl=0.002 的早停阈值） | 同上（截至 01:30 快照） |
| `debug_hidden.py` 逐帧 hidden/action/logprob 回放 | 修复后复跑无 mismatch（lead 验证） | 脚本 `/tmp/debug_hidden.py` |

**影响与教训**：

1. **P0/P1/P2 是在 bug 存在时跑的**，其 KL/clip/EV 曲线与策略轨迹都受污染：P1 的 81.0% 不能干净归因于 PPO 更新，P0 的早停也可能被污染；因此它们只作为“发现 bug”的证据，**不进入最终模型选择**。
2. **冻结 Actor 的 `approx_kl≈0` 应作为 PPO 实现的硬性不变量测试**：任何 warmup/冻结阶段出现非零 KL，首先怀疑 logprob 采样/回放不一致，而不是学习率。
3. ≈7.25 的 clamp 反演上限是 tanh-Gaussian 实现的常见坑；该修复对 `a_D` 这类饱和通道是必需的。若以后增大 `log_std` 或改变动作边界，需要重新检查该测试。

### 4.4 ONNX / 部署契约

PPO checkpoint 与 BC 使用相同的部署契约；导出只取 Actor（`ActorStep`：`obs [B,26]`, `h_in [1,B,128]` → `action [B,4]`(已 tanh), `h_out [1,B,128]`）。`training_pipeline_version` 从 BC 的 7 升为 **8**（`train_ppo_v52.py::TRAINING_PIPELINE_VERSION=8`），导出要求 `>=7`，因此 PPO checkpoint 可直接导出；C++ 节点不读该字段（但读取其余全部 metadata）。

| metadata 键 | 值 | BC | PPO | C++ 强制校验 |
|---|---|---|---|---|
| `feature_version` | 5 | ✓ | ✓ | ✓ |
| `action_contract_version` | 2 | ✓ | ✓ | ✓ |
| `action_contract` | `ned_acceleration_plus_relative_yaw_reference` | ✓ | ✓ | ✓ |
| `yaw_delta_max_rad` | π | ✓ | ✓ | ✓ |
| `dataset_schema_version` | 8 | ✓ | ✓ | ✓ |
| `recurrent_reset_contract_version` | 2 | ✓ | ✓ | ✓ |
| `obs_dim` / `act_dim` / `gru_hidden` | 26 / 4 / 128 | ✓ | ✓ | ✓ |
| `camera_frame` | `roc_fpv_camera_optical` | ✓ | ✓ | ✓ |
| `camera_signature` | `[1080,1440,1739.13043,1739.13043,539.5,719.5]` | ✓ | ✓ | ✓ |
| `camera_to_body` | `[[0,0,1],[1,0,0],[0,1,0]]` | ✓ | ✓ | ✓ |
| `training_pipeline_version` | 7（BC）/ **8（PPO）** | ✓ | ✓ | 不读取（Python 检查 ≥7） |

- PPO checkpoint 额外包含 `actor.*` 与 `critic.*`（`model` 为 `ActorCritic.state_dict()`）、`anchor_actor`（可选）、optimizer/hparams/eval 历史等；`load_actor_checkpoint`/`export.py` 只取 `actor.*`，多余键不影响导出。
- 导出链路的 dry-run 已由部署审计验证（`deployment_audit.md` §3.5）：patched trainer 产物导出成功、`check_v5_2_onnx.py` 64 步 parity `max_abs_diff=7.15e-7`、隔离节点加载成功。**正式 PPO checkpoint 仍需重跑一次导出与 parity/SITL（§8）**。
- 与 BC 相同的限制：ONNX 只导出 Actor 确定性路径；训练时的随机采样、Critic、reward 均不进入部署图。

### 4.5 为什么 Critic 独立训练 + warmup

- BC 阶段从未训练 Critic（旧 V5.1 PPO 用单一 lr 同时更新 actor/critic，privileged critic 的 explained variance 长期≈0.02，advantage 基本是噪声）；V5.2-PPO 从随机 Critic 开始，必须让它先拟合 v4.1 奖励回报，再让 Actor 依赖优势。
- 因此引入 **critic warmup**：前 `critic_warmup_updates` 个 update 中把 Actor 学习率置 0（Actor 权重冻结）、BC/teacher/anchor 系数置 0、Critic 训练 `critic_warmup_epochs=8` 个 epoch，只让 Critic 拟合当前 BC 策略的回报。Q 实验 warmup=4（4×8192 steps），P 实验 warmup=2–6，config 默认 6。
- 由于 reward v4.1 的失败尾部在 `lost_count=10` 就有 −25 的强信号，Critic 在 warmup 阶段即可把“即将丢失”的价值学低；Q 日志显示 warmup 4 个 update 后 EV（full rollout）从 0.31→0.77，随后 actor 才解冻。

---

## 5. PPO 算法与训练器

实现：`guidance_rl/train/ppo_v52.py`（`RolloutBuffer`、`PPO`）与 `guidance_rl/train/train_ppo_v52.py`（rollout、奖励缩放、正则调度、warmup、多半径评估/选择/早停、checkpoint、审计）。算法目标不是“从零 RL”，而是 **保守的 on-policy 微调**：BC anchor + on-policy teacher 正则 + 很小的 Actor LR + 低 target KL + 多半径门控。

### 5.1 训练循环总览

```text
load BC actor (strict contract; critic random); save anchor_actor = frozen copy
BC baseline eval @ target(0.5) mixed100 + circle30 + baseline(0.8) mixed100
best_eval.pt ← BC baseline;  best_score ← score(BC)
for update = 1..U:
    reset h / histories at episode boundaries
    rollout: for t = 1..T:
        μ, logprob, V ← current actor/critic (stochastic, GPU)
        compute teacher/anchor weights (close-band conditioned on pre-step dist)
        env.step(a);  r_buffer = r_env * reward_scale
        timeout bootstrap from final_observation; store transition
    GAE (gamma, lambda) over T×N; mask-aware advantage normalization
    in_warmup ? actor_lr=0, epochs=8, bc=anchor=0 : actor_lr=base, epochs=4, annealed bc/anchor
    for epoch in 1..epochs:
        for minibatch of envs:
            burn-in → h0 under current actor (no grad)
            evaluate: logprob, entropy, V, mean_action
            losses: PPO clip + vf + entropy + annealed teacher-BC + annealed BC-anchor
            separate grad clip (actor 0.5 / critic 1.0) → Adam step
            recompute post-step approx_kl with updated actor; if > target_kl: stop epochs
    rebuild live h from rollout histories under updated actor
    log train metrics; periodic multi-radius eval → update best_eval / early stop
save last.pt, best_eval.pt, run_meta.json, CSVs
```

### 5.2 Rollout 布局与采集细节

| 项 | config 当前默认 | Q 实验实际（A_base + CLI） | P 预实验 |
|---|---|---|---|
| `num_envs` × `rollout_steps` | 16 × 128 = 2048 | **32 × 256 = 8192** | 32 × 256 |
| `total_steps` | 1,500,000 | **200,000**（25 updates） | 120,000（15 updates） |
| `epochs` / `num_minibatches` | 4 / 4 | 4 / 4 | 4 / 4（warmup 8） |
| `eval_every_updates` / `save_every_updates` | 25 / 25 | **2 / 2** | 2 / 2 |
| `eval_workers` | 16 | **3**（4 个 pilot 并行） | 4（P0–P2）/ 16（P3） |
| `seed` | 43 | 43 | 43 |
| `reward_scale` | 0.1 | 0.1 | 0.1 |
| `gru_lr_mult`（新增） | 1.0（默认） | 1.0 | 1.0 |

> **T/U/W 与 Stage-A（01:58 更新）**：T1–T4/U1–U2 从原 BC、旧数据、HG80 教师出发（负结果，§7.5）；**Stage-A** 用 `data/v5_2_hg80_05/`（HG80、0.5 m；train 900 + val 150 + DAgger 300 集）做 BC 预热/DAgger 得到 `hg_bc_dagger1`（91.0%，§7.1）；**W1–W5** 从 `hg_bc_dagger1` 初始化、HG80 教师、reward v4.1，`32×256`、`eval_every=2`、`eval_workers=2`、`save_every=2`、预算 100–200k（§7.6）。T1–T4/U 的 `eval_every=save_every=3`、`eval_workers=3`、budget 100–300k；`gru_lr_mult=1.0`（T1/T4、W1/W2）或 `0.0`（T2/T3、U1/U2、W3/W5）；W4 为 0.5。close band：T/U 为 1.5 m、boost 3–4、anchor 0.05–0.1；W 为 1.5 m、boost 1.5–2.0、anchor 0.25–0.5（W4 关闭）。§5.2 公式通用，参数按配置替换。

- **缓冲区布局** `[T, N, ...]`：`obs[T,N,26]`、`priv[T,N,9]`、`act[T,N,4]`、`teacher_action`、`teacher_mask`、`anchor_mask`、`logprob`、`reward`、`value`、`next_value`、`terminated`、`episode_end`、`policy_mask`、`reset_before`，以及 `burn_in_obs[N,1200,26]` / `burn_in_lengths[N]`。
- **burn-in 历史**：维护每个 env 自最近一次 reset 之后的观测队列 `histories[i]`；写入 buffer 前打包为左对齐的最近 1200 步（`burn_in_steps=1200 = episode_max_steps`，由 `config.py` 强制保证覆盖整集）。episode 结束或 `recurrent_reset`（如 TRACK_LOST 进入/重捕获）时清空该 env 历史并置 `reset_next=1`；下一轮 update 开始时对 `reset_next>0.5` 的 env 再清一次。
- **状态条件正则权重**（在 `env.step` 之前按当前观测计算）：
  \[
  \mathrm{close}_i=\mathbb{1}[d_i<1.2]\cdot m_i,\quad
  w^{\text{teacher}}_i=m_i\big(1+(2.0-1)\mathrm{close}_i\big),\quad
  w^{\text{anchor}}_i=m_i\big(1-(1-0.25)\mathrm{close}_i\big),
  \]
  其中 \(m_i=\text{policy\_action\_mask}_i\)（当前状态是否可见），Q/P 实验 `close_bc_band_m=1.2`、`close_bc_boost=2.0`、`close_anchor_scale=0.25`（T 系列为 band=1.5、boost=3–4、anchor scale=0.05–0.1；`HG80_teacher_only` 为 1.5/3.0/0.05）。即：可见且在 close band 内时，teacher MSE 权重 ×boost，anchor MSE 权重 ×anchor_scale；其余可见状态 ×1；无效状态权重 0。两者存在 `teacher_mask` 与 `anchor_mask` 中（加权后的值，不再是 0/1）。
- **奖励缩放**：`r_buffer = r_env * 0.1`；日志里的 `reward_*` 是**未缩放**分项均值（原始量级），`recent_mean_return` 也是未缩放回报。
- **auto-reset 与终观测**：`VecInterceptEnv` 在 done 时保存 `final_observation/final_priv/final_terminated/final_truncated/final_info` 并立即 reset 下一个 episode；训练器对 `terminated` 不 bootstrap，对 `truncated`（timeout）用 `final_observation` 的 Critic 值作为 `next_value`，并置 `episode_end=1` 截断 GAE 传播。
- **历史与 h 同步**：rollout 中 `h` 按 `h = h*(1−reset_before)` 在每步前清零；rollout 结束后用 `_pack_histories` + `model.actor.encode_context` 在更新后的 Actor 参数下**重建 live hidden**（`h = h*(1−reset_next)`），保证下一 rollout 的初始 hidden 与更新后的策略一致。这是 recurrent PPO 的关键细节：不能在参数更新后继续用旧 hidden。
- **训练/评估设备**：rollout 与 PPO 更新在 CUDA 上（`--device cuda`），selection 评估固定用 CPU fork 池（`_evaluate` 先拷贝模型到 CPU）；这样评估不占 GPU、与最终 CPU 口径一致。
- **rollout 统计**：`recent_hit_rate`/`recent_mean_return`/`recent_mean_min_dist` 统计本 rollout 内完成的回合并只作趋势参考；**它使用随机策略（σ≈0.15/0.15/0.12/0.07）且环境 RNG 为训练 seed=43，而 selection 是 700000 固定 seed 的确定性评估**。Q1–Q3 update 1 的 `recent_hit=97.4%` 与 selection 的 77.0% 不可比（少数 rollout 回合 + 随机动作 + 不同 seed/分布），按“训练期趋势参考”处理，不作为选模指标。
- `episode_returns`、`recent_outcomes` 等用于 TensorBoard/`train_metrics.csv`（`recent_hit_rate`、`recent_mean_min_dist`、`action_saturation_rate`、`reward_*` 分量均值等）。

### 5.3 GAE、优势归一化与返回

\[
\delta_t = r_t + \gamma V(s_{t+1})(1-\mathbb{1}_{\mathrm{term},t}) - V(s_t),\qquad
A_t=\delta_t+\gamma\lambda(1-\mathbb{1}_{\mathrm{end},t})A_{t+1},\qquad
R_t=A_t+V(s_t).
\]

- `gamma=0.995`、`gae_lambda=0.95`；`reward` 已乘 `reward_scale`。
- 优势归一化只用 `policy_mask>0.5` 的 transition 计算均值/标准差（`valid_adv`），再把同一组均值/标准差应用到全部 transition。这样无效帧（状态机 override）不会污染 actor 的优势尺度；无效帧仍保留 `A_t` 并在 Critic 的 value loss 中使用（Critic 需要解释它们的价值）。
- `terminated`（hit/fov_lost/ground）不 bootstrap；`truncated`（timeout）bootstrap 但 `episode_end=1` 停止 GAE 传播，避免跨 episode 泄漏。

### 5.4 PPO 更新、损失与优化器

每个 minibatch（按环境索引切分：`N=32`、`num_minibatches=4` → 每批 8 个环境 × 256 步 = 2048 transition；`np.random.shuffle(idx)`，每个 epoch 重洗）：

1. **Burn-in**：`context = buf.burn_in_obs[ids]`（最多 1200 步），`with torch.no_grad(): h0 = actor.encode_context(context, lengths)`；随后对 256 步 `obs/act/reset_before` 做 `evaluate`（`evaluate_actions` + Critic）。burn-in 用当前 Actor 参数重放，但不反传梯度。
2. **PPO clip 目标**：
   \[
   \rho_t=\exp(\log\pi_\theta(a_t|s_t)-\log\pi_{\theta_{\text{old}}}(a_t|s_t)),\quad
   L^{\mathrm{PI}}=-\frac{\sum_t m_t\min(\rho_t A_t,\ \operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)A_t)}{\sum_t m_t},
   \]
   `clip_eps` Q 实验=0.1（config 0.15，P0/P2/P3 0.15），`m_t=policy_mask`。
3. **熵**：`entropy` = 每步 4 维 Gaussian 熵之和（未 tanh 修正）；`- ent_coef * entropy_loss` 加入总损失，熵只在 `policy_mask` 上平均（`ent_coef=3e-4`）。
4. **Value**：`vf_loss = 0.5 * mean((V - R)^2)`，对 **全部** transition（含无效帧）平均；`vf_coef=0.5`。
5. **On-policy teacher BC**：
   \[
   L^{\mathrm{BC}}=\frac{\sum_t w^{\text{teacher}}_t\,\frac14\sum_d(\bar a_{t,d}-a^{E}_{t,d})^2}{\sum_t w^{\text{teacher}}_t},
   \]
   其中 \(\bar a=\tanh(\mu)\) 是当前 Actor 的确定性动作均值，\(a^{E}\) 是采样状态上的教师动作（来自 `info["teacher_action"]`，存于 buffer）。教师由训练配置的 `svpn_ttc` 段生成：Q1–Q4/P 用**原 SVPN**（gains 3.5/2.5/4.5）；T1–T4 用 **SVPN-HG80**（gains 8.0/6.0/10.0；`HG80_base.yaml`）。权重由 §5.2 的 close-band 公式给出。
6. **BC anchor**：
   \[
   L^{\mathrm{anchor}}=\frac{\sum_t w^{\text{anchor}}_t\,\frac14\sum_d(\bar a_{t,d}-a^{\text{BC}}_{t,d})^2}{\sum_t w^{\text{anchor}}_t},
   \]
   \(a^{\text{BC}}\) 由冻结 `anchor_actor` 在**同一 context + obs + reset_before** 上前向得到（`no_grad`）；anchor 的上下文编码也用 anchor 自己的 `encode_context`，避免当前 Actor 漂移影响参考状态。权重同样由 close-band 公式给出。
7. **总损失**：
   \[
   L=\text{pi\_weight}\cdot L^{\mathrm{PI}}+\text{vf\_coef}\cdot L^{V}-\text{ent\_coef}\cdot H
   +\beta_{\text{bc}}(t)L^{\mathrm{BC}}+\beta_{\text{anchor}}(t)L^{\mathrm{anchor}}.
   \]
   正常 `pi_weight=1.0`；`H_teacher_only` 消融设 `pi_weight=0`（只做 BC/teacher 正则）；warmup 时 \(\beta_{\text{bc}}=\beta_{\text{anchor}}=0\)。
8. **优化器（分层 LR）**：单个 Adam，**三组**参数（01:32 新增 `--gru-lr-mult`）：
   - `actor_gru`：GRU 编码器参数，`lr = base_actor_lr × gru_lr_mult`；
   - `actor_head`：head + `log_std` 参数，`lr = base_actor_lr`；
   - `critic`：`lr = critic_lr`（1e-3）。
   `gru_lr_mult=1.0` 时与旧“actor 单群”等价；`0.0` 时 **GRU 编码器冻结**、仅 head（与 critic）更新；`--gru-lr-mult` 可覆盖并写入 hparams/`run_meta.json`。无 weight decay；使用默认 \((\beta_1,\beta_2)\)。Actor/Critic **分别**做全局梯度裁剪：`max_grad_norm=0.5`（Actor 两组合计）、`max_grad_norm_critic=1.0`；然后 `opt.step()`。Q1–Q4 与 T1/T4 用 `gru_lr_mult=1.0`；T2/T3 用 `0.0`。
9. **KL 早停（post-step）**：`opt.step()` 后，用更新后的 Actor 重新 `encode_context` 得到 `h0_after`，重算 `new_logprob`，再计算
   \[
   \widehat{\mathrm{KL}}=\frac{\sum_t m_t\big[(\rho'_t-1)-\log\rho'_t\big]}{\sum_t m_t},\qquad \rho'_t=\exp(\log\pi_{\theta'}-\log\pi_{\theta_{\text{old}}}),
   \]
   同时记录 `clip_frac`（\(|\rho'-1|>\epsilon\) 的 masked 比例）。若 `target_kl` 非空且 \(\widehat{\mathrm{KL}}>\text{target\_kl}\)，丢弃本 rollout 其余 epochs/minibatches（`stop=True`）。注意：是 **post-step** KL，不是更新前 ratio——更新前 ratio 恒≈1，无法用于早停；且必须用新的 `h0_after` 重放，否则 recurrent hidden 仍是旧策略的，KL 失真。
10. **诊断统计**（`train_metrics.csv` / TensorBoard）：`pi_loss`、`vf_loss`、`entropy`、`bc_loss`、`anchor_loss`、`approx_kl`、`clip_frac`、`explained_variance`（minibatch）、`explained_variance_full(_masked)`（update 后全 rollout Critic 前向）、`policy_mask_rate`、`teacher_mask_rate`、`anchor_mask_rate`、`actor_grad_norm`、`critic_grad_norm`、`log_std_mean`、`value_mean`、`return_mean`、`mean_action_abs`、`action_saturation_rate`（|a|≥0.98 的 valid 动作比例）、各 `reward_*` 分量均值。

**warmup 与正则调度**（`train_ppo_v52.py`）：

- `in_warmup = critic_warmup_updates>0 and global_step <= critic_warmup_updates * batch_size`；warmup 期间 **Actor 两组（`actor_gru`、`actor_head`）学习率置 0**（`actor_scale=0`）、`epochs=critic_warmup_epochs=8`、`bc_coef=anchor_coef=0`；Critic 仍以 `critic_lr` 训练。warmup 结束后恢复 `actor_gru=base×gru_lr_mult`、`actor_head=base`、epochs=4、bc/anchor 开始线性退火。Q1–Q4 warmup=4（updates 1–4）；T1/T2/T4 warmup=4；T3 warmup=2；P2 warmup=2；config 默认 6。
- 线性退火（`_linear_schedule`）：\(\beta(t)=\beta_0\max(0,1-t/\text{decay})\)；Q/P 的 decay=800k；T1/T2/T4、U1/U2、W1/W2/W3/W5 的 decay=600k（W4 bc=0、anchor decay=600k）；T3 为 800k。Q 仅 200k steps，结束时 \(\beta_{\text{bc}}=0.3\times0.75=0.225\)、\(\beta_{\text{anchor}}=0.5\times0.75=0.375\)；T 的 bc 基数 1–2、decay 600k，在 300k 步时 \(\beta_{\text{bc}}\) 仍有 50% 基数；W1–W3/W5 的 bc/anchor 基数 0.5–2.0、预算 100–200k，结束时仍保留 67–83% 基数——**整个 T/U/W 都保持较强教师/锚点正则**。W 的 anchor 是 `hg_bc_dagger1`（warm-start），不是原 BC（§7.6）。
- 注意日志里的 `bc_coef`/`anchor_coef` 是**调度后的当前值**；`train_bc_loss`/`train_anchor_loss` 是未加权 MSE（即使系数为 0 也会计算并记录；warmup 时 `anchor_loss=0` 因为跳过 anchor 前向）。

### 5.5 训练稳定化清单

| 措施 | 参数（Q；T/U/W 差异见 §7.5/§7.6） | 作用 |
|---|---|---|
| 初始策略 = BC，Critic 随机 + warmup | warmup 4 updates，8 epochs，Actor 两组 lr=0 | 先拟合价值，避免早期噪声 advantage 破坏 BC |
| 极小 Actor LR + 较大 Critic LR | 3e-6（Q1）/6e-6（Q2）/1.5e-5（Q3）/3e-6（Q4）；critic 1e-3 | Actor 慢变、Critic 快学；分离 Adam param group |
| 分层/冻结 GRU（`--gru-lr-mult`） | Q 默认 1.0；T1/T4=1.0，T2/T3=0.0；U1/U2=0.0；W1/W2=1.0，W3/W5=0.0，W4=0.5 | 降低长时域策略漂移；保留 warm/BC 编码器、只调输出层 |
| 分离梯度裁剪 | actor 0.5 / critic 1.0 | 防止 critic 大梯度拖累 actor |
| PPO clip + target KL（post-step） | clip 0.1；target_kl 0.002 | 限制单次更新幅度，早停失控 epoch |
| Reward scaling | 0.1 | value target O(1–10)，配合 vf_coef/critic_lr |
| 小 `log_std` 初始化 | [-1.9,-1.9,-2.1,-2.6]（Q4 更小） | 不破坏 BC 末端，保留适度探索 |
| BC anchor + teacher BC，各自退火 | Q：0.5 / 0.3，decay 800k；T/U：anchor 0.1–0.25 / bc 1.0–2.0，decay 600–800k；W：anchor 0.2–1.0 / bc 0–2.0，decay 600k；close band boost 1.5–4、anchor 0.05–0.5；**W 的 anchor 为 `hg_bc_dagger1`** | 远端保持 BC/warm 稳定性；close band 内弱 anchor、强教师；T/W 偏 HG 教师蒸馏 |
| 多半径选择 + no-regression gate + best 初始为 BC | §5.7 | 不因 0.5 m 指标牺牲 0.8 m；不发布坏更新 |
| 早停 | target < BC−5 pp 连续 3 次 eval | 防止持续退化；保留 best |
| 固定评估设备（CPU batched） | eval_workers=3–16 | 避免 CPU/GPU 数值翻转干扰选模（§6.4） |
| logprob 一致性修复 | §4.3 | 消除伪 KL/伪 clip，保证 PPO 比率可信 |

### 5.6 BC anchor、on-policy teacher 与 close-band 条件权重

**教师与 anchor 来源（01:58 更新）**：on-policy teacher 标签由训练环境配置的 `svpn_ttc` 控制器生成。Q1–Q4 使用**原 SVPN**（gains 3.5/2.5/4.5）；T1–T4、U1–U2、**W1–W5** 使用 **SVPN-HG80**（gains 8.0/6.0/10.0，仅改 `a_pn` 的 PN 增益；`yaw_ref`、观测特征、动作契约不变；§1.5）；**Stage-A 的 BC 数据也由 HG80 教师在 0.5 m 下生成**。BC anchor：Q/T/U 为原 0.8 m BC；Stage-A BC 为原 BC；**W1–W5 为 `hg_bc_dagger1`（Stage-A warm-start）**。部署 fallback 仍为原 SVPN 参数（除非最终决定同步，§8.3）。**因此 T/U/W 的强教师/锚点正则本质上是“向 HG 专家做 on-policy 蒸馏 + 保守 PPO 微调”**；W 还叠加了 Stage-A 初始化的强先验，收益归因必须同时考虑教师增益、Stage-A 数据/初始化与 PPO/reward（§7.0、§7.9）。

**为什么需要两套正则**：

- **BC anchor** 把当前 Actor 拉回“0.8 m BC 行为流形”：远距/中距（>1.2 m）BC 数据充分、行为可靠，anchor 防止 PPO 为追求 0.5 m 而破坏 0.8 m 能力与跟踪稳定性；它是**固定目标**（冻结副本），不随训练漂移。
- **on-policy teacher BC** 在**当前策略实际访问的状态**上提供 SVPN-TTC 标签：0.5–1.2 m 区域 BC 数据几乎没有覆盖，BC anchor 在这些状态上是“外推的、不可信的”；但教师（解析制导）在这些状态仍有合理动作，因此用 teacher 监督把策略引向教师行为。教师标签与 BC 标签在远距通常一致；在近距两者可能分歧，此时降低 anchor、提高 teacher。
- **close-band 条件权重**（`close_bc_band_m=1.2`）：`w_teacher = 2.0`、`w_anchor = 0.25`（band 内可见帧）；band 外均为 1.0；无效帧 0。`D_noclose.yaml` 将该机制关闭（band=0, boost=1, anchor=1）作为消融；`C_teacher.yaml` 加强 teacher（boost 3.0, anchor 0.1, bc 0.5）；`H_teacher_only.yaml` 完全关闭 PPO 梯度（pi_weight=0）只做正则。
- 由于 `bc_reg`/`bc_anchor` 随 step 线性退火，Q 200k 步时仍保留 75% 强度、T 300k 步时仍有 50%（T1/T2/T4，decay 600k）或 62.5%（T3，decay 800k）基数；W 预算 100–200k（decay 600k），结束时 bc/anchor 仍保留 67–83% 基数；W5 为 100k（83%）。这使策略变化保守；若跑满 1.5M steps 或更长 W，正则才会在 600–800k 步附近降到 0。
- 数学上，anchor 与 teacher 都是对**确定性均值** \(\bar a=\tanh(\mu)\) 的 MSE（与 BC 训练一致），不是对采样动作；梯度经 tanh 反传，天然对饱和动作有界。

### 5.7 多半径选择、无回归门控与早停

**选择分数**（`_score`，字典序，元组越大越好）：

\[
\text{score}=\big(\text{hit}_{0.5}^{\text{mixed}},\ -\text{mean\_min\_dist}_{0.5},\ \text{hit}_{0.5}^{\text{circle}},\ \text{visible}_{0.5},\ -\text{fov\_lost}_{0.5},\ \text{hit}_{0.8}^{\text{mixed}}\big).
\]

即优先 0.5 m mixed hit，其次最小距离（越小越好），再 circle hit、visible、少 fov_lost，最后 0.8 m hit。基线 `best_score` = BC 在 selection 上的分数的元组。

**资格与更新规则**（每次周期性评估）：

1. 候选必须满足 `baseline_feasible`：\(\text{hit}_{0.8}^{\text{mixed}}\ge \text{BC}_{0.8}-0.05\)（默认 tolerance 5 pp；即 0.5 m 调优不能把 0.8 m mixed 从 90% 打到 85% 以下）。
2. 仅当 `baseline_feasible and (best_score is None or score > best_score)` 时，`best_eval.pt` 才被替换，并更新 `best_score`/`best_summary`；否则保留旧 best。初始 `best_eval.pt` 是 **BC baseline**（update 0），因此“PPO 没赢过 BC”时不会发布坏模型。
3. 早停：若连续 `eval_regression_patience=3` 次评估的 0.5 m mixed hit 低于 `BC_{0.5} - 5 pp`，则终止训练并保留 `best_eval.pt`（`--no-early-stop` 可关闭）。早停只看 target hit（不看 baseline gate）；`regression_streak` 记录在 `eval_metrics.csv`/TensorBoard；`stopped_for_regression` 写入最终 checkpoint 与 run_meta。
4. 评估周期：Q 实验 `eval_every=2`（每 2 updates 约 16k steps 评估 230 回合：100 mixed@0.5 + 30 circle@0.5 + 100 mixed@0.8）；T 实验 `eval_every=3`（约 24.6k steps/次；T3 150k 共 19 updates）；config 默认 25。最后一步（`update==updates_end`）必定评估。
5. `save_every=2` 保存 `last.pt`；最终额外写入 `run_meta.json` 的 `best_summary`、`eval_history`、`best_score`、`updates_completed`、`elapsed_seconds`、`stopped_for_regression` 等。

**为什么用“多半径 + 字典序”而不是单一 0.5 m hit**：100 回合的统计标准误约 4.2 pp（p≈0.77），单独看 mixed hit 容易把噪声当改进；同时 0.5 m hit 可能与 0.8 m 能力冲突。字典序把“0.5 m 命中”放首位、把 0.8 m 作为硬门槛与末位 tie-breaker，并用 circle/visible/min_dist 防止“盲命中/近失刷分”。详见 §6.6 的统计功效讨论。

### 5.8 训练产物、checkpoint 元数据与 resume

输出目录（`--out-dir`）：

| 文件 | 内容 |
|---|---|
| `bc_baseline.pt` | update 0 的 BC 基线状态（`kind="bc_baseline"`，含 `eval_summary`/`bc_baseline_summary`/`anchor_actor`/hparams） |
| `best_eval.pt` | 当前最优模型（初始即 BC baseline；仅在满足门控且字典序更优时替换）；部署/导出候选 |
| `last.pt` | 最新周期/最终状态（含 `stopped_for_regression` 等） |
| `run_meta.json` | 配置路径、BC 初始化、hparams、环境 reward 全量、BC 基线评估、最终 best/eval 历史、耗时、完成 updates、是否早停 |
| `train_metrics.csv` | 每个 update 的训练/rollout/奖励分量/EV/梯度/饱和率等 |
| `eval_metrics.csv` | 每次多半径评估的 target/baseline hit、fov_lost、visible、min_dist、circle、feasible、improved_best、score |
| TensorBoard（`--logdir`） | `rollout/*`、`train/*`、`eval/*`、`reward/*` |

Checkpoint 顶层字段（`_checkpoint_state`）：`model`（ActorCritic state_dict）、`cfg_model`、契约键（`feature_version=5`、`feature_names`、`action_contract_version=2`、`action_contract`、`yaw_delta_max_rad`、`dataset_schema_version=8`、`camera_to_body`、`camera_frame`、`camera_signature`、`recurrent_reset_contract_version=2`）、`training_pipeline_version=8`、`global_step`、`update`、`optimizer`、`eval_summary`、`best_score`、`train_episode_seeds`、`val_episode_seeds`、`selection_eval_seed/episodes`、`bc_init_checkpoint`、`ppo_hparams`、`bc_baseline_summary`、`eval_history`、`run_meta`、`note`、`anchor_actor`、`baseline_target_hit_rate`、`baseline_baseline_hit_rate`、`stopped_for_regression`。

- **resume**（`--resume`，01:18–01:32 修复）：加载 model/optimizer/`anchor_actor`/`eval_history`/best_score/best_summary；**BC baseline 不再用恢复后的 PPO Actor 重新评估**，而是从 checkpoint 的 `bc_baseline_summary` 读取原始 target/circle/baseline 摘要（缺失时直接报错，要求重新开始，避免破坏选择溯源）；若 `out_dir` 已有 `bc_baseline.pt`/`best_eval.pt` 则保留（缺失时才写入恢复的 checkpoint 副本）；`bc_target_hit`/`bc_baseline_hit` 从 checkpoint 读取，`run_meta.json` 记录 `resumed_from`。`--force-hparams` 可强制覆盖超参；`gru_lr_mult` 等 hparams 写入 `ppo_hparams`/`run_meta`；`_check_eval_seeds` 仍执行 seed 审计。
- **seed 审计**：保护 BC train/val seed 区间、DAgger seed 区间（按 config 计）、`--audit-data` 传入的 npz 中记录的 `episode_seeds`；检查 selection target_mixed / target_circle / baseline_mixed 三个块不与保护集重叠、彼此不重叠（同一 start seed 在不同半径重评是允许的）。`eval_suite.py` 在 `--split test` 时还会把 checkpoint 记录的 selection seed 块加入保护集，保证 final 测试与选择严格隔离。
- **curriculum**：`ppo.curriculum` 当前为空列表；`_stage_hit_radius` 支持 `[{until_steps, hit_radius}]` 阶段，并在 update 边界调用 `env.set_hit_radius`。`G_hit04_train.yaml` 预置了“训练 0.4 m、评估 0.5 m”的配置（用 `--eval-hit-radius 0.5`），尚未作为主实验运行。
- **`--bc-init` 与 selection baseline**：Q/T/U 用 `checkpoints/bc_policy_v5_2.pt`（原 BC）初始化，trainer 以它为 baseline（0.5 m 77.0%/circle 53.3%/0.8 m 90.0%）；**W1–W5 用 `checkpoints/ppo_v5_2/hg_bc_dagger1.pt` 初始化**，W 日志的 `[BC baseline]` 即 warm-start（0.5 m 91.0%/circle 90.0%/0.8 m 93.0%，minD 0.558），`best_eval.pt` 初始为 `hg_bc_dagger1`，早停/门控下限相应为 86%/88%。`run_meta.json` 的 `bc_init`/`bc_init_checkpoint`/`hparams` 记录该来源。
- **T/U/W 产物**：`/tmp/ppo_t/T*`、`/tmp/ppo_t/U*`、`/tmp/ppo_w/W*`（`bc_baseline.pt`、`best_eval.pt`、`last.pt`、`run_meta.json`、`train_metrics.csv`、`eval_metrics.csv`），日志 `results/v5_2_ppo/experiments/logs/{T,U,W}*.log`；T/U/W 使用了新 `eval_gym`，`summary` 含 `hit_visible_rate`/`blind_hit_rate`/`blind_hit_share`。T1/T4、U2 为手动中止（可能无最终 `run_meta` 终值，以日志与 `eval_metrics.csv` 为准）。

### 5.9 实现中的几个易错点（答辩/复现提醒）

1. **eval mode 与 GRU backward**：评估后模型处于 `eval()`；`PPO.update()` 开头强制 `self.model.train()`，否则 cuDNN GRU 反向会报错/行为异常。
2. **burn-in 与 live hidden 必须用当前 Actor 重建**：更新后若不重建 `h`，下一 rollout 的 hidden 来自旧策略；trainer 在 update 后显式 `encode_context` 并应用 `reset_next` 掩码。
3. **`policy_mask` 与 `teacher_mask` 的语义**：`policy_mask` 是 `transition_policy_mask`（决策时可见性），用于 PPO/熵/KL；`teacher_mask` 是当前观测可见性加的权重，用于 BC/teacher；两者在本环境一致，但实现上分开存储，便于未来扩展。
4. **`anchor_actor` 必须冻结**：BC 加载后 deepcopy，务必 `eval()` 且 `requires_grad_(False)`；否则 anchor loss 会反传到锚点并破坏参考。
5. **超时（timeout）不是失败**：`truncated` 要 bootstrap 且 `episode_end=1`；把 timeout 当 terminated 会让 Critic 低估长回合价值。
6. **奖励缩放不要漏乘**：`buf.add` 时 `reward_np * reward_scale`；`compute_gae` 使用缩放后的 reward，因此 value/EV 也是 scaled 量级。
7. **`target_kl` 是 post-step 且用新 hidden**：见 §5.4 第 9 条。
8. **训练 rollout 指标不可与 selection 混用**：见 §5.2 最后一条。
9. **分层 LR / GRU 冻结**：`gru_lr_mult` 只改优化器 param group 的 lr，不改网络结构；`0.0` 时 GRU 参数仍参与前向与梯度计算（梯度被裁但不更新），head 仍可训练；`run_meta.json` 的 `gru_lr_mult` 是复现的关键字段。
10. **resume 的 baseline 溯源**：恢复 checkpoint 缺少 `bc_baseline_summary` 会报错；不要用恢复后的 PPO actor 重新当 BC anchor（`anchor_actor` 从 checkpoint 恢复）。

---

## 6. 评估协议

### 6.1 seed 分区与隔离

| 用途 | seeds | 回合数 | 说明 |
|---|---|---|---|
| BC 训练 | 120000–121799 | 1800 | 与 PPO 无关，但受保护 |
| BC 验证 | 220000–220199 | 200 | 受保护 |
| DAgger R1 | 620000–620299 | 300 | 受保护 |
| **PPO selection（target）** | **700000–700099**（mixed）；**710000–710029**（circle） | 100 + 30 | 周期评估与选模；`ppo.eval_seed=700000`、`ppo.eval_circle_seed=710000` |
| **PPO selection（baseline 半径）** | 700000–700099（mixed，`hit_radius=0.8`） | 100 | 与 target 同一批 seed，只改半径；用于 no-regression gate |
| 基线诊断 per-mode 30 | 720000/730000/740000 起各 30 | 30×3 | baseline 分析用；不参与 PPO 选模（也不是 final） |
| **最终测试（冻结后）** | **950000–950199**（mixed）、960000/970000/980000/990000 起各 100；**1700000–1700199**（mixed）、1710000–1740000 起各 100 | 每 seed 600（200 + 4×100） | **从未用于训练/选模**；与 V5.1 历史测试同起点 950000；1700000 为 V5.2 新盲测 |

- `_check_eval_seeds` / `config.py` / `eval_suite.py` 在训练和评估前检查 seed 重叠；发现重叠直接报错。
- 选择用 700000 系列，final 用 950000/1700000，二者完全隔离；PPO 选择过程只读 selection 结果，不触碰 final seeds。

### 6.2 指标与口径

`evaluate_policy` 返回逐回合 `rows` 与 `summary`（`guidance_rl/eval/eval_gym.py`）：

- **结果**：`hit`/`fov_lost`/`ground`/`timeout` 二值及 rate；`outcome` 字符串；`min_dist`（整回合最小线段距离，含盲飞阶段）；`steps`；`mean_min_dist`（跨回合均值）；`mean_steps`；`reward`（未缩放）。
- **可见性/跟踪**：`visible_rate`（post-step 有效帧比例）、`ttc_valid_rate`、`mean_ttc_confidence`、`mean_fov_risk`、`mean_fov_risk_valid_only`、`mean_fov_risk_last_1s_visible`、`bbox_truncated_rate`、`action_override_rate`（无效步/总步）、`action_saturation_rate`（|a|≥0.98 的 valid 动作占比）、`mean_action_delta_sq`、`mean_teacher_student_action_delta_l2`、`first_*_step`（首次高 FOV risk/无效/trunc/TTC 紧急/动作分歧）。
- **新增可见/盲命中口径（pre-step，和基线 audit 一致）**：
  - 每回合在最后一个决策步记录 `end_pre_valid`（终止转移前的观测是否有效）；
  - `hit_pre_valid = 1` 当且仅当 `outcome=="hit" and end_pre_valid`；`hit_blind = 1` 当且仅当 `outcome=="hit" and not end_pre_valid`；
  - summary 新增：`hit_visible_rate = mean(hit_pre_valid)`（**占全部回合**的可见命中率）、`blind_hit_rate = mean(hit_blind)`（占全部回合的盲命中率）、`blind_hit_share = sum(hit_blind)/sum(hit)`（盲命中占命中比例）。
  - 该定义与基线诊断的 blind-hit 表（§1.2）完全一致：BC@0.5 m mixed 100 为 76 hits、73 visible、3 blind（`hit_visible_rate=73%`、`blind_hit_rate=3%`、`blind_hit_share=3.9%`）。
- 字段上线时间：`eval_gym.py` 的可见/盲命中字段于 01:26 加入；Q1–Q4 启动较早（01:25），其 `run_meta`/CSV 中的 `hit_visible_rate` 等为空；T1–T4、`analysis/cpu_protocol/` 与后续 selection/final 评估均包含该字段。比较时对 Q 结果使用 pre-step 可回算的旧字段/轨迹，不将空值当 0。
- **两种“可见命中”口径的差异（必须区分）**：
  1. **评估/统计口径（pre-step）**：命中前一帧观测是否有效——衡量“跟踪到最后一刻”的命中，基线报告使用；`hit_visible_rate`/`blind_hit_rate` 使用此口径。
  2. **reward v4.1 `w_visible_hit` 口径（post-step）**：命中转移**之后** `_observe()` 的检测是否有效（`det is not None`）。BC@0.5 m mixed 100 中 71/76 命中拿 +10，而 pre-step 口径为 73/76；差 2 个回合（命中前可见、但命中转移后检测丢失）。该差异由 lead 确认保留，不需要改 env；文档与结果表应分别注明口径。
- Gym 的 `hit` 是 5 ms 线段最小距离 `< hit_radius`；C++ 节点是 **GPS 距离** `< hit_radius`（§8.2）。同一数字（如 0.5 m）在两端语义不同，不能直接等价。
- `hit_radius` 只改变终止判定与迭代长度；不改变动力学/观测/动作，因此同一 seed 下不同半径是**嵌套**的（轨迹在终止前一致），可用于跨半径对照（但注意设备数值敏感性 §6.4）。

### 6.3 批量化评估实现与精确性

**需求**：selection/final 的 100–1200 回合评估若用顺序 batch=1，在 CPU 上约 27 s/100 回合（0.5 m），且多 pilot 并行时更慢。要求“加速但不改变任何逐回合结果”。

**实现**（`guidance_rl/eval/eval_gym.py`）：

- `evaluate_policy(..., batch_size=1)`：新增尾参，默认 1 = 历史顺序路径（bit-for-bit 不变）；`batch_size>1` 且 `trace_dir is None` 时转 `evaluate_policy_batched`；`trace_dir` 非空始终回退顺序路径，保证 trace CSV 完全不变。
- `evaluate_policy_batched(cfg, model, policy, episodes, mode, seed, device, batch_size, ...)`：**多进程并行回合**，而不是把多个 environment 塞进一个 batched GRU 前向：
  - CPU：`fork` 进程池，每 worker 独立模型副本、独立 env RNG、独立 hidden；每个回合执行**完全相同的 `run_episode` 代码路径**，Actor 始终 **batch=1**；
  - CUDA：`spawn` 池（避免 CUDA context 继承），默认最多 8 workers（`workers=` 可覆盖）；
  - 回合 i 固定使用 `seed+i`，结果按 i 顺序收集；summary 与顺序版使用同一 `_summarize_rows`；
  - 子进程把 state_dict 拷到 CPU（CUDA 时），不修改父进程模型状态。
- `scripts/eval_v5_2_suite.sh` / `eval_v5_2_ppo.sh` 支持 `BATCH_SIZE` / `--batch-size`；`eval_suite.py` 将 `batch_size` 写入 `summary.json`，便于审计设备与并行度。
- 为什么不做 in-process batched actor：PyTorch 不同 batch 大小的 GEMM/GEMV 内核不同，8 回合测试中 batch=4 与 batch=1 的 min_dist 最大差 **9.78e-3 m**、reward 差 9.34e-2，违反 1e-9 一致性要求；且 `env.step` 占 80–90% 墙上时间，batched actor 只快 1.14×。进程并行才是正确加速点。`guidance_rl/tests/test_eval_batched.py`（7 个测试）覆盖 SVPN/BC、0.5 m 配置、alias/trace fallback、无 CUDA、CLI；eval_batch 报告时点全测试套件 53 passed。
- 注意：rollout 训练（32 envs）是在 GPU 上批量前向的，这与评估的 batch=1 精确性无关；评估时用 CPU batch=1 是为了与历史顺序评估/基线审计口径逐位一致。

**基准（100 mixed，selection seeds 700000–700099，BC checkpoint；host 有并行 PPO pilot 负载）**：

| 配置 / 设备 | 顺序 batch=1 | 并行 batch=16 | 加速 | 一致性 |
|---|---:|---:|---:|---|
| 0.8 m，CPU（12 线程默认） | 61.52 s | **6.27 s** | **9.82×**（vs 1 线程 22.45 s 为 3.58×） | 100/100 逐字段一致，min_dist 差 0.0 |
| 0.5 m，CPU（1 线程参考） | 27.17 s | **5.31 s** | **5.12×** | 100/100 逐字段一致，min_dist 差 0.0 |
| 0.8 m，CUDA（4 workers） | 31.03 s | 10.68–14.45 s | 2.15–2.91× | 100/100 逐字段一致，min_dist 差 0.0 |

- `train_ppo_v52.py::_evaluate` 正是用 **CPU fork 进程池**（`evaluate_policy(..., device="cpu", batch_size=eval_workers)`）做所有 selection 评估：先把当前模型拷到 CPU 再评估，不占 GPU、避免 CUDA context 开销；评估后 `model.train()` 恢复。Q 实验 4 个 pilot 并行时 `eval_workers=3`，单次 230 回合评估约 30–38 s；P3 单跑 16 workers 时 7.2 s；单独 benchmark 0.5 m 100 回合 batch=16 为 5.31 s。
- 评估加速细节与原始 JSON/日志见 `results/v5_2_ppo/analysis/eval_batch/benchmark.md`、`benchmark_cpu_base*.json`、`device_parity_100eps.txt`。

### 6.4 CPU/GPU 数值敏感性

同一 checkpoint、同一 seed、确定性 batch=1 评估，CPU 与 GPU 的 GRU 前向存在 ~1e-6 级数值差；在 0.5 m 的边界附近会被闭环放大：

| 对比（100 mixed，BC@0.5 m） | 结果 |
|---|---|
| CPU sequential vs CPU batched(batch=16) | 100/100 outcome/steps 相同，max min_dist diff **0.0** |
| 0.5 m PPO reward config vs 0.5 m baseline reward config（CPU） | 100/100 相同（奖励不改变动力学） |
| **CPU sequential vs GPU sequential** | **97/100** outcome/steps 相同，max min_dist diff **0.0636 m**；1 个边界回合翻转（CPU **77.0%** vs GPU **76.0%**） |
| 0.8 m BC：CPU vs GPU | hit 均 **90.0%**；mean min_dist CPU 0.891425 vs GPU 0.891338（仅数值差） |
| CPU protocol sweep（BC/SVPN，4 半径；`analysis/cpu_protocol/`） | BC 0.3/0.5/0.6/0.8 = 64.0/77.0/79.0/90.0%；SVPN = 60.0/81.0/85.0/89.0%；与 GPU sweep 仅 BC@0.5（76→77）、BC@0.3（63→64）边界差异 |

**协议结论**：

1. **selection 与最终测试统一使用 CPU batched**（每回合 batch=1 精确前向、多进程并行）；最终报告用 CPU 口径；
2. 对关键结论/最终表用 CUDA 顺序评估做**交叉校验**（记录差异声明，不混入同一表）；
3. 不把 baseline 诊断的 GPU sweep 数字与 PPO 的 CPU 数字直接相减；0.5 m 的 BC 基线在 CPU 口径是 **77.0%**（GPU 76.0%），0.8 m 两者都是 90.0%；CPU 协议 4 半径复核见 `results/v5_2_ppo/analysis/cpu_protocol/summary_tables.md`；
4. 不跨设备混用同一模型的选择/最终数字；设备、`batch_size`、`evaluation_split`、seed 区间都写入 `summary.json`。

### 6.5 选择与最终测试流程

**Selection（每 `eval_every` updates）**：

1. target：100 mixed @0.5 m（seed 700000）+ 30 circle @0.5 m（seed 710000）；
2. baseline：100 mixed @0.8 m（seed 700000）；
3. 计算 `_score` 与 `baseline_feasible`；更新 `best_eval.pt`/`best_score`（规则见 §5.7）。**Baseline 由 `--bc-init` 决定**：Q/T/U 为原 BC（77.0/53.3/90.0），W 为 `hg_bc_dagger1`（91.0/90.0/93.0，minD 0.558），故 W 的 target 早停下限 86.0%、0.8 m 门控下限 88.0%；
4. 写 `eval_metrics.csv`、TensorBoard、`eval_history`；连续 3 次 target 低于 baseline−5 pp 则早停。
5. **教师增益与选择的关系**：RL 策略评估的动力学/观测不读取 teacher 动作（`teacher_action` 只用于 `mean_teacher_student_action_delta_l2` 等诊断）；因此同一 PPO checkpoint 在“原 SVPN”或“HG80”配置下评估的 PPO 轨迹相同/近似（观测由固定特征观测器给出）。但 **SVPN 对照评估必须使用对应的教师配置**（原教师用 `configs/svpn_ttc_v5_2*.yaml`；HG 用 `HG80` 或等价 `svpn_ttc` 段），否则对照不公平。T/U/W 的 selection 仍用 100 mixed@0.5 + 30 circle@0.5 + 100 baseline@0.8；扩展 200 回合块（`/tmp/sel_*`、`analysis/teacher_hg80/`）用于教师能力比较，不作为最终选择分数。
6. **最终测试矩阵**：`scripts/eval_v5_2_ppo_final.sh` 在 final seeds 上评估 PPO（`configs/svpn_ttc_v5_2_ppo.yaml`）、原 BC、SVPN 原教师、SVPN-HG（均同一 seeds/CPU batched）；`scripts/compare_v5_2_ppo_eval.py` 做同 seed 配对比较与 bootstrap CI。Stage-A 的 `hg_bc_warm`/`hg_bc_dagger1` 如需对照，用同一 `eval_v5_2_ppo.sh` 单独跑。

**Final test（模型冻结后）**：

- `scripts/eval_v5_2_ppo.sh`：对 PPO/BC/SVPN 分别在 seeds `950000 1700000`、半径 `0.5 0.6 0.8` 上评估；`MIXED=200`、`PER_MODE=100`、`DEVICE=cpu`、`BATCH_SIZE=16`；输出目录 `results/v5_2_ppo/final/<policy>_hit<rr>_seed<seed>/`（`summary.json` + `episodes.csv`）；
- 配对比较：同一 seed/半径下 BC vs PPO vs SVPN；`scripts/summarize_v5_2_ppo_eval.py` 生成 overall 与 paired 表；
- 需同时报告：hit、fov_lost、mean min_dist、visible、per-mode（circle/sinusoidal/random_walk/hover）、`hit_visible_rate`/`blind_hit_rate`/`blind_hit_share`；
- 最终表与结论以 **CPU batched** 为准，附 CUDA 交叉校验结果（1 个边界回合差异的说明）；
- final 结果不反馈到模型选择；若发现需要改模型，回到 selection/训练，而不是用 final 调参。

### 6.6 统计功效与选择稳健性

- 100 回合、p≈0.77 时 hit 率的标准误 \(\sqrt{p(1-p)/100}\approx4.2\) pp；80% 时约 4.0 pp。**1–3 pp 的 mixed100 差异在单次评估里不显著**；30 回合 circle 的 SE≈9 pp，更只能看大方向。这就是：
  - 选择规则不只看 hit，还看 mean_min_dist/circle/visible/fov_lost（字典序、多指标）；
  - 选择同时纳入 circle 30 与 baseline 100；
  - final 测试用 200 mixed + 每模式 100 / seed，两个 seed 共 1200 回合（但每 seed 内部仍是同一预算）；
  - 配对同 seed 比较（PPO 与 BC 在相同 seed/环境噪声下）比独立样本更能识别差异。
- 由于 `best_eval` 是在 selection 上选出的最优，selection 数字存在选择偏差（winner's curse）；最终测试的独立 seeds 才是无偏估计。这也是为什么 final seeds 从一开始就隔离。
- 若 PPO 在 selection 上仅比 BC 高 1–2 pp，应表述为“与 BC 同水平/略有提升，未超出统计不确定性”，而不是“显著提升”；需要更多 seed 或更大 rollout 预算才能宣称更大改进（§9）。
- 教师增益贡献：HG 教师本身在原教师失败类别上带来 ~+20 pp 的 0.5 m 提升（§1.5）；在比较“W PPO”与“原 BC”时，必须同时报告“原教师 vs HG 教师”“原 BC vs `hg_bc_warm` vs `hg_bc_dagger1`”“Stage-A warm-start vs W”的对照，以及 T3（纯教师正则）与 W4（reward-only）控制组，才能拆分教师增益、Stage-A 数据/初始化与 PPO/reward 的贡献。
- **Stage-A 的选择偏差**：`hg_bc_warm`/`hg_bc_dagger1` 的 89/91% 也是在 selection seeds 上选择；与 HG 教师增益一起构成“selection 上调优”的叠加。final seeds（950000/1700000）必须独立验证；若 final 低于 selection，需按 final 修正结论。

---

## 7. 训练稳定性、纯 PPO 负结果与 Stage-A 蒸馏实验

> **阅读提示**：本章结构：§7.0 关键发现与实验脉络；§7.1 **Stage-A**（HG80 教师引导 BC 预热 + DAgger，最大正向贡献）；§7.2 实验矩阵与配置；§7.3 P0–P3 预实验（logprob bug）；§7.4 原教师 Q1–Q4（纯 PPO 负结果）；§7.5 HG 教师下 T1–T4/U1–U2（纯 PPO 仍负结果）；§7.6 W1–W5（从 warm-start 的 PPO 微调，W5 选中）；§7.7 最终选择与 selection；§7.8 final test；§7.9 消融与归因；§7.10 训练诊断；§7.11 失败复诊；§7.12 结论。

### 7.0 关键新发现与实验脉络

2026-12-18 01:38–01:56 的几次转折决定了本轮的最终技术路线：

1. **教师增益（§1.5）**：原 SVPN 的 `navigation_gain=3.5/2.5/4.5` 偏低；HG60/65/80 把 0.5 m 教师能力从 81.5% 提升到 **89.0/91.0/93.5%**（200 回合）。HG80 官方结果：mixed200@0.5 **93.5%**、circle30 90.0%、minD 0.525、visible 92.2%、hit_visible 92.0%、blind_share 1.6%、sat 3.5%、override 7.8%；@0.8 96.5%/circle 93.3%（`results/v5_2_ppo/analysis/teacher_hg80/`）。
2. **纯 PPO（从原始 BC 初始化）无稳定收益**：Q1–Q4（原教师）best 78%（Q1/Q2）、Q3 早停、Q4 无 best（§7.4）；T1–T4（HG80 教师）best 78/78/81/79%（T3 纯教师/BC 正则、无 PPO 梯度反而最高），U1/U2（head-only 高 lr）峰值 77/80% 后退化（§7.5）。**只有 PPO/教师正则、不改变初始化/数据分布，不能完成 0.8→0.5 m 能力迁移。**
3. **bc_loss 诊断**：T 系列 `train/bc_loss` 对 HG 教师始终约 **0.05**（原教师约 **0.018**）；on-policy 状态下 BC Actor 与 HG 教师的动作 MSE 为 a_N **0.23**、a_E **0.22**、a_D **0.30**、yaw **0.10**（即使对原教师也有 0.11–0.18）。每 update 仅 16 个梯度步，lr 3e-6–2e-5（即使 1e-4 也仅约 200 步），远不足以把 HG 教师的能力搬进 Actor。**瓶颈是 0.5 m 近距专家数据/初始化，不是 PPO 优化器。**
4. **Stage-A 成功**（§7.1）：用 HG80 教师在 `hit_radius=0.5` 重新采集 BC 数据（900 训练 + 150 验证集），以原 BC 为初始化做 18 epoch BC 预热，再做 DAgger R1（300 集、β 0.65→0.10、聚合 1200 集/146,336 transitions）12 epoch 微调：`hg_bc_warm` 0.5 m **89.0%** / circle 80.0%，`hg_bc_dagger1` 0.5 m **91.0%** / circle **90.0%**（@0.8 93.0%），已接近 HG80 教师。
5. **W1–W5**（§7.6）：从 `hg_bc_dagger1` 初始化、HG80 教师、reward v4.1、锚定 warm-start 的 PPO 微调；W4 为 reward-only 消融（无教师 BC），W5 为 teacher-refine。W5 最终选中：selection 200 94.5%、final 400 **91.3%**（DAgger1 89.2%，+2.0pp），0.8m 95.0%；SITL run5 未通过（本地 0.877m）。

**归因框架（最终结论必须保留）**：**Stage-A（0.5 m 近距专家数据 + warm-start/DAgger）是本轮 0.8→0.5 m 能力提升的主要贡献；HG 教师增益是其前提；纯 PPO/教师正则（从原始 BC 初始化）是负结果/消融；W 系列用于检验 PPO + reward v4.1 在 warm-start 之上的边际贡献（尤其 W4 reward-only 与 W1–W3/W5 的对照）**。不要写成“纯 PPO 算法实现 0.5 m 压缩”。

### 7.1 Stage-A：HG80 教师引导的 BC 预热与 DAgger

**动机**：纯 PPO/T/U 的 `bc_loss` 诊断（§7.5）表明，从原始 BC 初始化出发，on-policy 状态与 HG80 教师差距很大，短程优化无法迁移；需要先在 0.5 m 分布上重新做示范学习。Stage-A 仍以原 BC 为初始化，但用 HG80 教师在 `hit_radius=0.5` 下采集新数据，补上“0.5 m 近距无数据”的缺口。

**新数据**（`data/v5_2_hg80_05/`；schema 8 / feature 5 / action 2 / reset 2；相机/动作契约不变）：

| 数据块 | seeds | 回合数 | transitions | 教师 hit | 说明 |
|---|---|---:|---:|---:|---|
| teacher/train | 320000–320899 | 900 | 111,239 | 92.3% | mixed；actor-owned 91,164；override 20,075；resets 2,870 |
| teacher/validation | 420000–420149 | 150 | 18,497 | 93.3% | mixed；actor-owned 15,516；override 2,981；resets 479 |
| DAgger round1（聚合后） | 320000–320899 + 520000–520299 | 1200 | 146,336 | — | 学生=`hg_bc_warm`，β 0.65→0.10；新增 300 集/35,097 transitions；actor-owned 121,035；override 25,301；resets 3,861 |

- 采集日志：`results/v5_2_ppo/experiments/logs/collect_hg80_05.log`、`collect_hg80_dagger1.log`；DAgger 数据带 `dataset_kind=dagger_aggregate`、`dagger_policy`、`dagger_teacher_mix`、`base_data` 字段。
- Seed 隔离：Stage-A 使用 320000/420000/520000 段，与旧 BC（120000/220000）、旧 DAgger（620000）、selection（700000/710000）、final（950000/1700000）均不重叠；训练/验证/DAgger seed 审计通过。
- 数据质量：HG80 教师在 900 训练集上 hit 92.3%、150 验证集上 93.3%；旧 BC 数据只有 0.8 m 教师标签，无 0.5 m 近距覆盖，这是核心差异。

**BC 训练与 selection 结果**（日志 `bc_hg80_warm.log`、`bc_hg80_dagger1.log`；checkpoints `checkpoints/ppo_v5_2/hg_bc_warm.pt`、`hg_bc_dagger1.pt`；selection 100 mixed + per-mode 30）：

| 模型 | 初始化 | 训练数据 / epochs | best val MSE | mixed@0.5 hit | fov_lost | minD | visible | hit_visible | blind_share | sat | override | circle30 | @0.8 mixed / circle |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 原 BC（对照） | — | 旧 0.8 m 数据 | 0.000814 | 77.0% | 23.0% | 0.648 | 82.0% | 73.0% | 3.9% | 0.33% | 17.9% | 53.3% | 90.0% / 73.3% |
| `hg_bc_warm` | 原 BC | HG80 train 900 集 / 18 epochs | 0.004316 | **89.0%** | 11.0% | 0.575 | 89.7% | 87.0% | 2.25% | 1.12% | 10.25% | 80.0% | 94.0% / 83.3% |
| `hg_bc_dagger1` | `hg_bc_warm` | DAgger R1 聚合 1200 集 / 12 epochs | **0.003530** | **91.0%** | 9.0% | 0.558 | 91.1% | 89.0% | 2.20% | 1.22% | 8.93% | **90.0%** | 93.0% / 90.0% |
| SVPN-HG80（教师上限） | — | — | — | 93.5%（200 回合） | 6.5% | 0.525 | 92.2% | 92.0% | 1.6% | 3.5% | 7.8% | 90.0% | 96.5% / 93.3% |

- 分模式（`hg_bc_dagger1` @0.5）：circle **90.0%**、sinusoidal 96.7%、random_walk 96.7%、hover_escape 100%；与 HG80 教师（circle 90.0、sin 100、RW 93.3、hover 100）基本持平（random_walk 更高、sin 略低）。
- 训练细节：`hg_bc_warm` 18 epochs，best val 0.004316（各维 val MSE [0.0038, 0.0043, 0.0091, 0.0000]）；`hg_bc_dagger1` 12 epochs，best val 0.003530（[0.0032, 0.0037, 0.0072, 0.0000]）；验证集为 HG80 validation 150 集（external，不参与训练）；BC 训练沿用 V5.2 风险加权（FOV 0.75/0.7、TTC 0.5/0.15、mode_balance、seq_len 64）。
- 关键观察：仅把 0.5 m 的 HG80 教师数据喂给从原 BC 初始化的 BC 预热，mixed 从 77→89%；DAgger R1 在 warm 学生访问状态上补 300 集后 89→91%、circle 80→90%，验证 MSE 0.004316→0.003530；@0.8 从 94→93（仍高于原 BC 的 90）。**Pipeline 的顺序是“原 BC → (HG80, 0.5m) BC 预热 → DAgger R1 → W 系列 PPO 微调”**。
- **含义**：0.5 m 压缩的核心瓶颈是 **0.5 m 近距专家数据与初始化**，而不是 PPO 优化器；这解释了为何纯 PPO/T/U 从原 BC 出发最多 78–81%（§7.5），而 Stage-A 一步把 warm-start 推到 89–91%。`hg_bc_dagger1` 作为 W 系列的初始化与 BC anchor；相应地，W 的 selection baseline 变为 warm-start（target **91.0%** / circle **90.0%** / baseline@0.8 **93.0%**，minD 0.558）。
- **选择偏差提醒**：HG 教师增益、`hg_bc_warm`/`hg_bc_dagger1` 的选择均在 selection seeds（700000 系列）上完成，存在 selection 过拟合风险；final seeds（950000/1700000）是独立检验（§7.8）。

### 7.2 实验矩阵与配置

| 组 | 初始化 / 教师 / 数据 | 关键变量 | 预算 | 结果 / 位置 |
|---|---|---|---|---|
| P0–P3 | 原 BC；原 SVPN；旧数据 | lr、teacher-only、logprob bug 排查 | 120k | 发现 logprob bug；不用于选择（§7.3） |
| Q1–Q4 | 原 BC；原 SVPN；旧数据 | lr ∈ {3e-6,6e-6,1.5e-5}、init_log_std | 200k（25 upd） | 负结果：best 78%，Q3 早停，Q4 无 best（§7.4） |
| T1–T4 | 原 BC；**HG80**；旧数据 | bc/anchor/close、GRU 冻结、lr | 300k/150k | 负结果：best 78/78/81/79%，T3 纯正则最高（§7.5） |
| U1–U2 | 原 BC；HG80；旧数据 | head-only、高 lr（1e-4/5e-5）、teacher-only vs PPO | 100k/150k | 峰值 77%/80% 后退化（§7.5） |
| **Stage-A** | 原 BC → HG80 0.5 m 数据 BC → DAgger R1 | BC epochs、DAgger β | 18/12 epochs | warm 89.0%、dagger1 **91.0%**（§7.1） |
| **W1–W5** | `hg_bc_dagger1`；HG80；0.5 m 数据 + 旧数据 | PPO lr/gru、bc/anchor、close、reward-only、teacher-refine | 100–200k | W5 选中：selection 93.0%（100）/94.5%（200）、final 91.3%（§7.6–§7.8） |

预置配置（`results/v5_2_ppo/experiments/configs/`）：`A_base`、`B_conservative`、`C_teacher`、`D_noclose`、`E_baseline_reward`、`F_explore`、`G_hit04_train`、`H_teacher_only`（§7.3 P2）；`HG80_base`（HG80 教师；T1/T2/T4、U2、W1–W5）、`HG80_teacher_only`（HG80 + `pi_weight=0`；T3、U1）。Stage-A 数据/checkpoint 见 §7.1。

**Q1–Q4 命令**（原教师；4 并行；`eval_every=2`、`eval_workers=3`、`save_every=2`；输出 `/tmp/ppo_q/Q*`，日志 `Q*.log`）：

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 -m guidance_rl.train.train_ppo_v52 \
  --config results/v5_2_ppo/experiments/configs/A_base.yaml \
  --out-dir /tmp/ppo_q/Q1 --logdir /tmp/ppo_q/Q1_tb \
  --total-steps 200000 --num-envs 32 --rollout-steps 256 \
  --eval-every 2 --eval-workers 3 --save-every 2 \
  --lr 3e-6 --bc-reg-coef 0.3 --bc-anchor-coef 0.5 \
  --init-log-std=-1.9,-1.9,-2.1,-2.6 --target-kl 0.002 --clip-eps 0.1 \
  --critic-warmup-updates 4
# Q2: --lr 6e-6；Q3: --lr 1.5e-5；Q4: --lr 3e-6 --init-log-std=-2.2,-2.2,-2.4,-2.8
```

**T/U/W 命令**：T/U 见 §7.5；W 见 §7.6。训练期输出在 `/tmp/ppo_t/T*`、`/tmp/ppo_t/U*`、`/tmp/ppo_w/W*`；日志/关键产物已归档到 `results/v5_2_ppo/experiments/` 与 `checkpoints/ppo_v5_2/`。

**Stage-A/W 相关配置变化**：`HG80_base.yaml` 与 `A_base.yaml` 仅差 `svpn_ttc.navigation_gain_* = 8.0/6.0/10.0`。W 系列的 `--bc-init` 改为 `checkpoints/ppo_v5_2/hg_bc_dagger1.pt`，因此 trainer 的 selection baseline 自动变为 warm-start（91.0/90.0/93.0）；`configs/svpn_ttc_v5_2_ppo.yaml` 已更新为最终 W5 配方（HG80 gains + W5 超参 + pi_weight/gru_lr_mult 等）；`scripts/train_v5_2_ppo.sh` 默认 `BC_INIT=checkpoints/bc_policy_v5_2_hg80_dagger1.pt`（§7.6/§7.7）。

### 7.3 预实验 P0–P3：发现 logprob bug

**配置与结果**（P0–P2 均 120k steps / 15 updates；原 SVPN 教师；`eval_every=2`；selection 为 100 mixed + 30 circle；baseline 为 100 mixed@0.8 m）：

| run | 配置 / 关键覆盖 | 最优或最终 target@0.5 m | baseline@0.8 m | 说明 |
|---|---|---|---:|---|
| P0 | A_base + CLI：lr=1e-5, target_kl=0.003, warmup=4, bc=0.3, anchor=0.5, init=[-1.9,-1.9,-2.1,-2.6] | final（upd15）**68.0%**；upd12 最低 **67.0%**；best 仍是 BC **77.0%** | 90% → 82%（upd8）→ 86%（upd15） | **早停**（upd15）：target 连续 3 次低于 BC−5 pp；`best_eval.pt` 保留 BC baseline。P0 在 bug 存在时快速退化并早停（不能单独归因于 lr，但说明 bug + 较大 lr 的风险） |
| P1 | A_base + CLI：lr=3e-6, target_kl=0.002, warmup=4, bc=0.3, anchor=0.5, init 同 P0 | upd12 79.0% → upd14 80.0% → **upd15 81.0%**（min_dist 0.625 m、visible 84.3%、circle 53.3%） | 90% → 91% → 90% | 未早停；best=upd15。**但这是 bug 存在时的结果**：upd7/upd9 的 approx_kl 达 0.0069/0.0076（target_kl=0.002），比率被污染，不能作为 PPO 改进证据 |
| P2 | **H_teacher_only**：pi_weight=0, bc=1.0, anchor=0.1, warmup=2, target_kl=0.01, clip=0.15, close boost=3.0 / anchor 0.1；CLI lr=3e-5, init 同 P0 | upd8 **79.0%**（min_dist 0.653、visible 83.3%、circle 53.3%）；upd12 74%、upd15 76% | 87% → 91%（upd8）→ 90%（upd15） | 无 PPO 梯度、仅 teacher BC 更新；upd3 出现 approx_kl=0.0460、clip_frac=0.565，后续 0.0075–0.0265；同样被饱和动作 logprob 放大，不能当作正常收敛证据 |
| P3 | A_base + CLI：lr=3e-5, target_kl=0.005, clip=0.15, init=[-1.8,-1.8,-2.0,-2.5], warmup=6, bc=0.1, anchor=0.25 | —（在 update 1 后被中止，无 eval） | — | 早期 pilot，未完成 |

**P0–P2 的 eval 轨迹（target@0.5 m hit / baseline@0.8 m hit / circle@0.5 m hit）**：

| update | P0 | P1 | P2 |
|---:|---|---|---|
| 2 | 77.0 / 90.0 / 53.3 | 77.0 / 90.0 / 53.3 | 77.0 / 90.0 / 53.3 |
| 6 | 75.0 / 85.0 / 53.3 | 75.0 / 88.0 / 53.3 | 75.0 / 89.0 / 50.0 |
| 8 | 70.0 / 82.0 / 50.0 | 75.0 / 88.0 / 56.7 | **79.0** / 91.0 / 53.3 |
| 10 | 73.0 / 84.0 / 50.0 | 75.0 / 89.0 / 50.0 | 78.0 / 90.0 / 46.7 |
| 12 | 67.0 / 83.0 / 50.0 | 79.0 / 91.0 / 53.3 | 74.0 / 85.0 / 43.3 |
| 14 | 71.0 / 85.0 / 60.0 | 80.0 / 91.0 / 53.3 | 73.0 / 87.0 / 46.7 |
| 15 | 68.0 / 86.0 / 60.0 | **81.0** / 90.0 / 53.3 | 76.0 / 90.0 / 43.3 |

**bug 如何被发现**：

1. P0/P1 在 critic warmup 期间（updates 1–4，`actor_lr=0`）update 3 的 `approx_kl=0.005147`：Actor 权重未变，KL 却非零且超过 `target_kl`（0.003/0.002），并触发 epoch 早停。这是“采样 logprob 与回放 logprob 不一致”的直接指纹（§4.3）。
2. P0 的 update 13 `approx_kl=0.0163`；P2 的 teacher-only 更新 update 3 `approx_kl=0.0460`、`clip_frac=0.565`、update 10 `0.0265`。
3. `debug_logprob.py` 对 rollout 回放逐帧核对定位到 `a_D` 饱和（raw μ=+6…+9）与 `_atanh` clamp 的交互；`debug_hidden.py` 修复后复跑无 mismatch；冻结 Actor warmup 的 `approx_kl≈1e-11`（Q1–Q4）。
4. P0–P2 的 eval 数字只用于记录现象；P1 的 81.0% 不能与修复后 Q/T 比较。补充溯源：`/tmp/sel_P1/` 对 P1 best_eval 在扩展 200 回合块复评得到 83.0% @0.5 m（BC 80.5%、原 SVPN 81.5%），但 P1 是修复前结果，+2.5 pp 也不足以单独证明收益，不改变后续负结论。

### 7.4 原教师下 Q1–Q4：纯 PPO 负结果/消融

**结果（原 SVPN 教师；Q1–Q4 均完成 25 updates / 204,800 steps；2026-12-18 01:40 完成）**：

| run | `--lr` | `init_log_std` | 最优 / 最终 | target@0.5 hit | fov_lost | mean minD | visible | circle@0.5 | baseline@0.8 | feasible | 早停 | best |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| Q1 | 3e-6 | [-1.9,-1.9,-2.1,-2.6] | best=final upd25（ppo） | **78.0%** | 22.0% | 0.690 | 82.7% | 53.3% | 86.0% | 是（≥85） | 否 | PPO upd25 |
| Q2 | 6e-6 | 同 Q1 | best=final upd25（ppo；upd14 亦 78%） | **78.0%** | 22.0% | **0.625** | 83.0% | **56.7%** | 87.0% | 是（≥85） | 否 | PPO upd25 |
| Q3 | 1.5e-5 | 同 Q1 | 无 PPO best；final upd25 | 70.0% | 30.0% | 0.684 | 77.5% | 50.0% | 84.0% | 否 | **是**（连续 3 次 <72%） | BC baseline |
| Q4 | 3e-6 | [-2.2,-2.2,-2.4,-2.8] | 无 PPO best；最高 77%，final 73% | 73.0% | 27.0% | 0.654 | 79.6% | 53.3% | 85.0% | 是（≥85） | 否 | BC baseline |

> Q1/Q2 的 best 是 PPO（均 upd25；Q2 upd14 的 78% 因 circle 46.7/minD 0.640 被 upd25 的 circle 56.7/minD 0.625 覆盖）；Q3/Q4 没有候选在字典序上超过 BC baseline。Q 系列启动时 `eval_gym` 尚未加入 `hit_visible_rate`/`blind_hit_rate`（01:26 添加）。

**target@0.5 m hit 轨迹（selected updates）**：

| update | 2 | 6 | 8 | 12 | 16 | 20 | 22 | 25 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 77 | 76 | 74 | 77 | 74 | 71 | 71 | **78** |
| Q2 | 77 | 75 | 75 | 77 | 77 | 72 | 76 | **78** |
| Q3 | 77 | 74 | 69 | 70 | 73 | 74 | 69 | 70 |
| Q4 | 77 | 76 | 75 | 76 | 72 | 76 | 76 | 73 |

**结论**：① 无稳定提升：Q2 仅 +1 pp（78 vs 77，100 回合 SE≈4.2 pp，完全在噪声内），Q1 仅末次 78% 且过程 U 形（74→71→78）、多次低于 BC，Q4 最高 77%（等于 BC）、最终 73%，Q3 持续退化并早停；P1 的 81% 未复现。② 0.8 m 能力没有稳定守住：Q1 best baseline 86%（−4 pp，虽在 5 pp 容忍内但已回退）、Q2 87%（−3 pp）、Q3 84%（跌破 85% 门控）；只有 Q4 多数维持 88–90%（但 0.5 m 未超 BC，最终 85%）。③ 与原教师 0.5 m 能力（200 回合 81.5%）一致：在 BC anchor + 强正则 + 小 lr 下，PPO 难超“教师 + BC”的组合上限。④ 原因：原教师上限低（§1.5）、强正则（200k 时仍 75%）、Actor 每步被 0.5 裁剪（有效步长名义 lr 的 4–9%，§7.10）、100 回合选择噪声。Q1–Q4 作为**原教师瓶颈的负结果/消融**保留。

### 7.5 HG 教师下纯 PPO：T1–T4 与 U1–U2（仍为负结果）

**T1–T4（HG80 教师，从原始 BC 初始化；`32×256`，seed 43，eval_every=save_every=3，eval_workers=3；T3 150k=19 updates，其余 300k=37 updates；输出 `/tmp/ppo_t/T*`）**：

| run | 模型 / `gru_lr_mult` / lr | bc / anchor / close band | best（update） | best target@0.5 | circle | minD | baseline@0.8 | 最终/停止情况 |
|---|---|---|---:|---:|---:|---:|---:|---|
| T1 | 全模型 / 1.0 / 1e-5 | 1.0 / 0.25 / 1.5, 3.0, 0.1 | upd9 | **78.0%** | 53.3% | 0.689 | 89.0% | 后降至 66–76%；**upd30 手动中止**（76/87/53.3） |
| T2 | GRU 冻结 / 0.0 / 2e-5 | 2.0 / 0.2 / 1.5, 3.0, 0.1 | upd9 | **78.0%** | 50.0% | 0.646 | 85.0% | **早停**（upd24）；final 68/85/43.3 |
| T3 | GRU 冻结 / 0.0 / 2e-5；**`pi_weight=0`** | 2.0 / 0.1 / 1.5, 3.0, 0.05；warmup2；kl 0.01 | upd18 | **81.0%** | 50.0% | 0.608 | 90.0% | **最高**；upd19 回 76%（circle 40、baseline 88）；正常结束（19 updates） |
| T4 | 全模型 / 1.0 / 3e-6 | 2.0 / 0.2 / 1.5, 4.0, 0.05；kl 0.002/clip 0.1 | upd18 | **79.0%** | 53.3% | 0.647 | 89.0% | upd30 73%（87/46.7）；**upd30 手动中止** |

**U1–U2（HG80，head-only 高 lr；试图验证“更大 lr/冻结 GRU 能否迁移”）**：

| run | 配置 | best（update） | best target@0.5 | circle | minD | baseline@0.8 | 最终/停止 |
|---|---|---:|---:|---:|---:|---:|---|
| U1 | `HG80_teacher_only`；lr=1e-4；`gru_lr_mult=0.0`；pi=0；bc2.0/anchor0.1；warmup1；100k | upd4 | **77.0%** | 46.7% | 0.645 | 88.0% | 退化至 60%；**早停**（upd12） |
| U2 | `HG80_base`；lr=5e-5；`gru_lr_mult=0.0`；pi=1；bc2.0/anchor0.1；warmup1；150k | upd4 | **80.0%** | 60.0% | 0.636 | 90.0% | 随后 upd14 降至 60%（81/53.3）；**手动中止** |

**为什么纯 PPO/教师正则迁移不了（关键诊断）**：

- `train_bc_loss` 在 T 系列始终约 **0.041–0.062**（均值 ~0.05）；作为对照，Q（原教师）约 **0.016–0.020**。HG 教师的动作在当前（原 BC 初始化的）on-policy 状态上差异很大。
- 分维 MSE（on-policy 状态，BC Actor vs HG 教师）：**a_N 0.23、a_E 0.22、a_D 0.30、yaw 0.10**；即使对原教师也有 0.11–0.18。即：HG 教师能力在动作空间上离 BC 初始策略很远。
- 每次 PPO update 仅 `epochs=4 × num_minibatches=4 = 16` 个梯度步；37 updates 仅约 592 步；lr 3e-6–2e-5（即使 U 的 1e-4 也仅约 200 步）；叠加 `max_grad_norm=0.5` 裁剪，策略几乎无法把 HG 教师“搬进来”。
- 结果：T3（无 PPO 梯度、纯教师/BC 正则）best 81% 反而高于 T1/T2/T4（78/78/79%），说明在旧数据/原初始化下，**PPO 梯度没有带来额外收益**；U1/U2 的更高 lr 只带来短时峰值与随后崩溃/退化。**结论：瓶颈是 0.5 m 近距专家数据/初始化，不是 PPO 优化器；这是设计 Stage-A 的直接依据（§7.1）。**

### 7.6 W1–W5：从 warm-start（`hg_bc_dagger1`）的 PPO 微调

**W 系列设定**：初始化 `checkpoints/ppo_v5_2/hg_bc_dagger1.pt`（selection 91.0%/circle 90.0%/baseline@0.8 93.0%，minD 0.558）；教师 **HG80**（`HG80_base.yaml`）；reward v4.1；`bc_reg`/`bc_anchor` 以 warm-start 为锚；selection baseline 自动变为 warm-start（target 91%、circle 90%、baseline 93%），早停下限 = 86%、baseline 门控下限 = 88%、`best_eval.pt` 初始为 warm-start。5 个并行（`eval_every=2`、`eval_workers=2`、`save_every=2`；输出 `/tmp/ppo_w/W*`，日志 `W*.log`）：

| run | 目的 | 模型 / lr / gru | 正则与 close band | 预算 |
|---|---|---|---|---|
| W1 | 全模型保守微调 | 全模型 / lr 1e-5 / 1.0 | bc 0.5、anchor 0.5、close 1.5/1.5/0.5、warmup4、kl 0.005、clip 0.15 | 150k（19 upd） |
| W2 | 更慢 Actor、强 warm anchor | 全模型 / lr 3e-6 / 1.0 | bc 0.5、anchor 1.0、close 1.5/1.5/0.5、warmup4、kl 0.003、clip 0.1、init [-2.0,-2.0,-2.2,-2.7] | 200k（25 upd） |
| W3 | 冻结 GRU、更强教师 | GRU 冻结 / lr 3e-5 / 0.0 | bc 0.5、anchor 1.0、close 1.5/2.0/0.5、warmup2、kl 0.005、clip 0.15 | 150k（19 upd） |
| W4 | **reward-only 消融** | 全模型 / lr 1e-5 / 0.5 | **bc=0**、anchor 1.0、close 关闭（0/1/1）、warmup4、kl 0.005、clip 0.15 | 150k（19 upd） |
| W5 | **teacher-refine** | GRU 冻结 / lr 3e-5 / 0.0；`pi_weight=0.2` | bc 2.0、anchor 0.2、close 1.5/2.0/0.25、warmup2、kl 0.01、clip 0.15 | 100k（13 upd） |

**W1 命令示例**（其余 run 的参数差异见上表；完整命令与 hparams 在 `/tmp/ppo_w/W*/run_meta.json` 及日志头）：

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3 -m guidance_rl.train.train_ppo_v52 \
  --config results/v5_2_ppo/experiments/configs/HG80_base.yaml \
  --bc-init checkpoints/ppo_v5_2/hg_bc_dagger1.pt \
  --out-dir /tmp/ppo_w/W1 --logdir /tmp/ppo_w/W1_tb \
  --total-steps 150000 --num-envs 32 --rollout-steps 256 \
  --eval-every 2 --eval-workers 2 --save-every 2 \
  --lr 1e-5 --bc-reg-coef 0.5 --bc-reg-decay-steps 600000 \
  --bc-anchor-coef 0.5 --bc-anchor-decay-steps 600000 \
  --close-bc-band-m 1.5 --close-bc-boost 1.5 --close-anchor-scale 0.5 \
  --critic-warmup-updates 4 --init-log-std=-1.9,-1.9,-2.1,-2.6 \
  --target-kl 0.005 --clip-eps 0.15 --gru-lr-mult 1.0
```

**W1–W5 结果（selection 100 mixed + circle30 + baseline 100；W 的 warm baseline = 91.0/90.0/93.0，minD 0.558）**：

| run | best upd | target@0.5m | circle30 | baseline@0.8m | minD | 状态 |
|---|---:|---:|---:|---:|---:|---|
| W1 | 6 | 92.0% | 86.7% | 93.0% | 0.550 m | 后段 88–90%；upd10 手动停（best 保留） |
| W2 | 8 | 91.0% | 90.0% | 93.0% | 0.549 m | 稳定但提升小；upd10 手动停 |
| W3 | 6 | 92.0% | 83.3% | 95.0% | 0.567 m | 后段 88–89%；upd10 手动停 |
| W4 | 6 | 91.0% | 90.0% | 93.0% | 0.550 m | reward-only：hit 未升，minD 0.558→0.550 |
| **W5** | **6** | **93.0%** | 86.7% | **95.0%** | **0.543 m** | **选中**；upd12 亦 93%（minD 0.546、circle 76.7）；完成 13 updates |

W5 轨迹（每 2 updates eval；target / circle / baseline / minD）：
upd2（warm 基线）91.0/90.0/93.0/0.558 → upd4 91.0/86.7/93.0/0.550 →
**upd6 93.0/86.7/95.0/0.543** → upd8 91.0/80.0/95.0/0.548 →
upd10 91.0/83.3/95.0/0.546 → upd12 93.0/76.7/95.0/0.546 →
upd13 91.0/76.7/95.0/0.559。

**W5 在 200 回合 selection 复评**：0.5m **94.5%**（FOV lost 5.5%、
visible 92.7%、minD **0.531 m**、circle30 86.7%、sin 100%、RW 96.7%、
hover 100%）；0.6m 96.0%；0.8m 96.5%（circle30 90.0%）；0.4m 89.5%、
0.3m 82.0%。W5 相对 warm-start（91.0/200）在 selection 上 +1.5pp，相对
DAgger1（93.0/200）+1.5pp，并把 0.8m 从 95.0% 提到 96.5%。

**最终模型**：`checkpoints/ppo_policy_v5_2.pt` = W5 upd6（step 49,152），
sha256 `2aaa3159...c22ace29`；ONNX `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`
（sha256 `7d3930fe...ec5438f5`，parity max_abs_diff=5.96e-07）。
`configs/svpn_ttc_v5_2_ppo.yaml` 已写入 W5 配方（HG80 gains 8/6/10、
pi_weight 0.2、bc2.0、anchor0.2、GRU 冻结、lr3e-5、close 1.5/2.0/0.25、
warmup2、32×256、100k、kl0.01、clip0.15）；`scripts/train_v5_2_ppo.sh`
默认从 `checkpoints/bc_policy_v5_2_hg80_dagger1.pt` 初始化。
详细实验表见 `docs/V5_2_PPO_EXPERIMENTS.md` §8。

### 7.7 最终模型选择与 selection 结果

最终选择 **W5 update 6（`checkpoints/ppo_policy_v5_2.pt`）**：100 回合
selection 上 93.0%（warm 基线 91.0%），200 回合复评 94.5%（warm 91.0%、
dagger1 93.0%、HG80 教师 93.5%、原 BC 80.5%），0.8m 保持 96.5%；
满足 baseline 无回退门控（≥88%），按字典序 score（target hit 优先，
其次 −minD、circle、visible）胜出。最终配置见
`configs/svpn_ttc_v5_2_ppo.yaml`（§7.6）。部署默认**不**切到 PPO/0.5，
原因见 §8.4（SITL run5 未通过）。

**Selection 完整表（CPU batched；200 mixed + 每模式 30；seed 700000 系列；
`results/v5_2_ppo/selection/analysis.md`）**：

| policy | hit_radius | mixed hit | hit_visible | blind_share | FOV lost | mean minD | visible | circle | sin | RW | hover | override |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PPO（W5）** | 0.5 | **94.5%** | 91.0% | 3.7% | 5.5% | 0.531 m | 92.7% | 86.7% | 100% | 96.7% | 100% | 7.3% |
| BC-HG DAgger1 | 0.5 | 93.0% | 91.0% | 2.2% | 7.0% | 0.534 m | 91.6% | 90.0% | 96.7% | 96.7% | 100% | 8.4% |
| BC-HG warm | 0.5 | 91.0% | 89.0% | 2.2% | 9.0% | 0.547 m | 90.3% | 80.0% | 96.7% | 93.3% | 100% | 9.7% |
| BC（交付） | 0.5 | 80.5% | 77.0% | 4.3% | 19.5% | 0.632 m | 83.8% | 53.3% | 96.7% | 93.3% | 100% | 16.2% |
| SVPN-HG80 | 0.5 | 93.5% | 92.0% | 1.6% | 6.5% | 0.525 m | 92.2% | 90.0% | 100% | 93.3% | 100% | 7.8% |
| SVPN 原教师 | 0.5 | 81.5% | 78.5% | 3.7% | 18.5% | 0.609 m | 84.5% | 56.7% | 100% | 93.3% | 100% | 15.5% |
| **PPO（W5）** | 0.6 | **96.0%** | 94.5% | 1.6% | 4.0% | 0.625 m | 93.5% | 90.0% | 100% | 96.7% | 100% | 6.5% |
| BC-HG DAgger1 | 0.6 | 94.0% | 91.5% | 2.7% | 6.0% | 0.626 m | 92.2% | 90.0% | 100% | 96.7% | 100% | 7.8% |
| BC（交付） | 0.6 | 82.0% | 80.0% | 2.4% | 18.0% | 0.713 m | 84.6% | 53.3% | 100% | 96.7% | 100% | 15.3% |
| SVPN-HG80 | 0.6 | 95.5% | 94.0% | 1.6% | 4.5% | 0.618 m | 93.3% | 90.0% | 100% | 96.7% | 100% | 6.7% |
| **PPO（W5）** | 0.8 | **96.5%** | 95.5% | 1.0% | 3.5% | 0.816 m | 93.9% | 90.0% | 100% | 100% | 100% | 6.2% |
| BC-HG DAgger1 | 0.8 | 95.0% | 93.0% | 2.1% | 5.0% | 0.815 m | 92.8% | 90.0% | 100% | 100% | 100% | 7.1% |
| BC（交付） | 0.8 | 89.5% | 81.5% | 8.9% | 10.5% | 0.882 m | 89.3% | 73.3% | 100% | 100% | 100% | 10.6% |
| SVPN-HG80 | 0.8 | 96.5% | 93.0% | 3.6% | 3.5% | 0.810 m | 94.0% | 93.3% | 100% | 100% | 100% | 6.0% |

配对 vs 交付 BC（0.5m mixed 200）：PPO +14.0pp（95% CI [+9.0,+19.0]，
29 赢 / 1 输）；DAgger1 +12.5pp [+7.5,+17.5]；HG80 +13.0pp [+8.0,+18.5]；
warm +10.5pp [+5.5,+15.5]；SVPN 原教师 +1.0pp [−3.0,+5.0]。0.8m：PPO
+7.0pp [+3.5,+10.5]，0 输。

**Selection 与 final 的差异**：200 回合 selection 上 PPO 94.5%，最终测试
400 回合为 91.3%（低 3.2pp）；主要来自 seed 分布差异与选择乐观偏差（以及
circle 在 selection 上 86.7%、final 79.0%）。最终报告以 final 的 91.3%
为准，并把 selection 仅作为选模记录。

### 7.8 最终测试结果

最终测试矩阵：`scripts/eval_v5_2_ppo_final.sh`（seeds 950000/1700000；
mixed 200 + 每模式 100；`RADII=0.5/0.8`；CPU batched=6，每策略 400 混合
+ 每模式 200 回合；PPO、原 BC、DAgger1、SVPN 原教师、SVPN-HG80 同口径）。
完整逐 seed 表见 `results/v5_2_ppo/final/summary_tables.md`，配对检验见
`results/v5_2_ppo/final/analysis.md`。

**@ hit_radius = 0.5 m（final 400 mixed / 每模式 200；CPU batched）**

| 策略 | mixed hit | hit_visible | blind | blind_share | FOV lost | mean minD | visible | circle | sin | RW | hover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PPO（W5）** | **91.3%** | **89.2%** | 2.0% | 2.2% | 8.8% | 0.535 m | 90.5% | 79.0% | 95.5% | 93.0% | 99.5% |
| BC-HG DAgger1 | 89.2% | 87.0% | 2.2% | 2.5% | 10.8% | 0.537 m | 89.3% | 80.0% | 92.5% | 91.5% | 99.0% |
| BC（交付） | 82.0% | 78.5% | 3.5% | 4.3% | 18.0% | 0.629 m | 84.9% | 55.0% | 92.5% | 87.5% | 100% |
| SVPN-HG80 | 92.8% | 89.8% | 3.0% | 3.2% | 7.3% | 0.516 m | 91.6% | 83.0% | 93.5% | 94.5% | 100% |
| SVPN 原教师 | 79.5% | 77.0% | 2.5% | 3.1% | 20.5% | 0.618 m | 83.6% | 57.0% | 89.5% | 91.0% | 100% |

**@ hit_radius = 0.8 m（final 400 mixed）**

| 策略 | mixed hit | hit_visible | blind_share | FOV lost | mean minD | visible | circle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PPO（W5）** | **95.0%** | 90.0% | 5.3% | 5.0% | 0.814 m | 92.8% | 83.5% |
| BC-HG DAgger1 | 95.0% | 91.0% | 4.2% | 5.0% | 0.813 m | 92.9% | 84.5% |
| BC（交付） | 88.2% | 81.8% | 7.4% | 11.8% | 0.885 m | 88.9% | 71.5% |
| SVPN-HG80 | 96.8% | 92.3% | 4.7% | 3.2% | 0.801 m | 93.8% | 91.0% |
| SVPN 原教师 | 87.0% | 82.2% | 5.5% | 13.0% | 0.869 m | 88.1% | 69.0% |

**配对比较（vs 交付 BC，400 混合回合，bootstrap 5000）**：

| 半径 | 策略 | hit 差 | 95% CI | 翻盘（赢/输） | minD 差 | visible 差 |
|---|---:|---:|---|---:|---:|---:|
| 0.5 | **PPO** | **+9.3pp** | [+6.2, +12.5] | **41 / 4** | −0.094 m | +5.5pp |
| 0.5 | DAgger1 | +7.3pp | [+4.0, +10.8] | 39 / 10 | −0.093 m | +4.4pp |
| 0.5 | SVPN-HG | +10.8pp | [+7.2, +14.2] | 49 / 6 | −0.113 m | +6.7pp |
| 0.5 | SVPN 原教师 | −2.5pp | [−4.8, −0.5] | 4 / 14 | −0.011 m | −1.4pp |
| 0.8 | **PPO** | **+6.8pp** | [+4.0, +9.5] | 30 / 3 | −0.071 m | +3.9pp |
| 0.8 | DAgger1 | +6.8pp | [+4.0, +9.5] | 31 / 4 | −0.072 m | +4.0pp |
| 0.8 | SVPN-HG | +8.5pp | [+5.5, +11.5] | 38 / 4 | −0.085 m | +4.9pp |
| 0.8 | SVPN 原教师 | −1.2pp | [−3.0, +0.5] | 4 / 9 | −0.016 m | −0.8pp |

分 seed：PPO@0.5m = 91.0%（950000）/ 91.5%（1700000）；BC@0.5m =
81.5% / 82.5%；PPO@0.8m = 95.5% / 94.5%；BC@0.8m = 86.5% / 90.0%。

**CUDA 交叉校验**（seed 950000、mixed200、0.5m）：PPO CPU 91.0%/0.543m →
CUDA 91.0%/0.542m；BC CPU 81.5%/0.656m → CUDA 81.5%/0.655m（回合结果完全
一致；minD 1mm 级数值差）。报告统一用 CPU batched。

**答辩口径**：

- PPO 在独立 final seeds @0.5m 达到 **91.3%**，比交付 BC@0.5m（82.0%）
  高 9.3pp（CI [+6.2,+12.5]），并**超过交付 BC@0.8m 的 88.2%**；
  0.8m 也从 88.2% 提升到 95.0%。
- PPO 略低于 HG80 教师 final@0.5m 的 92.8%（−1.5pp，selection 上反超），
  高于 Stage-A DAgger1 的 89.2%（+2.0pp）；因此 PPO 阶段的边际贡献是
  **在 Stage-A 之上 +2.0pp**，而主要增益来自 HG 教师与 Stage-A。
- 贡献拆分（从低到高）：BC 82.0% →（HG80 教师上界 92.8%）→ Stage-A
  DAgger1 89.2% → W5 PPO **91.3%**。不能把 9.3pp 全部归因于 PPO 算法。
- SITL run5 未通过（§8.4），因此部署默认仍为 BC/0.8；PPO/0.5 以显式参数
  启用。

### 7.9 消融与归因结论

**已完成、可写进结论的部分**：

1. **纯 PPO（从原 BC 初始化）是负结果**：Q1–Q4（原教师）best 78%，Q3 早停，Q4 无 best；T1–T4（HG80 教师）best 78/78/81/79%，T3（无 PPO 梯度、纯教师/BC 正则）最高；U1/U2（head-only 高 lr）峰值 77/80% 后退化。`bc_loss` 诊断（HG 教师 ~0.05、各维 MSE 0.10–0.30；每 update 16 步、lr 3e-6–2e-5）解释了为何“旧数据 + 原初始化 + 短程 PPO”无法迁移 HG 教师能力。
2. **HG 教师增益是前提**：原教师 0.5 m 为 81.5%（200 回合）；HG60/65/80 为 89.0/91.0/93.5%，circle 56.7%→76.7/90.0/90.0%，饱和率低、override 下降（§1.5）——这是“专家能力”改进，非 PPO 贡献。
3. **Stage-A（0.5 m 近距专家数据 + BC 预热 + DAgger R1）是主要正向贡献**：原 BC 77.0% → warm **89.0%** → dagger1 **91.0%**（circle 53.3→80.0→90.0%，minD 0.648→0.575→0.558，@0.8 90→94→93）；验证 MSE 0.004316→0.003530；接近 HG80 教师（93.5% 200 回合）。这证明瓶颈在数据/初始化，不在 PPO 优化器。
4. **logprob 修复**是 PPO 可信的前提（P0/P1 冻结 Actor 的伪 KL=0.0051、P2 0.046；修复后 Q warmup KL≈1e-11）。
5. **reward v4.1**：静态重打分证明方向与量级（末端梯度、信用前移、CPA 降权、visible-hit）；W4（reward-only：bc=0、anchor=1.0、close off、GRU mult 0.5）显示 reward/PPO 本身能把 minD 从 0.558 降到 0.550，但 hit 仍 91.0%（未超过 warm），所以 reward 的独立 hit 贡献**未被证明**。
6. **W 阶段（warm-start 之上）**：W5（teacher-refine：pi_weight 0.2、bc 2.0、anchor 0.2、GRU 冻结）在 selection 100 上 93.0%、200 上 94.5%，final 上 91.3%；比 DAgger1 高 +1.5~2.0pp，0.8m 从 95.0% 提到 95.0–96.5%。W1/W2/W3 为 91–92% 或后段退化；W4 reward-only 只改善 minD；GRU 冻结（W3/W5）比全模型（W1/W2）更稳，但差异不大。结论：**在 Stage-A 强 warm-start 上，teacher-heavy PPO 有 +1.5–2pp 的边际收益；纯 reward PPO 的独立收益有限**。

**最终归因表（final 400 mixed @0.5m）**：

| 层级 | 结果 | 增量 |
|---|---:|---:|
| 交付 BC（0.8m 模型） | 82.0% | — |
| + HG80 教师（上界参考，非策略） | 92.8% | +10.8pp |
| + Stage-A warm/DAgger（DAgger1） | 89.2% | +7.3pp（相对 BC） |
| + Stage-B W5 PPO | **91.3%** | **+2.0pp（相对 DAgger1）** |

结论必须保留：“纯 PPO 从原 BC 是负结果；HG 教师增益是前提；Stage-A/DAgger 是最大增益来源；W5 的 teacher-heavy PPO 在 warm-start 上有 +2pp 边际收益；reward v4.1 的独立 hit 贡献未被证明（仅 minD 改善）”。B–G 旧配置未作为最终路线运行，不写成已验证。

### 7.10 训练诊断（EV / KL / 梯度 / 饱和）

**P0–P2 预实验（修复前）**：

| run | `approx_kl` 范围（update） | `clip_frac` 范围 | EV（full）范围 | `log_std_mean` | `recent_mean_return` | 备注 |
|---|---|---:|---:|---:|---:|---|
| P0 | 3.1e-7 – **0.0163**（upd13）；upd3=0.0051 | 0 – 0.149 | 0.33 → 0.78 | −2.125 | 56.5 → −0.8 → 1.9 | warmup 期即出现非零 KL；策略退化+早停 |
| P1 | 3.1e-7 – **0.0076**（upd9）；upd3=0.0051；upd7=0.0069 | 0 – 0.056 | 0.32 → 0.75 | −2.125 | 56.5 → 5.4 | warmup 期 KL 超 target；eval 后期表面改善但受 bug 污染 |
| P2 | 3.1e-7 – **0.0460**（upd3）；upd10=0.0265 | 0 – **0.565**（upd3） | 0.32 → 0.77 | −2.125 | 56.5 → 12.5（upd14） | teacher-only；KL/clip 受饱和动作放大 |

**Q1–Q4（原教师；25 updates）**：

| run | `approx_kl` max | `clip_frac` max | EV(full) max / last | actor grad max（裁剪前） | critic grad max | `log_std_mean` | saturation | recent_hit | recent_return（min–max；last） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q1 | 9.47e-4 | 4.02% | 0.789 / 0.747 | 8.30 | 0.771 | −2.125 | 0.32–0.60% | 59.5–97.4% | 2.60–56.49；11.77 |
| Q2 | 1.26e-3 | 5.83% | 0.767 / 0.727 | 12.01 | 0.837 | −2.125 | 0.35–0.62% | 59.0–97.4% | 1.68–56.49；9.22 |
| Q3 | **2.45e-3** | **14.42%** | 0.780 / 0.667 | 11.61 | 0.897 | −2.125 | 0.33–0.65% | 57.0–97.4% | −2.07–56.49；−2.07 |
| Q4 | 1.32e-3 | 6.40% | 0.834 / 0.799 | 13.26 | 1.09 | −2.400 | 0.30–0.62% | 70.5–100% | 19.79–58.41；25.28 |

**T1–T4 与 U1–U2（HG80 教师；训练日志/metrics）**：

| run | updates | `approx_kl` max | `clip_frac` max | EV(full) max | actor grad max | `train_bc_loss` 范围 | saturation | recent_hit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 | 30（手动停） | 2.77e-3 | 6.10% | 0.777 | 11.89 | 0.041–0.059 | 0.34–0.71% | 57.0–97.4% |
| T2 | 24（早停） | 2.44e-3 | 5.15% | 0.776 | 9.41 | 0.044–0.062 | 0.35–0.71% | 56.0–97.4% |
| T3 | 19 | **5.19e-3** | 12.72% | 0.785 | 1.42 | 0.040–0.054 | 0.30–0.57% | 62.0–97.4% |
| T4 | 30（手动停） | 9.77e-4 | 4.50% | 0.809 | 8.76 | 0.042–0.054 | 0.35–0.65% | 63.5–97.4% |
| U1 | 12（早停） | **1.33e-2** | **25.19%** | 0.791 | 2.28 | 0.046–0.058 | 0.32–0.62% | 62.5–97.4% |
| U2 | 14（手动停） | 3.44e-3 | 7.53% | 0.775 | 9.41 | 0.047–0.054 | 0.30–0.55% | 66.0–97.4% |

- **Q 的裁剪诊断**：Q 中 actor 裁剪前 grad norm 5.7–13.3 vs `max_grad_norm=0.5`，每步都触发裁剪；有效步长约名义 lr 的 4–9%；`log_std` 几乎不变（Q1–Q3 恒 −2.125，Q4 恒 −2.400）。这解释了 25 updates 内策略漂移小、Q1–Q4 的差异主要在噪声范围。
- **T/U 的 bc_loss 诊断**：T 的 `train_bc_loss` ~0.041–0.062，远高于 Q 的 ~0.016–0.020；T3（无 PPO 梯度）actor grad 只有 0–1.4（仅教师/BC 正则），U1 的 1e-4 高 lr 使 KL 达 1.33e-2、clip 25.2%，随后崩溃。T3 的 KL 较高（5.19e-3）是因为 BC 更新本身改变了策略（不是 logprob bug；修复后 warmup 仍是 1e-11）。
- **Stage-A**：`hg_bc_warm`/`hg_bc_dagger1` 的验证 MSE 0.004316→0.003530（各维 [0.0038,0.0043,0.0091,0]→[0.0032,0.0037,0.0072,0]）；闭环 selection 91.0%；DAgger 聚合 1200 集/146,336 transitions。训练诊断细节见 `bc_hg80_warm.log`、`bc_hg80_dagger1.log` 与 `checkpoints/ppo_v5_2/*.metrics.csv`。
- **T 的 recent_hit** 与 Q 一样不可与 selection 混用（随机策略、训练 seed=43）；但 T/U 的 rollout 命中率在训练中从 ~97% 降到 56–68%，与 selection 退化一致。
- `action_saturation_rate` 在 Q/T/U 中约 0.3–0.7%（采样动作 |a|≥0.98 的比例）；不直接反映 raw μ 饱和（后者是 logprob bug 来源）。
- **W 诊断（W5，13 updates，`results/v5_2_ppo/experiments/W5/train_metrics.csv`）**：
  `approx_kl` 0.0032–0.0053（< target_kl 0.01）、`clip_frac` 3.5–7.1%；
  `bc_loss` 0.0482→0.0339 持续下降；EV(full) 0.35→0.81；actor 梯度范数
  1.6–3.6（裁剪到 0.5）；`log_std_mean` 保持 −2.125；action saturation
  1.2–1.4%；rollout `recent_hit` 从 0.976 降至 0.845–0.900（随机策略，
  仅作趋势）；`bc_anchor_loss` ≤1e-4（warm-start 锚定有效）。
- **W1–W4 诊断（摘要）**：W1/W2/W3/W4 均在 upd6–8 达到 best（92/91/92/91%），
  之后 2–4 updates 内 hit 回落至 88–90%；`approx_kl`、`clip_frac` 均在正常
  范围（W4 actor grad 10–22，因 bc=0 仅 anchor/pi，裁剪后仍稳）；W1/W3/W4
  在 upd10 手动停、W2 在 upd10 手动停，best checkpoint 已保存。

### 7.11 失败模式再诊断

对 final 测试 @0.5m 的 400 混合回合逐回合复诊（`results/v5_2_ppo/final/`）：

| 策略 | 失败数/400 | 失败模式构成 | 失败回合 minD 中位 | 失败中 <0.8m / <0.6m | 盲命中（占 hit） |
|---|---:|---|---:|---:|---:|
| **PPO（W5）** | **35** | circle 21 / RW 11 / sin 3 | 0.89 m | 15 / 7 | 8（2.2%） |
| BC-HG DAgger1 | 43 | circle 24 / RW 13 / sin 4 / hover 2 | 0.76 m | 23 / 9 | 9（2.5%） |
| BC（交付） | 72 | circle 45 / RW 20 / sin 7 | 0.97 m | 25 / 14 | 14（4.3%） |
| SVPN-HG80 | 29 | circle 13 / RW 13 / sin 3 | 0.73 m | 16 / 6 | 12（3.2%） |
| SVPN 原教师 | 82 | circle 50 / RW 25 / sin 7 | 0.94 m | 30 / 15 | 10（3.1%） |

要点：

1. **Stage-A/PPO 消除的主要是 circle 与 random_walk 失败**：BC→PPO 的失败数
   72→35（−37），其中 circle 45→21（−24）、RW 20→11（−9）、sin 7→3（−4）。
   失败回合的 minD 中位从 0.97 m 降到 0.89 m，说明“接近但差一点”的失败也
   减少。
2. **circle 仍是最大残差**：PPO 的 35 个失败中 21 个（60%）是 circle；而
   HG80 教师只有 13 个 circle 失败。即 Stage-A/W5 尚未完全搬回 HG80 的
   circle 能力（selection circle 也显示 W5 86.7% < warm 90.0% < HG 90.0%）；
   但 W5 在 RW（11 vs 13）、sin（3 vs 3）、hover（0 vs 0）上不输/略优于
   HG80，因此 mixed 总失败数仍接近教师（35 vs 29）。
3. **盲命中显著下降**：PPO 盲命中 8/400（2.0%），低于 BC 的 14/400（3.5%）；
   即命中更依赖“看得见目标时命中”。剩余 35 个失败中 15 个曾到 <0.8m、
   7 个 <0.6m，0 个 <0.5m（定义上），说明多数失败是“末段丢失/过冲 0.1–0.4m”，
   与 §1.2 的末端 FOV 出框/几何丢失诊断一致。
4. **与 HG80 残差拆分**：HG80 残差 = 29/400（circle 13、RW 13）；PPO 相对
   HG80 多 6 个失败，其中 circle +8、RW −2、hover 0；PPO 的相对短板集中在
   circle，RW 反而略好。

### 7.12 结果小结与答辩口径

**已确认（可写入论文/答辩）**：

1. **任务瓶颈定位**：0.5 m 压缩的主要瓶颈依次是：① 原 SVPN 教师 `navigation_gain` 偏低（提升后教师 0.5 m 从 81.5%→93.5%）；② 0.5 m 近距专家数据/初始化缺失（Stage-A 把 BC/warm-start 从 77%→89%→91%）；③ 末端特征饱和与 yaw plant 限速（§1.2/§9）。**不是 PPO 优化器**。
2. **纯 PPO 负结果**：原教师下 Q1–Q4、HG 教师下 T1–T4/U1–U2，从原始 BC 初始化都不能稳定超过 78–81%，且 0.8 m 有回退/不稳；`bc_loss` 诊断说明 on-policy 状态离 HG 教师太远、短程 PPO/正则迁移不了。该负结果本身是有价值的消融，避免把“教师增益/数据增益”误记为“PPO 收益”。
3. **Stage-A 是主要正向贡献**：HG80 教师在 0.5 m 采集 900+150 集 + 原 BC 初始化 18 epoch BC 预热（89.0%），再 DAgger R1 聚合 1200 集 12 epoch（91.0%，circle 90.0%，@0.8 93.0%），逼近 HG80 教师（93.5%）。这证明“0.5 m 近距专家数据 + 初始化 + DAgger”是 0.8→0.5 m 迁移的关键。
4. **logprob 修复**是 PPO 可信的前提（§4.3）。
5. **reward v4.1** 的静态预算证据（§3.5）成立；W4（reward-only）显示 reward/PPO 能把 minD 从 0.558 降到 0.550，但 hit 未升；其独立 hit 贡献**未被证明**。
6. **最终模型（W5 update6）**：selection 100/200 = 93.0%/94.5%，final 400 @0.5m = **91.3%**（95% CI vs BC +6.2~+12.5pp），@0.8m = **95.0%**；比 DAgger1 高 +2.0pp，略低于 HG80 教师（92.8%）。**PPO 阶段的边际收益是真实的（+2pp），但主要增益来自教师与 Stage-A。**
7. **SITL run5 未通过**（本地最小 0.877m、GPS 1.299m、TRACK_LOST）：训练分布是 Gym HG80 合成检测，无 SITL 标定数据；高增益策略在真实检测噪声/延迟/近距 ROI 退化下于 1.8–2.3m 丢失并过冲。**因此部署默认仍为 BC/0.8，PPO/0.5 以显式参数启用；默认切换前需 SITL 数据/域适应并复跑通过。**

**答辩口径（推荐表述）**：

- “我们在 V5.2 0.8m BC 基础上，设计并验证了一套 **教师引导的 PPO 调优流程**：先通过奖励/失败审计设计 reward v4.1 与训练稳定化，再用高增益 SVPN 教师（HG80）在 0.5m 采集专家 demo 做 BC 预热与 DAgger 初始化（Stage-A），最后以 teacher-heavy PPO（W5：pi_weight 0.2、GRU 冻结、warm-start 锚定）微调（Stage-B）。最终 PPO 在独立 final seeds 上 0.5m 命中 **91.3%**（BC 82.0%，+9.3pp，95% CI [+6.2,+12.5]），0.8m 95.0%（BC 88.2%），**0.5m 命中超过原 0.8m 基线（88.2%）**。”
- “同时我们诚实报告：① 从原 BC 出发的纯 PPO（Q/T/U）是负结果；② 主要增益来自 HG 教师增益与 Stage-A 数据/DAgger，PPO 阶段贡献约 +2pp；③ reward v4.1 的独立 hit 贡献未被证明（仅 minD 改善）；④ SITL run5 未通过（域差距），因此默认部署仍保持 BC/0.8，PPO/0.5 作为候选/显式启用。”

---

## 8. 部署与 SITL

### 8.1 导出与验证链路

```text
PPO trainer best_eval.pt
  └─ validate_checkpoint_contract()        # feature/action/camera/reset/schema + ppo metadata
       └─ python -m guidance_rl.export --config configs/svpn_ttc_v5_2_ppo.yaml \
              --ckpt <best_eval.pt> --out src/uav_rl_guidance/models/ppo_policy_v5_2.onnx
            ├─ ONNX (opset 17, IR 8; obs/h_in → action/h_out; metadata 内嵌)
            ├─ <out>_meta.json sidecar
            └─ scripts/check_v5_2_onnx.py  # metadata + 64 步 PyTorch/ORT parity (atol 2e-5)
                 ├─ uav_rl_guidance C++ loadPolicy() 强制 metadata/张量校验
                 └─ SITL（§8.4）
```

命令与期望输出见 §10.4。关键点：

- **C++ 源码不需要改**：`hit_radius=0.5` 是合法参数（仅校验 `>0`），PPO ONNX 与 BC ONNX 的 metadata/张量契约完全相同；`training_pipeline_version=8` 只被 Python 检查。
- **最终模型候选**：W 系列 best（若 PPO 在 warm-start 上有增益）或 `hg_bc_dagger1`（若 W 无进一步增益，作为 0.5 m BC/DAgger 模型交付）或原 BC（回退）。`scripts/eval_v5_2_ppo_final.sh` 默认 `CKPT_PPO=checkpoints/ppo_policy_v5_2.pt`、`configs/svpn_ttc_v5_2_ppo.yaml`（预计更新为 HG80 gains + 选中 W 超参）；若最终选用 `hg_bc_dagger1`，它也是同一 Actor 契约的 checkpoint（`load_actor_checkpoint` 校验通过、`training_pipeline_version≥7`），按同样流程导出 ONNX/parity/SITL 即可（建议命名 `hg_bc_dagger1.onnx` 或按 lead 最终命名）。
- **导出后必须重跑** `validate_checkpoint_contract`（防止 trainer 改动漏键）、`check_v5_2_onnx.py`（Python parity）、以及 C++ 加载/SITL（覆盖 Python 未显式检查的 metadata 项，如 `gru_hidden`/`camera_frame`/`recurrent_reset_contract_version`）。
- **保留 BC 资产**：新 ONNX 用独立文件名（建议 `ppo_policy_v5_2.onnx`），不覆盖 `bc_policy_v5_2.onnx`/`.pt`；`checkpoints/ppo_v5_2/` 与 `src/uav_rl_guidance/models/` 均保留双模型，便于回退。

### 8.2 `hit_radius=0.5 m` 的语义：Gym vs C++ GPS，以及链路时延

这是部署阶段最容易被误读的一点，必须在答辩/交付中讲清：

| 口径 | 定义 | 数据源 | 含义 |
|---|---|---|---|
| **Gym（本文 §1–§6）** | 任一 5 ms 子步的**线段最小距离** `< hit_radius` | 仿真真值位置 | 物理最近距离；0.5 m 表示拦截机轨迹在 0.5 m 内穿过目标 |
| **C++ 节点（`uav_rl_guidance`）** | 两机 **GPS 距离** `< hit_radius`（`updateStatistics`） | `/px4_1/fmu/out/vehicle_gps_position` 与 `/px4_2/...` 经 LocalCartesian 转换 | 传感器读数；存在 GPS 偏差/链路时延，且只在 `INTERCEPT/TRACK_LOST` 状态统计 |
| **独立 SVPN 节点** | 同 C++ 语义，独立 `hit_radius` 参数（默认 0.8） | GPS | 与 RL 节点互不影响 |

**`hit_radius` 在 C++ 中的精确语义**（`deployment_audit.md` §2.7）：

- **不影响** 26-D 观测、控制器/限幅/速度阻尼、状态机在触发前的行为；**只**在 `updateStatistics()` 里做 `distance < hit_radius_` 判定；
- 触发时：`hit_recorded_=true`、记录命中时间、`state_ = DONE`，随后 `handleDone()` 制动/保持 yaw，停止策略推理；`min_distance_m` **冻结在首次 GPS 读数低于阈值处**（因此 run4 报告 0.717 m 不是真实最近距离）；
- 没有参数回调：`ros2 param set /uav_rl_guidance hit_radius 0.5` **无效**，必须在启动时通过 `params_file`/`params.yaml` 设置；
- 命中后不 reset GRU（但不再推理，无影响）；RL 与 SVPN fallback 共用同一 `hit_radius`；
- 目标 GPS 缺失时永不命中；目标 GPS 过期无新鲜度检查（沿用最后值）。

**run4 的 GPS vs 本地真值交叉复核**（`deployment_audit.md` §5.1，SITL 历史 run）：

| t（wall） | GPS 距离 (m) | 本地位置 p1/p2 (m) | GPS−本地 (m) | 接近速度 (m/s) |
|---|---:|---:|---:|---:|
| …632.125 | 23.179 | 23.114 | +0.065 | 1.04 |
| …634.126 | 18.695 | 18.402 | +0.293 | 2.24 |
| …636.126 | 11.423 | 11.026 | +0.397 | 3.64 |
| …638.125 | 2.074 | 1.544 | +0.530 | 4.68 |
| …638.500（hit） | **0.7166** | **0.242** | +0.475 | — |

- run4 拟合 `GPS − 本地 ≈ 0.096 s × closing_speed + 0.069 m`；run3 约 `0.115 s × closing_speed + 0.170 m`。与约 **0.10–0.15 s 的 GPS/距离链路时延**一致（也可能是 GPS 偏差/本地 EKF 时序差）。
- **关键含义**：run4 的“最小距离 0.717 m”只是节点 GPS 首次低于 0.8 m 的读数；按本地位置真值，BC 实际已飞到约 **0.23 m**。因此“0.5 m 部署”必须区分：
  - **口径 A**：节点日志 `[STATS] event=hit ... hit_radius_m=0.500`（GPS 阈值）；
  - **口径 B**：真实/本地最小距离 ≤ 0.5 m（与 Gym 线段最小距离更接近）。
- 在 ~0.1–0.15 s 时延下：若真实最小距离约 0.5 m，GPS 在最近点可能仍读到 ~0.8 m，命中会**延后到过冲之后**；若真实最小距离 0.5–0.8 m，可能**永不触发** `event=hit`（或已过冲）；只有真实最小明显 <0.5 m 时才会在近点附近触发。**不要把“GPS 未 hit”直接判为策略失败**；run5 必须同时看口径 A/B。
- 安全含义：0.5 m 阈值下的“命中”通常意味着非常近的物理接近/过冲；实飞前必须评估碰撞风险、时延补偿、地理围栏与人工接管（§9）。

### 8.3 C++/配置改动清单与向后兼容

**最小改动（推荐两阶段）**——详见 `deployment_audit.md` §4.4：

| 阶段 | 改动 | 说明 |
|---|---|---|
| **阶段 1：SITL 验证（零源码/配置/install 改动）** | ① 导出 PPO ONNX 到 `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`；② 用 `results/v5_2_ppo/analysis/deploy/templates/hit05_params.yaml` 作 `params_file:=`（仅 `hit_radius: 0.5`）；③ 启动时显式 `policy_enabled:=true fallback_svpn:=false model_path:=.../ppo_policy_v5_2.onnx execution_provider:=cpu require_gpu:=false`；④ 用 `sitl_recorder.py` 记录；⑤ `sitl_analyze.py --hit-radius 0.5` 同时看 GPS 与本地最小距离 | 不改默认行为，BC/0.8 可随时回退；RL 启动必须同时给 `policy_enabled=true` 与 `fallback_svpn=false`（否则静默跑 SVPN） |
| **阶段 2：通过后设为默认** | ① `src/uav_rl_guidance/config/params.yaml`：`hit_radius: 0.8→0.5`，`model_path: "models/bc_policy_v5_2.onnx"→"models/ppo_policy_v5_2.onnx"`（两者必须配套）；② `hit_radius` launch 参数**已加入并重建/同步 install**（本次阶段 1 已用该能力/模板）；③ `./scripts/build_v5_2_ros.sh` 或仅 `colcon build --packages-select uav_rl_guidance` 并同步 `install/`（非 symlink 安装不会自动同步）；④ 同步文档、`checksums.sha256`、模型 README；⑤ 可选取 `export_v5_2_onnx.sh` 的 `CONFIG` 可覆盖 | `install/uav_rl_guidance/share/.../params.yaml` 才是默认 launch 实际读取的副本；只改源码 `params.yaml` 不重建/复制不生效。**本次 run5 未通过，阶段 2 未执行** |

- **Stage-A / W 模型与资产（终稿）**：Stage-A 新数据在 `data/v5_2_hg80_05/`，checkpoint 在 `checkpoints/ppo_v5_2/`（`hg_bc_warm.pt`、`hg_bc_dagger1.pt`）与 `checkpoints/bc_policy_v5_2_hg80_{warm,dagger1}.pt`；原 BC 资产保持不变。最终选定 **W5**：`checkpoints/ppo_policy_v5_2.pt`（`training_pipeline_version=8`）已按 `configs/svpn_ttc_v5_2_ppo.yaml` 导出 ONNX/parity 并尝试 SITL run5；**run5 未通过，因此默认仍为原 BC/0.8**。训练教师=HG80、部署 fallback=原 SVPN 的差异已明确写入 §8.4/§9。
- **HG 教师与部署 fallback（01:45 补充）**：`HG80_*`/`svpn_hg65.yaml` 只改训练配置的 `svpn_ttc.navigation_gain_*`；`uav_rl_guidance` 与 `uav_vision_svpn_ttc` 的 fallback 仍使用**原 SVPN 参数（3.5/2.5/4.5）**。若最终决定把 HG 作为部署 fallback，需要单独修改 C++/params 中的 SVPN 教师增益、重新构建/同步 `install/` 并重跑 SITL；这与“换 PPO ONNX”是两项独立改动。RL 主策略动作由 ONNX 输出，训练教师 gains 不改变 Actor 观测特征公式/动作契约。
- **向后兼容**：保留 `bc_policy_v5_2.onnx`/`.pt` 与 0.8 参数模板；切换默认后，用 `hit_radius:=0.8 model_path:=...bc...`（需加 launch 参数）或 `params_file:=<BC 0.8 params>` 切回；`configs/svpn_ttc_v5_2.yaml` 保持 0.8 不动，PPO 用 `configs/svpn_ttc_v5_2_ppo.yaml`。
- **不要做的**：用 `ros2 param set` 改 `hit_radius`（无效）；只改 `hit_radius` 不改 `model_path`（BC@0.5 会飞得更近、行为未经验证）或只改 `model_path` 不改 `hit_radius`（PPO 在 0.8 m 提前终止，不能证明 0.5 m 能力）；覆盖 BC ONNX；改 `uav_vision_svpn_ttc` 或 C++ 源码（0.5 参数合法）；把训练配置里的 HG 增益当成已同步到部署 fallback（二者独立）。
- **现有测试不会被 0.5 m 破坏**：`test_deployment_contract.py`、`check_v5_contract.py` 不检查 `hit_radius`/`model_path`/`training_pipeline_version`；`scripts/check_v5_2_onnx.py` 默认指向 BC，验证 PPO 需显式传 `--config/--ckpt/--onnx`；`scripts/export_v5_2_onnx.sh` 的 `--config` 当前硬编码 baseline（相机/模型/特征段与 PPO 配置一致，导出结果等价；建议后续加 `CONFIG=${CONFIG:-...}`）。
- **SITL 前置检查**：无残留 PX4/Gazebo/guidance 节点与 swarm 锁；可用内存 ≥~5 GiB（run4 经验：RL 用 CPU ~0.5 ms/步，ARD-MAV 用 CUDA；总内存 15 GiB 在多 pilot 同时跑时紧张）；记录 `gps1/gps2` 以分离 GPS 与本地真值；结束时优雅停止以拿到 `[STATS] event=summary`。

### 8.4 SITL 方案与结果

**历史 SITL（V5.2 BC，0.8 m 阈值）**（`deployment_audit.md` §5.1）：

| 运行 | 制导/模型 | 节点 GPS 命中读数 | 本地位置最小距离 | 结果 |
|---|---|---:|---:|---|
| run1 | B0（未标定） | 未命中 | — | 过冲，min_distance 1.4609 m |
| run2 | SVPN-TTC 独立节点 | 0.6316 m（阈值 0.8） | **0.077 m** | 命中 |
| run3 | BC B2（audit 前二进制） | 0.7182 m（阈值 0.8） | **0.178 m** | 命中 |
| run4 | BC B2（最终二进制 + 最终 ONNX） | **0.7166 m（阈值 0.8）** | **0.229 m** | 命中 |

run4 关键日志证据：`[INFER] submitted=136 completed=136 ... avg=0.514 ms p95=0.957 ms deadline_misses=0`；6511 条 setpoint 全部 `yaw` 有限、`yawspeed=NaN`；`|a_xy|max=4.5`、`|a_z|max=2.0`、`|a|max=4.924`（限幅内）；`[STATS] event=hit gps_distance_m=0.7166 hit_radius_m=0.800`。已知限制：ARD-MAV 近距出现 `ROI homography failed`、`LOCAL/NONE` 等；命中时 `lost=12`；节点未输出 `event=summary`（疑为非 SIGINT 退出）；SITL 是 Gazebo+PX4 仿真，不等价实飞。

**run5（最终模型 PPO ONNX @ hit_radius=0.5 m；2026-12-18 03:37–03:39）**：

**结论：FAIL_POLICY_MISS（未命中）**。完整记录与判定见
`results/v5_2_ppo/sitl_run5_hit05/README.md`、`sitl_analysis.txt`/`.json`。

| 项 | 结果 |
|---|---|
| 模型/参数 | `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`（= `checkpoints/ppo_policy_v5_2.pt`，W5 upd6）；`params_file=.../templates/hit05_params.yaml`（`hit_radius: 0.5`）；`policy_enabled:=true fallback_svpn:=false execution_provider:=cpu require_gpu:=false` |
| 场景 | hover 目标 `(5,5,−10)`；ARD-MAV CUDA；目标正常解锁悬停；ONNX 加载成功，`source=rl_cpu` |
| 推理/控制 | `submitted=206 completed=205 dropped=0 errors=0 reset_discard=1 latency avg=0.485ms p95=0.813ms max=1.079ms control_deadline_misses=0`；setpoint 5950 行，yaw 全有限、yawspeed 全 NaN、`|a_xy|max=4.500`、`|a_z|max=1.997`、`|a|max=4.914` |
| 口径 A（节点 GPS） | **无 `event=hit`**；`summary hit=false min_distance_m=1.2988 hit_time_s=-1.000` |
| 口径 B（本地 p1/p2） | **最小 0.8769 m**（t≈16.87 s，相对 ready）；`<1.5 m` 仅约 0.6 s（16.58–17.18 s）；`<0.8 m` 未达到 |
| 轨迹 | GPS 25.99→18.77→8.91→1.44→**1.299**→3.50→5.53 m；t≈16.3 s（本地≈2.3 m）首次 `valid=false`；t≈16.8 s GPS 1.44 m 时 `lost=12`；t≈20.6 s 进入 `TRACK_LOST`；最终 `detections=468 lost=308` |
| ARD | `LOCAL_MULTI/NONE ×10`、`ROI homography failed ×4`（run4：×8/×4） |
| 判定 | **FAIL_POLICY_MISS**（无 hit 且本地最小 0.877 m > 0.5 m） |

**解释**：① 近距（本地约 1.8–2.3 m）检测丢失是直接触发点，随后 coast/braking 盲飞掠过
目标（本地最小 0.877 m）并分离，未重新捕获；② 策略在 SITL 上横向指令远距即多次
在 ±4.3–4.5 m/s² 间切换，明显比 run4 的 BC 更激进/振荡；③ Stage-A/PPO 训练数据全部
来自 Gym（HG80 教师 + 合成检测噪声），**不含 V5.2 BC 的 SITL 标定数据**；真实检测抖动/
延迟/近距 ROI 退化下高增益策略更容易丢跟踪并过冲；④ 不是环境/契约故障（推理、限幅、
yaw、目标悬停均正常；run4 同环境命中）；⑤ 不是阈值口径问题（本地 0.877 m > 0.5 m）。
训练教师 HG80 与部署 fallback（原 SVPN 3.5/2.5/4.5）仍不同步；本轮 `fallback_svpn=false`，
未触发 fallback。

> 注：SITL 验证的是“ONNX Actor + 部署 fallback + hit_radius=0.5”；训练教师增益与
> Stage-A 数据不改变 ONNX 契约，但决定训练分布。run5 的失败说明 Gym 0.5m 指标不能
> 直接外推到 SITL/实飞，需域适应后复测。
**SITL 判定要点**：① 同时记录 `gps1/gps2` 与本地位置；② 检查 `[INFER]` 无 deadline miss/NaN；③ 检查所有 setpoint `yawspeed=NaN`、`yaw` 有限；④ 看 `[STATS]` 的 `event=hit`、`min_distance_m`、`state=TRACK_LOST` 次数、ARD-MAV 检测质量；⑤ 分析脚本 `results/v5_2_ppo/analysis/deploy/sitl_analyze.py --run-dir ... --hit-radius 0.5`；⑥ 结论必须区分口径 A/B，并说明 SITL ≠ 实飞。

### 8.5 交付与部署建议

1. **默认参数配套与本次决策**：`model_path` 与 `hit_radius` 必须同时切；否则会出现“PPO@0.8 提前终止”或“BC@0.5 未验证”的错配。**本次因 SITL run5 未通过，默认保持 BC/0.8 不变；PPO/0.5 通过 launch 参数 `model_path` + `hit_radius:=0.5` 显式启用**（已加 `hit_radius` launch 参数并重建/同步 install）。待 SITL 域适应通过后再按以下顺序切默认：改 `params.yaml` 两处 → 重建/同步 → SITL 复跑通过 → 更新文档/checksums。
2. **发布前 gate**：代码/配置/install 同步 → `check_v5_contract.py` → `pytest guidance_rl/tests` → checkpoint contract → 导出 ONNX → `check_v5_2_onnx.py` → C++ 加载/隔离 smoke → SITL（run5，标注口径 A/B）→ 文档/checksums。本次已完成除“SITL 通过/默认切换”外的全部 gate；最终报告包含原 BC、`hg_bc_dagger1`、最终 PPO、SVPN 原教师、SVPN-HG80 的 final seeds 结果；`hg_bc_warm` 与完整 Stage-A 数字见 selection/实验文档。SVPN-HG 与部署 fallback 不同步，文档已明确区分，不用 HG 数字代替 fallback。
3. **回退能力**：保留 BC/0.8 资产与启动命令；`fallback_svpn`、watchdog、限幅、PX4 failsafe、人工接管不得关闭。
4. **真实飞行前**：Orin NX 部署、相机内外参标定、时延/温升/长时运行、失效保护与安全审查；当前节点只接受 `roc_fpv_camera_optical` 1080×1440，真机 `hikrobot_camera` 需适配/标定（见 `V5_2_ARCHITECTURE.md` §15）。

---

## 9. 局限与后续工作

### 9.1 算法与任务层

1. **yaw/plant 上限与教师增益（01:58 更新）**：far circle 失败有两个耦合原因：① 目标方位角速度（中位 3.12 rad/s）远高于实际 yaw 速率（~0.2 rad/s），yaw 参考受 `max_yaw_rate=0.8`、一阶滤波与纯追踪限制；② 原教师 PN 导航增益偏低（3.5/2.5/4.5），横向加速度不足以抑制 LOS 角速度。**提高教师 PN 增益（SVPN-HG）非常有效**：0.5 m 200 回合 81.5%→89.0/91.0/**93.5%**（HG60/65/80），circle 56.7%→76.7/90.0/90.0%，sat 2.5–4.4%、override 下降（§1.5）。HG80 仍剩 6.5% mixed/10% circle 失败，需结合 §7.11 失败复诊判断是否来自 yaw 上限、末端特征饱和或检测丢失；若仍有明显 far 失败，再考虑 yaw lead/plant 或特征改造。
2. **末端特征饱和**：`fov_risk`/`bbox_truncated` 在 d<1.5 m 饱和、`log_bbox_area_norm` 在 d<3 m 被 clip 到 +2.0、TTC 在 d<0.6 m 有效率仅 14–18%、bbox 宽被裁到 1080 px。奖励 v4.1 用门控/居中/边缘项绕开一部分，但**观测信息本身缺失**；Stage-A（新数据/BC/DAgger）在现有特征下已达到 91.0%（接近 HG80 93.5%），说明特征不是当前主要瓶颈；若后续要继续压缩/提升，R6（放宽 `log_bbox_area_norm` clip 或增加尺度特征，需改观测契约并重训/重审计 ONNX+C++）是下一优先级。
3. **盲命中与口径**：`hit` 是几何判定，0.8 m 基线有 13.3% 盲命中；v4.1 用 +10 visible-hit 降低盲命中收益，但 `w_visible_hit` 是 post-step 判定，与评估的 pre-step 统计差 2 个回合（BC@0.5 m: 71 vs 73）。HG80 的 blind_share 1.6%、Stage-A dagger1 2.2%，均已低于原 BC 3.9%；盲命中改进空间减小，更本质的是“丢跟踪后仍碰巧穿过”不应被当成跟踪能力。
4. **纯 PPO 的真实定位**：Q1–Q4（原教师）best 78%，T1–T4/U1–U2（HG80 教师，从原 BC 初始化）best 78/78/81/79% 与 77/80%，T3（纯教师/BC 正则，无 PPO 梯度）反而最高 81%；`bc_loss` 对 HG 教师 ~0.05（原教师 ~0.018）、各维 on-policy MSE 0.10–0.30；每 update 仅 16 个梯度步、lr 3e-6–2e-5（U 的 1e-4 也仅约 200 步）；Q/T 的 actor 裁剪前 grad norm 5.7–13.3 远大于 `max_grad_norm=0.5`，有效步长约名义 lr 的 4–9%。结论表述为“**从原 BC 初始化、旧数据出发的纯 PPO/教师正则无法完成 0.8→0.5 m 能力迁移**”；在 Stage-A warm-start 上，W5 teacher-heavy PPO 取得 +2.0pp（final 89.2→91.3%），说明 PPO 可在强初始化上提供边际收益，但仍以教师/数据为主。
5. **统计功效与 selection 过拟合**：selection 100 mixed + 30 circle 的 SE 约 4.2pp / 9pp；Q/T/U 的 1–3pp 差异在噪声内；Stage-A warm→dagger（89→91%）在 100 回合上也仅 +2pp，但 200 回合 +12.5pp（相对 BC）与 final +7.3pp 确认了大幅增益。**selection 200 的 W5 94.5% 在 final 400 上回落至 91.3%（−3.2pp）**，即 selection 乐观偏差约 3pp；final 结果仍显著高于 BC（+9.3pp，CI [+6.2,+12.5]）。HG 教师、Stage-A、W5 均在 selection 700000 上选择，存在 winner's curse；final（950000/1700000）是独立检验。
6. **奖励设计的边界**：terminal-band 势能不是严格 PBRS（可见性 gating + 终端非零边界）；`loss_commit=-25` 是手工调参的强信号，可能对“偶发长丢失但最终命中”的回合过罚（静态重打分中 1 个命中回合被罚 −25）；`distance_progress`/`terminal-band`/CPA 使用仿真真值距离，属于特权塑形。W4（reward-only：bc=0、anchor=1.0、close off）只把 minD 从 0.558 降到 0.550，hit 仍 91.0%；**reward v4.1 的独立 hit 贡献未被证明**，只能表述为“静态预算与机制证据成立，W4 显示 minD 小幅改善；在 W5 中 reward 与 teacher 正则/锚定混合，无法单独归因”。
7. **归因分层（最关键）**：最终 final @0.5m：交付 BC **82.0%** → HG80 教师上界 92.8% → Stage-A DAgger1 **89.2%** → W5 PPO **91.3%**。即：教师增益是前提（+10.8pp 上界），Stage-A/DAgger 提供主要可学习增益（+7.3pp 相对 BC），PPO 阶段 +2.0pp；不能把 9.3pp 全部归因于 PPO 算法。T3（无 PPO 梯度）与 W4（reward-only）是控制组；原教师下 Q1–Q4 负结果保留为消融。
8. **Stage-A 数据与 sim-to-real（SITL run5 已暴露）**：`data/v5_2_hg80_05/` 由 HG80 教师在同一 Gym/相机/动作契约下生成；BC 预热与 DAgger 未包含 V5.2 BC 的 SITL 标定数据。SITL run5 中 PPO 在本地 1.8–2.3m 丢失检测、盲飞掠过 0.877m 后分离（FAIL_POLICY_MISS），而 run4 的 SITL 标定 BC 命中（本地 0.229m）。因此 Gym 0.5m 指标不能直接外推到 SITL；域适应（检测噪声/延迟/相机振动/静止悬停目标/SITL 数据 DAgger）是默认切换前的必需步骤。部署 fallback 默认仍是原 SVPN（未同步 HG）。
9. **随机性/复现**：rollout 采样、GPU 非确定性、评估设备数值差（CPU vs GPU 0.5 m 边界 1 回合翻转）都会影响小样本比较；文档已固定 seed 政策与评估口径，但不同 GPU/驱动/线程数仍可能有极小差异。
10. **已确认与未解决（终稿）**：已确认/可复核：HG 教师能力（0.5m 93.5%、0.8m 96.5%）、纯 PPO 负结果（Q/T/U）、Stage-A（warm 91.0%、dagger1 93.0% selection/89.2% final）、W5 PPO（final 91.3% @0.5m、95.0% @0.8m，+9.3pp vs BC）、logprob 修复、reward v4.1 静态预算与 W4、评估 benchmark、部署审计、SITL run5 失败记录。未解决：SITL/实飞域差距（run5 FAIL）、circle 残差（final 79% vs 教师 83%）、reward 独立贡献、selection 乐观偏差；T1/T4/U2/W1–W4 为手动中止，T2/U1 早停，结果表已注明。

### 9.2 评估与选择层

1. **设备口径**：最终选择与报告统一 CPU batched，但 baseline 诊断 sweep 是 GPU；跨文档比较时必须注明设备。CPU 77.0% vs GPU 76.0% 的 1 回合翻转提醒 0.5m 边界回合对数值实现敏感。最终测试 CUDA 交叉校验（seed 950000、mixed200、0.5m）：PPO CPU 91.0%/0.543m vs CUDA 91.0%/0.542m；BC CPU 81.5%/0.656m vs CUDA 81.5%/0.655m——回合结果完全一致（minD 1mm 级差）。
2. **选择偏差**：`best_eval` 在 selection 上选择，selection 数字有 winner's curse；final seeds 独立。实测 selection 200 → final 400：PPO 94.5%→**91.3%**（−3.2pp）；DAgger1 93.0%→89.2%（−3.8pp）；HG80 93.5%→92.8%（−0.7pp）；BC 80.5%→82.0%（+1.5pp）。这印证了约 3pp 的乐观偏差，故最终以 final 为准。
3. **教师/Stage-A 增益的独立检验已完成**：final seeds 上 SVPN-HG80 @0.5m = 92.8%、DAgger1 = 89.2%、W5 PPO = 91.3%、原 BC = 82.0%、SVPN 原教师 = 79.5%。HG 教师仍是最强 0.5m 上界（比 PPO 高 1.5pp），但 PPO 显著超过 BC 与原教师，且在 selection 200 上曾反超教师（94.5 vs 93.5）；final 上增益保持，未消失。`hg_bc_warm` 未跑 final（只作 Stage-A 中间对照；selection 91.0%）。
4. **`hit_visible_rate` 与 `w_visible_hit` 口径不同**：评估表与 reward 的“visible”定义差 2 个边界回合；结果表需并列或注明，避免误读；Q 系列启动早于字段上线（无该两项），T/U/W/Stage-A/final 有。
5. **最终测试的覆盖与配对**：`eval_v5_2_ppo_final.sh` 覆盖 PPO、原 BC、`bc_hg_dagger1`、SVPN 原教师、SVPN-HG80（`hg_bc_warm` 未进 final，仅 selection）。`scripts/analyze_v5_2_ppo_final.py` 生成 pooled 表与配对 bootstrap CI（`final/analysis.md`）；`compare_v5_2_ppo_eval.py` 可做逐 seed 配对。mode 分布仍为模拟目标；真实机动/风扰/检测退化未覆盖（SITL run5 已显示域差距）。

### 9.3 部署与安全层

1. **Gym loss ≠ C++ GPS**：Gym 是 5 ms 线段最小距离；C++ 是 GPS 距离，存在 ~0.1–0.15 s 时延与 GPS 偏差；0.5 m 阈值下命中判定可能延后/过冲。SITL 必须同时看口径 A/B，必要时做时延补偿或以本地真值评估。
2. **0.5 m 的物理风险**：更小的命中半径意味着更近的物理接近/过冲风险；C++ 命中后进入 DONE 制动，但制动距离/延迟可能已经发生碰撞风险；需要评估安全距离、限速/限接近率、人工接管。
3. **SITL 限制**：Gazebo/PX4 点质量/简化气动、目标悬停场景、ARD-MAV 近距跟踪退化（homography 失败）、节点未输出 summary 等；SITL 通过不等于实飞安全。
4. **最终模型/ONNX/SITL 状态**：最终模型已冻结（W5 upd6）、ONNX 已导出并通过 `check_v5_2_onnx.py` parity（5.96e-07）与 `check_v5_contract.py`；C++ 加载/SITL run5 已执行但**未通过**（FAIL_POLICY_MISS）。因此默认未能切换；若要默认启用 PPO/0.5，需先做 SITL 域适应并复跑通过。
5. **训练教师/数据与部署 fallback 不一致**：Stage-A/W 用 HG80 教师训练，部署 fallback 默认仍为原 SVPN；run5 中 `fallback_svpn=false`，未测试 fallback。异常回退/初始等待期仍是较弱教师（但主策略 ONNX 已由 HG80 蒸馏/Stage-A 训练得到）；若同步 HG fallback，需改 C++/params 并重跑 SITL（§8.3）。训练数据（`data/v5_2_hg80_05/`）为仿真 HG80 教师数据，不等于实飞示范。
6. **安装/配置同步**：`install/` 是副本，params/launch/ONNX 同步与 `checksums.sha256` 更新容易遗漏。本次已同步：PPO ONNX + meta → `install/.../models/`；`hit_radius` launch 参数 → 重建 `uav_rl_guidance`；`configs/svpn_ttc_v5_2_ppo.yaml` 已更新为 W5 配方；默认 `params.yaml` 保持 BC/0.8。交付前已重跑测试/契约并更新 checksums/交付清单。两阶段部署（先覆盖参数验证，再切默认）降低风险。

### 9.4 后续工作优先级（建议）

| 优先级 | 工作 | 目的 |
|---|---|---|
| P0 | **SITL 域适应与复测**：在 SITL 或带检测抖动/延迟/相机振动/悬停静止目标的仿真中采 0.5m 数据，做 1–2 轮 DAgger/PPO；复跑 SITL run6（同时看口径 A/B），确认后再考虑默认切 PPO/0.5 | 解决 run5 暴露的 sim-to-real 差距 |
| P1 | 近距检测/跟踪鲁棒性：分析 ARD `LOCAL_MULTI/NONE` 与 ROI homography 失败；限制近距横向指令变化率/加动作平滑正则；评估 TVA/检测阈值 | 降低 1–2m 处丢检概率 |
| P1 | circle 专项：final 79% vs HG 教师 83%；分析剩余 circle 失败（远距 yaw lead / 末段丢失），评估 HG80 参数（fov throttle 等）与 DAgger R2/更多 0.5m 数据 | 提升非 hover 模式上限 |
| P1 | 归因加强：W4 reward-only 与 W1–W3/W5 消融（已跑）；Stage-A 数据量/DAgger 轮次消融；B–G 旧初始化仅作对照 | 进一步拆分贡献 |
| P2 | R6：放宽 `log_bbox_area_norm` clip / 增加末端尺度特征（需同步 ONNX/C++/数据重采） | 解决末端观测饱和 |
| P2 | 统计加强：更多训练 seed（当前 seed=43）、更多 selection/final seeds；风扰/延迟/检测退化评估 | 结论稳健性 |
| P3 | 0.5m 安全/时延：Gym 时延模型、GPS/本地一致性、接近率限制；实飞前 Orin/相机标定/失效保护 | 实飞安全 |

---

## 10. 复现命令与文件地图

### 10.1 环境与基线诊断

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
export PYTHONPATH=.
# 注意：使用系统 python3（.venv 缺 onnx 且 numpy 2.x）；PPO 训练用 GPU 时确保 CUDA 可用
python3 -c "import torch, onnx, onnxruntime, yaml; print(torch.__version__, torch.cuda.is_available())"

# 基线诊断（可选复现；约 1–2 min；只读）
bash results/v5_2_ppo/analysis/baseline/scripts/run_sweep.sh
python3 results/v5_2_ppo/analysis/baseline/scripts/summarize_sweep.py
bash results/v5_2_ppo/analysis/baseline/scripts/run_traces.sh
PYTHONPATH=. python3 results/v5_2_ppo/analysis/baseline/scripts/analyze_failure_modes.py
PYTHONPATH=. python3 results/v5_2_ppo/analysis/baseline/scripts/diagnose_dropout_cause.py
PYTHONPATH=. python3 results/v5_2_ppo/analysis/baseline/scripts/analyze_reward_budget.py
```

### 10.2 训练（Stage-A BC/DAgger 与 PPO）

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

# ---------------- Stage-A：HG80 教师在 0.5 m 下采数据 + BC 预热 + DAgger R1 ----------------
CONFIG=results/v5_2_ppo/experiments/configs/HG80_base.yaml
# 1) 教师数据（seeds 320000–320899 / 420000–420149；HG80 增益、hit_radius=0.5）
python3 -m guidance_rl.train.collect_bc_data --config "$CONFIG" --episodes 900 --mode mixed \
  --seed 320000 --out data/v5_2_hg80_05/teacher/train
python3 -m guidance_rl.train.collect_bc_data --config "$CONFIG" --episodes 150 --mode mixed \
  --seed 420000 --out data/v5_2_hg80_05/teacher/validation
# 2) BC 预热：原 BC 初始化，18 epochs（external validation = 150 集）
CONFIG="$CONFIG" \
  DATA=data/v5_2_hg80_05/teacher/train/teacher_dataset.npz \
  VAL_DATA=data/v5_2_hg80_05/teacher/validation/teacher_dataset.npz \
  OUT=checkpoints/ppo_v5_2/hg_bc_warm.pt INIT_CKPT=checkpoints/bc_policy_v5_2.pt \
  EPOCHS=18 SEED=5202 ./scripts/train_v5_2_bc.sh
# 3) DAgger R1：学生=hg_bc_warm，β 0.65→0.10，300 集（seeds 520000–520299）
python3 -m guidance_rl.train.collect_dagger_data --config "$CONFIG" \
  --policy-ckpt checkpoints/ppo_v5_2/hg_bc_warm.pt \
  --base-data data/v5_2_hg80_05/teacher/train/teacher_dataset.npz \
  --episodes 300 --seed 520000 --beta-start 0.65 --beta-end 0.10 \
  --out data/v5_2_hg80_05/dagger/round1 --device cuda
# 4) DAgger 后 BC：从 warm 初始化，12 epochs（聚合 1200 集/146,336 transitions）
CONFIG="$CONFIG" \
  DATA=data/v5_2_hg80_05/dagger/round1/teacher_dataset.npz \
  VAL_DATA=data/v5_2_hg80_05/teacher/validation/teacher_dataset.npz \
  OUT=checkpoints/ppo_v5_2/hg_bc_dagger1.pt INIT_CKPT=checkpoints/ppo_v5_2/hg_bc_warm.pt \
  EPOCHS=12 SEED=5202 ./scripts/train_v5_2_bc.sh

# ---------------- 纯 PPO 对照（负结果，§7.4/§7.5）----------------
# 标准入口（配置默认 16×128/1.5M；可通过环境变量覆盖）
# 注意：configs/svpn_ttc_v5_2_ppo.yaml 的 ppo.* 默认值可能随 lead 最终确认更新；
#       以下 Q 命令显式覆盖了 Q 实验使用的超参，保证可复现。
python3 -m guidance_rl.train.train_ppo_v52 \
  --config results/v5_2_ppo/experiments/configs/A_base.yaml \
  --bc-init checkpoints/bc_policy_v5_2.pt \
  --out-dir /tmp/ppo_q/Q1 --logdir /tmp/ppo_q/Q1_tb \
  --total-steps 200000 --num-envs 32 --rollout-steps 256 \
  --eval-every 2 --eval-workers 3 --save-every 2 \
  --lr 3e-6 --bc-reg-coef 0.3 --bc-anchor-coef 0.5 \
  --init-log-std=-1.9,-1.9,-2.1,-2.6 --target-kl 0.002 --clip-eps 0.1 \
  --critic-warmup-updates 4
# Q2: --lr 6e-6；Q3: --lr 1.5e-5；Q4: --lr 3e-6 --init-log-std=-2.2,-2.2,-2.4,-2.8

# T/U 系列（HG80 教师 + PPO，从原 BC 初始化；负结果；见 §7.5）；T1 示例（T2/T3/T4/U1/U2 参数差异见 §7.5）
python3 -m guidance_rl.train.train_ppo_v52 \
  --config results/v5_2_ppo/experiments/configs/HG80_base.yaml \
  --out-dir /tmp/ppo_t/T1 --logdir /tmp/ppo_t/T1_tb \
  --total-steps 300000 --num-envs 32 --rollout-steps 256 \
  --eval-every 3 --eval-workers 3 --save-every 3 \
  --lr 1e-5 --bc-reg-coef 1.0 --bc-reg-decay-steps 600000 \
  --bc-anchor-coef 0.25 --bc-anchor-decay-steps 600000 \
  --close-bc-band-m 1.5 --close-bc-boost 3.0 --close-anchor-scale 0.1 \
  --critic-warmup-updates 4 --init-log-std=-1.9,-1.9,-2.1,-2.6 \
  --target-kl 0.005 --clip-eps 0.15 --gru-lr-mult 1.0
# T2: --lr 2e-5 --bc-reg-coef 2.0 --bc-anchor-coef 0.2 --gru-lr-mult 0.0
# T3: --config HG80_teacher_only.yaml --total-steps 150000 --lr 2e-5 --gru-lr-mult 0.0 \
#     --critic-warmup-updates 2 --close-anchor-scale 0.05
# T4: --lr 3e-6 --bc-reg-coef 2.0 --bc-anchor-coef 0.2 --close-bc-boost 4.0 \
#     --close-anchor-scale 0.05 --target-kl 0.002 --clip-eps 0.1 --gru-lr-mult 1.0
# U1: --config HG80_teacher_only.yaml --total-steps 100000 --lr 1e-4 --gru-lr-mult 0.0 \
#     --critic-warmup-updates 1 --close-anchor-scale 0.05
# U2: --config HG80_base.yaml --total-steps 150000 --lr 5e-5 --gru-lr-mult 0.0 \
#     --bc-anchor-coef 0.1 --critic-warmup-updates 1 --close-anchor-scale 0.05

# ---------------- W1–W5：从 hg_bc_dagger1 warm-start 的 PPO 微调（§7.6）----------------
# W1 示例（其余 run 的参数差异见 §7.6；完整 hparams 在 /tmp/ppo_w/W*/run_meta.json）
python3 -m guidance_rl.train.train_ppo_v52 \
  --config results/v5_2_ppo/experiments/configs/HG80_base.yaml \
  --bc-init checkpoints/ppo_v5_2/hg_bc_dagger1.pt \
  --out-dir /tmp/ppo_w/W1 --logdir /tmp/ppo_w/W1_tb \
  --total-steps 150000 --num-envs 32 --rollout-steps 256 \
  --eval-every 2 --eval-workers 2 --save-every 2 \
  --lr 1e-5 --bc-reg-coef 0.5 --bc-reg-decay-steps 600000 \
  --bc-anchor-coef 0.5 --bc-anchor-decay-steps 600000 \
  --close-bc-band-m 1.5 --close-bc-boost 1.5 --close-anchor-scale 0.5 \
  --critic-warmup-updates 4 --init-log-std=-1.9,-1.9,-2.1,-2.6 \
  --target-kl 0.005 --clip-eps 0.15 --gru-lr-mult 1.0
# W2: --total-steps 200000 --lr 3e-6 --bc-reg-coef 0.5 --bc-anchor-coef 1.0 \
#     --init-log-std=-2.0,-2.0,-2.2,-2.7 --target-kl 0.003 --clip-eps 0.1
# W3: --total-steps 150000 --lr 3e-5 --bc-reg-coef 0.5 --bc-anchor-coef 1.0 \
#     --close-bc-boost 2.0 --critic-warmup-updates 2 --gru-lr-mult 0.0
# W4 (reward-only): --total-steps 150000 --lr 1e-5 --bc-reg-coef 0.0 --bc-anchor-coef 1.0 \
#     --close-bc-band-m 0.0 --close-bc-boost 1.0 --close-anchor-scale 1.0 \
#     --gru-lr-mult 0.5 --init-log-std=-2.0,-2.0,-2.2,-2.7
# W5 (teacher-refine): --total-steps 100000 --lr 3e-5 --pi-weight 0.2 --bc-reg-coef 2.0 \
#     --bc-anchor-coef 0.2 --close-bc-boost 2.0 --close-anchor-scale 0.25 \
#     --critic-warmup-updates 2 --target-kl 0.01 --gru-lr-mult 0.0

# 默认 out-dir 为 checkpoints/ppo_v5_2，正式运行请改为持久化目录

# 或使用包装脚本（config 默认值；可用 EXTRA_ARGS 追加覆盖）
CONFIG=configs/svpn_ttc_v5_2_ppo.yaml OUT_DIR=checkpoints/ppo_v5_2/run \
  STEPS=1500000 ENVS=16 ROLLOUT=128 EVAL_EVERY=25 EVAL_WORKERS=16 \
  EXTRA_ARGS="--lr 3e-6 --critic-warmup-updates 4" ./scripts/train_v5_2_ppo.sh
```

训练产物：`<out-dir>/{bc_baseline.pt,best_eval.pt,last.pt,run_meta.json,train_metrics.csv,eval_metrics.csv}`；TensorBoard `<logdir>`。

### 10.3 评估（selection / final / 多半径）

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
export PYTHONPATH=.
# 快速单块评估（CPU batched；BC 基线）
python3 -m guidance_rl.eval.eval_gym \
  --config configs/svpn_ttc_v5_2_ppo.yaml --policy rl \
  --ckpt checkpoints/bc_policy_v5_2.pt --episodes 100 --mode mixed --seed 700000 \
  --device cpu --batch-size 16 --out /tmp/bc05_mixed.csv

# 多半径 selection 评估（BC/PPO/SVPN；seeds 700000/710000；MIXED=100 PER_MODE=30）
POLICY=bc CKPT=checkpoints/bc_policy_v5_2.pt SEEDS="700000" RADII="0.5 0.6 0.8" \
  MIXED=100 PER_MODE=30 SPLIT=selection OUT_ROOT=results/v5_2_ppo/selection/bc \
  BATCH_SIZE=16 DEVICE=cpu ./scripts/eval_v5_2_ppo.sh

# SVPN-HG 教师对照评估（200 回合扩展块用于教师能力比较；用 HG80/HG65 配置；SVPN 策略直接执行教师动作）
# 注意：HG80 配置只改 svpn_ttc 增益；HIT_RADIUS 仍用 0.5/0.8；SELECTION 块 700000–700199
CONFIG=results/v5_2_ppo/experiments/configs/HG80_base.yaml POLICY=svpn \
  SEEDS="700000" RADII="0.5 0.8" MIXED=200 PER_MODE=30 SPLIT=selection \
  OUT_ROOT=/tmp/sel_hg80 BATCH_SIZE=8 DEVICE=cpu ./scripts/eval_v5_2_ppo.sh

# CPU protocol 4 半径复核（BC/SVPN；100 mixed + per-mode 30；结果目录 results/v5_2_ppo/analysis/cpu_protocol/）
for R in 0.3 0.5 0.6 0.8; do
  POLICY=bc CKPT=checkpoints/bc_policy_v5_2.pt SEEDS="700000" RADII="$R" \
    MIXED=100 PER_MODE=30 SPLIT=selection OUT_ROOT=results/v5_2_ppo/analysis/cpu_protocol \
    BATCH_SIZE=8 DEVICE=cpu ./scripts/eval_v5_2_ppo.sh
done

# 最终测试（模型冻结后；seeds 950000 1700000；mixed 200 + 每模式 100；CPU batched）
# 一键矩阵：PPO（configs/svpn_ttc_v5_2_ppo.yaml）、原 BC、SVPN 原教师、SVPN-HG（同一 seeds）
CKPT_PPO=<final_best_eval.pt> SEEDS="950000 1700000" RADII="0.5 0.6 0.8" \
  MIXED=200 PER_MODE=100 BATCH_SIZE=16 DEVICE=cpu \
  OUT_ROOT=results/v5_2_ppo/final ./scripts/eval_v5_2_ppo_final.sh
# 或单独评估 PPO：
POLICY=ppo CKPT=<final_best_eval.pt> SEEDS="950000 1700000" RADII="0.5 0.6 0.8" \
  MIXED=200 PER_MODE=100 SPLIT=test OUT_ROOT=results/v5_2_ppo/final/ppo \
  BATCH_SIZE=16 DEVICE=cpu ./scripts/eval_v5_2_ppo.sh
python3 scripts/summarize_v5_2_ppo_eval.py results/v5_2_ppo/final --out results/v5_2_ppo/final/summary_tables.md
# 同 seed 配对比较（bootstrap 95% CI、flips）：
python3 scripts/compare_v5_2_ppo_eval.py \
  results/v5_2_ppo/final/ppo_hit05_seed950000 results/v5_2_ppo/final/bc_hit05_seed950000

# Stage-A warm/dagger1 与 SVPN-HG 对照（同一 seeds；按需）：
# POLICY=ppo CKPT=checkpoints/ppo_v5_2/hg_bc_dagger1.pt ...（沿用 eval_v5_2_ppo.sh）
# 交叉校验（GPU 顺序，仅用于对照；不要与 CPU 表混用）
# 将 DEVICE=cuda BATCH_SIZE=1 传入 eval_v5_2_suite.sh 即可
```

### 10.4 导出、契约检查与 SITL

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
export PYTHONPATH=.

# 1) checkpoint 契约校验（导出前必做）
python3 - <<'PY'
import torch
from guidance_rl.models.policy import validate_checkpoint_contract
ckpt = torch.load("<best_eval.pt>", map_location="cpu", weights_only=False)
validate_checkpoint_contract(ckpt)
print("checkpoint contract OK; pipeline=", ckpt.get("training_pipeline_version"),
      "global_step=", ckpt.get("global_step"))
PY

# 2) 导出 PPO ONNX（保留 BC 文件；export 脚本默认 CONFIG 为 baseline，但相机/模型段一致）
CKPT=<best_eval.pt> OUT=src/uav_rl_guidance/models/ppo_policy_v5_2.onnx ./scripts/export_v5_2_onnx.sh
# 或直接：
python3 -m guidance_rl.export --config configs/svpn_ttc_v5_2_ppo.yaml \
  --ckpt <best_eval.pt> --out src/uav_rl_guidance/models/ppo_policy_v5_2.onnx

# 3) ONNX metadata + 64 步 PyTorch/ORT parity
python3 scripts/check_v5_2_onnx.py --config configs/svpn_ttc_v5_2_ppo.yaml \
  --ckpt <best_eval.pt> --onnx src/uav_rl_guidance/models/ppo_policy_v5_2.onnx

# 4) 静态契约与单测
python3 scripts/check_v5_contract.py
python3 -m pytest guidance_rl/tests -q

# 5) C++ 重建/GTest（仅在改 params/launch/源码时需要）
./scripts/build_v5_2_ros.sh
set +u; source /opt/ros/humble/setup.bash; source install/setup.bash; set -u
./build/uav_rl_guidance/test_svpn_ttc_controller

# 6) SITL（按 deployment_audit.md §5.3–§5.4；零改动方式）
#    终端 A: ./run_swarm.sh --headless
#    终端 B: sitl_recorder.py --out-dir /tmp/sitl_record
#    终端 C/D: rl_guidance_v5_2.launch.py policy_enabled:=true fallback_svpn:=false \
#              params_file:=$PWD/results/v5_2_ppo/analysis/deploy/templates/hit05_params.yaml \
#              model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2.onnx \
#              execution_provider:=cpu require_gpu:=false
#    分析: python3 results/v5_2_ppo/analysis/deploy/sitl_analyze.py \
#          --run-dir <results dir> --hit-radius 0.5
```

> 若最终模型来自 HG 教师训练：ONNX 导出命令不变（Actor 契约未变）；部署 fallback 默认仍是原 SVPN 参数。若要把 fallback 同步为 HG，需要另行修改 `uav_rl_guidance`/`uav_vision_svpn_ttc` 的教师增益参数并重跑 SITL，不要只改训练配置（§8.3）。

### 10.5 文件地图

| 路径 | 职责 |
|---|---|
| `guidance_rl/envs/intercept_env.py` | Gym 环境、状态机、观测/动作、reward baseline + v4.1 可选项、`set_hit_radius` |
| `guidance_rl/features.py` | 26-D 特征、动作编解码、`OBS_INDEX` |
| `guidance_rl/svpn_ttc.py` | SVPN-TTC 观测器/控制律（教师、fallback、特征） |
| `guidance_rl/models/policy.py` | RecurrentActor / PrivilegedCritic / ActorCritic、logprob 修复、checkpoint 契约校验 |
| `guidance_rl/train/ppo_v52.py` | RolloutBuffer、GAE、PPO 更新（BC/teacher/anchor、KL、warmup 下的 loss）、三组 Adam（`actor_gru`/`actor_head`/`critic`） |
| `guidance_rl/train/train_ppo_v52.py` | PPO trainer：rollout、close-band 权重、warmup、`--gru-lr-mult` 分层 LR、多半径评估/选择/早停、checkpoint、resume 保留 BC 基线、seed 审计 |
| `guidance_rl/eval/eval_gym.py` | 顺序/并行固定 seed 评估、可见/盲命中字段、`evaluate_policy_batched` |
| `guidance_rl/eval/eval_suite.py` | 多模式测试套件、seed 审计、JSON/CSV |
| `guidance_rl/export.py` | Actor ONNX 导出 + metadata/sidecar + ORT smoke |
| `guidance_rl/config.py` | 配置校验（契约、reward 可选键、seed 区间、gamma 一致等） |
| `configs/svpn_ttc_v5_2.yaml` | V5.2 交付基线配置（0.8 m，baseline reward） |
| `configs/svpn_ttc_v5_2_ppo.yaml` | **最终 PPO 配置**（0.5 m，reward v4.1，HG80 gains 8/6/10，W5 超参：pi 0.2、bc 2.0、anchor 0.2、GRU 冻结、32×256、100k 等） |
| `configs/svpn_ttc_v5_2_hit06.yaml` / `hit03.yaml` | 基线诊断半径配置（0.6/0.3） |
| `results/v5_2_ppo/experiments/configs/{A..H}_*.yaml`、`HG80_base.yaml`、`HG80_teacher_only.yaml` | P/Q 实验、消融与 HG 教师配置 |
| `data/v5_2_hg80_05/` | Stage-A 新数据：HG80 教师、0.5 m；teacher/train（900）、validation（150）、dagger/round1（聚合 1200） |
| `checkpoints/ppo_v5_2/hg_bc_warm.pt`、`hg_bc_dagger1.pt`（+`_last.pt`、`.metrics.csv`）；`checkpoints/bc_policy_v5_2_hg80_{warm,dagger1}.pt`（+`.meta.json`） | Stage-A BC 预热 / DAgger R1 模型（pipeline_version=7，schema 8/feature 5/action 2/reset 2）；W 的初始化 |
| `results/v5_2_ppo/experiments/logs/P0–P3.log`、`Q1–Q4.log`、`T1–T4.log`、`U1–U2.log`、`W1–W5.log`、`bc_hg80_*.log`、`collect_hg80_*.log` | 预实验 / Q / T / U / W / Stage-A BC / 数据采集日志 |
| `results/v5_2_ppo/analysis/baseline/` | 基线诊断（sweep/failure_modes/reward_budget + scripts/data） |
| `results/v5_2_ppo/analysis/deploy/` | 部署审计与 SITL 方案/模板/证据 |
| `results/v5_2_ppo/analysis/eval_batch/` | 批量评估实现、一致性测试与 benchmark |
| `results/v5_2_ppo/analysis/cpu_protocol/` | BC/SVPN 4 半径 CPU batched 复核（`summary_tables.md` + 各块 summary/episodes） |
| `results/v5_2_ppo/experiments/{Q1–Q4,T1–T4,U1–U2,W1–W5,stage_a}/`、`checkpoints/ppo_v5_2/ablations/` | Q/T/U/W 与 Stage-A 产物归档（`best_eval.pt`、`run_meta.json`、`train_metrics.csv`、`eval_metrics.csv`/日志）；`/tmp` 仅训练期临时目录 |
| `results/v5_2_ppo/{selection,final,final_gpu_check,sitl_run5_hit05}/`、`analysis/{teacher_hg80,hgbc_dagger1_selection200,cpu_protocol}/` | 最终 selection 200、final 400、CUDA 复核、SITL run5、HG80/DAgger1 200 回合对照 |
| `scripts/train_v5_2_ppo.sh`、`build_v5_2_hg80_warmstart.sh`、`train_v5_2_bc.sh`、`collect_v5_2_data.sh`、`collect_v5_2_dagger.sh`、`eval_v5_2_ppo.sh`、`eval_v5_2_suite.sh`、`eval_v5_2_ppo_final.sh`、`summarize_v5_2_ppo_eval.py`、`analyze_v5_2_ppo_final.py`、`compare_v5_2_ppo_eval.py` | 训练/Stage-A/数据/评估/最终矩阵/汇总/配对比较入口 |
| `scripts/export_v5_2_onnx.sh`、`check_v5_2_onnx.py`、`check_v5_contract.py` | 导出与契约检查 |
| `guidance_rl/tests/test_ppo_v52.py`、`test_eval_batched.py` | PPO 奖励/契约/logprob/端到端 smoke 与批量评估测试 |
| `checkpoints/bc_policy_v5_2.pt` | V5.2 交付 BC（0.8 m）基线；PPO 初始化与 anchor 来源 |
| `checkpoints/ppo_policy_v5_2.pt`（+`.meta.json`、`ppo_v5_2/W5/`） / `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`（+`_meta.json`，已同步 install） | **最终 PPO 候选**：W5 upd6（step 49,152）；ONNX parity 5.96e-07；SITL run5 未通过，默认仍 BC/0.8 |
| `results/v5_2_ppo/sitl_run5_hit05/` | SITL run5 全套记录 + `README.md` + `sitl_analysis.{txt,json}`（FAIL_POLICY_MISS） |
| `docs/V5_2_ARCHITECTURE.md` | V5.2 系统/基线架构（本文的基线） |

---

## 附录

### 附录 A：超参数对照表

| 超参数 | 初始 config 默认（01:14） | Q1/Q2/Q3 实验 | Q4 实验 | P0 | P1 | P2（H_teacher_only） | P3（中止） |
|---|---:|---:|---:|---:|---:|---:|---:|
| `num_envs × rollout_steps` | 16×128 | 32×256 | 32×256 | 32×256 | 32×256 | 32×256 | 32×256 |
| `total_steps` | 1,500,000 | 200,000 | 200,000 | 120,000 | 120,000 | 120,000 | 120,000 |
| `epochs` / `num_minibatches` | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| `gamma` / `gae_lambda` | 0.995 / 0.95 | 同左 | 同左 | 同左 | 同左 | 同左 | 同左 |
| `clip_eps` | 0.15 | 0.1 | 0.1 | 0.1 | 0.1 | 0.15 | 0.15 |
| `ent_coef` / `vf_coef` | 3e-4 / 0.5 | 同左 | 同左 | 同左 | 同左 | 同左 | 同左 |
| `lr`（Actor） | 3e-5 | 3e-6 / 6e-6 / 1.5e-5 | 3e-6 | 1e-5 | 3e-6 | 3e-5 | 3e-5 |
| `critic_lr` | 1e-3 | 1e-3 | 1e-3 | 1e-3 | 1e-3 | 1e-3 | 1e-3 |
| `max_grad_norm` / critic | 0.5 / 1.0 | 同左 | 同左 | 同左 | 同左 | 同左 | 同左 |
| `target_kl` | 0.005 | 0.002 | 0.002 | 0.003 | 0.002 | 0.01 | 0.005 |
| `log_std_min/max` | -3.0 / -0.7 | 同左 | 同左 | 同左 | 同左 | 同左 | 同左 |
| `init_log_std` | [-1.8,-1.8,-2.0,-2.5] | [-1.9,-1.9,-2.1,-2.6] | [-2.2,-2.2,-2.4,-2.8] | [-1.9,-1.9,-2.1,-2.6] | 同 P0 | [-1.9,-1.9,-2.1,-2.6] | [-1.8,-1.8,-2.0,-2.5] |
| `burn_in_steps` | 1200 | 1200 | 1200 | 1200 | 1200 | 1200 | 1200 |
| `reward_scale` | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| `bc_reg_coef` / decay | 0.1 / 800k | 0.3 / 800k | 0.3 / 800k | 0.3 / 800k | 0.3 / 800k | 1.0 / 800k | 0.1 / 800k |
| `bc_anchor_coef` / decay | 0.25 / 800k | 0.5 / 800k | 0.5 / 800k | 0.5 / 800k | 0.5 / 800k | 0.1 / 800k | 0.25 / 800k |
| `critic_warmup_updates` / epochs | 6 / 8 | 4 / 8 | 4 / 8 | 4 / 8 | 4 / 8 | 2 / 8 | 6 / 8 |
| `close_bc_band_m` / boost / anchor_scale | 1.2 / 2.0 / 0.25 | 同左 | 同左 | 同左 | 同左 | 1.2 / 3.0 / 0.1 | 同 config |
| `pi_weight` | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | **0.0** | 1.0 |
| `eval_every_updates` / `save_every` | 25 / 25 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | 2 / 2 | — |
| `eval_workers` | 16 | 3 | 3 | 3 | 3 | 3 | — |
| `seed` | 43 | 43 | 43 | 43 | 43 | 43 | 43 |
| selection mixed / circle / baseline | 100 / 30 / 100 | 100 / 30 / 100 | 同左 | 100 / 30 / 100 | 同左 | 同左 | 同左 |
| `hit_radius`（训练 / target eval / baseline eval） | 0.5 / 0.5 / 0.8 | 同左 | 同左 | 同左 | 同左 | 同左 | 同左 |
| `gru_lr_mult` | 1.0（config 未写则默认） | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| 训练教师 | 原 SVPN | 原 SVPN | 原 SVPN | 原 SVPN | 原 SVPN | 原 SVPN | 原 SVPN |

> 注：表中“初始 config 默认（01:14）”是 PPO 初始 YAML；Q 实验通过 CLI/A_base 覆盖为表中值。**T/U/W/Stage-A 的配置见下表与 §7.1/§7.5/§7.6**；训练教师 T/U/W/Stage-A 为 SVPN-HG80（gains 8.0/6.0/10.0）。
>
> **当前 `configs/svpn_ttc_v5_2_ppo.yaml` 已更新为最终 W5 配方**：`num_envs=32, rollout_steps=256, total_steps=100000, lr=3e-5, pi_weight=0.2, gru_lr_mult=0.0, bc_reg_coef=2.0/decay600k, bc_anchor_coef=0.2/decay600k, close_bc_band_m=1.5, close_bc_boost=2.0, close_anchor_scale=0.25, critic_warmup_updates=2, target_kl=0.01, clip_eps=0.15, init_log_std=[-1.9,-1.9,-2.1,-2.6], eval_every_updates=2, save_every_updates=2, eval_workers=16, svpn_ttc.navigation_gain_{base,min,max}=8.0/6.0/10.0`；`scripts/train_v5_2_ppo.sh` 默认 `BC_INIT=checkpoints/bc_policy_v5_2_hg80_dagger1.pt`。最终结果见 §7.6–§7.8。

**A.2 Stage-A / T / U / W 关键配置**：

| 组 | 初始化 / 数据 | 教师 | 关键超参 | 预算 |
|---|---|---|---|---|
| T1 | 原 BC / 旧数据 | HG80 | lr 1e-5；gru 1.0；bc 1.0、anchor 0.25；close 1.5/3.0/0.1；warmup4；kl 0.005；clip 0.15 | 300k（upd30 手动停） |
| T2 | 原 BC / 旧数据 | HG80 | lr 2e-5；gru 0.0；bc 2.0、anchor 0.2；close 1.5/3.0/0.1；warmup4；kl 0.005；clip 0.15 | 300k（upd24 早停） |
| T3 | 原 BC / 旧数据 | HG80 | `HG80_teacher_only`：pi 0；lr 2e-5；gru 0.0；bc 2.0、anchor 0.1；close 1.5/3.0/0.05；warmup2；kl 0.01 | 150k（19 upd） |
| T4 | 原 BC / 旧数据 | HG80 | lr 3e-6；gru 1.0；bc 2.0、anchor 0.2；close 1.5/4.0/0.05；warmup4；kl 0.002；clip 0.1 | 300k（upd30 手动停） |
| U1 | 原 BC / 旧数据 | HG80 | `HG80_teacher_only`：pi 0；lr 1e-4；gru 0.0；bc 2.0、anchor 0.1；close 1.5/3.0/0.05；warmup1 | 100k（upd12 早停） |
| U2 | 原 BC / 旧数据 | HG80 | lr 5e-5；gru 0.0；pi 1；bc 2.0、anchor 0.1；close 1.5/3.0/0.05；warmup1 | 150k（upd14 手动停） |
| Stage-A warm | 原 BC / HG80 0.5 m train 900 | HG80（数据） | BC：18 epochs、batch 128、seq 64、FOV 0.75/0.7、TTC 0.5/0.15、mode_balance | 18 epochs |
| Stage-A dagger1 | `hg_bc_warm` / DAgger 聚合 1200 | HG80（数据） | BC：12 epochs；DAgger β 0.65→0.10、300 集、seed 520000 | 12 epochs |
| W1 | `hg_bc_dagger1` / 旧+新 | HG80 | lr 1e-5；gru 1.0；bc 0.5、anchor 0.5；close 1.5/1.5/0.5；warmup4；kl 0.005；clip 0.15 | 150k |
| W2 | 同上 | HG80 | lr 3e-6；gru 1.0；bc 0.5、anchor 1.0；close 1.5/1.5/0.5；warmup4；kl 0.003；clip 0.1；init [-2.0,-2.0,-2.2,-2.7] | 200k |
| W3 | 同上 | HG80 | lr 3e-5；gru 0.0；bc 0.5、anchor 1.0；close 1.5/2.0/0.5；warmup2；kl 0.005；clip 0.15 | 150k |
| W4 | 同上 | HG80 | reward-only：lr 1e-5；gru 0.5；bc 0；anchor 1.0；close 关闭；warmup4；kl 0.005；clip 0.15 | 150k |
| W5 | 同上 | HG80 | teacher-refine：lr 3e-5；gru 0.0；pi 0.2；bc 2.0、anchor 0.2；close 1.5/2.0/0.25；warmup2；kl 0.01 | 100k |

### 附录 B：Reward v4.1 完整键值（`configs/svpn_ttc_v5_2_ppo.yaml::env.reward`）

```yaml
hit_radius: 0.5
reward:
  w_close: 0.35
  distance_scale_m: 2.0
  w_cpa: 0.5
  cpa_horizon_s: 3.0
  cpa_scale_m: 5.0
  cpa_clip_m: 30.0
  potential_gamma: 0.995
  hit_bonus: 50.0
  w_fov: 0.2                       # 仅当 w_fov_cx/cy 缺省时回退
  w_fov_risk: 0.2
  invalid_penalty: 0.05
  w_truncated: 0.15
  w_smooth: 0.05
  w_ttc_progress: 0.02
  ttc_rate_clip: 2.0
  time_penalty: 0.01
  fov_lost_penalty: 20.0
  timeout_penalty: 10.0
  ground_penalty: 20.0
  w_close_terminal: 15.0
  terminal_band_m: 1.5
  fov_risk_gate_min_dist_m: 1.5
  fov_risk_gate_max_dist_m: 2.5
  w_fov_risk_guard: 0.0            # 预留，未启用
  fov_risk_guard_threshold: 0.7
  truncated_gate_min_dist_m: 1.5
  truncated_gate_max_dist_m: 2.5
  loss_entry_penalty: 0.0          # 预留，未启用
  w_hit_quality: 0.0               # 预留，未启用
  loss_commit_steps: 10
  loss_commit_penalty: 25.0
  w_fov_cx: 0.6
  w_fov_cy: 0.05
  w_fov_edge: 0.3
  fov_edge_threshold: 0.7
  terminal_close_power: 2.0
  terminal_close_requires_valid: true
  w_visible_hit: 10.0
```

对照基线 `configs/svpn_ttc_v5_2.yaml::env.reward`（`w_cpa=1.0`、`w_fov=0.1`、`invalid_penalty=0.2`；`hit_radius=0.8`；无上述 v4.1 新键）。`configs/svpn_ttc_v5_2_ppo.yaml` 还带 `ppo` 段（超参见附录 A）与 `baseline_hit_radius: 0.8`、`eval_seed: 700000`、`eval_circle_seed: 710000`、`baseline_eval_episodes: 100`、`eval_workers: 16`、`pi_weight: 1.0`。

**HG 教师配置不修改 reward**：`HG80_base.yaml` 与 `A_base.yaml` 的差异仅在 `svpn_ttc.navigation_gain_base/min/max = 8.0/6.0/10.0`（其余 reward 与 PPO 段相同）；`HG80_teacher_only.yaml` 相对 `HG80_base` 另设 `pi_weight=0`、`bc_reg_coef=2.0`、`anchor=0.1`、`warmup=2`、`target_kl=0.01`、`close 1.5/3.0/0.05`、`gru_lr_mult=0.0`。Stage-A 数据由 `HG80_base.yaml` 的教师（gains 8/6/10，hit_radius 0.5）采集，BC/DAgger 训练不改变 reward 定义。当前 `configs/svpn_ttc_v5_2_ppo.yaml` 仍是初始默认（未更新为最终超参）；最终配置以 lead 更新为准。

### 附录 C：Checkpoint / ONNX metadata 摘要

| 键/字段 | BC checkpoint | PPO checkpoint | ONNX metadata |
|---|---|---|---|
| `feature_version` | 5 | 5 | 5 |
| `feature_names` | 26-D 列表 | 26-D 列表 | 不写入 ONNX（sidecar 有） |
| `action_contract_version` / `action_contract` | 2 / `ned_acceleration_plus_relative_yaw_reference` | 同左 | 同左 |
| `yaw_delta_max_rad` | π | π | π |
| `dataset_schema_version` | 8 | 8 | 8 |
| `recurrent_reset_contract_version` | 2 | 2 | 2 |
| `camera_frame` / `camera_signature` / `camera_to_body` | 正立契约 | 同左 | 同左 |
| `training_pipeline_version` | 7 | **8** | 8 |
| `obs_dim/act_dim/gru_hidden` | 26/4/128 | 26/4/128 | 26/4/128 |
| 模型权重键 | `actor.*`（或 `model` 中 actor） | `model.actor.*` + `model.critic.*` + 可选 `anchor_actor` | 仅 Actor（`ActorStep`） |
| 其他 | BC 训练/验证 seed、val loss、eval summary | PPO hparams、optimizer、best_score/eval_history、bc_baseline_summary、selection seed、stopped flags | `source_checkpoint`、`evaluation_summary` 等（sidecar） |
| Stage-A checkpoint | `checkpoints/ppo_v5_2/hg_bc_{warm,dagger1}.pt`：`actor` 键，`training_pipeline_version=7`、schema 8、feature 5、action 2、reset 2、camera 正立 | — | 与 BC 相同 Actor 导出；导出前先跑 `validate_checkpoint_contract`/`export.py`（要求 pipeline≥7） |

### 附录 D：静态重打分 / 饱和 logprob 复算片段

**D.1 reward v4.1 静态重打分（伪代码，见 §3.5）**

```python
# 读取 results/v5_2_ppo/analysis/baseline/data/traces/bc_hit05_mixed_seed700000/steps.csv
# 对每个 episode（按 step 排序），prev_phi = 15*clip((1.5 - dist_pre0)/1.0, 0, 1)**2
for row in episode:
    d_pre, d = row.dist_pre, row.dist_post
    valid = row.valid_post == 1
    hit = (row.terminated == 1 and row.outcome == 'hit')
    phi = 15 * clip((1.5 - d) / 1.0, 0, 1) ** 2
    band = 0.995 * phi - prev_phi
    if not valid and not hit: band = 0.0          # 可见性 gating
    prev_phi = phi                                 # 状态始终更新
    r = 0.35 * (d_pre - d) / 2.0 + band + 0.5 * row.r_cpa_progress \
        + row.r_time_penalty + row.r_action_smoothness + row.r_ttc_progress
    if valid:
        cx, cy = row.cx_norm_post, row.cy_norm_post
        r += -0.6 * cx**2 - 0.05 * cy**2
        r += -0.3 * (max(0, abs(cx) - 0.7)**2 + max(0, abs(cy) - 0.7)**2)
        g = clip((d - 1.5) / 1.0, 0, 1)
        r += g * (-0.2 * clip(row.fov_risk_post, 0, 1)**2)
        r += g * (-0.15) if row.bbox_truncated_post == 1 else 0.0
    else:
        r += -0.05
    if row.lost_count_post == 10: r += -25.0
    if hit: r += 50.0 + (10.0 if valid else 0.0)
    if row.outcome == 'fov_lost' and last: r += -20.0
    if row.outcome == 'ground' and last: r += -20.0
    if row.outcome == 'timeout' and last: r += -10.0
# 旧奖励分项重建的回合和 == trace 的 reward（校验误差 0.0）；v4.1 汇总见 §3.5
```

**D.2 饱和动作 logprob 一致性（CPU，约 1 s；对应 §4.3 合成复现）**

```python
import torch
from guidance_rl.models.policy import RecurrentActor, _atanh
torch.manual_seed(0)
act = RecurrentActor(26, 4, 128, 64, -1.9)
with torch.no_grad():
    # 强制 a_D raw μ≈+8（BC 在某些状态可达 +6…+9）；测试里常用 +9
    act.head[-1].weight.zero_(); act.head[-1].bias.copy_(torch.tensor([0.0, 0.0, 8.0, 0.0]))
    act.log_std.copy_(torch.tensor([-1.9, -1.9, -2.1, -2.6]))
obs = torch.randn(8, 32, 26); h = torch.zeros(1, 32, 128)
# 修复后的 sample_step：逐帧采样
acts, lps = [], []
with torch.no_grad():
    for t in range(8):
        a, lp, h = act.sample_step(obs[t], h, -3.0, -0.7)
        acts.append(a); lps.append(lp)
    acts = torch.stack(acts); lps = torch.stack(lps)            # [T,N,4], [T,N]
    # 回放 evaluate_actions（burn-in 用同一初始 hidden；8 步逐帧与序列前向在本测试中一致）
    lp_replay, _, _ = act.evaluate_actions(
        obs.transpose(0, 1), acts.transpose(0, 1), torch.zeros(32, 8),
        torch.zeros(1, 32, 128), -3.0, -0.7)
print("fixed max |sample - replay |:", (lps - lp_replay.T).abs().max().item())  # 0.0
print("clamped fraction:", (acts.abs() >= 1 - 1e-6).float().mean().item())      # 0.25
# 旧逻辑对照（同一 raw/σ，用原始 z 记 logprob、回放 atanh）：
raw, h2 = [], torch.zeros(1, 32, 128)
with torch.no_grad():
    for t in range(8):
        r, h2 = act.forward_raw(obs[t].unsqueeze(1), h2); raw.append(r[:, 0])
raw = torch.stack(raw); dist = torch.distributions.Normal(raw, act.log_std.clamp(-3, -0.7).exp())
z = dist.rsample(); a = torch.tanh(z)
old_lp = (dist.log_prob(z) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1)
new_lp = (dist.log_prob(_atanh(a)) - torch.log(1 - a.pow(2) + 1e-6)).sum(-1)
print("old-logic max |sample - replay |:", (old_lp - new_lp).abs().max().item())  # ~18.9（本设定；更小 σ/更饱和可更大）
```

### 附录 E：术语表

| 术语 | 解释 |
|---|---|
| BC / DAgger | 行为克隆 / 数据集聚合；V5.2 基线为 BC（教师数据 1800 集 + 2 轮标定 warm-start） |
| SVPN-TTC | 解析制导教师/回退：LOS 观测 + 光学 TTC + FOV 风险；输出 NED 加速度与 yaw 参考 |
| PPO | Proximal Policy Optimization；本文为 recurrent（GRU）PPO，带 BC anchor 与 teacher 正则 |
| GAE | Generalized Advantage Estimation；\(\gamma=0.995,\lambda=0.95\) |
| PBRS | Potential-Based Reward Shaping；本文的 terminal-band 项为 PBRS 形式 + 可见性 gating |
| `terminal-band` | 1.5 m → 0.5 m 的末端势能带；\(\Phi_T(d)=15\cdot\operatorname{clip}(1.5-d,0,1)^2\) |
| `loss_commit` | 连续无效第 10 帧的一次性 −25 惩罚（替代 210 帧逐帧重罚） |
| `bbox_edge` | `abs(cx), abs(cy) > 0.7` 后的二次边缘惩罚 |
| `close band` | Q：1.2 m、boost 2.0、anchor 0.25；T/U：1.5 m、boost 3–4、anchor 0.05–0.1；W：1.5 m、boost 1.5–2.0、anchor 0.25–0.5（W4 关闭） |
| `anchor_actor` | 冻结的 BC Actor 副本，作为 MSE 正则目标 |
| `policy_mask` / `teacher_mask` / `anchor_mask` | 决策可见性掩码 / 教师 BC 权重 / anchor 权重（后两者含 close-band 加权） |
| burn-in | 用当前 Actor 从历史重放 GRU 隐状态；最多 1200 步，覆盖整集 |
| post-step KL | 优化器 step 后、用更新后 Actor + 新 hidden 重算的 approx_kl；用于 target_kl 早停 |
| EV | Explained Variance，\(1-\mathrm{Var}(R-V)/\mathrm{Var}(R)\) |
| `hit_radius` | Gym：5 ms 线段最小距离；C++：GPS 距离（§8.2） |
| blind / visible hit | 命中前是否已丢失（pre-step 口径）；reward `w_visible_hit` 用 post-step 口径（§6.2） |
| selection / final seeds | 700000/710000 系列（选择）vs 950000/1700000（最终测试，不参与选择） |
| `best_eval.pt` / `bc_baseline.pt` / `last.pt` | 选中的最优 / BC 基线 / 最新 checkpoint |
| `hit_visible_rate` / `blind_hit_rate` / `blind_hit_share` | 可见命中率 / 盲命中率（均占全部回合）/ 盲命中占命中比（pre-step 口径；01:26 后评估包含） |
| `SVPN-HG` / `HG60` / `HG65` / `HG80` | 高导航增益的 SVPN 教师变体：`navigation_gain` gains 分别约 6.0/4.5/8.0、6.5/5.0/8.5、8.0/6.0/10.0；训练用专家，部署 fallback 默认仍为原参数（§1.5、§8.3） |
| `navigation_gain` | SVPN 教师 PN 项 `a_pn = n_gain · v_closing · (ω×f)_⊥` 的增益；只影响教师加速度，不影响 yaw 参考公式与 Actor 观测特征 |
| `gru_lr_mult` | Actor GRU 编码器学习率相对 head 的倍率（`--gru-lr-mult`）；0 冻结 GRU、仅训 head；`run_meta` 记录 |
| `T1–T4` | HG80 教师 + reward v4.1 + BC anchor + PPO 的 4 个实验（从原 BC、旧数据）；best 78/78/81/79%，T3（纯教师/BC 正则、无 PPO 梯度）最高；负结果（§7.5） |
| `U1–U2` | HG80、head-only（`gru_lr_mult=0`）、高 lr（1e-4/5e-5）；峰值 77/80% 后退化（§7.5） |
| `Stage-A` | HG80 0.5 m 数据 + BC 预热 + DAgger R1：`hg_bc_warm` 89.0% → `hg_bc_dagger1` 91.0%（§7.1） |
| `hg_bc_warm` / `hg_bc_dagger1` | Stage-A 的 BC 预热 / DAgger 后模型（`checkpoints/ppo_v5_2/`）；后者是 W 系列初始化与 anchor |
| `W1–W5` | 从 `hg_bc_dagger1` 的 PPO/reward 微调（W4 reward-only、W5 teacher-refine）；W5 选中：selection 100/200 = 93.0%/94.5%，final 400 @0.5m=91.3%、@0.8m=95.0%（§7.6–§7.8） |
| `200 回合扩展块` | selection seeds 700000–700199，用于教师能力对比与 P1 复评；与 100 回合选模块不同，不作为最终选择分数 |
| SITL | Software-in-the-loop（Gazebo + PX4）；不等价实飞。run5（PPO@0.5m）为 FAIL_POLICY_MISS：本地最小 0.877m、GPS 1.299m、TRACK_LOST（§8.4） |

### 附录 F：引用文件清单

**源码/配置**：`guidance_rl/envs/intercept_env.py`、`guidance_rl/features.py`、`guidance_rl/svpn_ttc.py`、`guidance_rl/models/policy.py`、`guidance_rl/train/ppo_v52.py`、`guidance_rl/train/train_ppo_v52.py`、`guidance_rl/eval/eval_gym.py`、`guidance_rl/eval/eval_suite.py`、`guidance_rl/config.py`、`guidance_rl/export.py`、`configs/svpn_ttc_v5_2.yaml`、`configs/svpn_ttc_v5_2_ppo.yaml`、`configs/svpn_ttc_v5_2_hit06.yaml`、`configs/svpn_ttc_v5_2_hit03.yaml`。

**测试/脚本**：`guidance_rl/tests/test_ppo_v52.py`、`guidance_rl/tests/test_eval_batched.py`、`guidance_rl/tests/test_deployment_contract.py`、`scripts/train_v5_2_ppo.sh`、`scripts/train_v5_2_bc.sh`、`scripts/collect_v5_2_data.sh`、`scripts/collect_v5_2_dagger.sh`、`scripts/eval_v5_2_ppo.sh`、`scripts/eval_v5_2_suite.sh`、`scripts/eval_v5_2_ppo_final.sh`、`scripts/summarize_v5_2_ppo_eval.py`、`scripts/compare_v5_2_ppo_eval.py`、`scripts/export_v5_2_onnx.sh`、`scripts/check_v5_2_onnx.py`、`scripts/check_v5_contract.py`。

**Stage-A 数据与模型**：`data/v5_2_hg80_05/teacher/{train,validation}/teacher_dataset.npz`、`data/v5_2_hg80_05/dagger/round1/teacher_dataset.npz`；`checkpoints/ppo_v5_2/hg_bc_warm.pt`、`hg_bc_dagger1.pt`（+`_last.pt`、`.metrics.csv`）、`checkpoints/bc_policy_v5_2_hg80_{warm,dagger1}.pt`（+`.meta.json`）；日志 `results/v5_2_ppo/experiments/stage_a/` 与 `logs/bc_hg80_*.log`、`logs/collect_hg80_*.log`；200 回合 selection 对照 `results/v5_2_ppo/selection/`、`results/v5_2_ppo/analysis/hgbc_dagger1_selection200/`。

**基线诊断**：`results/v5_2_ppo/analysis/baseline/README.md`、`baseline_radius_sweep.md`、`failure_modes.md`、`reward_budget.md`、`baseline_radius_sweep.csv`、`data/traces/`、`data/failure/`、`data/reward/`、`scripts/`。

**部署审计**：`results/v5_2_ppo/analysis/deploy/deployment_audit.md`、`templates/hit05_params.yaml`、`templates/hit05_svpn_params.yaml`、`templates/sitl_recorder.py`、`sitl_analyze.py`、`evidence/`。

**CPU 协议复核**：`results/v5_2_ppo/analysis/cpu_protocol/summary_tables.md`、`bc_hit*/svpn_hit*/{summary.json,episodes.csv}`。

**HG 教师评估**：`results/v5_2_ppo/analysis/teacher_hg80/summary_tables.md`、`teacher_hg80_sweep.log`、`svpn_hit05|06|08_seed700000/{summary.json,episodes.csv}`（HG80，200 mixed + per-mode 30，CPU batched=8）；最终 `results/v5_2_ppo/final/svpn_hg_*`（final seeds）；selection 对照 `results/v5_2_ppo/selection/svpn_hg_*`；增益扫描脚本 `scripts` 与 `results/v5_2_ppo/analysis/teacher_hg80/`（HG60/65 为早期 `/tmp` 扫描，结论已在 §1.5/§5 记录）。

**评估加速**：`results/v5_2_ppo/analysis/eval_batch/benchmark.md`、`benchmark_cpu_base*.json`、`benchmark_gpu_base*.json`、`device_parity_100eps.txt`、`baseline_sequential_snapshot.json`、`scripts/`。

**实验记录**：`results/v5_2_ppo/experiments/configs/{A..H}_*.yaml`、`HG80_base.yaml`、`HG80_teacher_only.yaml`；`results/v5_2_ppo/experiments/logs/{P0–P3,Q1–Q4,T1–T4,U1–U2,W1–W5}.log`、`bc_hg80_*.log`、`collect_hg80_*.log`；归档目录 `results/v5_2_ppo/experiments/{Q1–Q4,T1–T4,U1–U2,W1–W5,stage_a}/`（`best_eval.pt`、`run_meta.json`、`train_metrics.csv`、`eval_metrics.csv`、日志）；消融 checkpoint `checkpoints/ppo_v5_2/ablations/W1–W4_best.pt`。

**V5.2 基线文档**：`docs/V5_2_ARCHITECTURE.md`、`docs/V5_2_TRAINING.md`、`docs/V5_2_VALIDATION.md`、`docs/V5_2_DEPLOYMENT.md`。

**最终产物**：`checkpoints/ppo_policy_v5_2.pt`（+`.meta.json`）、`src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`（+`_meta.json`，已同步 install）、`configs/svpn_ttc_v5_2_ppo.yaml`；`results/v5_2_ppo/{selection,final,final_gpu_check,sitl_run5_hit05}/`；`results/v5_2_ppo/experiments/{Q1–Q4,T1–T4,U1–U2,W1–W5,stage_a}/`；`checkpoints/ppo_v5_2/{W5,ablations,stage_a}`；`docs/V5_2_PPO_ARCHITECTURE.md`、`docs/V5_2_PPO_EXPERIMENTS.md`、`results/v5_2_ppo/README.md`。
