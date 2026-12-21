# FPV-Intercept V5.2 PPO 实验记录（0.8 m BC → 0.5 m）

> 说明：文中的 `data/`、`results/`、`checkpoints/ppo_v5_2/` 等路径为 V5.2 实验与
> 证据位置；主仓库当前未纳入这些大体积过程产物，可按文档命令重新生成，或从
> `../FPV-Intercept-V5.2/` 工作区复制。

> **2026-12-21 部署参数更新**：主工作区部署 fallback 的 SVPN-TTC 导航增益已同步为
> HG80（8.0/6.0/10.0）；本文历史训练/评估配置与数字仍基于原 fallback 3.5/2.5/4.5，
> HG80 fallback 尚未单独 SITL 复测。
>
> 配套主文档：[V5.2 PPO 架构与逻辑](V5_2_PPO_ARCHITECTURE.md)。
> 本文件记录实验矩阵、每轮结果、失败/负结果与最终选择；所有数字均来自
> `results/v5_2_ppo/` 与 `checkpoints/ppo_v5_2/` 下的真实产物，未使用最终测试
> seeds 做模型选择。

> **迭代 2（2026-12-20）**：新增 DR Stage-A + PPO-DR 实验，见
> [V5_2_PPO_SITL_ITERATION.md](V5_2_PPO_SITL_ITERATION.md) 与
> [V5_2_PPO_DR_VS_W5.md](V5_2_PPO_DR_VS_W5.md)；本文记录迭代 1（W5）历史。
>
> **状态**：已冻结（2026-12-18）。最终模型 `checkpoints/ppo_policy_v5_2.pt`
> （W5 update6），最终测试 400 混合回合 @0.5m = **91.3%**（vs BC 82.0%），
> SITL run5 = FAIL_POLICY_MISS（本地最小 0.877 m，详见 §11）。

---

## 1. 评估协议与口径

- **选择集（selection）**：seed `700000` 起；训练期选择用 mixed 100
  （`700000–700099`）+ dedicated circle 30（`710000–710029`）+ baseline@0.8m
  mixed 100；最终候选复评扩张到 mixed 200（`700000–700199`）+ circle 30 +
  per-mode 30，以降低 100 回合的小样本噪声（≥5pp 提升才超出 ~4.2pp 的 1σ
  选择噪声）。
- **最终测试（final）**：seed `950000` 与 `1700000`，mixed 200 + 每模式
  100；在模型冻结后运行，未参与任何选择。
- **设备口径**：最终比较统一使用 **CPU 多进程 batched 评估**（每 env
  batch=1 精确前向，与 CPU 顺序评估逐位一致；见
  `results/v5_2_ppo/analysis/eval_batch/benchmark.md`）。CPU 与 GPU 顺序评估
  存在数值敏感性：BC@0.5m mixed100 CPU=77.0%、GPU=76.0%（仅 1 回合边界翻转；
  0.8m 均 90.0%）。基线诊断报告（`analysis/baseline/`）为 GPU 口径；本文与
  最终报告在引用处标注设备。
- **命中/盲命中口径**：`hit` 为 Gym 线段最小距离 < `hit_radius`（与最终距离
  无关）；`hit_visible_rate` 为“命中且最后一步 pre-step 观测有效”，
  `blind_hit_rate` 为“命中但最后一步 pre-step 已丢失”（与基线审计一致）。
  注：环境奖励 `w_visible_hit` 使用 hit 后 post-step 检测有效口径，与 pre-step
  口径在 BC@0.5m 上相差 2 个边界回合，主文档 §3.2/§6.2 已说明。
- **BC 200 回合 selection 参考值（CPU）**：0.5m hit **80.5%**、FOV lost 19.5%、
  visible 83.8%、mean min_dist 0.632 m；0.8m hit **89.5%**。
- **原始 SVPN-TTC 200 回合 selection（CPU）**：0.5m hit **81.5%**、visible
  84.5%、mean min_dist 0.609 m；0.8m hit 89.5%。

---

## 2. 基线诊断摘要（详细见 `results/v5_2_ppo/analysis/baseline/`）

BC 0.5m mixed 100（GPU 口径；CPU 为 77%）：

| 指标 | BC 0.5m | SVPN 0.5m | 说明 |
|---|---:|---:|---|
| hit | 76.0% | 81.0% | CPU 口径 BC=77.0% |
| FOV lost | 24.0% | 19.0% | 所有失败均为 FOV lost（ground/timeout=0） |
| mean min_dist | 0.648 m | 0.623 m | 失败回合多数 min_dist 0.6–1.6 m |
| 0.8m hit | 90.0% | 89.0% | 其中 BC 盲命中 12/90（13.3%） |
| 0.3m hit | 63.0% | 60.0% | |

关键诊断：

1. **circle 是瓶颈**：BC 0.5m mixed 中 circle 失败 17/31；dedicated circle
   30 为 BC 53.3% vs SVPN 56.7%。
2. **失败是几何 FOV 出框而非 miss 噪声**：71% 水平出框、25% 垂直、4%
   目标到相机后方、0% 随机 miss；丢失帧目标方位角速率中位 3.12 rad/s，而
   实际 yaw rate 仅 ~0.20 rad/s（上限 0.8 rad/s）。BC 的纯追踪 yaw 参考 +
   低导航增益不足以抑制 LOS 角速率。
3. **末端特征/惩罚饱和**：d<1.0m 有效帧 `fov_risk=1` 与 `bbox_truncated=1`
   均为 100%；d<1.5m 为 99.7%/96.4%。命中与失败在末端主要差在 bbox 居中
   （`|cx|` 0.022 vs 0.771、`|yaw_err|` 2.4° vs 14.7°）。
4. **210 帧丢失尾部**：一次丢失 = 210 帧 invalid（10.5 s），逐帧 -0.2 的
   `detection_lost` 合计 -42，加 terminal -20；GAE(λ=0.95) 从尾部传回最后
   有效动作仅约 -5.3，终端 -20 的有效传回几乎为 0（(γλ)^210≈7.5e-6）。
5. **末端塑形几乎为零**：最后 1m 的 distance+CPA+TTC 仅 +0.13，而 hit_bonus
   为 50；0.8→0.5m 的 distance 梯度全程只有 +0.0525；CPA shaping 对
   hit/fail 无区分（+4.13 vs +4.40）。
6. **奖励预算**：hit +43.84±5.08，fov_lost -75.40±6.94，swing 119.24；
   99.4% 的回报方差由 hit/fov_lost 结果解释。

上述诊断直接推导出 reward v4.1（主文档 §3）与 PPO 稳定化设计（主文档 §5）。

---

## 3. 预实验 P0–P2（发现饱和动作 logprob bug）

预实验使用原 SVPN 教师、reward v4.1、32 env × 256 step、critic warmup +
BC anchor + teacher 正则；运行中发现 **PPO logprob 采样/回放不一致**：
BC Actor 的 `a_D` raw mean 在部分状态可达 +6…+9，`tanh` 饱和后经 float32 与
`_atanh` clamp 得到的 z 与采样 z 不同，导致冻结 Actor（lr=0）时仍出现
`approx_kl>0`。修复见主文档 §4.3。

| 运行 | 配置要点 | 结果（selection @0.5m / baseline@0.8m） | 备注 |
|---|---|---|---|
| P0 | lr 1e-5；bc 0.3 / anchor 0.5；warmup 4；120k | best=BC（77/53.3/90）；最终 68% / baseline 86% | 早停；受 bug 污染 |
| P1 | lr 3e-6；bc 0.3 / anchor 0.5；warmup 4；120k | best upd15：**81%** / circle 53.3 / baseline 90 / minD 0.625 | 受 bug 污染；200 回合复评 83.0% vs BC 80.5%（+2.5pp，95% CI [-2.0,+6.5]pp，不显著） |
| P2 | teacher-only（pi_weight=0）；lr 3e-5；bc 1.0/anchor 0.1；120k | best upd8：79% / baseline 91；最终 76% | 受 bug 污染；仅作诊断 |
| P3 | 原计划 PPO 默认配置 | 因并发评估资源争用中止 | 不进入结论 |

**P0/P1 冻结期反例**：critic warmup（actor lr=0，Actor 权重不变）update 3
仍出现 `approx_kl=0.005147`（P0 target_kl=0.003、P1=0.002，触发早停）；
P2 update 3 `approx_kl=0.0460`、`clip_frac=0.565`。修复后 Q1–Q4 warmup
`approx_kl≈1.9e-11~3.9e-11`、`clip_frac=0`（主文档 §4.3、附录 D）。

**结论**：P1 的 81% 不能干净归因于 PPO；P0–P2 仅作为发现 bug 的证据与
bug 影响量级参考，不进入最终模型选择。

---

## 4. 修复后 Q1–Q4：原教师 + reward v4.1 + BC anchor（负结果）

配置：reward v4.1、原 SVPN 教师（nav gain 3.5/2.5/4.5）、32×256、200k
steps、warmup 4、bc 0.3 / anchor 0.5（Q1/Q2/Q4）、close band 1.2m
（teacher×2、anchor×0.25）、clip 0.1、target_kl 0.002~0.003；Q4 初始
log_std 更低（-2.2,-2.2,-2.4,-2.8）；Q2 lr=6e-6、Q1 lr=3e-6、Q3 lr=1.5e-5。

| 运行 | best update / 步数 | target@0.5m | circle30 | baseline@0.8m | min_dist | 备注 |
|---|---:|---:|---:|---:|---:|---|
| BC baseline | — | 77.0% | 53.3% | 90.0% | 0.648 m | 100 mixed selection |
| Q1 lr 3e-6 | 25 / 200k | 78.0% | 53.3% | 86.0% | 0.690 m | baseline 回退 4pp；U 形波动 |
| Q2 lr 6e-6 | 25 / 200k | 78.0% | 56.7% | 87.0% | 0.625 m | upd14 亦 78%（circle 46.7%） |
| Q3 lr 1.5e-5 | — | 70.0% | 50.0% | 84.0% | 0.684 m | 持续退化，早停，无 best |
| Q4 lr 3e-6 低 std | — | 73.0% | 53.3% | 85.0% | 0.654 m | 无 best（最高 77%），baseline 前期保持好 |

**结论**：原教师 0.5m 能力（200 回合 81.5%）仅比 BC（80.5%）高 1pp，且
BC anchor / teacher 正则把策略钉在原教师行为附近；PPO 在 200k 步内没有稳定
可复现的 target 提升，baseline 反而常回退 3–6pp。**瓶颈是教师能力，而非
PPO 优化器本身**；据此转向教师侧改进（见 §5）。

---

## 5. 教师增益发现（SVPN navigation gain）

失败诊断指出 circle 远/中距 FOV 出框与 LOS 角速率抑制不足有关。SVPN 的
导航增益原为 base 3.5 / min 2.5 / max 4.5；提高该增益后，PN 横向加速度
更快抑制 LOS 角速率，教师能力显著提升。所有数值为 CPU batched，selection
seeds（mixed 100 或 200；circle 30 独立 seed 710000–710029）。

### 5.1 100 mixed（seed 700000–700099）

| teacher | nav gain base/min/max | hit@0.5m | circle@0.5m | visible@0.5m | min_dist | hit@0.8m | sat@0.5m | blind@0.5m |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SVPN 原版 | 3.5 / 2.5 / 4.5 | 81.0% | 58% (mixed subset) | 84.9% | 0.623 m | 89.0% | ~1.7% | 4.9% |
| hg60 | 6.0 / 4.5 / 8.0 | 90.0% | 77% | 90.6% | 0.553 m | 95.0% | ~3.3% | — |
| hg65 | 6.5 / 5.0 / 8.5 | 90.0% | 77% | 90.6% | 0.545 m | — | 2.6% | — |
| **hg80** | **8.0 / 6.0 / 10.0** | **93.0%** | **90%** | **92.7%** | **0.533 m** | **96.0%** | **3.3%** | **1.1%** |
| hg90 | 9.0 / 7.0 / 11.0 | 93.0% | 90% | 92.8% | 0.529 m | 97.0% | 3.9% | 1.1% |
| hg100 | 10.0 / 7.5 / 12.0 | 93.0% | 90% | 92.7% | 0.521 m | 97.0% | 4.4% | 1.1% |
| hg120 | 12.0 / 9.0 / 15.0 | 91.0% | 87% | 91.5% | 0.513 m | — | 5.3% | 4.4% |
| hg80 + fov_throttle 0.2 | 8.0 / 6.0 / 10.0 | 95.0% | 87% | 93.8% | 0.526 m | 97.0% | 3.4% | 4.2% |

### 5.2 200 mixed（seed 700000–700199）+ 独立 circle 30

| teacher | hit@0.5m mixed200 | circle30@0.5m | visible@0.5m | min_dist@0.5m | hit@0.8m mixed200 | circle30@0.8m |
|---|---:|---:|---:|---:|---:|---:|
| SVPN 原版 | 81.5% | 56.7% | 84.5% | 0.609 m | 89.5% | 63.3% (100 mixed) |
| hg60 | 89.0% | 76.7% | 89.2% | 0.540 m | 96.0% | 93.3% |
| hg65 | 91.0% | 90.0% | 90.5% | 0.535 m | 96.0% | 93.3% |
| **hg80** | **93.5%** | **90.0%** | **92.2%** | **0.525 m** | **96.5%** | **93.3%** |

观察：

- 高增益教师的动作饱和率仅 2.5–4.4%（3.3% for hg80），override 率反而
  下降（0.5m：原版 15.1% → hg80 ~10.8%）；提升不是靠饱和硬冲，而是更早
  抑制 LOS 角速率、把目标保持在视场内。
- hg80 在 0.5m 与 0.8m 都明显优于原教师（0.5m 200 回合 +12.0pp；
  0.8m +7.0pp，circle 93.3% vs 63.3%）；官方落盘目录
  `results/v5_2_ppo/analysis/teacher_hg80/`（200 mixed+per-mode30，seeds
  700000–700199）显示 0.5m hit_visible_rate 92.0%、blind_hit_share 1.6%、
  action saturation 3.5%、override 7.8%、mean min_dist 0.525 m。
- 更高增益（hg90/hg100）在 100 回合上与 hg80 持平，但盲命中与饱和率略高；
  0.8m 略好。选择 **hg80（8.0/6.0/10.0）** 作为 PPO 的 on-policy 辅助专家。
- 这说明 V5.2 的 0.8m BC 基准并非任务上限；0.5m 压缩的主要瓶颈是教师
  覆盖与近距专家质量，而不是 PPO 本身。

> 注：部署 fallback 仍使用原 SVPN 参数（`configs/svpn_ttc_v5_2.yaml`），
> 避免改变已交付基线/BC 数据语义；HG80 仅作为 `configs/svpn_ttc_v5_2_ppo.yaml`
> 中 PPO 的辅助教师。是否把 fallback 升级到 hg80 见主文档 §8/§9。

---

## 6. T1–T4 与 U1–U2：从原始 BC 出发的纯 PPO（负结果/消融）

这些运行均从 **原始 0.8 m BC** 初始化，使用 HG80 教师、reward v4.1、32×256
rollout、GRU 可训或冻结；目的不是最终选模，而是检验“仅靠 on-policy PPO +
教师正则”能否完成 0.8→0.5 m 的能力迁移。选择指标：target@0.5m mixed100 +
circle30；baseline@0.8m mixed100；BC 基线 77.0/53.3/90.0。

| 运行 | 初始化 / 教师 | 关键超参 | best update | target@0.5m | circle30 | baseline@0.8m | min_dist | 终止 |
|---|---|---|---:|---:|---:|---:|---:|---|
| T1 | 原 BC / HG80 | full GRU，lr1e-5，bc1.0，anchor0.25，close 1.5/3.0/0.1，warmup4，300k | 9 | 78.0% | 53.3% | 89.0% | 0.689 m | 手动停于 upd30（后段 66–76%） |
| T2 | 原 BC / HG80 | GRU 冻结，lr2e-5，bc2.0，anchor0.2，close 1.5/3.0/0.1，warmup4，300k | 9 | 78.0% | 50.0% | 85.0% | 0.646 m | 早停 upd24 |
| T3 | 原 BC / HG80 | teacher-only：pi_weight=0，GRU 冻结，lr2e-5，bc2.0，anchor0.1，close 1.5/3.0/0.05，150k | 18 | **81.0%** | 50.0% | 89.0% | 0.608 m | 完成 19 updates（upd19 回 76%） |
| T4 | 原 BC / HG80 | full GRU，lr3e-6，bc2.0，anchor0.2，close 1.5/4.0/0.05，warmup4，300k | 18 | 79.0% | 53.3% | 89.0% | 0.647 m | 手动停于 upd30（后段 72–74%） |
| U1 | 原 BC / HG80 | teacher-only，GRU 冻结，lr1e-4，bc2.0，anchor0.05，close 1.5/3.0/0.05，100k | — | 峰值 77.0%（upd4） | 46.7% | 88.0% | 0.645 m | 完成（upd12 降至 60%） |
| U2 | 原 BC / HG80 | PPO pi_weight=1，GRU 冻结，lr5e-5，bc2.0，anchor0.1，close 1.5/3.0/0.05，150k | 4 | 峰值 80.0% | 60.0% | 90.0% | 0.636 m | 手动停于 upd14（降至 60%） |

**失败原因诊断**：

1. **教师动作与 BC 动作差距大，on-policy 梯度步数不够**：对同一批 BC
   on-policy 观测，原始教师动作 MSE 为 a_N 0.148 / a_E 0.153 / a_D 0.183 /
   yaw 0.110；HG80 教师为 0.228 / 0.220 / 0.300 / 0.101。训练日志中
   `bc_loss` 对 HG80 教师始终约 0.05（原教师约 0.018），300k 内几乎不下降。
2. **每个 PPO update 只有 16 个梯度步**（4 epochs × 4 minibatches）；即使
   GRU 冻结、lr 提到 1e-4（U1），300 步量级的参数移动也远不足以把 HG 教师
   的 LOS-rate 控制行为搬进 Actor；lr 过高（U2, 5e-5）则先升后崩。
3. **分布偏移**：教师动作在“学生自己访问的状态”上与 BC 输出差异很大，
   小步 on-policy 蒸馏会被当前策略的闭环状态分布拖着走，而不是收敛到教师。

**结论**：0.8→0.5 m 的主要瓶颈是 **0.5 m 近距专家数据/初始化**，不是 PPO
优化器本身。于是设计 Stage-A（教师引导蒸馏 + DAgger）先提供强初始化，
再由 PPO 做 reward 微调（§7）。

---

## 7. Stage-A 教师引导预热：warm-start BC 与 DAgger R1

数据：`data/v5_2_hg80_05/`（见 `data/README.md`）。教师 = SVPN-HG80
（nav gain 8.0/6.0/10.0），环境 hit_radius=0.5 m；数据合同不变
（schema 8 / feature 5 / action 2 / reset 2）。

1. **warm-start BC**：900 集教师 demo（111,239 transitions，教师 hit 92.3%）
   训练 18 epochs，初始化自原 0.8 m BC（`checkpoints/bc_policy_v5_2.pt`）。
2. **DAgger R1**：用 warm BC 作学生采集 300 集（β 0.65→0.10，教师标签），
   与 900 集教师数据聚合（1200 集 / 146,336 transitions），从 warm BC 再训练
   12 epochs，得到 `hg_bc_dagger1.pt`。

### 7.1 闭环 selection（CPU batched；200 mixed + 每模式 30；seed 700000 系列）

| 策略 | 初始化/来源 | 0.5m hit | 0.5m circle30 | 0.5m minD | 0.5m visible | 0.8m hit | 0.8m circle30 |
|---|---|---:|---:|---:|---:|---:|---:|
| BC（交付 0.8m 模型） | V5.2 B2 | 80.5% | 53.3% | 0.632 m | 83.8% | 89.5% | 73.3% |
| BC-HG warm | 原 BC + HG80 教师 demo | 91.0% | 80.0% | 0.547 m | 90.3% | 95.5% | 83.3% |
| **BC-HG DAgger1** | warm + DAgger R1 | **93.0%** | **90.0%** | **0.534 m** | **91.6%** | **95.0%** | **90.0%** |
| SVPN 原教师 | 部署参数 3.5/2.5/4.5 | 81.5% | 56.7% | 0.609 m | 84.5% | 89.5% | 63.3% |
| SVPN-HG80 教师 | 8.0/6.0/10.0 | 93.5% | 90.0% | 0.525 m | 92.2% | 96.5% | 93.3% |

DAgger1 将 BC 在 0.5m 的命中率从 80.5% 提升到 **93.0%**（+12.5pp），
circle 从 53.3% 提升到 90.0%，且 0.8m 从 89.5% 提升到 95.0%——离线教师
蒸馏/DAgger 解决了大部分“0.5 m 近距跟踪”问题，并已逼近 HG80 教师（93.5%）。

### 7.2 压缩曲线（DAgger1，selection 200 mixed）

| hit_radius | 0.8 m | 0.6 m | 0.5 m | 0.4 m | 0.3 m |
|---|---:|---:|---:|---:|---:|
| 原 BC（CPU 100 mixed；各半径均 100 回合） | 90.0% | 79.0% | 77.0% | — | 64.0% |
| BC-HG DAgger1（200 mixed） | 95.0% | 94.0% | 93.0% | 88.5% | 80.5% |

### 7.3 产物

| 文件 | 说明 |
|---|---|
| `data/v5_2_hg80_05/teacher/{train,validation}/teacher_dataset.npz` | 教师 demo |
| `data/v5_2_hg80_05/dagger/round1/teacher_dataset.npz` | 教师 + DAgger R1 聚合 |
| `checkpoints/ppo_v5_2/hg_bc_warm.pt`、`checkpoints/bc_policy_v5_2_hg80_warm.pt` | warm-start BC |
| `checkpoints/ppo_v5_2/hg_bc_dagger1.pt`、`checkpoints/bc_policy_v5_2_hg80_dagger1.pt` | DAgger1 预热模型（PPO 初始化） |
| `scripts/build_v5_2_hg80_warmstart.sh` | 一键复现 Stage-A |

---

## 8. W1–W5：Stage-B PPO（从 DAgger1 预热出发）

共同设置：初始化 = `hg_bc_dagger1.pt`（`--bc-init`；同时作为 BC anchor 与
selection baseline）、HG80 教师、reward v4.1、32×256、warmup 4（W3/W5 为 2）、
`init_log_std=(-1.9,-1.9,-2.1,-2.6)` 或 (-2.0,-2.0,-2.2,-2.7)。教师/锚定
权重在 close band（1.5 m）内按 `close_bc_boost` / `close_anchor_scale` 调整。
selection 100 mixed 的 warm baseline：91.0% / circle90.0 / baseline@0.8 93.0 /
minD0.558。

| 运行 | 关键超参 | best update | target@0.5m | circle30 | baseline@0.8m | minD | 备注 |
|---|---|---:|---:|---:|---:|---:|---|
| W1 | full GRU lr1e-5；bc0.5，anchor0.5；close 1.5/1.5/0.5；target_kl0.005/clip0.15；150k | 6 | 92.0% | 86.7% | 93.0% | 0.550 m | 后段 88–90%；手动停于 upd10 |
| W2 | full GRU lr3e-6；bc0.5，anchor1.0；close 1.5/1.5/0.5；kl0.003/clip0.1；200k | 8 | 91.0% | 90.0% | 93.0% | 0.549 m | 稳定但提升小；手动停于 upd10 |
| W3 | GRU 冻结 lr3e-5；bc0.5，anchor1.0；close 1.5/2.0/0.5；150k | 6 | 92.0% | 83.3% | 95.0% | 0.567 m | 后段 88–89%；手动停于 upd10 |
| W4 | **reward-only**：lr1e-5，GRU0.5；bc=0，anchor1.0，close off；150k | 6 | 91.0% | 90.0% | 93.0% | 0.550 m | 主要改善 minD（0.558→0.550） |
| **W5** | **GRU 冻结 lr3e-5；pi_weight0.2；bc2.0，anchor0.2；close 1.5/2.0/0.25；warmup2；kl0.01/clip0.15；100k** | **6** | **93.0%** | **86.7%** | **95.0%** | **0.543 m** | **选中；upd12 亦 93%（minD0.546、circle 76.7），upd6 最优** |

W5 的 selection 轨迹（100 mixed / circle30 / baseline@0.8，单位 %）：

| update | target hit | circle | baseline hit | minD |
|---:|---:|---:|---:|---:|
| 2（warm 基线） | 91.0 | 90.0 | 93.0 | 0.558 |
| 4 | 91.0 | 86.7 | 93.0 | 0.550 |
| **6** | **93.0** | **86.7** | **95.0** | **0.543** |
| 8 | 91.0 | 80.0 | 95.0 | 0.548 |
| 10 | 91.0 | 83.3 | 95.0 | 0.546 |
| 12 | 93.0 | 76.7 | 95.0 | 0.546 |
| 13 | 91.0 | 76.7 | 95.0 | 0.559 |

训练诊断（W5，`train_metrics.csv` / TB）：`bc_loss` 0.048→0.034 持续下降；
`approx_kl` 0.0032–0.0053、clip_frac 3.5–7.1%（未触发 target_kl=0.01）；
EV_full 0.35→0.81；actor 梯度范数（裁剪前）2.4–3.6，`mean_action_abs`
约 0.29；reward 项有效。说明 warm-start 之后 teacher-heavy PPO 能继续稳定
提高命中与 0.8m 保持。

### 8.1 W5 在 200 回合 selection 与压缩曲线

`checkpoints/ppo_policy_v5_2.pt`（= W5 update6，step 49,152）在
selection seeds 700000–700199（CPU batched）：

| hit_radius | 0.8 m | 0.6 m | 0.5 m | 0.4 m | 0.3 m |
|---|---:|---:|---:|---:|---:|
| W5 PPO hit | 96.5% | 96.0% | **94.5%** | 89.5% | 82.0% |
| mean min_dist | 0.816 m | 0.625 m | 0.531 m | 0.439 m | 0.355 m |

0.5m 细分（200 mixed）：FOV lost 5.5%、visible 92.7%、circle30 86.7%、
sinusoidal 100%、random_walk 96.7%、hover 100%；0.8m：hit 96.5%、
circle30 90.0%、visible 93.9%。

**归因**：Stage-A（HG80 demo + DAgger）将 0.5m 命中从 80.5% 提升到 93.0%；
Stage-B W5 PPO 在其上再提升到 94.5%（selection 200）/ 91.25%（final 400），
同时 0.8m 从 95.0% 提升到 96.5%（selection）/ 95.0%（final）。W5 的
pi_weight=0.2 是 teacher-heavy 设置；纯 reward PPO（W4）主要改善 minD 而不
提高 hit，因此最终采用 W5，并在文档中明确 PPO 贡献与教师/DAgger 贡献的
边界。

---

## 9. 最终模型选择与最终测试

### 9.1 最终选择

`checkpoints/ppo_policy_v5_2.pt` = **W5 update 6（step 49,152）**，
sha256 `2aaa31598b0e0ba112ce4beb35b3c4fbeb13622e23eecae84eba5a73c22ace29`；
ONNX `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx`（sha256
`7d3930fe018fe57bfefdb87db206b326bf82cf23aa20b597b410ce9eec5438f5`，
PyTorch/ORT parity `max_abs_diff=5.96e-07`）。选择依据：W5 在 100 回合
selection 上为 93.0%（baseline@0.8=95.0%），并在 200 回合复评中达到
94.5%（0.8m 96.5%）；其余 W 运行在 91–92% 或后段退化。最终测试在模型
冻结后运行，未参与任何选择。

`configs/svpn_ttc_v5_2_ppo.yaml` 已更新为 W5 配方（HG80 教师
8.0/6.0/10.0、pi_weight 0.2、teacher BC 2.0、anchor 0.2、GRU 冻结、
lr 3e-5、close 1.5/2.0/0.25、warmup 2、32×256、100k steps、target_kl 0.01、
clip 0.15）；`scripts/train_v5_2_ppo.sh` 默认从
`checkpoints/bc_policy_v5_2_hg80_dagger1.pt` 初始化。

### 9.2 最终测试（seeds 950000 / 1700000；mixed 200 + 每模式 100；CPU batched）

每策略 400 混合回合 + 每模式 200 回合；完整逐 seed 表见
`results/v5_2_ppo/final/summary_tables.md`，配对检验见
`results/v5_2_ppo/final/analysis.md`。

**@ hit_radius = 0.5 m（未见最终测试 seeds）**

| 策略 | mixed hit | hit_visible | blind | FOV lost | mean minD | visible | circle | sinusoidal | RW | hover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PPO（W5）** | **91.3%** | **89.2%** | 2.0% | 8.8% | 0.535 m | 90.5% | 79.0% | 95.5% | 93.0% | 99.5% |
| BC-HG DAgger1 | 89.2% | 87.0% | 2.2% | 10.8% | 0.537 m | 89.3% | 80.0% | 92.5% | 91.5% | 99.0% |
| BC（交付 0.8 m 模型） | 82.0% | 78.5% | 3.5% | 18.0% | 0.629 m | 84.9% | 55.0% | 92.5% | 87.5% | 100.0% |
| SVPN-HG80 教师 | 92.8% | 89.8% | 3.0% | 7.3% | 0.516 m | 91.6% | 83.0% | 93.5% | 94.5% | 100.0% |
| SVPN 原教师 | 79.5% | 77.0% | 2.5% | 20.5% | 0.618 m | 83.6% | 57.0% | 89.5% | 91.0% | 100.0% |

**@ hit_radius = 0.8 m**

| 策略 | mixed hit | hit_visible | blind | FOV lost | mean minD | visible | circle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PPO（W5）** | **95.0%** | 90.0% | 5.0% | 5.0% | 0.814 m | 92.8% | 83.5% |
| BC-HG DAgger1 | 95.0% | 91.0% | 4.0% | 5.0% | 0.813 m | 92.9% | 84.5% |
| BC（交付） | 88.2% | 81.8% | 6.5% | 11.8% | 0.885 m | 88.9% | 71.5% |
| SVPN-HG80 教师 | 96.8% | 92.3% | 4.5% | 3.2% | 0.801 m | 93.8% | 91.0% |
| SVPN 原教师 | 87.0% | 82.2% | 4.8% | 13.0% | 0.869 m | 88.1% | 69.0% |

**配对比较（400 混合回合，bootstrap 5000 次，vs 交付 BC）**

| 半径 | 策略 | hit 差 (pp) | 95% CI (pp) | 翻盘（赢/输） | minD 差 | visible 差 |
|---|---:|---:|---|---:|---:|---:|
| 0.5 m | **PPO** | **+9.3** | [+6.2, +12.5] | **41 / 4** | −0.094 m | +5.5 pp |
| 0.5 m | DAgger1 | +7.3 | [+4.0, +10.8] | 39 / 10 | −0.093 m | +4.4 pp |
| 0.5 m | SVPN-HG | +10.8 | [+7.2, +14.2] | 49 / 6 | −0.113 m | +6.7 pp |
| 0.5 m | SVPN 原教师 | −2.5 | [−4.8, −0.5] | 4 / 14 | −0.011 m | −1.4 pp |
| 0.8 m | **PPO** | **+6.8** | [+4.0, +9.5] | 30 / 3 | −0.071 m | +3.9 pp |
| 0.8 m | DAgger1 | +6.8 | [+4.0, +9.5] | 31 / 4 | −0.072 m | +4.0 pp |
| 0.8 m | SVPN-HG | +8.5 | [+5.5, +11.5] | 38 / 4 | −0.085 m | +4.9 pp |
| 0.8 m | SVPN 原教师 | −1.2 | [−3.0, +0.5] | 4 / 9 | −0.016 m | −0.8 pp |

分 seed：PPO@0.5m = 91.0%（950000）/ 91.5%（1700000）；BC@0.5m =
81.5% / 82.5%；PPO@0.8m = 95.5% / 94.5%；BC@0.8m = 86.5% / 90.0%。

**核心结论**：

1. PPO 在完全未见的最终 seeds 上 @0.5m 达到 **91.3%**，显著高于交付 BC
   的 82.0%（+9.3pp，95% CI [+6.2,+12.5]pp，赢 41 / 输 4）；并且
   **PPO@0.5m（91.3%）高于交付 BC@0.8m（88.2%）**，实现了“把命中范围从
   0.8m 压到 0.5m”的目标。
2. 在 0.8m 上 PPO 从 BC 的 88.2% 提升到 95.0%（+6.8pp，CI [+4.0,+9.5]pp），
   没有用半径换命中率。
3. PPO 比 Stage-A DAgger1 在 0.5m 再高 2.0pp（final）/ 1.5pp（selection 200），
   0.8m 持平；说明 PPO 阶段在强 warm-start 上仍有边际收益（主要来自
   teacher-heavy 正则 + 少量 reward/PPO 更新；见 §10 归因）。
4. HG80 教师本身在 final 0.5m 为 92.8%，仍略高于 PPO（91.3%）；PPO 在
   selection 200 上反超教师（94.5% vs 93.5%）。两者差距在 1–1.5pp 量级，
   最终测试以 PPO 91.3% 为交付口径，教师作为辅助专家/上界参考。

### 9.3 CUDA 交叉校验与设备敏感性

在 seed 950000、mixed200、0.5m 上用 CUDA（`batch_size=4`）重跑：

| 策略 | CPU hit / minD / visible | CUDA hit / minD / visible |
|---|---|---|
| PPO（W5） | 91.0% / 0.543 m / 89.9% | 91.0% / 0.542 m / 89.9% |
| BC | 81.5% / 0.656 m / 84.5% | 81.5% / 0.655 m / 84.5% |

200 回合上 CPU/CUDA 回合结果完全一致（minD 仅 1mm 级数值差）；此前 100 回合
BC@0.5m 曾出现 CPU 77.0% vs CUDA 76.0% 的 1 回合边界翻转（§1）。因此报告
统一用 CPU batched，并保留 CUDA 复核，不把 1 回合差异解读为策略差异。

---

## 10. 消融与归因结论

| 层级 | 操作 | 0.5m hit（selection 200 / final 400） | 结论 |
|---|---|---:|---|
| 基线 | 交付 BC（V5.2 B2） | 80.5% / 82.0% | 0.8m 训练模型，0.5m 下 circle 是瓶颈 |
| 教师 | SVPN 原教师 → HG80 | 81.5% → 93.5%（selection） | 导航增益是 0.5m 能力上限的首要瓶颈 |
| Stage-A | 原 BC → warm BC → DAgger1 | 80.5 → 91.0 → 93.0%（selection）；final 89.2% | 教师引导蒸馏/DAgger 是最大单一增益来源（+12.5pp） |
| Stage-B | DAgger1 → W5 PPO | 93.0 → 94.5%（selection）；final 89.2 → 91.3% | PPO 阶段 +1.5~2.0pp，并把 0.8m 提到 96.5%/95.0% |
| 纯 PPO | 原 BC → Q/T/U | 78–81%（100 回合） | 无稳健增益；瓶颈是初始化/数据分布，不是优化器 |
| reward-only | W4（bc=0, anchor=1.0, close off） | 91.0%（100 回合，minD 0.558→0.550） | reward/PPO 本身能小幅改善 minD，但单独不足以提升 hit |
| 相对教师 | W5 vs HG80 | final 91.3% vs 92.8%；selection 94.5% vs 93.5% | PPO 基本回收教师能力，未稳定超越 |
| 相对 BC@0.8m | PPO@0.5m vs BC@0.8m | final 91.3% vs 88.2% | 0.5m 命中已超过原 0.8m 基线 |

**诚实归因**：

- 本轮“0.8→0.5 m 压缩”的主要贡献顺序是：**HG 教师增益（前提）→
  Stage-A 教师引导预热 + DAgger（最大增益）→ Stage-B PPO 微调（+1.5–2pp，
  主要是 teacher-heavy 正则下的进一步对齐 + 少量 reward 改善）**。
- W5 的 `pi_weight=0.2`，属于 teacher-heavy PPO；不是“纯 reward PPO 从零
  学会 0.5m”。纯 reward PPO（W4）只把 minD 从 0.558 降到 0.550，hit 未升；
  纯 PPO 从原始 BC 的 Q/T/U 都是负结果。这两点必须在答辩/汇报中说明，
  不能把教师增益和 Stage-A 增益写成“PPO 算法本身”的贡献。
- W5 的 PPO 边际收益是真实的：final 上比同源 DAgger1 高 2.0pp（91.3 vs
  89.2），0.8m 持平（95.0）；且训练中 bc_loss 0.048→0.034、EV 0.81、
  KL/clip 正常，策略确实在 PPO 目标下继续演化。
- `reward v4.1` 的静态预算证据（§3）与 W4 的 minD 改善一致；但 reward 的
  独立 hit 贡献未被证明大于 PPO/教师正则，报告应避免夸大 reward 的单独作用。

**局限**：

- 选择集（200 mixed）上 94.5% 高于最终测试（400 mixed）的 91.3%，说明
  seed 差异与选择乐观偏差约 3pp；最终结论以 **91.3%** 为准。
- 测试 seeds 与训练/选择 seeds 独立，但同属 Gym 合成检测分布；SITL 见 §11，
  域差距显著。
- 最终模型 0.5m 的 circle 为 79.0%（final），仍低于 HG 教师的 83.0%；
  W5 的 selection circle 也只 86.7%（低于 warm 的 90.0%），circle 仍是
  非 hover 模式中的主要失败来源。
- 为跑完 final 与 SITL，W1/W2/W3/W4 在 update10 手动停止（best 已保存），
  T1/T4 在 update30 手动停止、U2 在 update14 手动停止；这些运行只作消融
  趋势，不能用于精确收敛曲线。

---

## 11. SITL run5（PPO ONNX @ 0.5m）

**结论：FAIL_POLICY_MISS**。本地真值 p1/p2 最小距离 **0.877 m**，节点 GPS
最小距离 **1.299 m**，未触发 `event=hit`；`TRACK_LOST` 后未重新捕获。
完整记录、时间线、判定矩阵与归因见
`results/v5_2_ppo/sitl_run5_hit05/README.md`，分析文件为
`sitl_analysis.txt` / `sitl_analysis.json`。

关键事实：

- 环境/接口正常：ONNX 加载成功、`source=rl_cpu`、推理 `errors=0`、
  `deadline_misses=0`、setpoint 限幅内、目标悬停；run4（BC）在同一套环境
  命中（本地 0.229 m / GPS 0.717 m）。
- 本 run：`Takeoff complete → INTERCEPT` 后，GPS 距离
  `25.99 → 18.77 → 8.91 → 1.44 → 1.299 → 3.50 → 5.53` m；在 GPS≈1.8–2.3 m
  （本地≈1.8–2.3 m）时检测丢失，`lost` 迅速升至 12→24→69→114→308；
  载体在 coast/braking 中掠过目标，本地最小 0.877 m（`<1.5 m` 仅约 0.6 s），
  随后分离并在 t≈20.6 s 进入 `TRACK_LOST`。
- 日志中横向指令在远距即多次出现 ±4.3–4.5 m/s² 的大幅切换（如
  `a_cmd=(4.32,-0.66,0.37)`、`(-2.90,1.44,2.00)`），明显比 run4 的 BC
  策略激进；ARD 出现 `LOCAL_MULTI/NONE ×10`、`ROI homography failed ×4`。

**归因**：Stage-A/PPO 的训练数据全部来自 Gym（HG80 教师 + 合成检测噪声），
未包含 V5.2 BC 的 SITL 标定数据；高增益策略在真实检测抖动/延迟与近距 ROI
退化下容易在 1–2 m 处丢失跟踪并过冲。**不是阈值口径问题**（本地最小
0.877 m > 0.5 m），也**不是环境/契约故障**。

**部署决策**：保持 `src/uav_rl_guidance/config/params.yaml` 默认 BC/0.8 不变
（已 SITL 验证）；PPO ONNX 作为 Gym 验证通过的候选资产，使用显式参数
启用（`model_path:=.../ppo_policy_v5_2.onnx hit_radius:=0.5`）。默认切换
到 PPO/0.5 之前，需要先做 SITL 数据/域适应（检测噪声/延迟/相机振动/
静止悬停目标）并复跑 SITL 通过。

---

## 12. 复现命令

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
export PYTHONPATH=.

# 最终 PPO 训练（选中配置见 configs/svpn_ttc_v5_2_ppo.yaml）
./scripts/train_v5_2_ppo.sh

# selection / 多半径评估
POLICY=ppo CKPT=checkpoints/ppo_policy_v5_2.pt SEEDS="700000" \
  RADII="0.5 0.6 0.8" MIXED=200 PER_MODE=30 SPLIT=selection \
  OUT_ROOT=results/v5_2_ppo/selection ./scripts/eval_v5_2_ppo.sh

# 最终测试（BC / PPO / 原 SVPN / SVPN-HG）
./scripts/eval_v5_2_ppo_final.sh

# 配对比较与汇总
python3 scripts/summarize_v5_2_ppo_eval.py results/v5_2_ppo/final
python3 scripts/compare_v5_2_ppo_eval.py \
  results/v5_2_ppo/final/ppo_hit05_seed950000 \
  results/v5_2_ppo/final/bc_hit05_seed950000
```

---

## 13. 证据索引

| 内容 | 路径 |
|---|---|
| 基线诊断（radius sweep / failure / reward budget） | `results/v5_2_ppo/analysis/baseline/` |
| 部署审计与 SITL runbook | `results/v5_2_ppo/analysis/deploy/` |
| 批量评估 benchmark 与精确性证据 | `results/v5_2_ppo/analysis/eval_batch/` |
| CPU 口径基线 sweep（BC/SVPN，0.8/0.6/0.5/0.3） | `results/v5_2_ppo/analysis/cpu_protocol/` |
| 实验配置与日志 | `results/v5_2_ppo/experiments/configs/`、`logs/` |
| 训练 checkpoints / 指标 | `checkpoints/ppo_v5_2/`、`checkpoints/ppo_policy_v5_2.pt` |
| selection / final / SITL 结果 | `results/v5_2_ppo/selection/`、`final/`、`sitl_run5_hit05/` |
| 主架构文档 | `docs/V5_2_PPO_ARCHITECTURE.md` |
