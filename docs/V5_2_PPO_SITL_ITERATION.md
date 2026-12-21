# FPV-Intercept V5.2 PPO 迭代 2：SITL 域鲁棒化 + circle / reward 归因

> **状态**：迭代 2 已完成（2026-12-20；Stage-A/PPO 两臂/候选评估/SITL 5+3+2 次复跑均已归档）。基线 W5、交付 BC/0.8、部署默认参数均未改动；
> 新模型、数据、结果全部以独立路径新增，见 §7。  
> **工作区**：`/home/ake/SJTU/graduation-project/FPV-Intercept-V5.2`（主工作区
> `FPV-Intercept` 的 RL 部分与 V5.2 功能等价，见 §1；数据/结果/历史归档仅在 V5.2）。  
> **范围**：按上一轮总结的“限制与下一步”执行：① 用 SITL 实测标定的检测噪声/时延/
> 近距丢检测域随机化（DR）采 0.5 m 数据，做 1–2 轮 DAgger + PPO；② 复跑 SITL；
> ③ 继续处理 circle 残差与 reward 独立贡献。观测/动作/相机/状态机/ONNX 契约、
> `hit_radius=0.5` 训练口径与交付默认（BC/0.8）均不变。


> **主工作区说明**：本文件已并入 `FPV-Intercept` 主仓库；迭代 2 的模型资产
> （`checkpoints/ppo_policy_v5_2_dr.pt`、`checkpoints/bc_policy_v5_2_sitl_dr_dagger2.*`、
> `checkpoints/ppo_v5_2_dr/hg_bc_*` 与 `checkpoints/ppo_v5_2_dr/{main,reward_only}/` 指标）、
> ONNX/metadata（`src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx` + `_meta.json`）、
> 训练/评估代码、配置与脚本均已同步到主仓库。
> `data/`、`results/`（含 `results/v5_2_ppo_dr/`、`results/v5_2_ppo/sitl_*`）、SITL 自动化脚本
> `scripts/run_sitl_eval.sh` + `scripts/sitl_eval/`、以及 PPO 中间 `updNN.pt` 归档体积较大，
> 仍保留在 `../FPV-Intercept-V5.2/`；本文中的 `data/...`、`results/...` 与
> `checkpoints/ppo_v5_2_dr/main/updNN.pt` 路径均指该 V5.2 证据/归档位置。主仓库中的
> `checkpoints/ppo_policy_v5_2_dr.pt` 即选中的 `main/upd16.pt`。
> 与上一版 W5 的严格配对对比见 [V5_2_PPO_DR_VS_W5.md](V5_2_PPO_DR_VS_W5.md)。

---

## 0. 摘要

1. **RL 对比**：主工作区 `FPV-Intercept` 与 V5.2 的 `guidance_rl` / `configs` /
   `uav_rl_guidance` 源码 / 模型权重 / ONNX 功能等价（仅 `src/` 布局与说明差异）；
   数据、结果、历史归档只在 V5.2，故迭代在 V5.2 完成。
2. **SITL 复测冻结 W5**：0/4 命中（run5 0.877 m、run6 12.16 m、run6b 0.654 m、
   dry1 0.231 m 但 GPS 0.513 m → FAIL_GPS_HIT_MISSED）；run-to-run 方差极大。
3. **域差距**：ARD 3.2 m 附近近距/截断丢检测 + 1–2 帧视觉时延 + EKF 慢偏置 +
   PPO 振荡（roll 11.3° vs BC 4.7°）；另发现 **~0.1 s GPS/链路时延使 0.5 m GPS
   门槛实际要求本地 ~0.2 m 级接近**（run4 BC local 0.229 ↔ GPS 0.717）。
4. **迭代**：实现可选 SITL 感知损伤（`guidance_rl/envs/impairment.py`，缺省逐位
   兼容基线）→ 采 0.5 m DR 数据（900+150 集、circle 加权）→ 2 轮 DAgger（BC
   dagger2：clean 94.0%、circle 90.0%）→ 两条 PPO 臂（teacher-heavy `main` 与
   reward-only）。候选 `ppo_policy_v5_2_dr.pt`（main upd16）：
   - **clean final（400 mixed）**：r0.5 **92.0%**（W5 91.3%，+0.7pp）、
     circle **82.0%**（W5 79.0%，+3.0pp；距 HG80 教师 83.0% 仅 1pp）；
     r0.8 **96.5%**（W5 95.0%，+1.5pp）、circle 87.5%（W5 83.5%）。
   - **DR 保守评估**：86.5%（W5 88.5%），但 hit_visible 45.0% vs 37.0%、
     blind 占比 48.0% vs 58.2%、circle 83.3% vs 73.3%、SITL-like roll 3.92° vs 4.03°
     （W5 2.96°）。
   - **SITL 复跑 @0.5 m（5 次）**：本地最小 **0.129–0.365 m**（**5/5** 达 0.5 m
     本地口径，冻结 W5 仅 1/4）；GPS 命中 **1/5**（0.404 PASS；0.539/0.737/0.575/
     0.601 为 FAIL_GPS_HIT_MISSED，TRACK_LOST 均在过靶后 ~4 s）。`BC@0.5` 对照
     2/3 PASS（0.398/0.440；0.552 失败）；`PPO@0.6` 1 次 local 0.405/GPS 0.602
     （差 0.002）；`PPO@0.8` 1/1 PASS（local 0.490/GPS 0.608）。GPS−local 差
     0.4–0.7 m，反演时延 ~0.09–0.12 s；见 §4.5。
5. **归因**：主要增益来自 DR 数据 + 2 轮 DAgger（circle、clean 不掉点、SITL 本地
   5/5 达 0.5 m）；PPO 在候选上带来 DR 可见命中 +8pp、clean final +0.7pp、
   circle +3pp；reward-only 臂内部选择 +6pp 但离线 200 回合未复现（reward 独立
   贡献仍不稳健，详见 §4.2/§5）。
6. **默认切换**：不直接切换默认。新模型已把“策略侧 0.5 m 本地命中”做到
   5/5 次，但 0.5 m **GPS** 门槛在 ~0.1 s 时延、5–6.5 m/s 接近速度下只有 1/5
   （BC@0.5 为 2/3；两者差异在 GPS 误差/时序噪声内）。阻塞点已从“策略到不了
   0.5 m”变为“GPS 判据口径/时延”；建议部署侧做时延补偿/本地 EKF 判距，或按
   本地口径校准 hit_radius（0.8 m GPS 已验证通过），再复跑确认（见 §6）。

---

## 1. 主工作区 `FPV-Intercept` 与 `FPV-Intercept-V5.2` 的 RL 对比

结论：**RL 逻辑与模型资产功能等价，仅目录布局/路径/说明文字不同；V5.2 额外保留
了数据、结果与训练历史，因此迭代在 V5.2 中进行。**

| 项目 | 对比结果 | 证据 |
|---|---|---|
| `guidance_rl/` 训练/环境/评估/模型代码 | **一致**（仅 5 处路径/注释差异：`src/` 前缀、docstring、默认路径） | `diff -rq`：`config.py`、`envs/target_motion.py`、`export.py`、`svpn_ttc.py`、`tests/test_deployment_contract.py` |
| `configs/`（含 PPO 配方、hit03/hit06） | **逐字节一致** | `sha256sum` 对比 |
| `uav_rl_guidance` C++/launch/params/CMake | **源码一致**（聚合源文件哈希 `bc7cfcc…`）；仅 `README.md`、`models/README.md`、`package.xml`、`build_gpu_desktop.sh` 的 ROS 布局差异 | `diff -rq` + 源文件聚合哈希 |
| 模型权重 `bc_policy_v5_2.pt`、`ppo_policy_v5_2.pt`、`hg80_{warm,dagger1}.pt` | **SHA256 完全一致** | `ad9592b6…`、`2aaa3159…`、`a44ac2b9…`、`5af2c3e3…` |
| 部署 ONNX `bc_policy_v5_2.onnx`、`ppo_policy_v5_2.onnx` | **SHA256 完全一致** | `51a796ec…`、`7d3930fe…` |
| `checkpoints/*.meta.json` | 仅 `onnx`/启动命令路径从 `src/uav_rl_guidance/...` 改为 `uav_rl_guidance/...` | meta diff |
| `docs/V5_2_PPO_{ARCHITECTURE,EXPERIMENTS}.md` | 仅工作区路径、`src/` 前缀与“主仓库未纳入 data/results”说明不同；数字/结论一致 | doc diff |
| 主工作区缺少的 RL 过程资产 | `data/`、`results/`、`checkpoints/ppo_v5_2/`、`training_history/`、`V5_VERSION.txt`、`DELIVERY_MANIFEST.md`、`checksums.sha256` | 目录检查 |
| 主工作区其它改动 | `fpv` 包迁入 `src/`、ROS/CMake、orin_fps/tensorRT 等，与 RL 策略无关 | git log `rebuild`/`RL-BC-PPO` |

> 相关但不同：主工作区是重排后的 ROS 工作区；V5.2 是带完整实验证据的 RL 工作区。
> 因此所有新训练/评估/SITL 证据放在 V5.2，未修改主工作区。

---

## 2. SITL 复测证据与域差距

### 2.1 W5 PPO（冻结候选）SITL run5–run6 复测

同一冻结模型 `ppo_policy_v5_2.onnx`、`hit_radius=0.5`、hover `(5,5,−10)`，使用可复现的
自动化脚本 `scripts/run_sitl_eval.sh`（`results/v5_2_ppo/sitl_run6_ppo05_repro/README.md`）：

| run | 条件 | 本地 p1/p2 min | GPS min | 节点 min | 判定 | TRACK_LOST (RL+s) | 说明 |
|---|---|---:|---:|---:|---|---:|---|
| run5（2026-12-18，旧二进制） | settled | 0.877 m | 1.299 m | 1.299 m | FAIL_POLICY_MISS | 19.96 | 参考基线 |
| run6（官方复跑，当前 19:12 二进制） | settled | **12.161 m** | 12.236 m | 12.237 m | FAIL_POLICY_MISS | 23.63 | 远/中距指令振荡、12 m 处丢目标 |
| run6b（repeat，同配置） | settled | 0.654 m | 0.891 m | 0.891 m | FAIL_POLICY_MISS | 21.45 | 复现 run5 近失 |
| dry1（诊断，目标未稳定） | err 0.492 m | **0.231 m** | **0.513 m** | 0.513 m | **FAIL_GPS_HIT_MISSED** | 29.47 | 到 0.23 m，但 GPS 滞后差 0.28 m 未触发 0.5 m |
| run4（对照 BC@0.8） | — | 0.229 m | 0.717 m | 0.717 m | PASS@0.8 | — | 同一场景 BC 命中 |

- **W5 在 0.5 m 口径下 0/4 命中**；run-to-run 方差极大（本地 min 0.23 / 0.65 / 0.88 / 12.16 m）。
- run6 是“早段特征/TTC 抖动 → 高增益策略振荡 → 目标出视场 → 12 m 丢失”；run6b 复现
  run5 的近距丢失/过冲；dry1 证明即使到达 0.23 m，**GPS 阈值 0.5 m 仍可能因 ~0.1 s
  链路时延不触发**（GPS−local ≈ 0.28–0.49 m，见 §2.2）。
- 当前 RL 部署二进制（2026-12-18 19:12）与 run5 的旧二进制存在 `handleTrackLost`
  搜索方向等 26 行差异；run6 测的是当前二进制。URDF 路径已迁至
  `../FPV-Intercept/assets/roc_fpv_urdf`，脚本自动探测。

### 2.2 域差距量化（`results/v5_2_ppo/analysis/domain_gap/README.md`）

由 run4/run5 的 `p1/p2/gps1/gps2/detections/odom/setpoint` 与日志重建真值得到：

1. **失败链（run5）**：最后有效检测在真值 3.21 m（bbox 244×131，顶部截断 `y=0`），
   第一帧无效 3.12 m；此时目标高 0.87–0.95 m、滚转 18.6°，相机系目标仰角 23.6–27.4° >
   竖半视场 22.49°；随后目标出上视场（丢后 0/441 帧在画面内），0.72 s 后本地最小
   0.878 m（仍在 1.5 s coast 内），+4.46 s 进入 TRACK_LOST。run4 BC 在 2.9 m 时目标
   仅高 0.48 m、滚转 12.9°，仅 7 帧/0.317 s burst、0.95 m 重捕获后命中。
2. **检测时延/帧率**：ARD `CameraInfo→RectMsg` 中位 33.9–34.5 ms、p95 46 ms；
   ARD 输出 19.8–20.5 Hz、跳过 16% 相机帧、输出 dt p95 ~100 ms、max 250–368 ms；
   真值对齐总视觉滞后 ~0.06–0.10 s → **1–2 帧 @20 Hz**（激进 1–3 帧）。
3. **丢帧形态**：pre-loss 有效率 run4 448/448、run5 602/603；6 m 内逐 0.5 m bin 均
   100% 有效。Gym 的独立 2%/帧 `miss_base` 形态错误且远距高约 10×；真实是
   **近距/截断门控的持续 burst**（7 帧短 burst vs 441 帧终止丢失）。
4. **Bbox**：SITL 等效目标尺寸 0.64–0.70 × 0.39–0.43 m（Gym 0.75×0.45 ±25% 已覆盖）；
   高频中心抖动 MAD 2.8–15.6 px（≈3–21% bbox），AR(1) ρ≈0.7–0.9；慢偏置为 EKF yaw
   收敛（起飞前 +6–10° → 跟踪 −1.5~−2.5°，p95 至 +10°）。
5. **控制/姿态**：PX4 水平加速度滞后 0.10–0.16 s、竖直 0.04–0.06 s，与 Gym
   `tau_acc=0.12` 同量级；**振荡是策略行为**：PPO vs BC 横向 |a| RMS 2.76 vs 1.57 m/s²、
   20 Hz Δa 0.90 vs 0.39、roll RMS 11.3° vs 4.7°、yaw 误差 4.0° vs 2.0°；
   yaw-rate 相关滞后 ~0.30 s。

### 2.3 Gym 能复现什么、不能复现什么（基线矩阵，`results/v5_2_ppo_dr/baselines/`）

用新诊断（`roll_rms_deg`、`lateral_action_delta_rms`、`lateral_turn_gt60_per_s`、
`gps_proxy_min`、`committed_loss`、`impairment_bursts` 等，见
`guidance_rl/eval/eval_gym.py`）评估 4 个参考策略 + 新 BC 在 4 种条件下的 26 个 run：
clean、DR（保守损伤）、SITL-like hover（20–26 m、高差 4.0–4.5 m、目标 0.68×0.41 m）、
SITL-like clean。

- **能复现**：W5 相对 BC0.8 的振荡方向一致（SITL-like：W5 roll 2.96° vs BC0.8 1.58°，
  Δa 0.69 vs 0.37，>60° 转向 0.32 vs 0.09 /s；DR：roll 5.65 vs 4.21）；W5 与
  clean DAgger1 几乎相同（W5 由其 warm-start，teacher 权重大）。
- **不能复现**：SITL 的远/中距 ±4.3 m/s² 大幅摆动和 0.5 m 附近持续丢失；SITL-like 下
  所有 Gym 策略本地 hit 96.5–99.5%，而 SITL 本地达标仅 1/4。保守损伤主要把 hit
  转为 **blind hit**（DR 下 hit_visible 降至 28.5–38.0%，blind 占 48–52%），而非
  产生 SITL 式终端丢失。
- **GPS 阈值问题**：Gym 在 local 0.5 m 处终止，因此 `gps_proxy_min` 恒 ≥ ~0.50
  （全局最小 0.504 m，`gps_proxy_hit=0%`）；SITL 会继续飞到 local min 0.23 m 才
  触发 GPS 判据。用 `gps_proxy = local + 0.10 s × closing` 可复现 SITL 三个
  失败/近失读数（0.513、0.891、1.299 m）。**结论：0.5 m GPS 命中门槛实际等价于
  本地 ≈0.2 m 级接触+较低接近速度**；这是默认切换前必须与策略问题一并处理的
  部署口径问题。
- **SITL-like 配置小瑕疵**：`spawn_az_jitter=0.30 rad` 等于水平半视场 17.24°，
  极少数 seed（如 400129）初始即在画面外（1/200，所有策略一致）；评估时按
  “未检测”单列，不影响相对比较。

---

## 3. 方法：检测域随机化 + DR 数据 + DAgger/PPO

### 3.1 可选的 SITL 感知损伤模型（`guidance_rl/envs/impairment.py`）

仅在 `env.impairment` 配置存在且 `enabled: true` 时生效；缺省/禁用时 RNG 序列与
V5.2 基线**逐位一致**（测试覆盖）。作用在感知路径（原始检测 → 策略收到的 bbox），
不改动力学/状态机/奖励/契约：

| 机制 | 实现 | 标定依据 |
|---|---|---|
| 视觉/传输时延 | 每集采样 1–3 帧（20 Hz）延迟队列 | 总视觉滞后 0.06–0.10 s；ARD 帧率/丢帧 |
| 像素/尺寸噪声 | AR(1) 相关像素抖动（ρ=0.70–0.75）+ 绝对像素下限（1–2.5 px）+ 尺寸缩放 | 高频 MAD 2.8–15.6 px；AR(1) ρ≈0.7–0.9 |
| 瞬态漏检 | `transient_miss_scale` 0.2–0.3×（**降低** Gym 2% 漏检以逼近 SITL 0.2%） | pre-loss 有效 99.8–100% |
| 近距 ARD 丢失 | 3.6–3.8 m 起线性升至 2.4–2.6 m 满 hazard；短 burst 5–12 帧 + 长尾 20–70 帧（p=0.25）+ 1–6 帧重捕获延迟 | run4 7 帧可恢复 burst；run5 3.2 m 后终止丢失 |
| 截断触发 | bbox 截断时额外 hazard（0.05–0.10） | run5 失锁帧顶部截断 `y=0` |
| 角度偏置 | 每集 u/v 恒定偏置（评估 ±4° / 训练 ±5°；v −1~+3°） | EKF yaw 收敛导致的慢偏置 |
| 奖励平滑 | DR 配置 `w_smooth 0.05→0.10` | SITL PPO 横向 Δa 0.90 vs BC 0.39 |

配置：
`configs/svpn_ttc_v5_2_ppo_dr.yaml`（训练，75% 受损/25% clean）、
`..._dr_eval.yaml`（保守评估，100% 受损）、
`..._dr_circle.yaml`（Stage-A 采集/BC，circle 0.40 / RW 0.30 / sinusoidal 0.15 / hover 0.15）、
`..._dr_sitl_like.yaml`（保守损伤 + SITL hover 几何；seed 400000+）、
`..._dr_sitl_like_clean.yaml`（同几何、无损伤参考）。
目标概率在训练/DR 评估保持交付的 0.25/0.25/0.35/0.15，保证与 W5 可比；仅在
Stage-A 数据采集/BC 提高 circle 占比。

### 3.2 Stage-A DR 数据与 DAgger（`scripts/build_v5_2_dr_warmstart.sh`）

- 教师：SVPN-HG80（8.0/6.0/10.0），0.5 m；初始 = 上一轮 clean Stage-A
  `bc_policy_v5_2_hg80_dagger1.pt`；种子 820000+/830000+/840000+ 与旧数据/选择/测试集不相交。
- 采集：teacher train 900 集（136,653 transitions，教师 hit 81.2%）、val 150 集
  （22,236，81.3%）；DAgger R1 300 集（46,043 新 transitions，β 0.65→0.10）；R2 300 集
  （β 0.55→0.10）；最终聚合 1500 集 / 227,280 transitions，教师 hit 81.1%。
- BC：warm 18 epochs（val 0.004116）；DAgger1 12 epochs（0.003968）；
  DAgger2 12 epochs（**0.003774**，best epoch 6）→
  `checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt`（meta 见同目录）。
- **两轮 DAgger 是必要的**：warm/DAgger1 在受损 SITL-like 下分别只有 87.5%/85.5%
  且出现 13/10 次触地（对高目标垂直控制失稳）；DAgger2 恢复到 99.0%、0 次触地。

### 3.3 PPO 臂（`scripts/run_v5_2_ppo_dr_arms.sh`）

均从 `bc_policy_v5_2_sitl_dr_dagger2.pt` 初始化，DR 训练配置，32×256、150k steps、
GRU 冻结、lr 3e-5、critic lr 1e-3、warmup 2、`w_smooth=0.10`、每 2 update 评估并
保存 `updNN.pt`：

| 臂 | teacher BC | pi_weight | anchor | 目的 |
|---|---:|---:|---:|---|
| `main` | 2.0（HG80） | 0.2 | 0.2 | teacher-heavy（W5 配方）在 DR 下的鲁棒性 |
| `reward_only` | 0.0 | 1.0 | 0.2（close scale 1.0） | **reward 独立贡献**：去掉教师蒸馏，仅 reward+anchor |

内部选择：target 0.5 m mixed 100 + circle 30 + baseline@0.8 gate（与 W5 相同），
但评估环境为混合 DR（75% 受损）；最终候选再用离线 clean/DR/SITL-like 200 回合复选。

---

## 4. 结果

### 4.1 Stage-A DR BC（`checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt`）

| 条件（mixed 200，r=0.5） | hit | hit_visible | circle | minD | roll RMS | Δa | commit |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean selection | **94.0%** | 91.5% | **90.0%** | 0.524 | 4.92° | 2.09 | 10.9% |
| clean selection r=0.8 | 96.5% | 92.5% | 93.3% | 0.808 | — | — | — |
| DR 保守（200） | 86.0% | 38.0% | **83.3%** | 0.608 | 6.02° | 0.85 | 27.2% |
| SITL-like（200，seed 400000） | 99.0% | 46.0% | — | 0.624 | 4.07° | 0.77 | 7.4% |
| 对照 W5 clean | 94.5% | 91.0% | 86.7% | 0.531 | 4.89° | 1.61 | 10.3% |
| 对照 W5 DR | 88.5% | 37.0% | 73.3% | 0.579 | 5.65° | 0.82 | 24.7% |
| 对照 clean DAgger1 clean | 93.0% | 91.0% | 90.0% | 0.534 | 4.86° | 1.63 | 11.9% |

- DR Stage-A 在 **clean 上不掉点**（94.0% vs W5 94.5%），**circle 90.0%**（W5 86.7%，
  r=0.8 93.3% vs 90.0%）；DR 下 mixed 86.0%、circle 83.3%（W5 73.3%，+10pp）。
- 代价：roll/Δa 仍为 teacher-level（SITL-like 4.07°/0.77 vs W5 2.96°/0.69，
  BC0.8 1.58°/0.37），说明振荡主要来自 HG80 教师/数据，而非 PPO 阶段。

### 4.2 PPO 两臂内部评估（训练配置，mixed 100 / circle 30 / base0.8 100）

| 臂 | best update | target@0.5 | circle | baseline@0.8 | minD | 备注 |
|---|---|---:|---:|---:|---:|---|
| BC init | — | 79.0% | 70.0% | 86.0% | 0.644 | 同一混合受损评估 |
| main | upd16 | 81.0% | 76.7% | 90.0% | 0.592 | 全程 73–81%，upd6/upd8 有回落 |
| reward_only | upd6 | **85.0%** | 70.0% | **91.0%** | 0.585 | 前 8 update 稳定优于 init，后段退化 |

- `main` 臂 teacher-heavy 在 DR 下更不稳定（upd6/upd8 回落至 73–79%），提示高增益
  教师标签在受损观测下会放大振荡；最终按离线 clean+DR+SITL-like 复选。
- **reward 独立贡献（诚实结论）**：去掉 teacher BC 的 `reward_only` 臂在训练期
  100 回合 DR 选择上把 target hit 79.0→85.0%（+6pp）、minD 0.644→0.585 m；但
  离线独立 200 回合复评时 DR 为 82.5%（BC init 86.0%）、clean 91.0%（init 94.0%）、
  clean circle **93.3%**（init 90.0%）、SITL-like 99.5%、gps<1.0 70.5%（init 68.5%）。
  即 reward-only 在 circle 与 GPS 代理上有正向信号、但整体 hit 未能稳定超过 BC
  init；**reward 的独立 hit 贡献仍未被证明**，与上一轮结论一致。相对地，主候选的
  增益更多来自 DR Stage-A/DAgger 与 teacher-heavy PPO 的可见命中保持。

### 4.3 候选离线复选（clean / DR / SITL-like，mixed 200，r=0.5）

| 候选 | clean hit / vis / circle / minD | DR hit / vis / blind / circle / minD | SITL-like hit / vis / minD / roll / Δa / gps<1.0 |
|---|---|---|---|
| **main_upd16（选中）** | **93.5 / 92.0 / 86.7 / 0.529** | **86.5 / 45.0 / 48.0 / 83.3 / 0.605** | 99.0 / 50.0 / 0.612 / 3.92° / 0.78 / 0.66 |
| main_upd10 | 92.5 / 91.0 / 90.0 / 0.547 | 87.5 / 38.0 / 49.5 / 73.3 / 0.628 | 99.0 / 43.0 / 0.611 / 4.15° / 0.76 / 0.685 |
| main_upd14 | 93.0 / 90.0 / 86.7 / 0.530 | 83.5 / 40.0 / 43.5 / 86.7 / 0.637 | 99.0 / 44.0 / 0.611 / 3.93° / 0.76 / 0.700 |
| main_last19 | 92.0 / 88.5 / 90.0 / 0.527 | 85.5 / 36.0 / 49.5 / 80.0 / 0.629 | 99.5 / 51.5 / 0.611 / 3.84° / 0.77 / 0.655 |
| reward_upd04 | 91.0 / 89.0 / **93.3** / 0.524 | 82.5 / 36.5 / 46.0 / 73.3 / 0.620 | 99.5 / 45.0 / 0.612 / 4.12° / 0.77 / 0.705 |
| 参照 W5 | 94.5 / 91.0 / 86.7 / 0.531 | 88.5 / 37.0 / 51.5 / 73.3 / 0.579 | 99.0 / 50.5 / 0.612 / 2.96° / 0.69 / 0.655 |
| 参照 BC-DR dagger2 | 94.0 / 91.5 / 90.0 / 0.524 | 86.0 / 38.0 / 48.0 / 83.3 / 0.608 | 99.0 / 46.0 / 0.624 / 4.07° / 0.77 / 0.685 |

选择 `main_upd16`：在 clean 基本不掉点（−0.5pp vs BC-DR、−1.0pp vs W5）的前提下，
DR 可见命中 45.0%（W5 37.0%，+8pp）、blind 占比 48.0%（W5 58.2%）、circle 83.3%
（W5 73.3%，+10pp），SITL-like 99.0%、roll 3.92°（BC-DR 4.07°；仍高于 W5 2.96°，
振荡未完全解决）。`main_upd14` gps<1.0 70.0% 最高但 DR hit 低；`main_last19`
SITL-like 99.5% 但 clean 仅 92.0%；`reward_upd04` clean circle 93.3% 最高但 clean
mixed/DR 掉点。

### 4.4 最终测试与 circle

候选 `checkpoints/ppo_policy_v5_2_dr.pt`（= main upd16，ONNX
`src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx`，parity 8.94e-7）：

| 测试（seeds 950000/1700000，400 mixed） | r=0.5 hit | hit_visible | blind | minD | circle | r=0.8 hit | circle |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PPO-DR（本轮）** | **92.0%** | 90.5% | 1.5% | 0.521 | **82.0%** | **96.5%** | **87.5%** |
| W5（上一轮冻结） | 91.3% | 89.2% | 2.0% | 0.535 | 79.0% | 95.0% | 83.5% |
| HG80 教师 | 92.8% | 89.8% | 3.0% | 0.516 | 83.0% | 96.8% | 91.0% |
| clean DAgger1 | 89.2% | 87.0% | 2.2% | 0.537 | 80.0% | 95.0% | 84.5% |

- **circle 残差**：final circle 79.0% → **82.0%**（+3.0pp），与 HG80 教师 83.0% 的差
  从 4.0pp 缩到 **1.0pp**；r0.8 circle 83.5%→87.5%（+4.0pp）。
- clean final mixed 92.0%（+0.7pp vs W5；逐 seed 93.0/91.0 vs W5 91.0/91.5）、
  r0.8 96.5%（+1.5pp），无回归。
- DR final（seeds 950000/1700000，r0.5）：86.5%（circle 73.5%、visible 35.2%）；
  DR 选择 86.5%、circle 83.3%。W5 DR 选择 88.5%/circle 73.3%。
- SITL-like 留出 seed 450000：r0.5 96.5%（hover_escape 100%，mean minD 被 ~7 个
  初始在画面外的 az-edge 回合抬高）；r0.25 91.0%、hover_escape 96.7%、
  hover_escape minD **0.234 m**。深度 0.25 m 选择（seed 400000）：PPO-DR
  hover_escape 96.7%/minD 0.234 vs W5 90.0%/0.256、BC-DR 90.0%/0.575。
  但即使 local 0.25 m，`gps_proxy = local + 0.1 s × closing` 均值 ~0.72 m（<0.6 仅
  ~53%），再次说明 0.5 m GPS 门槛需要部署侧时延补偿/口径校准。

### 4.5 新模型 SITL 复跑（@0.5 m ×5、BC@0.5 ×3、@0.6、@0.8）

使用 `src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx`、hover `(5,5,−10)`、
settled-target gate、当前 19:12 二进制；每 run 约 58–70 s，全部 `PROCS_NONE`，
推理 errors=0、deadline_misses 0–1、setpoint 限幅内、yaw 有限。完整日志/CSV 与
时延反演见 `results/v5_2_ppo/sitl_ppo_dr_runs/`（`variance_all_tables.md`）：

| run | 模型/阈值 | 本地 min | GPS min | 节点 min | 判定 | TRACK_LOST | 备注 |
|---|---|---:|---:|---:|---|---|---|
| PPO-DR run1 | PPO@0.5 | **0.174 m** | **0.404 m** | 0.474 m | **PASS** | — | `event=hit` |
| PPO-DR run2 | PPO@0.5 | **0.235 m** | 0.539 m | 0.539 m | FAIL_GPS_HIT_MISSED | +4.01 s | 过靶后丢失 |
| PPO-DR run3 | PPO@0.5 | **0.365 m** | 0.737 m | 0.737 m | FAIL_GPS_HIT_MISSED | +4.08 s | 过靶后丢失 |
| PPO-DR run4 | PPO@0.5 | **0.129 m** | 0.575 m | 0.575 m | FAIL_GPS_HIT_MISSED | +4.15 s | 近接触仍 GPS 未过阈 |
| PPO-DR run5 | PPO@0.5 | **0.353 m** | 0.601 m | 0.601 m | FAIL_GPS_HIT_MISSED | +4.32 s | 过靶后丢失 |
| PPO-DR @0.6 | PPO@0.6 | 0.405 m | 0.602 m | 0.602 m | FAIL_GPS_HIT_MISSED | +4.05 s | 差 0.002 m |
| PPO-DR @0.8 | PPO@0.8 | 0.490 m | 0.608 m | 0.797 m | **PASS** | — | `event=hit` |
| BC@0.5 #1 | BC@0.5 | 0.215 m | 0.398 m | 0.398 m | **PASS** | — | `event=hit` |
| BC@0.5 #2 | BC@0.5 | 0.236 m | 0.552 m | 0.552 m | FAIL_GPS_HIT_MISSED | +4.11 s | 过靶后丢失 |
| BC@0.5 #3 | BC@0.5 | 0.126 m | 0.440 m | 0.498 m | **PASS** | — | `event=hit` |
| W5 run5 | W5@0.5 | 0.877 m | 1.299 m | 1.299 m | FAIL_POLICY_MISS | +3.76 s | 参考 |
| W5 run6 | W5@0.5 | 12.161 m | 12.236 m | 12.237 m | FAIL_POLICY_MISS | +7.96 s | 远距振荡丢目标 |
| W5 run6b | W5@0.5 | 0.654 m | 0.891 m | 0.891 m | FAIL_POLICY_MISS | +3.89 s | 参考 |
| W5 dry1 | W5@0.5 | 0.231 m | 0.513 m | 0.513 m | FAIL_GPS_HIT_MISSED | +11.85 s | 目标未稳定 |
| BC run4 | BC@0.8 | 0.229 m | 0.717 m | 0.717 m | **PASS** | — | 历史参考 |

- **策略侧结论**：新 PPO 5/5 次本地 min <0.5 m（0.129–0.365 m），且失败 run 的
  TRACK_LOST 都在最近点后 4.0–4.3 s；冻结 W5 仅 1/4 次本地 <0.5 m 且 0/4 hit。
  即“策略到不了 0.5 m / 远距振荡丢目标”的域差距已被消除。
- **GPS 门槛结论**：所有 run 的 GPS→local 差值 0.4–0.7 m，反演时延 **0.09–0.12 s**；
  接近速度 4.8–6.5 m/s。`0.5 m` GPS 命中因此是“本地 ≤~0.2 m 且时序恰好”的事件：
  run4 本地 0.129 m 仍因 GPS 0.575 m 未触发；PPO@0.6 本地 0.405 m/GPS 0.602 m
  差 0.002 m。新 PPO@0.5 GPS 命中 1/5，BC@0.5 2/3（差异在 GPS 噪声/时序内，
  GPS EPH 中位 0.9 m，本身大于 0.5 m 阈值）；@0.8 m 命中稳定。
- **安全/过冲**：本地 min 0.126–0.174 m 已属接触/碰撞级（x500 尺寸 ~0.3–0.4 m）；
  PASS 轮目标被撞离 1.29–7.31 m；PPO@0.8 为干净掠过（target knock 0.02 m）。
  若验收要求“命中但不碰撞”，需把过靶速度/最小距离一起纳入判据。
- **参数对照注意**：PPO run 使用 `hit05_params.yaml`（`max_jerk=25`，与 Gym 训练
  `safety.max_jerk=25` 一致）；BC@0.5 对照使用交付默认 `params.yaml`
  （`max_jerk=10`），因此 BC 与 PPO 的 SITL 绝对值不是完全同参数对照；但 GPS 门槛
  结论在各自参数下均成立。**若将来把 PPO 设为默认，除 `model_path`/`hit_radius`
  外还需把 `max_jerk` 同步为 25**。
- 复现：`results/v5_2_ppo/sitl_ppo_dr_runs/README.md`（10 新 run + 参考，
  `variance_all_tables.md`）、`scripts/run_sitl_eval.sh`、
  `scripts/sitl_eval/summarize_runs.py`。

---

## 5. 归因与限制

- 归因层次（沿用上一轮规范）：干净基线 BC0.8 → HG80 教师/Stage-A（clean）→ DR
  感知损伤 + 两轮 DAgger（DR Stage-A）→ Stage-B PPO（main teacher-heavy vs
  reward-only）。实际增益需区分：DR 数据/DAgger、reward/PPO、SITL 域差距。
- **本轮主要发现**：
  1. 冻结 W5 在 0.5 m SITL 下 0/4 命中，失败模式多样（12.2 m 振荡丢目标 / 0.65–0.88 m
     近失 / 0.23 m 但 GPS 0.513 m）；单次 SITL 不足以判定策略，需 3–5 次重复。
  2. Gym 损伤模型能捕捉 SITL 的近距丢检测、时延/抖动和振荡方向，但**不能**复现
     远距 ±4.3 m/s² 振荡与 0.5 m GPS 阈值问题；因此 Gym 通过 ≠ SITL 通过。
  3. 0.5 m **GPS** 命中门槛在 ~0.1 s GPS/链路时延、5–6.5 m/s 接近速度下对应本地
     ~0.2 m 级深接近：新候选 5/5 本地 <0.5 m（0.129–0.365 m），但 GPS hit 1/5；
     BC@0.5 2/3 PASS；PPO@0.6 差 2 mm、PPO@0.8 PASS。GPS−local 差 0.4–0.7 m
     （反演时延 0.09–0.12 s），且 GPS EPH 中位 0.9 m > 0.5 m 阈值；建议部署侧做
     时延补偿/EKF 相对位置，或把 GPS 阈值校准到 0.8–1.0 m 并重复验证。
  4. DR Stage-A + 2 轮 DAgger 是 SITL 本地命中的主要贡献：clean 不掉点
     （94.0% vs 94.5%）、circle 提升（90.0% vs 86.7%）、DR circle 提升
     （83.3% vs 73.3%），并把 SITL 本地最小从 W5 的 0.23–12.16 m 收敛到
     0.13–0.37 m（5/5 <0.5 m）。
  5. PPO 候选（main upd16）相对 BC-DR init：DR 可见命中 38.0→45.0%（blind 占比
     48.0%）、DR circle 持平 83.3%、clean final 92.0%/circle 82.0%（W5
     91.3%/79.0%）、SITL-local 5/5。**reward-only** 内部选择 +6pp 但离线
     200 回合未复现（82.5% vs init 86.0%），仅 clean circle 93.3%（+3.3pp）与
     gps<1.0 70.5%（+2.0pp）有正向信号；reward 独立 hit 贡献仍不稳健。
  6. **振荡未完全解决**：新候选 SITL-like roll 3.92°（BC-DR 4.07°，W5 2.96°）、
     Δa 0.78（W5 0.69）；teacher-heavy 标签仍带高增益振荡特征。
- 限制：DR 预设为工程标定（n=1 hit + 1 fail 证据，部分参数为保守估计）；SITL
  复跑仅 hover 单场景；Gym `hit_radius=0.5` 为本地几何口径，与部署 GPS 口径不同。

---

## 6. 默认切换建议

- **暂不切换默认**（仍为 BC/0.8）。新候选把策略侧 0.5 m 本地命中做到 5/5
  （local 0.129–0.365 m、无命中前 TRACK_LOST），但 0.5 m **GPS** 命中仅 1/5；
  BC@0.5 单模型仅改阈值也仅 2/3，且 GPS EPH 中位 0.9 m > 0.5 m 阈值、反演时延
  0.09–0.12 s。阻塞点已从“策略/域差距”转为“GPS 命中判据口径”。
- 若要启用 0.5 m 能力，建议二选一（需另行评审）：
  (a) 部署侧命中判据改为**时延补偿 GPS 距离**或两机 **EKF 本地相对位置**，
      再用 PPO-DR@0.5 复跑 ≥3–5 次；
  (b) 沿用 GPS 判据，把 `hit_radius` 校准到 **0.8–1.0 m**（对应本地 ~0.3–0.5 m）：
      PPO@0.8 单次 PASS 但余量仅 3.1 mm（node 0.797）、PPO@0.6 差 2.0 mm，
      因此需 ≥3–5 次重复确认，优先 0.9–1.0 m 或做时延补偿。
  若采用 PPO，还必须同步 `max_jerk=25`（见 §4.5 参数对照注意）。
- 若只做最小改动验证 0.5 m 本地口径：可保持 BC/0.8 为默认，把 PPO-DR 作为
  候选（`model_path:=...ppo_policy_v5_2_dr.onnx hit_radius:=0.5`），并补做
  BC@0.5 / PPO@0.5 各 5–10 次 SITL 重复；当前 n=5/3 的 1/5 vs 2/3 不具统计显著性。
- 模型侧结论：新候选在 clean final（92.0%/circle 82.0%）与 circle 残差上优于
  W5（91.3%/79.0%），SITL 本地命中从 1/4 提到 5/5；可作为 0.5 m 交付的首选
  策略候选。若默认保持 BC/0.8，则本轮改动全部为新增资产，不影响既有交付。

---

## 7. 复现命令与文件索引

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept-V5.2
export PYTHONPATH=.

# 测试（含 impairment / 诊断字段）
python3 -m pytest guidance_rl/tests -q

# Stage-A DR 数据 + 2 轮 DAgger + BC
./scripts/build_v5_2_dr_warmstart.sh

# PPO 两臂（main + reward_only）
STEPS=150000 EVAL_WORKERS=5 ./scripts/run_v5_2_ppo_dr_arms.sh all

# 候选快速筛选 / 离线评估
python3 scripts/screen_v5_2_ppo_dr_candidates.py --ckpt name=path ...
POLICY=ppo CKPT=... TAG=... EVAL_GROUPS="clean dr sitl_like" RADII="0.5" \
  MIXED=200 PER_MODE=30 OUT_ROOT=results/v5_2_ppo_dr/candidates/<tag> \
  ./scripts/eval_v5_2_ppo_dr.sh
python3 scripts/analyze_v5_2_ppo_dr.py --root results/v5_2_ppo_dr/candidates \
  --out results/v5_2_ppo_dr/candidates/analysis.md

# SITL 复跑（先确认无其他重负载任务）
MODEL_PATH=$PWD/src/uav_rl_guidance/models/<model>.onnx \
  scripts/run_sitl_eval.sh --mode ppo --model-tag <tag> \
  --out results/v5_2_ppo/sitl_<tag>_run1
python3 scripts/sitl_eval/summarize_runs.py results/v5_2_ppo/sitl_<tag>_run{1,2,3} \
  --out results/v5_2_ppo/sitl_<tag>_variance.json
```

| 内容 | 路径 |
|---|---|
| 域差距分析（run4/run5、损伤规格、SITL-like 协议） | `results/v5_2_ppo/analysis/domain_gap/README.md` |
| SITL run6 复测与方差（run5/run6/run6b/dry1） | `results/v5_2_ppo/sitl_run6_ppo05_repro/README.md`、`variance_summary.json` |
| SITL 自动化脚本 | `scripts/run_sitl_eval.sh`、`scripts/sitl_eval/` |
| 基线矩阵（clean/DR/SITL-like） | `results/v5_2_ppo_dr/baselines/{README,analysis,diagnostics_extended}.md` |
| 新损伤模型 + 测试 | `guidance_rl/envs/impairment.py`、`guidance_rl/tests/test_impairment.py` |
| DR 配置 | `configs/svpn_ttc_v5_2_ppo_dr*.yaml` |
| Stage-A DR 数据 | `data/v5_2_sitl_dr/`（900+150 teacher；DAgger R1/R2 聚合 1200/1500 集） |
| Stage-A DR 模型与谱系 | `checkpoints/ppo_v5_2_dr/`、`checkpoints/bc_policy_v5_2_sitl_dr_dagger2.{pt,meta.json,metrics.csv}` |
| PPO 两臂 | `checkpoints/ppo_v5_2_dr/{main,reward_only}/`、`results/v5_2_ppo_dr/experiments/logs/` |
| 候选评估 | `results/v5_2_ppo_dr/candidates/`、`results/v5_2_ppo_dr/screen.json` |
| 新候选 ONNX | `src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx`（+meta） |
| 新 SITL 复跑（PPO@0.5 ×5、BC@0.5 ×3、PPO@0.6、PPO@0.8） | `results/v5_2_ppo/sitl_ppo_dr_runs/`（`variance_all_tables.md`、`variance_*.json`）、`results/v5_2_ppo/sitl_ppo_dr_run{1..5}/`、`sitl_bc05_control{,_rep2,_rep3}/`、`sitl_ppo_dr06_run1/`、`sitl_ppo_dr08_run1/` |
