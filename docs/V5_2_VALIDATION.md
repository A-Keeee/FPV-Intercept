# V5.2 验证记录与限制

> **迭代 2（2026-12-20）**：PPO-DR 候选在 clean final 92.0%/circle 82.0%（r0.5）、
> 96.5%/87.5%（r0.8）；SITL @0.5 m 本地 5/5 <0.5 m、GPS 命中 1/5（BC@0.5 2/3、
> PPO@0.8 PASS）。详见 [V5_2_PPO_SITL_ITERATION.md](V5_2_PPO_SITL_ITERATION.md)；
> 原始 SITL/评估证据位于 `../FPV-Intercept-V5.2/results/`。默认部署仍为 BC/0.8。

> 本页只记录**实际执行过**的验证与产物；未执行/未通过的项明确标出。
> 日期：2026-12-17（2026-12-18 追加 PPO 调优验证）；环境：Ubuntu 22.04、RTX 3060、ROS 2 Humble、PX4 SITL、
> Gazebo Harmonic 8.15、PyTorch 2.11+cu128、ONNX Runtime 1.27。
>
> 主仓库当前不包含 `data/`、`results/` 等大体积过程产物；文中这些路径是
> V5.2 交付证据位置，可用脚本重新生成或从 `../FPV-Intercept-V5.2/` 复制。

---

## 1. 结论摘要

| 验证项 | 结果 | 证据 |
|---|---|---|
| 相机几何修正（Python/C++/ONNX/数据） | 通过 | GTest + Python 测试 + 探针实验 |
| 动作契约 2（加速度 + 期望 yaw） | 通过 | 单元测试、ONNX parity、SITL setpoint 记录 |
| Python 测试 | **56 passed**（含 PPO reward/logprob/GRU 分层 LR/批量评估） | `guidance_rl/tests` |
| C++ GTests | **11 + 9 = 20 passed** | `test_svpn_ttc_controller`、`test_svpn_ttc_accel` |
| ROS 2 colcon 构建 | 通过 | `uav_common_msg`、`px4_msgs`、`uav_rl_guidance`、`uav_vision_svpn_ttc`、`roc_fpv_camera`、`uav_ard_mav`、`uav_target_sim` |
| 数据集 schema 8 / seed 隔离 | 通过 | `validate_bc_data`、`eval_suite` 审计 |
| ONNX 导出 + PyTorch/ORT parity | 通过 | `max_abs_diff ≈ 6.6e-7` |
| PPO ONNX 导出 + parity | 通过 | `ppo_policy_v5_2.onnx`，`max_abs_diff=5.96e-07` |
| Gym selection（seed 700000） | 完成 | B2 90% mixed / 73.3% circle，优于教师 89% / 63.3% |
| Gym 最终测试（seed 950000 / 1700000） | 完成 | BC 86.5%/90.0% mixed；教师 86.5%/87.5% |
| PX4/Gazebo SITL（V5.1 失败场景） | **B2 命中 0.718 m（run3）/ 0.717 m（run4，最终代码+ONNX）** | `results/v5_2_sitl_run3_calibrated_bc/`、`results/v5_2_sitl_run4_final_binary/` |
| SITL run5（0.5m PPO 候选） | **未通过**（FAIL_POLICY_MISS：本地最小 0.877 m、GPS 1.299 m、TRACK_LOST） | `results/v5_2_ppo/sitl_run5_hit05/` |
| PPO Gym final（0.5m） | **91.3%**（BC 82.0%，+9.3pp）；0.8m 95.0%（BC 88.2%） | `results/v5_2_ppo/final/` |
| 真机 / Orin NX / 实飞 | **未验证** | 见 §7 |

---

## 2. Python 静态/单元测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. python -m pytest guidance_rl/tests -q
# 56 passed
python scripts/check_v5_contract.py
# 全部 PASS
```

覆盖：

- `feature_version=5`、26-D 顺序、动作编码/解码、相对 yaw 跨 ±π；
- 正立 `R_C2B`：body-right → image-right、body-down → image-down；
- 旧滚转矩阵/旧 feature_version/旧 schema 被拒绝；
- dataset schema 8（`camera_to_body`、mask、行为来源、seed 对齐/隔离）；
- GRU reset 契约与闭环环境有限性；
- C++ 关键契约静态检查（feature 5、schema 8、动作 2、20 Hz、相机矩阵、
  丢失计数按策略帧、异步总年龄、`repeat_latest_observation=false`）；
- C++ 相机矩阵与 Python `R_C2B` 一致。

---

## 3. C++ 构建与 GTest

```bash
./scripts/build_v5_2_ros.sh
# Summary: uav_common_msg, px4_msgs, uav_rl_guidance, uav_vision_svpn_ttc 构建成功

source /opt/ros/humble/setup.bash
source install/setup.bash
./build/uav_rl_guidance/test_svpn_ttc_controller     # 11 passed
./build/uav_vision_svpn_ttc/test_svpn_ttc_accel     # 9 passed
```

> 上述 GTest 在本机构建阶段实际执行通过，日志保存于
> `results/v5_2_diagnostics/gtest_uav_rl_guidance.log` 与
> `gtest_uav_vision_svpn_ttc.log`；交付时裁剪 `build/`，重新构建后即可再次运行。

SITL 额外构建：`roc_fpv_camera`、`uav_ard_mav`、`uav_target_sim` 均成功。
C++ 审计还验证：

- 旧 feature 4 ONNX、滚转矩阵 ONNX、schema 7 ONNX 被节点拒绝；
- 合成“图像右上方目标”在修正后 RL 节点与独立 SVPN 节点产生一致的 yaw/加速度方向；
- 按 60 Hz 无效检测流测试丢失计数：brake 约 1.5 s、TRACK_LOST 约 4.5 s
  （旧实现约 0.5 s / 1.5 s）；
- CPU/CUDA EP 均可加载并运行新 ONNX（本机 CPU 推理即可满足 20 Hz）。

---

## 4. 数据验证

| 数据 | Episodes | Transitions | Actor-owned | 状态机 override | Seeds |
|---|---:|---:|---:|---:|---|
| 标定训练 | 1800 | 230,531 | 180,411 | 50,120 | 120000–121799 |
| 标定验证 | 200 | 24,878 | 19,876 | 5,002 | 220000–220199 |
| DAgger R1 聚合 | 2100 | 268,677 | 210,456 | 58,221 | 120000–121799 + 620000–620299 |

- `validate_bc_data` 通过；train/validation/DAgger 的 episode seeds 无重叠；
- 标定数据 `fov_risk` 均值约 0.47，`>=0.8` 高风检帧约 20.4%；目标框宽高比均值
  为正（宽>高），`los_d` 均值约 −0.08（目标偏上），与 SITL 物理场景一致；
- 旧 V5.1/rolled 数据不在 V5.2 训练路径中。

---

## 5. 闭环评估

### 5.1 选择集（seed 700000；mixed 100，单模式各 30）

| 策略 | mixed hit | FOV lost | visible | mean min d | circle hit | sinusoidal | random | hover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SVPN-TTC | 89.0% | 11.0% | 90.0% | 0.878 m | 63.3% | 100% | 100% | 100% |
| B1 标定 warm | 86.0% | 14.0% | 87.9% | 0.891 m | 73.3% | 100% | 100% | 100% |
| **B2 最终** | **90.0%** | **10.0%** | **90.5%** | **0.891 m** | **73.3%** | 100% | 100% | 100% |
| B3 warm3 | 88.0% | 12.0% | 89.4% | 0.882 m | 70.0% | 100% | 100% | 100% |
| C DAgger R1 | 88.0% | 12.0% | 89.3% | 0.884 m | 73.3% | 100% | 100% | 100% |

B2 的 mixed 比教师高 1 个百分点、circle 高 10 个百分点；B3/C 的 val loss 更低
但 selection 更差，因此最终选择 B2。

### 5.2 最终测试（模型冻结后）

**seed 950000**（mixed 200 + 每模式 100；与 V5.1 历史测试同起点）：

| 模式 | BC hit | BC FOV lost | BC visible | BC min d | SVPN hit | SVPN FOV lost | SVPN visible |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 86.5% | 13.5% | 87.8% | 0.909 m | 86.5% | 13.5% | 87.6% |
| circle | 69.0% | 31.0% | 67.5% | 1.049 m | 67.0% | 33.0% | 67.8% |
| sinusoidal | 95.0% | 5.0% | 94.8% | 0.837 m | 93.0% | 7.0% | 93.5% |
| random_walk | 98.0% | 2.0% | 96.7% | 0.811 m | 97.0% | 3.0% | 95.9% |
| hover_escape | 100.0% | 0.0% | 98.0% | 0.789 m | 100.0% | 0.0% | 98.2% |

**seed 1700000**（mixed 200 + 每模式 100；V5.2 新盲测）：

| 模式 | BC hit | BC FOV lost | BC visible | BC min d | SVPN hit | SVPN FOV lost | SVPN visible |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 90.0% | 10.0% | 90.1% | 0.864 m | 87.5% | 12.5% | 88.6% |
| circle | 74.0% | 26.0% | 73.1% | 0.957 m | 71.0% | 29.0% | 72.0% |
| sinusoidal | 96.0% | 4.0% | 95.4% | 0.811 m | 95.0% | 5.0% | 94.8% |
| random_walk | 94.0% | 6.0% | 93.9% | 0.811 m | 95.0% | 5.0% | 94.6% |
| hover_escape | 100.0% | 0.0% | 98.0% | 0.789 m | 100.0% | 0.0% | 97.9% |

合并两个 seed（每个 600 回合）：

- BC 总命中 1079/1200（89.9%），SVPN 1066/1200（88.8%）；
- 配对结果：BC 相对 SVPN **28 个 lost→hit、15 个 hit→lost**；
- mixed 合并：BC 353/400（88.25%），SVPN 348/400（87.0%）；
- BC 的 action saturation 约 0.23%–0.25%，SVPN 约 1.1%（BC 输出更平滑/少饱和）；
- BC 与教师动作 L2 差异约 0.076–0.077（含状态机 override 帧的影响）。

结果文件：`results/v5_2_final/{bc,svpn}_seed{950000,1700000}/`（`summary.json` 与
`episodes.csv`）。ground/timeout rate 均为 0。

### 5.3 旧模型/几何探针

来自 `results/v5_2_diagnostics/`（由独立探针复制）：

| 模型/几何 | 评估 | Hit | FOV Lost | Visible |
|---|---|---:|---:|---:|
| V5.2-rolled BC，滚转几何 | mixed 200 | 90.5% | 9.5% | 90.5% |
| V5.2-rolled BC，**正立几何** | mixed 100 | **41.0%** | **57.0%** | 51.0% |
| SVPN teacher，滚转几何 | mixed 200 | 91.0% | 9.0% | 90.8% |
| SVPN teacher，**正立几何** | mixed 100 | 90.0% | 10.0% | 89.3% |

同模型仅改相机矩阵就从 90.5% 跌到 41.0%，而教师不变；这是相机滚转根因的直接
控制变量证据。

---

## 6. SITL 验证

目标场景与 V5.1 失败 run 一致：悬停目标 local NED `(5,5,−10)`，拦截机起飞 6 m；
目标在图像左/上边缘，初始 FOV risk 约 0.5–0.8。

| 运行 | 制导/模型 | 最小距离 | 结果 | 关键观察 |
|---|---|---:|---|---|
| V5.1 `logs_20261217_000420` | V5.1 BC（滚转、30 Hz、yaw rate） | 16.46 m | 未命中 | FOV risk→1.0，目标出视场 |
| V5.2 run1 | B0（修相机、未标定目标） | 1.4609 m | 未命中（过冲） | 能看到并跟踪目标；目标框尺度和高度与训练不符 |
| V5.2 run2 | 独立 SVPN-TTC（原增益 3.5/2.5/4.5） | 0.6316 m | 命中 | 同场景可行性对照；2026-12-21 起部署默认已同步为 HG80 8/6/10，尚未单独 SITL 复测 |
| V5.2 run3 | B2 最终模型（audit 修复前二进制） | 0.7182 m | **命中** | 20 Hz；CPU 推理 avg 0.183 ms / p95 0.367 ms / max 0.972 ms；deadline misses=0；4585 条 setpoint 全部 yaw 有限、yawspeed NaN |
| **V5.2 run4** | **B2 最终模型（最终二进制 + 最终 ONNX）** | **0.7166 m** | **命中** | 20 Hz；CPU 推理 avg 0.514 ms / p95 0.957 ms / max 1.692 ms；deadline misses=0；6511 条 setpoint 全部 yaw 有限、yawspeed NaN |

SITL 证据目录：

- `results/v5_2_sitl_run1/`：B0 运行日志、检测/位置/CSV（原始 ULog 已裁剪）；
- `results/v5_2_sitl_run2_svpn_control/`：SVPN 对照、检测/位置/setpoint CSV；
- `results/v5_2_sitl_run3_calibrated_bc/`：B2 首次命中、检测/位置/setpoint CSV；
- `results/v5_2_sitl_run4_final_binary/`：最终二进制 + 最终 ONNX 复测命中、检测/位置/setpoint CSV。

> **2026-12-28/29 独立 SVPN-TTC 调参补充**：HG80 在悬停 SITL 上出现明显横向
> 振荡与末端过冲，且 `(5,5,−5)` 多次 GPS 最小 0.60–0.61 m 未触发 0.6 m 命中后
> 丢失目标；平滑稳态组合（增益 5/4/6.5、LOS τ=0.15、jerk=15、yaw 0.20/0.6、
> 阻尼 0.25）保存在 `params_new.yaml`，抖动/末端速度更低但平均命中约 9.8 s。
> 纯追击组合 `params_best.yaml`（`params_new` 仅去掉阻尼）在悬停+随机游走
> 6/6 GPS 命中、平均 6.79 s、0 次 TRACK_LOST，但正弦 GPS 1/3、撞击速度高。
> 完整证据见 [`SVPN_TTC_TUNING.md`](SVPN_TTC_TUNING.md) 与
> [`SVPN_TTC_PURSUIT_BENCHMARK.md`](SVPN_TTC_PURSUIT_BENCHMARK.md)；
> `params.yaml` 当前仍为 HG80，`uav_rl_guidance` 未联动修改，上表历史结果口径不变。

SITL 目标框实测（run2/run3）与标定对照：

- 25 m 处检测框约 50–60 × 30–40 px，宽高比约 1.7；
- 最终模型运行中检测框尺度与训练标定一致；
- 目标初始约在图像左侧 11°、上方 10°（与标定分布一致）。

> SITL 只覆盖了一个悬停、高位、边缘目标场景；不是实飞证明。

---

## 7. 未验证项与限制

| 项目 | 状态/风险 |
|---|---|
| 真机相机（`hikrobot_camera`） | 当前发布 `hikrobot_camera_optical_frame`、逆时针旋转、无 CameraInfo，与 V5.2 严格契约不一致；必须适配/标定后才能上真机 |
| Jetson Orin NX | 未在 Orin 上构建/测时延/温升/功耗 |
| 真机飞行 | 未进行；需要台架、系留、限高、地理围栏、人工接管与安全审查 |
| 移动目标、风扰、检测丢失/重捕获 | Gym 覆盖部分模式；SITL 只测悬停场景；ARD-MAV 失锁未修复 |
| PPO | 2026-12-18 已完成 0.5m PPO 调优（Gym final 91.3%；SITL run5 未通过，默认仍 BC/0.8），见 §9；不得引用 V5.1 PPO 作为 V5.2 结果 |
| 真值/相机外参 | 仿真外参为理论值；真机需标定相机内参、畸变与安装外参 |
| 长时间运行 | 未做 SITL/Orin 长时稳定性与内存/热测试 |
| 目标尺寸标定来源 | 来自单次 SITL 悬停场景；不同目标机/镜头/检测器需重新标定 |
| 数据量与场景 | 1800 训练集 + 300 DAgger；更多场景/鲁棒性需继续采集 |

---

## 8. 可复现命令

```bash
# 静态/单元测试 + 契约 + 数据 + ONNX parity
ONNX_PARITY=1 ./scripts/validate_v5_2.sh

# 重新构建并跑 C++ 测试
./scripts/build_v5_2_ros.sh
source /opt/ros/humble/setup.bash && source install/setup.bash
./build/uav_rl_guidance/test_svpn_ttc_controller
./build/uav_vision_svpn_ttc/test_svpn_ttc_accel

# SITL（见部署文档 §5）
export ROC_FPV_URDF_DIR=/home/ake/SJTU/graduation-project/FPV-Intercept/assets/roc_fpv_urdf
./run_swarm.sh --headless
```

结果目录结构：

- `results/v5_2_selection/`：selection（`bc_b1`、`bc_b2`、`bc_b3`、`bc_dagger1`、`svpn`）；
- `results/v5_2_final/`：最终测试（`bc_seed950000`、`svpn_seed950000`、`bc_seed1700000`、`svpn_seed1700000`）；
- `results/v5_2_sitl_run1/`、`run2_svpn_control/`、`run3_calibrated_bc/`、`run4_final_binary/`：SITL；
- `results/v5_2_diagnostics/`：相机几何探针与报告；
- `results/legacy_v5_1/`：V5.1 历史结果与日志摘要。

---

## 9. PPO 调优验证（2026-12-18 追加）

完整架构/实验见 [V5_2_PPO_ARCHITECTURE.md](V5_2_PPO_ARCHITECTURE.md)、
[V5_2_PPO_EXPERIMENTS.md](V5_2_PPO_EXPERIMENTS.md)。

### 9.1 结果摘要

| 验证项 | 结果 | 证据 |
|---|---|---|
| 教师增益 | SVPN-HG80（gains 8/6/10）selection 200 @0.5m = 93.5%，@0.8m = 96.5% | `results/v5_2_ppo/analysis/teacher_hg80/` |
| Stage-A DAgger1 | 原 BC → warm（91.0%）→ DAgger1（93.0% selection / 89.2% final @0.5m） | `results/v5_2_ppo/selection/`、`final/` |
| **PPO 最终模型（W5 upd6）** | **final 400 mixed @0.5m = 91.3%**（BC 82.0%，+9.3pp，95% CI [+6.2,+12.5]）；**@0.8m = 95.0%**（BC 88.2%）；@0.6m selection 96.0% | `results/v5_2_ppo/final/{summary_tables.md,analysis.md}` |
| 配对翻转（vs BC @0.5m） | 41 赢 / 4 输；minD −0.094 m；visible +5.5pp | `final/analysis.md` |
| CUDA 交叉校验 | PPO CPU 91.0%/0.543m vs CUDA 91.0%/0.542m；BC 81.5%/0.656m vs 81.5%/0.655m（seed950000 mixed200） | `final_gpu_check/` |
| ONNX 导出/契约 | PPO ONNX parity `max_abs_diff=5.96e-07`；metadata 契约与 BC 相同；`check_v5_contract.py` 通过 | `src/uav_rl_guidance/models/ppo_policy_v5_2*` |
| **SITL run5（PPO@0.5）** | **FAIL_POLICY_MISS**：无 GPS hit；本地最小 0.877 m、GPS 1.299 m；TRACK_LOST；默认部署保持 BC/0.8 | `results/v5_2_ppo/sitl_run5_hit05/` |
| Python 测试 | 见 §2 更新（PPO reward/logprob/GRU 分层 LR/批量评估测试） | `guidance_rl/tests/` |

### 9.2 关键限制（必须与结果一起引用）

1. **selection 到 final 的回落**：W5 selection 200 @0.5m 94.5% → final 400 91.3%
   （−3.2pp）；最终以 final 为准。
2. **归因**：final 分层为 BC 82.0% → HG80 教师上界 92.8% → DAgger1 89.2% →
   W5 PPO 91.3%；主要增益来自 HG 教师与 Stage-A，PPO 阶段贡献约 +2pp。
   纯 PPO 从原始 BC（Q1–Q4/T1–T4/U1–U2）为负结果（best 78–81%）。
3. **reward/教师权重**：W5 为 teacher-heavy PPO（pi_weight=0.2）；W4
   reward-only 仅改善 minD，未提升 hit；reward v4.1 的独立 hit 贡献未被证明。
4. **SITL 域差距**：Gym 0.5m 91.3% 不能外推到 SITL；run5 在近距 1.8–2.3m
   丢检并过冲（本地 0.877m），而 run4 的 SITL 标定 BC 命中（本地 0.229m）。
   默认部署**未切换**到 PPO/0.5；PPO ONNX 仅作为 Gym 验证通过的候选资产。
