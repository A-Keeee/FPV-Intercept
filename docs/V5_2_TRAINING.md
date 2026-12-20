# V5.2 数据、BC 训练与 DAgger 复现

> 本页给出从零采集 V5.2 数据、训练最终 BC 模型、导出 ONNX 的完整流程。
> 架构与契约见 [架构文档](V5_2_ARCHITECTURE.md)，失败分析见 [诊断](V5_2_DIAGNOSIS.md)。
> 所有命令在仓库根目录执行，并设置 `export PYTHONPATH=.`。
>
> 主仓库当前未包含 `data/v5_2/`、`data/v5_2_hg80_05/` 等大体积数据；直接执行
> 训练前请先运行 `./scripts/collect_v5_2_data.sh`（或迁移对应数据目录）。

---

## 1. 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r guidance_rl/requirements.txt
```

- Python 3.10；PyTorch ≥2.1（本机 2.11+cu128，RTX 3060）；
- 训练/评估只需要 NumPy/PyTorch/PyYAML；导出 ONNX 需要 `onnx`、`onnxruntime`
  与兼容 NumPy 1.x 的 `ml_dtypes`（见 `guidance_rl/requirements-export.txt`）；
- 本机曾出现 `onnx` 导入报错 `ml_dtypes compiled against NumPy 2.0`，
  原因是 `ml_dtypes 0.7.0` 要求 NumPy ≥2，而项目固定 NumPy <2。安装
  `ml_dtypes>=0.5.4,<0.6` 即可；或按脚本使用单独的导出 venv。

ROS 2/C++ 构建环境见 [部署](V5_2_DEPLOYMENT.md)。

---

## 2. 数据来源与种子

### 2.1 为什么不能复用 V5.1/V5.2-rolled 数据

V5.1 数据在错误的 90° 滚转相机几何下采集，且目标框尺寸/高度分布与 SITL 不符；
V5.2 修正了相机矩阵并重新标定目标分布。旧数据已在 schema/feature 契约层面被
拒绝；V5.2 的全部训练数据均由校正后的环境重新采集。旧的 V4/V5.1 数据、模型
保留在原 `FPV-Intercept-V5.1` 工作区，V5.2 不混用。

### 2.2 种子分区

| 数据/用途 | Seed 起点 | 规模 | 输出路径 |
|---|---:|---:|---|
| BC 训练（教师） | 120000 | 1800 mixed episodes | `data/v5_2/teacher/train/teacher_dataset.npz` |
| BC 验证（教师） | 220000 | 200 mixed episodes | `data/v5_2/teacher/validation/teacher_dataset.npz` |
| DAgger R1 | 620000 | 300 mixed episodes（聚合后 2100 集） | `data/v5_2/dagger/round1/teacher_dataset.npz` |
| 模型选择 | 700000 | mixed 100 + 单模式各 30 | 不写入训练数据 |
| 最终测试 | 950000 | mixed 200 + 单模式各 100 | 仅评估 |
| 最终测试（新盲测） | 1700000 | mixed 200 + 单模式各 100 | 仅评估 |

`eval_suite.py` 会自动检查评估 seeds 与训练/验证/DAgger/selection/checkpoint 中记录
seeds 的交集，有重叠即报错。

### 2.3 采集

```bash
./scripts/collect_v5_2_data.sh
```

等价于：

```bash
python -m guidance_rl.train.collect_bc_data \
  --config configs/svpn_ttc_v5_2.yaml \
  --episodes 1800 --mode mixed --seed 120000 \
  --out data/v5_2/teacher/train
python -m guidance_rl.train.collect_bc_data \
  --config configs/svpn_ttc_v5_2.yaml \
  --episodes 200 --mode mixed --seed 220000 \
  --out data/v5_2/teacher/validation
```

### 2.4 数据规模

| 数据 | Episodes | Transitions | Actor-owned 帧 | 状态机 override 帧 | 教师命中率 |
|---|---:|---:|---:|---:|---:|
| 标定教师训练 | 1800 | 230,531 | 180,411 | 50,120 | 89.8% |
| 标定教师验证 | 200 | 24,878 | 19,876 | 5,002 | 91.5% |
| DAgger R1 聚合 | 2100 | 268,677 | 210,456 | 58,221 | — |

DAgger R1 聚合数据中 behavior source：teacher 191,904、state_machine_override 58,221、
student 18,552；新增 300 集贡献 38,146 transitions。训练/验证 seeds 交集为 0。

### 2.5 Schema 8 关键点

- `feature_version=5`、`dataset_schema_version=8`、`action_contract_version=2`、
  `recurrent_reset_contract_version=2`；
- 必须包含 `camera_to_body=[[0,0,1],[1,0,0],[0,1,0]]`；
- `action` 是教师标签（NED 加速度 + 相对 yaw 参考）；`behavior_action` 是实际行为
  动作；`action_applied` 是限幅/状态机后的动作；`student_action` 是 Student 输出；
- `recurrent_reset` / `recurrent_reset_reason` 记录 GRU 重置；
- 校验命令：

```bash
python -m guidance_rl.train.validate_bc_data \
  --config configs/svpn_ttc_v5_2.yaml \
  --data data/v5_2/teacher/train/teacher_dataset.npz \
  --compare-data data/v5_2/teacher/validation/teacher_dataset.npz
```

---

## 3. 最终 BC 训练

### 3.1 配置

`configs/svpn_ttc_v5_2.yaml` 关键项：

| 项 | 值 |
|---|---:|
| obs / action / GRU | 26 / 4 / 128 |
| seq_len / burn_in_steps | 64 / 1200 |
| batch_size / lr | 128 / 3e-4 |
| epochs（脚本默认） | 36（本页谱系实际用 24/阶段，见 §3.3） |
| `fov_risk_weight` / threshold | 0.75 / 0.7 |
| `ttc_urgent_weight` / threshold | 0.5 / 0.15 |
| mode_balance | true |
| early_stopping_patience / min_delta | 8 / 1e-6 |
| weight_decay / grad_clip_norm | 1e-5 / 1.0 |

### 3.2 训练目标

对 Actor-owned 帧计算四维 MSE；训练帧按 FOV/TTC 紧迫度加权、验证不加权：

```text
w_t = mask * (1 + 0.75 * urgent_FOV + 0.5 * urgent_TTC)
urgent_FOV = clip((fov_risk - 0.7) / 0.3, 0, 1)
urgent_TTC = ttc_valid * clip((0.15 - ttc_norm) / 0.15, 0, 1)
```

每个 batch 的 GRU hidden 通过 burn-in context 重放得到；reset 事件按数据中的
`recurrent_reset` 精确处理。详细公式见 [架构](V5_2_ARCHITECTURE.md) §11。

### 3.3 实际训练谱系

最终模型 `checkpoints/bc_policy_v5_2.pt` 的训练谱系（复盘见
`checkpoints/training_history/v5_2/README.md`）：

| 阶段 | 初始化 | 数据 | epochs | best val | 说明 |
|---|---|---|---:|---:|---|
| A1 `scratch36` | 随机 | 校正几何、标定前 1800 集 | 36 | 0.005232 | 欠拟合，闭环 22% |
| A2 `scratch_long` | A1 | 同上 | +100 | 0.000706 | 从零长训；selection 92%/70% |
| B1 `calib_warm` | A2 | **SITL 标定** 1800 集 | 24 | 0.000979 | 适应标定分布 |
| **B2 `calib_warm2`** | B1 | 标定 1800 集 | +24 | **0.000814** | **最终模型**；selection 90%/73.3% |
| B3 `calib_warm3` | B2 | 标定 1800 集 | +24 | 0.000734 | val 更低、selection 88%/70%，未选 |
| C `calib_dagger1` | B2 | 标定教师 + DAgger R1 2100 集 | 20 | 0.000731 | selection 88%/73.3%，未选 |

> A1/A2 的 selection 与 B/C 的 selection 处于不同的目标分布；跨分布数字仅用于说明
> 训练阶段。最终 B2 不含任何 V5.1 滚转几何权重：A1 从随机初始化在修正几何下训练，
> B2 只继承 A2 的权重并继续在标定数据上训练。

复现最终模型（从 A2 开始，两阶段）：

```bash
# 1) SITL 标定数据；A2 权重位于 checkpoints/training_history/v5_2/scratch/
DATA=data/v5_2/teacher/train/teacher_dataset.npz \
VAL_DATA=data/v5_2/teacher/validation/teacher_dataset.npz \
INIT_CKPT=checkpoints/training_history/v5_2/scratch/bc_scratch_long.pt \
OUT=checkpoints/training_history/v5_2/calibration/bc_calib_warm.pt \
EPOCHS=24 SEED=5501 ./scripts/train_v5_2_bc.sh

# 2) 第二阶段（最终模型）
DATA=data/v5_2/teacher/train/teacher_dataset.npz \
VAL_DATA=data/v5_2/teacher/validation/teacher_dataset.npz \
INIT_CKPT=checkpoints/training_history/v5_2/calibration/bc_calib_warm.pt \
OUT=checkpoints/bc_policy_v5_2.pt \
EPOCHS=24 SEED=5502 ./scripts/train_v5_2_bc.sh
```

从零完整重训：`./scripts/train_v5_2_bc.sh`（默认 36 epochs；如需复现 A2 需把
`EPOCHS` 调大并依次训练，约 136 epochs 达到 0.0007 量级）。

### 3.4 Checkpoint 选择

- 训练脚本按**未加权验证损失**更新 best（`min_delta=1e-6`），并保存 `_last.pt`；
- 预测最终选择使用独立 selection seed：mixed 100 + 每模式 30；比较 hit / FOV Lost /
  visible / mean min distance；
- 最终测试 seeds（950000、1700000）不参与任何模型选择；
- B2（val 0.000814）优于 B3（val 0.000734）与 C（val 0.000731）的闭环选择，说明
  不能只看 val loss。

---

## 4. DAgger

```bash
# 用当前 Student 采集一轮（示例：Round 1，300 集，seed 620000）
BASE_DATA=data/v5_2/teacher/train/teacher_dataset.npz \
STUDENT_CKPT=checkpoints/bc_policy_v5_2.pt \
EPISODES=300 SEED=620000 OUT=data/v5_2/dagger/round1 \
./scripts/collect_v5_2_dagger.sh 1

# 在聚合数据上训练（从 B2 初始化，20 epochs）
DATA=data/v5_2/dagger/round1/teacher_dataset.npz \
VAL_DATA=data/v5_2/teacher/validation/teacher_dataset.npz \
INIT_CKPT=checkpoints/bc_policy_v5_2.pt \
OUT=checkpoints/training_history/v5_2/dagger/bc_calib_dagger1.pt \
EPOCHS=20 SEED=5601 ./scripts/train_v5_2_bc.sh
```

V5.2 实际 DAgger R1：

- Student 使用 B2，β 从 0.65 线性降到 0.10；
- 300 新集，聚合 2100 集 / 268,677 transitions；
- 训练后 val 0.000731（低于 B2），但 selection mixed 88%、circle 73.3%，
  未超过 B2 的 90% / 73.3%；因此最终部署模型仍为 B2；
- 这说明 DAgger 数据本身可用，但“加数据 + val 更低”不保证本轮闭环更优；
  后续可在 DAgger 分布上做更大规模采集与更严格 selection。

---

## 5. 评估与 ONNX 导出

### 5.1 Selection / 最终测试

```bash
# 模型选择（不参与最终报告）
SPLIT=selection SEED=700000 MIXED=100 PER_MODE=30 \
POLICY=bc CKPT=checkpoints/bc_policy_v5_2.pt \
OUT_TAG=bc_selection OUT_DIR=results/v5_2_selection/bc_b2_seed700000 \
./scripts/eval_v5_2_suite.sh

# 最终测试（seed 950000 与 1700000；SVPN 与 BC 使用同一 seed 块）
MIXED=200 PER_MODE=100 ./scripts/eval_v5_2_final.sh
```

结果表见 [验证记录](V5_2_VALIDATION.md)。

### 5.2 ONNX 导出与一致性

```bash
pip install -r guidance_rl/requirements-export.txt
./scripts/export_v5_2_onnx.sh
```

脚本会：

1. 加载 checkpoint 并校验 feature/action/schema/camera 契约；
2. 导出 `src/uav_rl_guidance/models/bc_policy_v5_2.onnx` 与 `_meta.json`；
3. 写入 ONNX 自定义 metadata（feature_version=5、action_contract_version=2、
   dataset_schema_version=8、camera_to_body 等）；
4. 运行 ONNX Runtime CPU 冒烟与 PyTorch/ONNX Runtime 64 步 parity
   （本机 max_abs_diff ≈ 6.6e-7）；
5. 若存在 `install/uav_rl_guidance/share/uav_rl_guidance/models/`，同步 artifact
   （symlink-install 下若已是软链接则跳过）。

> 注意：`torch.onnx.export` 对 GRU batch 可变长度有警告；本模型固定 `batch=1`、
> 单步 GRU，部署端也只用 `[1,26]`/`[1,1,128]`，不受影响。

---

## 6. 已知问题与建议

1. **不要只看 val loss**：B3/C 的 val 更低但 selection 更差；必须保留独立 selection
   闭环评估。
2. **不要用测试集调参**：最终测试仅在模型冻结后运行。
3. **数据分布决定上限**：V5.2 的标定来自一个 SITL 悬停场景；移动目标/风扰/检测
   丢失等分布仍需更多采集。
4. **PPO 调优（2026-12-18 追加）**：已完成从 0.8m BC 到 0.5m 的 teacher-guided PPO
   流程（Stage-A HG80 0.5m 数据 + BC 预热 + DAgger R1；Stage-B teacher-heavy PPO）。
   Gym final 上 PPO@0.5m 91.3%（BC 82.0%，0.8m 88.2%），但 SITL run5 未通过；
   默认交付仍为 BC/0.8。详见 §7 与 [PPO 架构](V5_2_PPO_ARCHITECTURE.md)、
   [PPO 实验](V5_2_PPO_EXPERIMENTS.md)。
5. **真机相机**：当前数据/模型面向 `roc_fpv_camera_optical` 正立竖图；真机相机
   适配与标定见 [部署](V5_2_DEPLOYMENT.md)。

---

## 7. PPO 调优训练（Stage-A + Stage-B，2026-12-18 追加）

完整架构/奖励/实验见 [V5_2_PPO_ARCHITECTURE.md](V5_2_PPO_ARCHITECTURE.md) 与
[V5_2_PPO_EXPERIMENTS.md](V5_2_PPO_EXPERIMENTS.md)；这里只列复现入口。

1. **Stage-A（教师引导预热 + DAgger R1）**：使用 `configs/svpn_ttc_v5_2_ppo.yaml`
   （`hit_radius=0.5`、SVPN-HG80 教师 gains 8/6/10、reward v4.1）：

   ```bash
   export PYTHONPATH=.
   ./scripts/build_v5_2_hg80_warmstart.sh
   ```

   产出 `data/v5_2_hg80_05/`（900+150 教师集 + DAgger R1 聚合 1200 集）、
   `checkpoints/bc_policy_v5_2_hg80_warm.pt` 与
   `checkpoints/bc_policy_v5_2_hg80_dagger1.pt`。

2. **Stage-B（W5 teacher-heavy PPO）**：

   ```bash
   ./scripts/train_v5_2_ppo.sh
   ```

   默认 `BC_INIT=checkpoints/bc_policy_v5_2_hg80_dagger1.pt`、`CONFIG=configs/svpn_ttc_v5_2_ppo.yaml`；
   配置即 W5 配方（HG80 教师、pi_weight=0.2、bc 2.0、anchor 0.2、GRU 冻结、
   32×256、100k、eval_every=2）。选中 checkpoint 为 update 6（step 49,152），
   已冻结为 `checkpoints/ppo_policy_v5_2.pt`。

3. **评估**：selection 与 final 分别用 `scripts/eval_v5_2_ppo.sh` 与
   `scripts/eval_v5_2_ppo_final.sh`；汇总/配对用
   `scripts/analyze_v5_2_ppo_final.py`。

4. **训练数据/种子**：Stage-A 数据 seeds 320000–320899（train）、
   420000–420149（val）、520000–520299（DAgger R1）；PPO rollout seed=43；
   selection 700000 系列；final 950000/1700000（不参与选择）。

5. **注意**：Stage-A/Stage-B 数据均为 Gym HG80 合成分布，未包含 SITL 标定数据；
   SITL run5 未通过（本地最小 0.877m），复现后不要直接把 PPO/0.5 设为默认。
