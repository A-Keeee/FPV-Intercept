# V5.2 训练谱系

所有模型均在修正相机几何（`feature_version=5` / 正滚转 `R_C2B`）后训练；不包含
V5.1 滚转几何权重。最终模型选择依据独立 selection seed 700000（mixed 100 +
每模式 30），最终测试 seeds 950000 / 1700000 不参与选择。

| 阶段 | 文件 | 初始化 | 数据 | epochs | best val | selection mixed / circle | 结论 |
|---|---|---|---|---:|---:|---|---|
| A1 scratch | `scratch/bc_scratch36.pt` | 随机 | 校正几何、标定前 1800 集 | 36 | 0.005232 | 22% / 26.7% | 欠拟合 |
| A2 scratch-long | `scratch/bc_scratch_long.pt` | A1 | 同上 | +100 | 0.000706 | 92% / 70.0% | 从零长训，用作 B 的初始化 |
| B1 calib-warm | `calibration/bc_calib_warm.pt` | A2 | SITL 标定 1800 集 | 24 | 0.000979 | 86% / 73.3% | 适应标定分布 |
| **B2 calib-warm2** | `calibration/bc_calib_warm2.pt`（= `../../bc_policy_v5_2.pt`） | B1 | SITL 标定 1800 集 | +24 | **0.000814** | **90% / 73.3%** | **最终部署** |
| B3 calib-warm3 | `calibration/bc_calib_warm3.pt` | B2 | SITL 标定 1800 集 | +24 | 0.000734 | 88% / 70.0% | val 更低但闭环更差，未选 |
| C DAgger R1 | `dagger/bc_calib_dagger1.pt` | B2 | 标定教师 + DAgger R1（2100 集） | 20 | 0.000731 | 88% / 73.3% | val 更低但未超过 B2，未选 |

注：A1/A2 的 selection 在“标定前”目标分布上评估，B/C 在“标定后”分布上评估；
跨分布数字不可直接比较。B3/C 说明 val loss 不能替代独立 selection 闭环评估。

最终模型选择与最终测试/SITL 结果见 `docs/V5_2_VALIDATION.md` 与
`checkpoints/bc_policy_v5_2.meta.json`。
