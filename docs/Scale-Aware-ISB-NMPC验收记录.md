# Scale-Aware ISB-NMPC 验收记录

日期：2026-11-20。范围：本机数值仿真原型，无真实检测网络或实机证据。
默认方法仍为 ISB-NMPC，新方法可通过窗口和命令行选择。

## 自动化与来源核对

- 完整测试 85 项通过：原 61 项及新增 24 项，包含实际 Tk 窗口测试，未因无显示而跳过。
- 官方固定版本的 102 个文件哈希全部一致；PNG、原 ISB、本地原桥接、几何、目标发生器及两种原动力学文件均未修改。
- 接入前保存的 PNG、ISB 各 201 个样本完全复现；分别核对 39、49 个非计时数值字段，含 NaN 空字段。
- 全部新功能关闭时直接使用原后端；包含有共同检测丢帧的严格回归。
- 固定 ACADO 版本重新生成原模型副本，再独立生成扩展模型并编译；各 100 组随机状态/控制输入的 18 维微分方程最大绝对误差均为 0。
- 检查尺度解析输入、未知尺寸比例消去、非扩张与旋转干扰、重复图像、截断、失观、断流、终端约束、初始松弛重建、权重上限、实例隔离、彻底重置、保存回放及求解失败终止。
- Python 未定义变量/未使用导入检查通过。

证据：[测试日志](../outputs/scale_aware_validation/tests.log)、[原方法回归](../outputs/scale_aware_validation/original_regression.json)、
[生成清单](../simulator/native/scale_aware_codegen/generation.json)、[动力学对照](../simulator/native/scale_aware_codegen/dynamics_verification.json)。

## 配对实验

使用原 ISB、TTC-only、Box-only、完整但固定居中权重、完整方法五组，保持每组场景、种子和源相机时钟一致。
配对运行启用共同检测框丢帧流。未根据结果修改原控制器增益。

九种运动 × 五组，seed=1，共 45 次：

- 五组均命中 7/9，圆周及螺旋均未在默认 40 s 时限内命中；没有求解恢复耗尽。
- 原 ISB 平均完整可见率 87.58%，完整方法 88.58%。
- 原 ISB 平均截断率 1.70%，完整方法 1.40%。
- 完整方法各场景 optical TTC MAE 的算术平均为 0.491 s，仅统计有效 TTC。
- 完整方法各运行 P95 的平均为 1.23 ms。

高速八字（10/2 m/s）× 五组，共 5 次：

- 五组均命中。原 ISB 15.251 s，完整方法 15.089 s。
- 完整可见率分别为 63.41% 和 61.90%；此例新方法并未提高完整可见率。

带扰动的悬停/八字 × seeds=2,3 × 五组，共 20 次：

- 四条边噪声标准差 0.75 px、1 px 量化、10% 丢帧、目标自转 0.5 rad/s，时限 12 s。
- 所有组均未在 12 s 内命中，未发生求解恢复耗尽；完整可见率均为 100%。
- 完整方法四次运行的有效 optical TTC MAE 均值为 18.60 s，明显大于无扰动结果。
  自转、较弱深度接近及测量噪声会导致尺度 TTC 误差，宽高一致性与可信度门控不足以完全排除这些情况。
  不能仅凭此组的“完整可见率 100%”判断控制有效或 TTC 准确。

额外检查未知目标宽度 0.25、0.5、1.0 m，控制器未获得这些尺寸：三次悬停均命中，
命中时间分别为 8.731, 8.731, 8.731 s。
这只是特定场景检查，不代表对所有未知尺寸具有性能不变性。

70 次配对运行的已记录求解最大值为 21.60 ms，最大单次运行 P95 为 1.60 ms，
所有运行超 50 ms 占比均为 0。尺度方法计时包括 KF 查询、速度/框调度和本地求解，
不含首次编译、结果记录和绘图；原 ISB 计时仅本地求解。结果属于本机测量，不是实时性证明。

结果目录：[九种运动](../outputs/scale_aware_validation/paired_nine/comparison.json)、
[高速八字](../outputs/scale_aware_validation/paired_highspeed/comparison.json)、
[扰动实验](../outputs/scale_aware_validation/paired_perturbed/comparison.json)、
[未知宽度](../outputs/scale_aware_validation/unknown_widths/comparison.json)。每次运行都保存实际配置和轨迹。

## 单次诊断与限制

完整方法悬停：8.731 s 命中，完整可见率 100%，TTC 有效比例 43.5%，
有效样本 TTC MAE 0.191 s，P95 1.24 ms；权重增益最大 4 倍。
记录的末端松弛最大为 0.280，反映未来膨胀包络需要软化约束，不能等同当前真实图像截断。

![尺度诊断](../outputs/scale_aware_validation/hover/scale_diagnostics.png)

[离线回放](../outputs/scale_aware_validation/hover/replay.html)及
[窗口导出画面](../outputs/scale_aware_validation/gui_check/session_001_constant_velocity/window_preview.png)已检查。

当前原型完成可切换、可复现、可消融的目标，没有证明新方法全面优于原 ISB。
光学 TTC 对应深度变化，指数框预测是短时近似，软约束没有概率可见性或命中保证。
命中提前结束会使可见率的时间分母不同，以上均值是每次实际运行比例的算术平均。
低有效率、大 TTC 误差、未命中和求解状态均保留在原始结果中。

运行命令和代码生成步骤见 [接入说明](Scale-Aware-ISB-NMPC接入说明.md)。
