# SVPN-TTC 第四种算法集成说明

## 1. 文件包内容

将本包解压后包含：

- `simulator/svpn_ttc.py`
- `simulator/svpn_engine.py`
- `configs/svpn_ttc.yaml`
- `tests/test_svpn_ttc.py`
- `standalone/simulate_svpn_ttc.py`
- `standalone/results/`
- `docs/SVPN-TTC理论推导与仿真方案.md`
- `apply_integration.py`

## 2. 集成到 FPV-Intercept

建议先备份当前工作区，然后执行：

```bash
python apply_integration.py /path/to/FPV-Intercept
```

脚本只做以下修改：

1. 在 `simulator/config.py` 的 `METHODS` 中注册 `svpn_ttc`；
2. 在 `simulator/engine.py` 中增加第四种方法的分发分支；
3. 在 `configs/default.yaml` 增加 `svpn_ttc` 参数段；
4. 在 `README.md` 增加第四种算法说明；
5. 新增控制器、引擎、配置和测试文件。

修改既有文件前会生成带时间戳的 `.bak` 文件；如果目标文件已有同名新模块且内容不同，脚本会停止，不会覆盖。

**PNG、ISB-NMPC、Scale-Aware ISB-NMPC 的实现文件不会被删除或改写。**

## 3. 运行方式

```bash
# 先运行新算法单元测试
env -u PYTHONPATH .venv/bin/python -m unittest discover -s tests -p 'test_svpn_ttc.py' -v

# 再运行仓库全部测试
env -u PYTHONPATH .venv/bin/python -m unittest discover -s tests -v

# 单场景运行
./run.sh run --config configs/svpn_ttc.yaml --replay

# GUI
./run.sh gui --config configs/svpn_ttc.yaml

# 显式选择
./run.sh run --controller svpn_ttc --motion constant_velocity --replay

# 批量运动
./run.sh batch --controller svpn_ttc --motions hover constant_velocity circle figure_eight --no-plots
```

## 4. 验收前检查

集成版引擎使用仓库中的 `QuadrotorState`、`advance_quadrotor()`、`BoxSensor` 和 `Target`。
它与独立降阶验证脚本不是同一个 plant，二者结果不能混为一谈。

集成后至少核对：

- `summary.json` 中 `controller_method == "svpn_ttc"`；
- `range_used_by_controller == false`；
- `target_velocity_used_by_controller == false`；
- `target_physical_size_used_by_controller == false`；
- `own_velocity_used_by_guidance == false`；
- TTC 无效时导航系数退回 `navigation_gain_base`；
- 框被截断时 TTC 置信度下降；
- `fov_infeasible` 在目标框居中但尺寸超过可用视场时能够触发；
- 命中判定沿用原有 `hit_radius`；
- 原三种算法的回归测试全部通过。

在完成这些检查前，不应宣称第四种算法已通过完整仓库验收或真实飞行验证。
