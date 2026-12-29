# SVPN-TTC 纯追击效果对比（2026-12-29）

> 目标：**不考虑抖动、平滑性、超调舒适度，只看追击/命中效果**。本轮以
> `hit_radius=0.6 m` 的节点命中为主判据，辅以命中时间、首次接近的本地真值
> 距离、`TRACK_LOST` 与丢帧数。
>
> 场景：用户实际使用的悬停 `(5,5,-5)`、`random_walk`，以及额外的确定性
> `sinusoidal`。每个配置每场景 3 次（`HG80`/`params_new` 的正弦为 2 次）。
> 平台：本地 PX4/Gazebo + ARD-MAV（`local_best` TensorRT），SITL 结果不等价实飞。
> 随机游走目标无固定 seed，各配置为独立抽样、非配对；单次困难路径会造成
> 20–40 s 的长尾，结论看整体趋势而非单次。

## 1. 结论

**HG80 不是最佳追击版本。**

- **HG80 是最快的“物理接近”版本**：首次接近（本地 <0.6 m）8/8，命中时间平均
  **7.98 s**、首次 CPA 平均 **7.71 s**；但节点 GPS 命中只有 **6/8（75%）**，
  其中用户悬停场景 **1/3**：两次本地已进入 **0.397/0.407 m**，但 GPS 最小
  0.604/0.609 m 未触发 0.6 m 命中，随后各出现 19 次 `TRACK_LOST` 并飞离。
  同时 HG80 的正弦场景命中后出现 **19.6/10.7 m/s** 的碰撞/物理发散。
- **`params_new`（C10）最稳**：GPS 命中 **8/8**、0 次 `TRACK_LOST`、首次接近
  8/8 <0.6 m；代价是慢，命中时间平均 **9.77 s**（悬停+随机游走 6 次平均 9.93 s）。
- **`params_best`（C2：`params_new` 仅去掉速度阻尼）最符合“最佳追击”**：
  用户实际的两个场景（悬停 `(5,5,-5)` + `random_walk`）**6/6 GPS 命中、0 次
  `TRACK_LOST`、全部本地 <0.6 m、平均命中 6.79 s**；比 HG80 少 2 次 GPS 漏命中，
  比 `params_new` 快约 3.1 s，且指令抖动明显低于 HG80。代价是末端速度/过冲大
  （与 HG80 同量级），正弦场景 3 次中 2 次本地 0.34–0.39 m 但 GPS 0.63–0.66 m
  漏触发。若也把正弦纳入“必须 GPS 命中”，用 `params_new` 更稳。
- **C5（阻尼 0.20）/B0（阻尼 0.15）**：全场景 9/9 GPS 命中，但随机游走有
  2 次 / 1 次首轮未进 0.6 m、分别用 23.7/33.1 s、25.7 s 才重新捕获命中，
  平均命中时间 13.30 s / 11.04 s，不如 `params_new` 稳、也不如 `params_best` 快。

**一句话选择**：

| 你的优先级 | 用哪个 |
|---|---|
| 悬停 + random_walk 追求最快且稳定命中（当前用户场景） | **`params_best.yaml`** |
| 还要兼顾正弦/全场景、尽量不丢目标、低过冲 | `params_new.yaml` |
| 只看最快物理接近、接受 GPS 漏触发/高碰撞 | `HG80`（但悬停 1/3 命中，不建议做默认） |

## 2. 参数配置

所有配置的其余参数（相机、限幅 4.5/2.0/6.0、`hit_radius=0.6`、TTC/FOV 等）一致。

| 配置 | 文件 | 增益 base/min/max | LOS τ | jerk | yaw τ / slew | 速度阻尼 |
|---|---|---:|---:|---:|---:|---:|
| HG80 | `src/.../config/params.yaml`（当前默认） | 8.0 / 6.0 / 10.0 | 0.08 | 25 | 0.12 / 0.8 | 0.0 |
| params_new | `src/.../config/params_new.yaml` | 5.0 / 4.0 / 6.5 | 0.15 | 15 | 0.20 / 0.6 | 0.25 |
| **params_best** | `src/.../config/params_best.yaml` | 5.0 / 4.0 / 6.5 | 0.15 | 15 | 0.20 / 0.6 | **0.0** |
| C5 | `configs/svpn_ttc_sitl_c5_pursuit_params.yaml` | 5.0 / 4.0 / 6.5 | 0.15 | 15 | 0.20 / 0.6 | 0.20 |
| B0 | 测试生成（`/tmp/pursuit_params/b0.yaml`） | 5.0 / 4.0 / 6.5 | 0.15 | 15 | 0.20 / 0.6 | 0.15 |

`params_best` 相对 `params_new` **只有一个参数不同**：`velocity_damping_gain_s_inv`
从 0.25 改为 0.0（`configs/params_best.yaml` 是指向该文件的符号链接）。

## 3. 结果

### 3.1 3×3 基准（每格 3 次，括号为每次结果）

| 配置 | 悬停 (5,5,-5) GPS 命中 | random_walk GPS 命中 | sinusoidal GPS 命中 | 总命中 | 平均命中时间* | 首次接近 <0.6m | TRACK_LOST |
|---|---:|---:|---:|---:|---:|---:|---:|
| HG80 | **1/3**（0.609/0.604 失败，0.479 命中） | 3/3 | 2/2 | **6/8 (75%)** | **7.98 s** | 8/8 | 38 |
| params_new | 3/3 | 3/3 | 2/2 | **8/8 (100%)** | 9.77 s | 8/8 | **0** |
| **params_best (C2)** | 3/3 | 3/3 | **1/3**（另两次 GPS 0.660/0.631，本地 0.340/0.387） | 7/9 (78%) | **7.36 s** | **9/9** | 44 |
| C5 | 3/3 | 3/3 | 3/3 | **9/9 (100%)** | 13.30 s | 7/9 | 35 |
| B0 | 3/3 | 3/3 | 3/3 | **9/9 (100%)** | 11.04 s | 8/9 | 14 |

\* 平均命中时间只统计成功命中的 run；失败 run 未计入，因此 `params_best` 的
正弦失败没有拉高 7.36 s。C5/B0 的均值被 23.7/33.1 s 与 25.7 s 的重捕获长尾拉高。

关键差异：

- **HG80 的失败是 GPS 判据边界，不是飞不到**：两次悬停失败本地 0.397/0.407 m
  已 <0.6 m，但 GPS 最小 0.604/0.609 m；随后目标丢失。若只看“是否从目标
  0.6 m 内穿过”，HG80 是 8/8；若看节点任务命中，只有 6/8。
- **`params_best` 在用户场景全胜**：悬停 6.97/7.03/7.07 s 命中，random_walk
  8.37/5.26/5.95 s 命中，全部 0 次 `TRACK_LOST`。
- **`params_new` 是唯一的全场景 100% + 0 丢跟踪配置**，但时间比 `params_best`
  慢约 3 s（悬停 9.43–9.48 s vs 6.97–7.07 s，随机游走 8.09–13.55 s vs
  5.26–8.37 s）。
- **C5/B0** 的全场景 100% 依赖二次捕获：随机游走分别有 2 次/1 次首次只接近到
  1.9–2.7 m / 1.6 m，之后重新捕获才命中。

### 3.2 用户实际场景（悬停 `(5,5,-5)` + `random_walk`）

| 配置 | 总命中 | 平均命中时间 | 全部本地 <0.6m | TRACK_LOST | 说明 |
|---|---:|---:|---:|---:|---|
| HG80 | 4/6 | 7.78 s | 6/6 | 38 | 悬停 2 次 GPS 漏触发后丢失 |
| params_new | 6/6 | 9.93 s | 6/6 | 0 | 稳但慢 |
| **params_best** | **6/6** | **6.79 s** | **6/6** | **0** | 最快且全命中 |
| C5 | 6/6 | 15.47 s | 4/6 | 35 | 随机游走 2 次长尾重捕获 |
| B0 | 6/6 | 11.54 s | 5/6 | 14 | 随机游走 1 次 25.7 s 重捕获 |

`params_best` 写盘后最终复核：悬停命中 0.559 m / 7.12 s；随机游走命中
0.560 m，但遇到一条困难路径，36.93 s 才重新捕获（TL=33）。这与
`params_new` 之前遇到的 39.65 s 困难路径同属无 seed 随机游走的轨迹方差。

### 3.3 正弦场景补充

| 配置 | GPS 命中 | 本地 <0.6m | 平均命中时间 | 命中后峰值速度 |
|---|---:|---:|---:|---:|
| HG80 | 2/2 | 2/2 | 8.40 s | **19.6 / 10.7 m/s**（碰撞发散） |
| params_new | 2/2 | 2/2 | 9.26 s | 4.4 / 4.6 m/s |
| params_best | 1/3 | 3/3 | 10.80 s（仅命中那次） | 5.4–5.7 m/s |
| C5 | 3/3 | 3/3 | 8.96 s | 4.7–4.9 m/s |
| B0 | 3/3 | 3/3 | 10.03 s | 4.4–4.9 m/s |

`params_best` 在正弦上两次本地 0.34/0.39 m 已进入 0.6 m 命中半径，但 GPS 最小
0.660/0.631 m 未触发，随后 `TRACK_LOST`。这是高速穿过 + GPS 判据滞后的组合，
不是制导完全脱靶。

## 4. 复现

```bash
# 终端 1
./run_swarm.sh --headless

# 终端 2：加载本次 session
source /opt/ros/humble/setup.bash
source install/setup.bash
source "$(ls -dt log/sitl/roc_fpv.* | head -1)/session.env"
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}

ros2 launch uav_ard_mav ard_mav.launch.py show:=false
ros2 run uav_target_sim uav_target_sim --ros-args \
  -p motion_mode:=hover -p takeoff_height:=5.0 -p hover_x:=5.0 -p hover_y:=5.0
# 或：ros2 launch uav_target_sim target_sim.launch.py motion_mode:=random_walk

# 最佳追击配置
ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py \
  params_file:=$PWD/src/uav_vision_svpn_ttc/config/params_best.yaml
# 全场景稳态配置
# params_file:=$PWD/src/uav_vision_svpn_ttc/config/params_new.yaml
# 当前默认 HG80
# params_file:=$PWD/src/uav_vision_svpn_ttc/config/params.yaml
```

每次 run 的原始指标在 `results/svpn_ttc_pursuit/summary.csv`；该目录与
`/tmp/sitl_runs/pursuit_*`、`log/sitl/roc_fpv.*` 为本地证据（可重新生成）。

## 5. 限制

1. **随机游走无 seed**：3 次样本、非配对；同配置遇到困难路径可长到 30–39 s，
   单次长尾不代表配置崩溃。建议给 `uav_target_sim` 增加可选 seed 后再做配对统计。
2. **GPS 命中 vs 本地真值**：本轮多次出现本地 <0.6 m、GPS 0.60–0.66 m 的漏触发；
   若任务允许，SITL 验收用 0.8 m 或改成本地/视觉近距判据更能反映真实追击。
3. **`params_best` 的代价**：去阻尼后末端速度/过冲大（悬停峰值约 6.1–6.5 m/s、
   撞击速度约 5.3–6.4 m/s），不如 `params_new` 平稳；若后续重新重视抖动/超调，
   用 `params_new.yaml` 或 `configs/svpn_ttc_sitl_c4_smooth_params.yaml`。
4. **SITL ≠ 实飞**：实机阻力/延迟不同，`params_best` 的高末端速度需重新评估
   安全性与结构强度；`params_new` 的阻尼也需实机辨识。
5. **当前默认未改**：`src/uav_vision_svpn_ttc/config/params.yaml` 仍是你改回的
   HG80；是否切换默认由你决定，`params_best.yaml` 作为独立可选项提供。
