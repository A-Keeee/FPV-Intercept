# uav_vision_svpn_ttc — V5.2 / V5.3 SVPN-TTC 加速度 + 期望 yaw 基线

独立 ROS 2 包：SVPN-TTC（Spherical Visual Proportional Navigation with optical TTC
adaptation）制导律，输出与 V5.2 RL Actor 相同的接口：

- `acceleration_ned = [a_N, a_E, a_D]`（NED m/s²）；
- `yaw_ref = atan2(LOS_E, LOS_N)`（rad）；
- PX4 `TrajectorySetpoint.yaw = yaw_ref`，`yawspeed = NaN`。

本包可作为同条件基线、教师/回退参考与回归对照。**不要与 `uav_rl_guidance`
同时运行**（两者都会发布 `/px4_1/fmu/in/trajectory_setpoint`）。

## 实现要点

- 相机：`roc_fpv_camera_optical` 正立 1080×1440，`fx=fy=1739.13043`、
  `cx/cy=539.5/719.5`；`cameraToBody` 为标准正立 optical→FRD 矩阵
  `[[0,0,1],[1,0,0],[0,1,0]]`；
- LOS/TTC/FOV：同 `guidance_rl/svpn_ttc.py`（球面 bearing、光学 TTC、完整框 FOV 预测）；
- 当前 `config/params.yaml` 为 **HG80**（增益 8.0/6.0/10.0、LOS τ=0.08、
  jerk 25、yaw 0.12/0.8、阻尼 0.0），与 C++ 默认值一致；
- `config/params_new.yaml` 为 2026-12-28 平滑稳态组合（增益 5.0/4.0/6.5、
  LOS τ=0.15、jerk 15、yaw 0.20/0.6、阻尼 0.25），抖动/末端速度更低但追击更慢；
- `config/params_best.yaml` 为 2026-12-29 纯追击组合（在 `params_new` 上仅将
  阻尼改为 0.0）：悬停+随机游走 6/6 GPS 命中、平均 6.79 s，但正弦 GPS 命中
  1/3、末端撞击速度高；详见 `docs/SVPN_TTC_PURSUIT_BENCHMARK.md`；
- 观测器与限幅随 profile 变化（见各 YAML）；`config/params.yaml` 保持 HG80；
- 丢失状态机：20 Hz 策略帧计数（coast 30 / lost 90），与 RL 节点 fallback 一致；
- 相机-机体矩阵、姿态/速度/目标 GPS 仅用于控制/统计，不进入观测器真值。

## 构建/启动

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to uav_vision_svpn_ttc \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py
```

本机 SITL（悬停目标 `(5,5,−10)`、拦截机 6 m）历史命中最小距离 0.632 m（原增益
3.5/2.5/4.5）；2026-12-28 调参后的悬停/用户 `(5,5,−5)`/正弦/随机游走结果与
抖动指标见 [`docs/SVPN_TTC_TUNING.md`](../../docs/SVPN_TTC_TUNING.md)。
历史 SITL 证据目录 `results/v5_2_sitl_run2_svpn_control/` 为可选生成产物
（当前未随主仓库提供）。

参数在 `config/params.yaml`（C++ 内声明默认值已同步为同一组调参值）；相机内参
也可由 `/camera/camera_info` 覆盖，但必须满足 frame/分辨率/内参契约。

## V5.3 / V5.3.2 基线参数

`config/params_v5_3.yaml` 为 V5.3 包络下的独立 SVPN-TTC 基线（与 V5.3.2 primary
RL 节点中的 fallback/teacher 参数一致）：

- 导航增益 **18.0/11.0/22.0**、`max_speed_mps: 10.0`、`max_jerk: 25.0`；
- 20 Hz 固定制导循环（非学习策略，无 50 Hz policy 调度）；`coast_thresh: 30` /
  `lost_thresh: 90` 仍为 1.5/4.5 s；
- `hit_radius: 0.5`（验证用 `hit_radius:=0.8` 覆盖）、无 RL 恢复窗口/盲恢复包络。

```bash
ros2 launch uav_vision_svpn_ttc svpn_ttc_accel_v5_3.launch.py
# 覆盖验证半径
ros2 launch uav_vision_svpn_ttc svpn_ttc_accel_v5_3.launch.py hit_radius:=0.8
```

`config/params.yaml` / `params_new.yaml` / `params_best.yaml` 仍是 2026-12-28/29
SITL 调参的部署 profile（HG80 / 平滑稳态 / 纯追击最优），不与 V5.3 的 18/11/22
参数混用；V5.3.2 的 RL 主模型使用 `uav_rl_guidance/config/params_v5_3.yaml`。

加速度限幅已支持 `max_speed_mps` / `speed_limit_gain`（拦截机速度包络，默认 15 m/s；
V5.3 profile 设为 10 m/s），并通过 `config/params*.yaml` 配置。
