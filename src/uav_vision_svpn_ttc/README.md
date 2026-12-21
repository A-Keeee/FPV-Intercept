# uav_vision_svpn_ttc — V5.2 SVPN-TTC 加速度 + 期望 yaw 基线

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
- 导航增益：默认 **HG80 = 8.0/6.0/10.0**（`navigation_gain_base/min/max`；2026-12-21
  从 V5.2 PPO 教师 sweep 同步到部署默认，与 `uav_rl_guidance` fallback 一致）；
  原增益为 3.5/2.5/4.5。历史 SITL 0.632 m 结果使用原增益，HG80 fallback 尚未单独复测；
- 加速度：cruise + PN + visibility，限幅 4.5/2.0/6.0 m/s²、jerk 25 m/s³；
- yaw 参考：wrap-aware 一阶低通 τ=0.12 s + 0.8 rad/s 速率限幅；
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

本机 SITL（悬停目标 `(5,5,−10)`、拦截机 6 m）命中，最小距离 0.632 m；详见
`docs/V5_2_VALIDATION.md`；SITL 证据目录
`results/v5_2_sitl_run2_svpn_control/` 为可选生成产物（当前未随主仓库提供）。

参数在 `config/params.yaml`；相机内参也可由 `/camera/camera_info` 覆盖，但必须
满足 frame/分辨率/内参契约。
