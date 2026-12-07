# PNG -> SVPN-TTC Direct Acceleration 接口映射

| 原 `uav_vision_png` | `uav_vision_svpn_ttc`（加速度版） | 处理 |
|---|---|---|
| `/camera_detect_result` `RectMsg` | 同名同类型 | 中心射线用于 LOS；宽高用于 TTC/FOV |
| `/camera/camera_info` `CameraInfo` | 同名同类型 | 仅接受 `roc_fpv_camera_optical` 帧并更新内参 |
| `/px4_1/fmu/out/vehicle_odometry` | 同名同类型 | 恢复机体到 NED 姿态 |
| `/px4_1/fmu/out/vehicle_local_position` | 同名同类型 | 自机速度阻尼整形、目标丢失制动和起飞高度 |
| `/px4_1/fmu/out/vehicle_status_v1` | 同名同类型 | Offboard 状态 |
| `/px4_1/fmu/out/hover_thrust_estimate` | 同名同类型 | 起飞完成判据 |
| 双机 `/vehicle_gps_position` | 同名同类型 | 仅距离统计/命中判定 |
| `/px4_1/fmu/in/offboard_control_mode` | 同名同类型 | 起飞时 position=true；拦截时 acceleration=true |
| `/px4_1/fmu/in/trajectory_setpoint` | 同名同类型 | 起飞时 position 有效；拦截时仅 acceleration 有效 |
| `/px4_1/fmu/in/vehicle_command` | 同名同类型 | Arm/Offboard 命令 |
| `/vpng_data` `Data` | 同名同类型 | 旧绘图话题保留；期望角字段映射为最终加速度方向 |
| — | `/svpn_ttc_data` `Float64MultiArray` | TTC/FOV/核心加速度/最终 PX4 加速度诊断 |

## 拦截阶段 setpoint 约束

```text
OffboardControlMode:
  position     = false
  velocity     = false
  acceleration = true

TrajectorySetpoint:
  position     = [NaN, NaN, NaN]
  velocity     = [NaN, NaN, NaN]
  acceleration = [a_N, a_E, a_D]  # m/s^2, NED
  yaw          = NaN
  yawspeed     = bounded yaw-rate command
```

`TrajectorySetpoint.acceleration` 是 PX4 接收的线加速度设定值。没有发布速度参考，也没有将加速度积分成速度后发布。
