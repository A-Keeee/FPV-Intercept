# PNG -> SVPN-TTC ROS 接口映射

| 原 `uav_vision_png` | 新 `uav_vision_svpn_ttc` | 处理 |
|---|---|---|
| `/camera_detect_result` RectMsg | 同名同类型 | 检测框中心用于相机射线；宽高用于 TTC/FOV |
| `/camera/camera_info` CameraInfo | 同名同类型 | 同样只接受 `roc_fpv_camera_optical` 帧并动态更新内参 |
| `/px4_1/fmu/out/vehicle_odometry` | 同名同类型 | 从四元数恢复机体到 NED 姿态 |
| `/px4_1/fmu/out/vehicle_local_position` | 同名同类型 | 起飞/低层适配统计；不进入 SVPN 制导核心 |
| `/px4_1/fmu/out/vehicle_status_v1` | 同名同类型 | 订阅 Offboard 状态 |
| `/px4_1/fmu/out/hover_thrust_estimate` | 同名同类型 | 起飞完成判据 |
| 双机 `/vehicle_gps_position` | 同名同类型 | 仅保留距离统计和命中判定 |
| `/px4_1/fmu/in/offboard_control_mode` | 同名同类型 | 位置起飞、速度拦截 |
| `/px4_1/fmu/in/trajectory_setpoint` | 同名同类型 | 保持 velocity setpoint 模式 |
| `/px4_1/fmu/in/vehicle_command` | 同名同类型 | Arm/Offboard 命令 |
| `/vpng_data` Data | 同名同类型 | 字段按角度/速度/加速度最接近语义填充，供旧绘图订阅者继续使用 |
| — | `/svpn_ttc_data` Float64MultiArray | 新增完整 TTC/FOV/加速度诊断量 |

## 控制量适配

源数值仿真核心输出加速度，旧 ROS PNG 包输出速度设定值。为不改变 PX4 topic/type 和 Offboard 模式，新包通过一阶参考速度模型积分加速度：

`v_ref[k+1] = v_ref[k] + dt * (a_svpn[k] - c_drag * v_ref[k])`

再由现有风格的速度、垂直速度、XY/Z 变化率及偏航角速度限幅器处理，最后发布到原 `TrajectorySetpoint.velocity`。这是接口适配，不是声称 PX4 直接执行了加速度或推力命令。
