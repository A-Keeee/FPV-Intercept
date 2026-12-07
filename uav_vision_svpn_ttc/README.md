# uav_vision_svpn_ttc

独立 ROS 2 Humble 包：将数值仿真中的 **SVPN-TTC（Spherical Visual Proportional Navigation with optical Time-to-Collision adaptation）** 接入 PX4 Offboard，并直接发布 **NED 线加速度设定值**。

ROS 包名为 `uav_vision_svpn_ttc`，可执行文件和节点名为 `uav_vision_svpn_ttc_accel`。

## 1. 本版本与速度接口版的区别

速度接口版的控制链路是：

```text
SVPN-TTC acceleration
        -> integrate / drag model
        -> velocity reference
        -> TrajectorySetpoint.velocity
        -> PX4 velocity controller
```

本包改为：

```text
SVPN-TTC acceleration (NED)
        -> acceleration safety limiter
        -> TrajectorySetpoint.acceleration (NED)
        -> PX4 acceleration controller
```

拦截阶段发布：

- `OffboardControlMode.position = false`
- `OffboardControlMode.velocity = false`
- `OffboardControlMode.acceleration = true`
- `TrajectorySetpoint.position = [NaN, NaN, NaN]`
- `TrajectorySetpoint.velocity = [NaN, NaN, NaN]`
- `TrajectorySetpoint.acceleration = [a_N, a_E, a_D]`，单位 `m/s^2`

因此，**不再生成、积分或发布速度参考值**。PX4 的多旋翼位置控制模块接收加速度设定值，并在飞控内部完成姿态/推力控制。本包不直接发布电机量，也不输出角加速度。

PX4 官方接口说明：<https://docs.px4.io/main/en/flight_modes/offboard>。其中多旋翼加速度设定值使用 `TrajectorySetpoint`，坐标为 NED；要使用该模式，必须将 `OffboardControlMode.acceleration` 置为 true，并将 position、velocity 设为 NaN。

## 2. 完整算法组成

1. **球面 LOS 观测器**：从连续单位视线向量计算球面最小旋转向量，估计 `omega_LOS`，一阶低通滤波，并投影到 LOS 切平面，消除数值自旋分量。
2. **光学 TTC 观测器**：在滑动时间窗内对 `ln(width/fx)`、`ln(height/fy)` 做 Theil-Sen 鲁棒斜率估计，以两方向扩张率形成 `TTC = 1 / gamma`。不需要目标物理尺寸或目标绝对距离。
3. **TTC 自适应球面 PNG**：`N(TTC) = N_min + (N_max - N_min) * TTC / (TTC + T_N)`；TTC 无效时回退到 `N_base`。制导项为 `a_PN = N * Vc_nom * (omega_LOS x f_hat)`。
4. **完整检测框 FOV 预测**：同时预测目标中心角与检测框角半宽/半高，检查预测时域内检测框四条边；截断框提高 FOV 风险。目标中心居中但框本身过大时报告 `fov_infeasible`。
5. **前向推进与加速度限幅**：TTC 和 FOV 风险调节前向推进项；横向加速度、总加速度和加加速度（jerk）均有限幅。

控制器核心 `Controller::update()` 的输入为相机射线、检测框和自机姿态，不读取目标 GPS、目标距离或目标速度。GPS 仅保留在原有统计/命中记录路径。

## 3. 直接加速度接口的速度/阻尼说明

数值仿真中的线性阻尼 `c_d` 是**植物模型**的一部分：

```text
v_dot = a_guidance - c_d * v
```

而 PX4 的 `TrajectorySetpoint.acceleration` 是期望的 NED 线加速度设定值。真实飞行器本身也存在气动阻力，因此本包默认**不**把仿真阻尼再次叠加到加速度指令上，默认直接发布核心输出：

```text
a_px4 = a_svpn_ttc
```

这避免在真实机体气动阻力之外重复施加一遍仿真阻尼。没有速度参考积分，发布量始终是加速度。

如果 SITL/实机测试表明前向加速度导致速度持续增长，可以启用可选的外层速度阻尼：

```text
a_px4 = a_svpn_ttc - k_damp * v_ned
```

参数为 `velocity_damping_gain_s_inv`，默认 `0.0`（关闭）。只有在根据实际飞行数据确认需要时才逐步增大；不要不加判断地把仿真植物阻尼 `drag_coefficient_s_inv=0.5` 原样复制过来，否则可能与真实气动阻力叠加，造成过度减速。该速度反馈仅用于 ROS 接口层的加速度整形，不进入球面 LOS / TTC 观测器或 SVPN-TTC 制导律。

目标丢失、等待目标或命中后，节点仍会使用自机速度反馈生成受限制动加速度；这同样是线加速度设定值，不是速度设定值。

## 4. ROS 接口兼容性

### 订阅

| Topic | Type | 用途 |
|---|---|---|
| `/camera_detect_result` | `uav_common_msg/msg/RectMsg` | 检测框中心、宽高与图像时间戳 |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | `roc_fpv_camera_optical` 相机内参 |
| `/px4_1/fmu/out/vehicle_odometry` | `px4_msgs/msg/VehicleOdometry` | 自机姿态 |
| `/px4_1/fmu/out/vehicle_local_position` | `px4_msgs/msg/VehicleLocalPosition` | 自机 NED 速度（阻尼整形/制动）和起飞高度 |
| `/px4_1/fmu/out/vehicle_status_v1` | `px4_msgs/msg/VehicleStatus` | Offboard 状态 |
| `/px4_1/fmu/out/hover_thrust_estimate` | `px4_msgs/msg/HoverThrustEstimate` | 起飞阶段悬停推力收敛判据 |
| `/px4_1/fmu/out/vehicle_gps_position` | `px4_msgs/msg/SensorGps` | 自机统计坐标 |
| `/px4_2/fmu/out/vehicle_gps_position` | `px4_msgs/msg/SensorGps` | 目标统计坐标/命中判定 |

### 发布

| Topic | Type | 用途 |
|---|---|---|
| `/px4_1/fmu/in/offboard_control_mode` | `px4_msgs/msg/OffboardControlMode` | 起飞阶段位置模式；拦截阶段加速度模式 |
| `/px4_1/fmu/in/trajectory_setpoint` | `px4_msgs/msg/TrajectorySetpoint` | 起飞阶段位置设定值；拦截阶段直接发布 NED 加速度 |
| `/px4_1/fmu/in/vehicle_command` | `px4_msgs/msg/VehicleCommand` | Arm、Offboard 模式切换 |
| `/vpng_data` | `uav_common_msg/msg/Data` | 保留旧 PNG 绘图话题与消息类型 |
| `/svpn_ttc_data` | `std_msgs/msg/Float64MultiArray` | SVPN-TTC 与最终 PX4 加速度诊断量 |

`/svpn_ttc_data.data[]` 字段顺序：

| Index | Value |
|---:|---|
| 0 | optical TTC (s)，无效时 `inf` |
| 1 | TTC valid (0/1) |
| 2 | TTC confidence |
| 3–4 | `gamma_w`, `gamma_h` (1/s) |
| 5 | navigation gain N |
| 6 | nominal closing speed (m/s) |
| 7–8 | predicted full-box horizontal/vertical margins (rad) |
| 9 | FOV risk [0,1] |
| 10 | FOV infeasible (0/1) |
| 11–13 | PN acceleration NED (m/s²) |
| 14–16 | visibility acceleration NED (m/s²) |
| 17–19 | SVPN-TTC core total acceleration NED (m/s²) |
| 20 | forward cruise factor |
| 21–22 | bbox width/height (px) |
| 23 | bbox valid (0/1) |
| 24 | bbox truncated (0/1) |
| 25–27 | final published PX4 acceleration NED (m/s²) |
| 28–30 | measured own velocity NED (m/s) |

### 检测消息兼容性

当前 `uav_common_msg/msg/RectMsg` 字段为 `header, x, y, depth, width, height`，没有置信度或截断标志。本包不修改消息定义：置信度默认按 1.0 处理；检测框接触图像边界时推断为截断，并降低 TTC 置信度、提高 FOV 风险。

## 5. 哪些 ROS 包需要修改

**只需要新增本包，不需要修改任何已有 ROS 包。**

- 不修改 `uav_vision_png`。
- 不修改 `uav_common_msg`、检测节点、相机节点或 `uav_vehicle_controller`。
- 不修改 `px4_msgs`，前提是当前 `px4_msgs` 中已有 `OffboardControlMode.acceleration` 和 `TrajectorySetpoint.acceleration` 字段，且与正在运行的 PX4 固件版本匹配。

本包和 PNG/速度版共用 `/px4_1/fmu/in/trajectory_setpoint`。同一时刻只能运行一个控制器发布该话题，不能并行启动。

## 6. 安装到工作区

在包含 `uav_vision_svpn_ttc/` 的 `FPV-Intercept` 工作区根目录执行：

```bash
cd ~/SJTU/graduation-project/FPV-Intercept
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to uav_vision_svpn_ttc
source install/setup.bash
```

如果旧的 CMake 缓存仍指向原来的嵌套目录，首次构建时加上 `--cmake-clean-cache`。

系统依赖（工作区已有 `px4_msgs`、`uav_common_msg`）：

```bash
sudo apt install ros-humble-rclcpp ros-humble-sensor-msgs ros-humble-std-msgs \
  libeigen3-dev libgeographiclib-dev
```

先检查当前工作区的 PX4 消息定义：

```bash
cd ~/SJTU/graduation-project/FPV-Intercept
bash uav_vision_svpn_ttc/scripts/check_px4_accel_interface.sh ./px4_msgs
```

如果你的 `px4_msgs` 没有加速度字段，先不要启动节点；检查 `px4_msgs` 分支/版本与 PX4 固件是否匹配，而不是修改原包接口来绕过。

## 7. SITL 接入测试

1. 启动原有双机 PX4 SITL、Gazebo、MicroXRCEAgent 和 QGroundControl。
2. 启动一个现有检测节点（例如 `uav_ARD-MAV`），确认 `/camera_detect_result` 持续发布；如果使用 roc_fpv 相机，还要确认 `/camera/camera_info` 的 `frame_id` 为 `roc_fpv_camera_optical`。
3. **停止 `uav_vision_png`、旧版 SVPN-TTC 速度控制节点、`uav_rl_guidance` 以及其他所有向 `/px4_1/fmu/in/trajectory_setpoint` 发布的控制节点。**
4. 启动新包：

   ```bash
   cd ~/SJTU/graduation-project/FPV-Intercept
   source /opt/ros/humble/setup.bash
   source install/setup.bash
   ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py
   ```

5. 检查订阅和发布：

   ```bash
   ros2 node info /uav_vision_svpn_ttc_accel
   ros2 topic info /camera_detect_result
   ros2 topic echo /camera_detect_result --once
   ros2 topic echo /svpn_ttc_data
   ros2 topic echo /px4_1/fmu/in/offboard_control_mode
   ros2 topic echo /px4_1/fmu/in/trajectory_setpoint
   ros2 topic hz /px4_1/fmu/in/trajectory_setpoint
   ```

6. 在拦截阶段核对：
   - `offboard_control_mode.acceleration == true`；`position` 和 `velocity` 为 false。
   - `trajectory_setpoint.position`、`velocity` 三轴均为 NaN。
   - `trajectory_setpoint.acceleration` 三轴为有限数，坐标顺序为 N/E/D。
   - `/svpn_ttc_data` 的 17–19 是核心 SVPN-TTC 加速度，25–27 是最终发布给 PX4 的加速度。
7. 先验证 TAKE_OFF → SEARCHING → INTERCEPT、丢失目标制动、TRACK_LOST 搜索和重新捕获；再检查加速度/jerk 限幅是否生效。

## 8. 单元测试

```bash
cd ~/SJTU/graduation-project/FPV-Intercept
source /opt/ros/humble/setup.bash
colcon test --packages-select uav_vision_svpn_ttc --event-handlers console_direct+
colcon test-result --verbose
```

测试覆盖球面 LOS 角速度符号与切平面约束、时间戳断档重置、光学 TTC、非扩张目标、完整框 FOV 不可行、控制加速度限幅以及 jerk 限幅。

## 9. 安全与验收边界

- 本包是 NED **线加速度设定值**控制，不是角加速度控制，也不是直接电机/推力控制。
- PX4 仍负责内部加速度到姿态/推力的转换；飞控必须具有可用姿态估计并支持 Offboard acceleration setpoint。
- 当前交付未在你的 ROS 2 Humble + PX4 固件环境执行 `colcon build` 或 PX4 SITL；请先完成 SITL，再进行台架和受控飞行验证。
- 真实飞行前重新核对机型、推力/倾角/加速度限制、Offboard 丢失行为、Failsafe 和人工接管方式。


## 编译兼容性修复

本包修复版已避免在 Eigen 向量表达式上使用两种不同表达式模板类型的条件运算符（`?:`），改为先实例化 `Eigen::Vector3d` 再通过 `if/else` 赋值，兼容 GCC 11 / Eigen 3（Ubuntu 22.04 常见环境）。
