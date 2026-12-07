# uav_vision_svpn_ttc

独立 ROS 2 Humble 包：将数值仿真中的 **SVPN-TTC（Spherical Visual Proportional Navigation with optical Time-to-Collision adaptation）** 移植为 PX4 视觉制导节点。包名、可执行文件名均为 `uav_vision_svpn_ttc`。

本包以 FPV-Intercept `sim` 分支的 `simulator/svpn_ttc.py` 和 `configs/svpn_ttc.yaml` 为算法参考（commit `8136686ec2ff92b047a70d24ed65e611b0ffd125`），并以 `main` 分支 `uav_vision_png` 为 ROS/PX4 接口基线（commit `c1d3893610b296f01cd9b38b0b94b2038282cbb7`）。它是新增包，不要求修改或删除原 `uav_vision_png`。来源和验证边界见 `docs/PROVENANCE_AND_VALIDATION.md`。

## 1. 算法组成

1. **球面 LOS 观测器**：从连续单位视线向量计算球面最小旋转向量，得到满足 `n_dot = omega_LOS x n` 的 LOS 角速度；一阶低通滤波，并移除沿 LOS 的数值自旋分量。
2. **光学 TTC 观测器**：对 `ln(width/fx)`、`ln(height/fy)` 使用窗口内 Theil-Sen 斜率估计 `gamma_w`、`gamma_h`，以两者均值形成 `TTC = 1/gamma`。不使用目标物理尺寸、目标距离或目标速度。
3. **TTC 自适应球面 PNG**：`N(TTC)=N_min+(N_max-N_min)*TTC/(TTC+T_N)`；TTC 无效时回退到 `N_base`。制导项为 `a_PN = N * Vc_nom * (omega_LOS x f_hat)`。
4. **完整检测框 FOV 预测**：同时预测目标中心角和检测框角半宽/半高，在预测时域检查框的四条边；截断框直接置最高 FOV 风险。中心接近光轴但框尺寸本身超出视场时输出 `fov_infeasible`。
5. **前向推进与限幅**：TTC 和 FOV 风险调节前向推进；横向加速度和总加速度分别限幅。

### 重要的 ROS/PX4 适配说明

数值仿真的 SVPN-TTC 核心输出 NED 加速度，而原 `uav_vision_png` 对 PX4 发布的是 `TrajectorySetpoint.velocity`。为保持原 PX4 控制接口，本包在 ROS 节点内增加一个**参考速度适配器**：

```text
v_ref_dot = a_svpn_ttc - drag_coefficient * v_ref
```

离散积分后将 `v_ref` 作为 PX4 速度设定值发布，再通过速度、垂直速度和变化率限幅器。该阻尼项对应 SVPN 数值仿真中的线性平动阻力模型，用于把加速度制导量映射为原有速度接口；它不是从目标距离反推速度，也不是 PX4 的真实推力/角速度输出。PX4 内部仍负责将速度设定值转换为姿态和推力。

本包另用 LOS 方位角误差生成受限 `yawspeed`，使机头朝向目标，与仿真中以 LOS 方位作为期望航向的接口作用一致。

## 2. ROS 接口兼容性

### 订阅

| Topic | Type | 用途 |
|---|---|---|
| `/camera_detect_result` | `uav_common_msg/msg/RectMsg` | 检测框中心、宽高和图像时间戳 |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | `roc_fpv_camera_optical` 相机内参 |
| `/px4_1/fmu/out/vehicle_odometry` | `px4_msgs/msg/VehicleOdometry` | 自机姿态 |
| `/px4_1/fmu/out/vehicle_local_position` | `px4_msgs/msg/VehicleLocalPosition` | 起飞状态、低层限幅器初始化和统计；不送入 SVPN 制导器 |
| `/px4_1/fmu/out/vehicle_status_v1` | `px4_msgs/msg/VehicleStatus` | Offboard 状态 |
| `/px4_1/fmu/out/hover_thrust_estimate` | `px4_msgs/msg/HoverThrustEstimate` | 起飞阶段悬停推力收敛判断 |
| `/px4_1/fmu/out/vehicle_gps_position` | `px4_msgs/msg/SensorGps` | 自机 GPS，仅统计 |
| `/px4_2/fmu/out/vehicle_gps_position` | `px4_msgs/msg/SensorGps` | 目标 GPS，仅统计/命中判定 |

### 发布

| Topic | Type | 用途 |
|---|---|---|
| `/px4_1/fmu/in/offboard_control_mode` | `px4_msgs/msg/OffboardControlMode` | Offboard 位置/速度控制模式 |
| `/px4_1/fmu/in/trajectory_setpoint` | `px4_msgs/msg/TrajectorySetpoint` | 位置/速度设定值，与原 PNG 相同 |
| `/px4_1/fmu/in/vehicle_command` | `px4_msgs/msg/VehicleCommand` | Arm、Offboard 模式切换 |
| `/vpng_data` | `uav_common_msg/msg/Data` | 保留原 PNG 绘图接口，字段映射为 SVPN 输出/速度参考 |
| `/svpn_ttc_data` | `std_msgs/msg/Float64MultiArray` | 新增 SVPN-TTC 完整诊断量 |

`/svpn_ttc_data` 的 `data[]` 固定顺序：

| Index | Value |
|---:|---|
| 0 | optical TTC (s)，无效时为 `inf` |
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
| 17–19 | total guidance acceleration NED (m/s²) |
| 20 | forward cruise factor |
| 21–22 | bbox width/height (px) |
| 23 | bbox valid (0/1) |
| 24 | bbox truncated (0/1) |

### RectMsg 限制

当前仓库的 `uav_common_msg/RectMsg` 只有 `header, x, y, depth, width, height`，没有置信度或截断字段。因此本包不修改消息定义、不要求修改检测节点：置信度按 `1.0` 处理；检测框接触/越过图像边界时推断为 truncated，并按配置降低 TTC 置信度、提高 FOV 风险。若以后检测节点提供显式 confidence/truncated，可再扩展输入消息适配。

## 3. 安装到现有工作区

解压 ZIP 后，把 `uav_vision_svpn_ttc/` 整个目录放到工作区根目录，与 `uav_vision_png/` 同级：

```bash
cd ~/SJTU/graduation-project/FPV-Intercept
unzip ~/Downloads/uav_vision_svpn_ttc_ros2_humble.zip

source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to uav_vision_svpn_ttc
source install/setup.bash
```

如果 ZIP 解压到了 Downloads 下的临时目录，手动复制：

```bash
cp -a ~/Downloads/uav_vision_svpn_ttc ./uav_vision_svpn_ttc
```

依赖：工作区已有 `px4_msgs`、`uav_common_msg`；系统需安装 ROS 2 Humble、Eigen3 和 GeographicLib：

```bash
sudo apt install ros-humble-rclcpp ros-humble-sensor-msgs ros-humble-std-msgs \
  libeigen3-dev libgeographiclib-dev
```

## 4. SITL 接入测试

**不要同时运行 `uav_vision_png`、`uav_rl_guidance` 或其他向 `/px4_1/fmu/in/trajectory_setpoint` 发布控制指令的节点。** 同一时刻只允许一个拦截控制器接管 PX4。

建议按以下顺序测试：

1. 启动原有双机 SITL、QGroundControl 和 MicroXRCEAgent，确认 `px4_1` 已进入可控状态。
2. 启动一个检测节点（`uav_ard_mav`、`uav_vision_dectect`、`uav_yolo_track` 三者择一），确认 `/camera_detect_result` 和 `/camera/camera_info` 正常。
3. 在独立终端启动新算法：

   ```bash
   cd ~/SJTU/graduation-project/FPV-Intercept
   source ./env.sh
   ros2 launch uav_vision_svpn_ttc svpn_ttc.launch.py
   ```

4. 检查输入/输出话题：

   ```bash
   ros2 topic info /camera_detect_result
   ros2 topic echo /camera_detect_result --once
   ros2 topic echo /svpn_ttc_data
   ros2 topic echo /px4_1/fmu/in/trajectory_setpoint
   ros2 topic info /px4_1/fmu/in/trajectory_setpoint
   ```

5. 检查节点状态与参数：

   ```bash
   ros2 node info /uav_vision_svpn_ttc
   ros2 param dump /uav_vision_svpn_ttc
   ```

6. 第一次仅在 SITL 中验证 TAKE_OFF → SEARCHING → INTERCEPT、目标丢失减速、TRACK_LOST 搜索和重新捕获；确认速度、垂直速度、变化率限幅正常后，再评估飞行性能。

如果 PX4 没有发布 `/px4_1/fmu/out/hover_thrust_estimate`，起飞状态机将无法按当前原包策略确认悬停推力收敛。请先按仓库 README 的 PX4 `dds_topics.yaml` 说明导出 `hover_thrust_estimate`，重新编译 PX4 并检查话题。

## 5. 单元测试

```bash
cd ~/SJTU/graduation-project/FPV-Intercept
source /opt/ros/humble/setup.bash
colcon test --packages-select uav_vision_svpn_ttc --event-handlers console_direct+
colcon test-result --verbose
```

测试覆盖球面角速度符号/切平面约束、时间戳断档重置、未知物理尺寸下 TTC 估计、非扩张目标、中心框过大导致 FOV 不可行，以及控制加速度限幅。

## 6. 安全与验收边界

- 先 SITL，再台架，再受控飞行；真实飞行前必须重新核对 PX4 机型、推力/速度限制、Failsafe、Offboard 丢失行为和手动接管。
- 该包保留原 PNG 的速度设定值话题，但控制律已从“角度递推 PNG”替换为“球面 LOS 角速度 + TTC 调度 + 完整框 FOV 约束”。
- GPS 仅用于原有命中/统计路径；SVPN-TTC 核心 `Controller::update()` 的输入只有相机射线、检测框和自机姿态。
- 本交付包未在真实 PX4 硬件上飞行验证；应在目标工作区完成 ROS/colcon 编译与 SITL 闭环验收后再使用。
