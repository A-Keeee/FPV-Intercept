# roc_fpv 双机仿真与验收

> 本页保留原验收记录；文中的历史日志和图像原路径在后续仿真运行中可能已被清理，
> 若对应 `log/sitl/` 目录不存在，请以本节说明和新的 SITL 检查结果为准。

## 启动与回退

```bash
# 启动 roc_fpv 与原第二架 x500
/home/ake/SJTU/graduation-project/FPV-Intercept/run_swarm.sh

# 结束本次仿真后，启动原 x500_depth 与原第二架 x500
/home/ake/PX4-Autopilot/run_swarm.sh --airframe x500_depth
```

默认打开 Gazebo 窗口。使用 `--headless` 可无界面运行。按 Ctrl+C 停止当次启动的进程。
两个入口使用同一个仓库脚本。脚本在仓库的 `log/sitl/` 下为每次运行创建独立目录，
并打印 `session.env` 的路径。生成的 SDF、airframe、PX4 参数、运行日志均保存在该目录。

首次更新到分离了原始图像和旋转输出的版本时，可以在仓库目录单独编译相机节点。

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select roc_fpv_camera --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
```

本机使用 PX4 `v1.16.0-1-g96ca8d5ac2`、Gazebo Harmonic `8.15.0` 和 ROS 2 Humble。
启动复用现有 PX4 SITL 二进制和通信组件。相机、PX4 和云台话题统一使用 ROS 2
域 0（`run_swarm.sh` 写入 `session.env`），Micro XRCE-DDS 使用 UDP 8898，
Gazebo 会话使用独立分区。
在另一个终端先加载 `/opt/ros/humble/setup.bash` 和仓库的 `install/setup.bash`，
再加载该次启动打印的 `session.env`。在 ROS 2 工具中可直接使用原话题名。

相机窗口在收到图像后出现。`/camera/image` 和 `/camera/camera_info` 发布在默认域 0。
已加载 `session.env` 的终端可用以下命令在域 0 查看原始画面。

```bash
ROS_DOMAIN_ID=0 ros2 run image_tools showimage --ros-args -r image:=/camera/image
```

## 模型和参数

- 第一架 `gz_roc_fpv` 使用 airframe 4998、PX4 实例 1。退回时使用原 `gz_x500_depth` 和 4002。
  第二架使用 `gz_x500`、4001、实例 2，出生坐标为 `(20, 0)`。
- 生成器读取仓库内 `FPV-Intercept/assets/roc_fpv_urdf` 中的源 URDF、网格和六个刚体的惯性数据。
  总质量为 1.5692296 kg。关节中立位下，组合质心约为 `(-0.000901, 0.000010, 0.205911) m`。
  CAD 装配绕 +X 旋转 180°，将源 −Z 端的尖头转至 Gazebo +Z。Gazebo 飞行机体系仍为 +X 向前、+Y 向左、+Z 向上。
  世界使用 ENU，PX4 机体系为 FRD、局部位置为 NED。仿真 IMU 安装在组合质心，
  旋翼分配位置以组合质心为参考。简化碰撞体以尾部接地，生成的模型姿态在静置时为零滚转、零俯仰。
- 电机输出 1、2、3、4 依次对应源关节 `propeller2`、`propeller3`、`propeller1`、`propeller4`
  与相应 `_Link`。从 Gazebo +Z 侧观察，前两副为 CCW，后两副为 CW。代理推力沿 Gazebo 机体 +Z，即 CAD 源 −Z。
  使用本机 x500 的电机代理参数，包括 `motorConstant = 8.54858e-6`、`momentConstant = 0.016`、
  150–1000 的现有仿真命令尺度及原时间常数。PX4 初始悬停推力采用 x500 的 0.60。
  这些值用于基础仿真，F100 动力与实际飞行参数待标定。
- 相机光心基于 `gamble_Link` 网格估算为 `(0.052, -0.013, -0.029) m`，零位朝 +X。
  正云台角使视线向上。原行程为 0–1.0472 rad。Gazebo 位置控制器使用带阻尼的力矩控制，
  以便从翻转后受重力压紧的零位限位起动。SDF 保留源速度和力矩上限。
  位置命令使用 `/roc_fpv/gimbal/command`，单位为弧度。反馈在 `/roc_fpv/joint_states`。
- Gazebo 模拟相机绕光轴横装 90°，以原生 1440×1080 RGB8 发送 `/roc_fpv/camera/image_raw`。
  节点对原始像素做一次顺时针 90° 旋转，以正立的 1080×1440 RGB8 发布到 `/camera/image`。
  `/camera/camera_info` 同步旋转内参与主点，并与输出图像共用原始采样时间和 `roc_fpv_camera_optical` 光学坐标系。
  仿真使用 6 mm 理想镜头和 3.45 µm 像元，正立竖图的理论水平、垂直视场约为 34.5°、45.0°。
  仿真假设主点居中、畸变为零。相机设为 30 帧/仿真秒，
  Gazebo 使用场景默认的 1.0 倍实时目标，实际倍率取决于运行负载。
  [海康机器人规格表](https://www.hikrobotics.com/en/machinevision/visionproduct/?id=80&typeId=78)

## 验收方法

在已加载会话环境的终端运行仓库 `scripts/` 下的三个检查脚本。

- `check_sitl_interfaces.py` 将已发现的输入订阅端、状态与图像发布端、ROS 2 消息类型和 QoS 写入 JSON。
  通过 `--baseline` 与原机型的快照逐项比较。
- `check_sitl_flight.py` 在第一架机上发送固定位置指令，记录 1 m 起飞、悬停、1 m 低速平移和降落。
  默认按 1.0 倍实时换算各阶段时长。下方旧配置的检查使用 `--real-time-factor 0.32`。
  执行器输出保存在 PX4 ULog。
- `check_sitl_camera.py` 在停稳后检查云台零位、30°、60°，验证理论内参和时间戳。
  比较 Gazebo 中红、绿标记在横向原始帧和正立竖图中的坐标，检查完成后移除标记。

## 横装相机与旋转输出复测（旧高帧率配置）

- 域 0 收到 1440×1080 原始横帧和经一次顺时针像素旋转后的 1080×1440 正立竖图。
  红绿标记的位置符合像素变换，全部收到的竖图在采样时间范围内都有对应的 CameraInfo。
  横向原始帧（`../../log/sitl/roc_fpv.r6A4SaoR/camera_raw.png`） · 识别输入帧（`../../log/sitl/roc_fpv.r6A4SaoR/camera_rotation.png`）
- 本机无界面采样中，输出约为 74.9 帧/墙钟秒、234.0 帧/仿真秒。跨两个域核对的 105 项接口与原基线一致。
  相机记录（`../../log/sitl/roc_fpv.r6A4SaoR/camera.json`） · 接口快照（`../../log/sitl/roc_fpv.r6A4SaoR/interfaces.json`）

## 尖头朝上与相机域复测（原竖屏渲染版本）

- 六个刚体的网格和惯性位姿均通过 180° 变换检查，总质量 1.5692296 kg。 生成模型视图（`../../log/sitl/roc_fpv.02AYGsAD/upright_model.png`）
- 相机话题在默认域 0 可见。跨两个域收集的 105 项接口在话题名称、消息类型和 QoS 上与基线一致。
  接口快照（`../../log/sitl/roc_fpv.02AYGsAD/interfaces.json`）
- 翻转后完成基础起飞、悬停、平移、降落和自动上锁。悬停平均高度误差 0.031 m，平移 0.977 m。
  飞行日志（`../../log/sitl/roc_fpv.02AYGsAD/flight.log`）
- 云台目标 0°、30°、60° 的反馈分别为 0.00°、30.25°、60.00°，峰值速度 2.93 rad/s。
  相机标记验证 1080×1440 顺时针竖图，ROS 2 实收约 79.2 帧/墙钟秒。
  相机与云台记录（`../../log/sitl/roc_fpv.02AYGsAD/camera.json`）

## 翻转前验收记录

- 原 `x500_depth` 与 `roc_fpv` 的 ROS 2 快照均包含 105 项被比较的话题。两台 PX4 各有 27 个输入订阅和
  25 个状态发布，另有 1 个彩色图发布。接口名、方向、消息类型和 QoS 逐项一致。
- `roc_fpv` 完成 1 m 起飞、悬停、平移、降落和自动上锁。悬停平均绝对高度误差为 0.029 m，
  平均倾角 0.13°，平移 0.984 m。ULog 的四路最大归一化输出依次为 0.647、0.652、0.646、0.651，
  536 条输出记录中未见饱和。原机型基线的高度误差为 0.041 m，平移 0.977 m，也完成降落并上锁。
- 云台实测为 0.000°、30.000°、59.997°，峰值速度 4.00 rad/s。标记图中红色在上、绿色在下，
  两者都位于画面中线右侧，符合预期的顺时针旋转。对应的相机内参、分辨率与光学帧匹配。
- 249.1 fps 配置下，Gazebo 传输端实测 250.0 帧/仿真秒及 79.4 帧/墙钟秒。
  ROS 2 在 10 秒采样中收到 786 张图，约 244.7 帧/仿真秒及 78.6 帧/墙钟秒。
  共同采样区间内有 17 条 `CameraInfo` 的时间戳缺少对应图像，约占 2.1%。
  该结果对应本机无界面、仿真更新率受限的配置。
- 回退入口重新启动了 `x500_depth_1` 和 `x500_2`，比对的 105 项话题与原基线一致，彩色图为 1920×1080。
- 单电机台架力矩、舵机实际输出力矩和 F100 实物参数未验证。镜头安装外参与畸变仍为理论值。

### 日志和证据

- 原机型接口与飞行记录 x500_depth 基线（`../../log/sitl/x500_depth.d9vrin6O/`）
- 新机型接口快照 interfaces.json（`../../log/sitl/roc_fpv.cJ8tNmxq/interfaces.json`）
- 新机型飞行记录 flight.log（`../../log/sitl/roc_fpv.cJ8tNmxq/flight.log`） · flight.csv（`../../log/sitl/roc_fpv.cJ8tNmxq/flight.csv`） · ULog（`../../log/sitl/roc_fpv.cJ8tNmxq/instance1/log/2026-11-24/11_53_21.ulg`）
- 相机与云台 camera.json（`../../log/sitl/roc_fpv.cJ8tNmxq/camera.json`） · Gazebo 帧率（`../../log/sitl/roc_fpv.cJ8tNmxq/gz_camera_rate.log`） · 方向标记图（`../../log/sitl/roc_fpv.cJ8tNmxq/camera_rotation.png`）
- 原机型回退接口快照 interfaces.json（`../../log/sitl/x500_depth.n0Fq8M9C/interfaces.json`）
