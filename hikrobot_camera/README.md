# MV-CB016-10UC-S ROS 2 相机

这个包用海康 MVS SDK 采集 USB3 Vision 相机，并发布两路 `sensor_msgs/msg/Image` 彩色图像。

- `/camera/image_raw` 为 1440×1080 横图，保留相机原始图像方向。
- `/camera/image` 为同一帧逆时针旋转 90° 后的 1080×1440 竖图。

两路图像编码均为 `bgr8`，同一帧使用相同的主机 ROS 时间戳。发布端采用可靠传输和深度 1 队列，SDK 优先返回最新帧。节点按订阅情况处理对应图像。

默认路径先把单通道 Bayer 图像分块旋转，再用 OpenCV 双线性插值直接写入竖图消息缓冲区。设 `bayer_conversion: "mvs"` 可沿用原有 MVS 插值。

## 编译和启动

安装 ROS 2 Humble、OpenCV 开发包和海康 MVS 4.9 SDK。默认 SDK 路径为 `/opt/MVS`。安装在其他位置时，给 `colcon build` 增加 `--cmake-clean-cache --cmake-args -DMVS_ROOT=/你的/MVS`。关闭正在访问相机的 MVS 客户端后，从工作区根目录运行以下命令。

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select hikrobot_camera --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 run hikrobot_camera camera_node
```

在另一个终端加载相同的 ROS 环境，使用以下命令查看帧率或画面。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 topic hz /camera/image
ros2 run rqt_image_view rqt_image_view
```

## 同机高帧率

采集帧率由 `config/camera.yaml` 中的 `frame_rate` 控制。节点启动前会为本进程加载包内 Fast DDS 配置，将共享内存段增至 64 MiB，保留 UDPv4。已指定的环境变量和当前工作目录中的默认 XML 优先。以下示例额外开启异步发送。每张完整竖图约 4.67 MB，订阅端的处理速度也会影响接收帧率。只需要竖图时，订阅 `/camera/image` 即可。[Fast DDS 共享内存文档](https://fast-dds.docs.eprosima.com/en/2.6.x/fastdds/transport/shared_memory/shared_memory.html)

```bash
camera_config="$(ros2 pkg prefix --share hikrobot_camera)/config"
FASTRTPS_DEFAULT_PROFILES_FILE="$camera_config/fastdds_camera.xml" \
  RMW_FASTRTPS_PUBLICATION_MODE=ASYNCHRONOUS \
  ros2 run hikrobot_camera camera_node --ros-args -p exposure_time_us:=3000.0
```

启动命令把手动曝光缩短到 3000 μs。光照不足时可删除该参数覆盖，沿用 YAML 中的 5000 μs 设置。`ros2 topic hz` 显示的是该命令自身的接收速率，测量峰值吞吐时可使用只计数的 C++ 订阅器。

## 相机参数

`ros2 run hikrobot_camera camera_node` 自动加载包内的 [`config/camera.yaml`](config/camera.yaml)，启动日志会打印实际文件路径。使用 `--symlink-install` 编译后，修改已有 YAML 并重启节点即可生效，无需重新编译。

临时调整单项参数可以使用 `ros2 run hikrobot_camera camera_node --ros-args -p frame_rate:=60.0`，其余参数仍来自默认 YAML。使用 `--ros-args --params-file /path/to/custom.yaml` 时，只加载指定的文件，其中未填写的参数沿用代码默认值。

`frame_rate`、`exposure_time_us` 和 `gain_db` 用浮点数填写，例如 `60.0`、`1500.0` 和 `6.0`。两路话题可用 `--ros-args -r` 重映射。实机和仿真同时运行时，可通过重映射给实机图像使用独立话题。

- `frame_rate` 以 YAML 中的值为准。使用 `ros2 run hikrobot_camera camera_node --ros-args -p frame_rate:=0.0` 关闭相机的帧率限制。设为正数，例如 `60.0`，会启用相机帧率上限。相机启动日志中的 `ResultingFrameRate` 对应当前相机设置下的帧率，实际 ROS 接收帧率还受曝光、USB 链路、图像转换、DDS 和订阅端处理能力影响。
- `adc_bits: 8` 是高速模式，海康在 1440×1080、BayerRG8 条件下的标称上限为 249.1 fps。`adc_bits: 12` 提高模数转换位深，标称上限为 165.4 fps。两种模式的 ROS 输出格式均为 `bgr8`。
- `exposure_auto: "Off"` 时，`exposure_time_us` 设置手动曝光。包内 YAML 设置为 5000 μs，缺省时回退到 3000 μs。延长曝光可能降低最高帧率。相机也支持 `"Once"` 和 `"Continuous"`。
- `gain_auto: "Off"` 时，`gain_db` 设置手动增益。`gain_auto` 和 `white_balance_auto` 也支持 `"Once"` 和 `"Continuous"`。
- `serial_number` 留空时使用唯一一台匹配型号的 USB 相机。存在多台时填入相机的序列号。
