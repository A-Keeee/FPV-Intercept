# uav_ARD-MAV

ROS 2 Humble / C++ 单目标检测与跟踪包，包名为 `uav_ard_mav`。默认使用 **TensorRT FP32**，以 640×640 输入逐帧处理 `phantom12.mp4`，不受视频原始帧率限制。

## 构建与视频测试

需要 ROS 2 Humble、OpenCV、`uav_common_msg` 和 ONNX Runtime C++。默认配置还需要 CUDA、TensorRT 和与本机兼容的 [模型引擎](models/)。节点使用 CUDA 版 OpenCV 时还需 SDL2 开发库。

在项目根目录执行以下命令。已构建的工作区可跳过 `colcon build`。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select uav_ard_mav
source install/setup.bash
ros2 launch uav_ard_mav ard_mav.launch.py
```

编译默认启用 `ARD_MAV_TENSORRT`。在 x86_64 主机上，CMake 可识别 `/usr/local/tensorrt-10.3.0` 和 `/usr/local/cuda-12.6` 这套安装。已有构建缓存保留上一次的选项和 SDK 路径，切换到新默认值时给构建命令追加一次 `--cmake-clean-cache`。

按 `Esc` 或 `Q` 提前结束测试。要关闭预览并测量整段视频的处理速度，可运行以下命令。

```bash
ros2 launch uav_ard_mav ard_mav.launch.py show:=false
```

结束日志中的 `frames` 是实际处理帧数，`displayed` 是窗口显示帧数。预览可以跳过画面，不影响逐帧处理。

## 关键配置

完整参数见 [config/params.yaml](config/params.yaml)。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `test_mode` | `true` | 视频逐帧处理，不发布 ROS 结果。相机模式共用推理核心，只处理最新帧 |
| `test_video` | `phantom12.mp4` | 相对路径先查当前目录，再查包的 share 目录 |
| `provider` | `tensorrt` | 使用 TensorRT 引擎。选 `cpu` 或 `cuda` 时使用 ONNX Runtime |
| `precision` | `fp32` | TensorRT 引擎精度，也支持 `fp16` |
| `decoder` | `ffmpeg` | 视频解码器，也支持 `nvdec` 和 `auto` |

默认关闭运动后备分类，ONNX Runtime 不参与默认推理，但仍是编译和运行依赖。

## 导出逐帧 CSV

```bash
ros2 launch uav_ard_mav ard_mav.launch.py video:=phantom12.mp4
```

指定 `video` 会启动独立的 TensorRT 测速工具，使用 C++ 默认参数，不读取 ROS YAML。默认不限速处理全部帧，结果写入 `results/ros-video-fp32.csv`。如需按视频原始帧率回放，可追加 `video_mode:=latest`。该模式在处理繁忙时会跳帧。
