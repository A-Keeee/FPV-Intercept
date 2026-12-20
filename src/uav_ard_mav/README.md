# uav_ard_mav

ROS 2 Humble / C++ 单目标检测与跟踪包，包名为 `uav_ard_mav`。默认使用 **TensorRT FP16**，模型输入固定为 640×640。默认订阅 `/camera/image`，只处理最新帧。

## 构建与相机启动

需要 ROS 2 Humble、OpenCV、`uav_common_msg` 和 ONNX Runtime C++。默认配置还需要 CUDA、TensorRT 和与本机兼容的 [模型引擎](models/)。节点使用 CUDA 版 OpenCV 时还需 SDL2 开发库。

在两个包的共同工作区根目录执行以下命令。已构建的工作区可跳过 `colcon build`。

```bash
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-up-to hikrobot_camera uav_ard_mav
source install/setup.bash
ros2 run hikrobot_camera camera_node
```

第二个终端也从这个工作区启动，避免加载其他工作区的同名包。

```bash
source install/setup.bash
ros2 launch uav_ard_mav ard_mav.launch.py
```

默认相机模式下，启动日志的 `Detector models` 应显示两个 `_fp16.engine`。如需复测下文的 FP32 配置，追加 `precision:=fp32`。相机模式每秒输出一行 `PERF`，各字段含义如下。

| 字段 | 含义 |
| --- | --- |
| `input` / `processed` | 订阅回调实际收到的帧率 / 检测和跟踪完成的帧率。窗口 FPS 按 0.5 秒统计 |
| `interval_ms p95` / `max` | 相邻处理完成时刻的间隔，第 95 百分位和最大值，包含等待相机的时间 |
| `mean_ms work` / `model` / `flow` | 单帧处理总耗时、其中模型推理和相机运动估计的平均耗时，单位为毫秒 |

`/camera_detect_result` 默认每处理完一帧立即发送一次。在等待首帧以及超过 `image_timeout`（默认 0.5 秒）没有新图像时，节点按 `publish_rate` 发送无效框。需要原先固定 60 Hz 输出的下游可追加 `publish_on_frame:=false`，这会定时重复发送最新结果。要看实际处理速度，用 `processed`，测量时避免另开大图订阅器。测试无窗口性能可追加 `show:=false`。

`motion.skip_full_roi_flow` 仅在常规 LOCAL 跟踪的基础 ROI 已覆盖全图且关闭运动后备时跳过相机运动估计，保留速度预测。局部裁剪、临时扩大的 ROI 和 LOCAL_FULL 仍使用光流。低纹理时 `motion.ransac_max_iters` 限制单应性拟合耗时，也可能降低匹配外点较多时拟合成功的概率。若需恢复原策略，分别设置 `false` 和 `2000`。

## 本机实测

历史相机测试数据（`results/jetson-fp32-camera.csv`，未随仓库提供） 来自 Jetson Orin NX、海康 USB3 相机和开启预览的 FP32 节点。每行约一秒，每次剔除前两个窗口后统计。测试时画面中的大框占比较高，默认裁剪覆盖全图。不同轮次为实时画面，没有保证场景逐帧相同。

| 运行配置 | 窗口数 | 平均处理 FPS | 每秒处理 FPS 范围 |
| --- | ---: | ---: | ---: |
| 原始 FP32，无相机限速 | 21 | 41.74 | 30.0–55.9 |
| 优化后，定时发布 | 40 | 59.98 | 58.7–60.7 |
| 优化后，按帧发布（默认） | 35 | 59.95 | 58.4–60.4 |
| 另将 `roi_padding` 临时改为 1.2，强制走局部光流 | 11 | 47.41 | 44.9–49.9 |

原始组仅启用本机 ROS 通信，优化组使用默认网络设置。所有测试均隔离在独立 ROS 域。另用结果订阅器对比优化后的两种发布策略，按图像时间戳去重后，定时发布约 53.2 帧/秒，按帧发布约 59.9 帧/秒。主机图像时间戳到结果到达的平均时间分别为 33.1 和 23.6 毫秒，未计入传感器曝光和 USB 传输时间。

## 视频测试

使用 `ros2 launch uav_ard_mav ard_mav.launch.py test_mode:=true` 逐帧处理测试视频。

按 `Esc` 或 `Q` 提前结束测试。要关闭预览并测量整段视频的处理速度，可运行以下命令。

```bash
ros2 launch uav_ard_mav ard_mav.launch.py test_mode:=true show:=false
```

结束日志中的 `frames` 是实际处理帧数，`displayed` 是窗口显示帧数。预览可以跳过画面，不影响逐帧处理。

## 关键配置

完整参数见 [config/params.yaml](config/params.yaml)。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `test_mode` | `false` | 默认使用相机。`true` 逐帧处理视频，不发布 ROS 结果 |
| `test_video` | `phantom12.mp4` | 相对路径先查当前目录，再查包的 share 目录 |
| `provider` | `tensorrt` | 使用 TensorRT 引擎。选 `cpu` 或 `cuda` 时同时设置 `video_cuda:=false`，使用 ONNX Runtime |
| `precision` | `fp16` | TensorRT 引擎精度，也支持 `fp32` |
| `decoder` | `ffmpeg` | 视频解码器，也支持 `nvdec` 和 `auto` |

默认关闭运动后备分类，ONNX Runtime 不参与默认推理，但仍是编译和运行依赖。

## 在目标 Jetson 上重建 FP32 引擎

本机引擎由原始 ONNX 生成，使用固定输入并关闭 TF32。换设备后，在 `src/uav_ard_mav` 目录执行下列命令生成独立副本，验证后可替换 `models` 下的同名文件。之前的 FP32 引擎备份在 `results/previous-jetson/engines/`。

```bash
trt=/usr/local/opt/uav-ard-mav/sdk/usr/src/tensorrt/bin/trtexec
mkdir -p results/engines
for model in global_best local_multiscale_ft_20261030; do
  "$trt" --onnx="models/$model.onnx" --saveEngine="results/engines/${model}_fp32.engine" \
    --minShapes=images:1x3x640x640 --optShapes=images:1x3x640x640 --maxShapes=images:1x3x640x640 \
    --timingCacheFile=results/engines/timing.cache --noTF32 --skipInference
done
```

## 导出逐帧 CSV

```bash
ros2 launch uav_ard_mav ard_mav.launch.py video:=phantom12.mp4
```

指定 `video` 会启动独立的 TensorRT 测速工具，使用 C++ 默认参数，不读取 ROS YAML。默认不限速处理全部帧，结果写入 `results/ros-video-fp32.csv`。如需按视频原始帧率回放，可追加 `video_mode:=latest`。该模式在处理繁忙时会跳帧。
