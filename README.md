# FPV-Intercept

## 快速上手

### 1. 环境与安装

本仓库根目录 `FPV-Intercept` 就是 ROS 2 工作空间，各功能包直接位于根目录下。
安装脚本生成 `build/`、`install/`、`log/`，并使用根目录中的 `px4_msgs/`，无需
另外建立 `src/` 目录。PX4 使用 `v1.16.0`，`px4_msgs` 使用 `release/1.16`。

在仓库根目录依次执行：

```bash
cd "/home/ake/SJTU/graduation-project/FPV-Intercept"

# 安装系统包，替换旧 Gazebo/ros_gz，并安装 ONNX Runtime C++ 库。
sudo bash scripts/install_system_dependencies.sh

# 以普通用户安装源码依赖、编译消息及功能包、构建 PX4 并复制仿真资源。
bash scripts/setup_workspace.sh
```

`setup_workspace.sh` 默认使用两个编译任务，可用 `AID_BUILD_JOBS` 调整。
MicroXRCEAgent 安装到用户目录，其依赖库仅对 Agent 进程生效。

### 2. 编译

```bash
source /opt/ros/humble/setup.bash

# 仅构建 V5.2 制导相关包
./scripts/build_v5_2_ros.sh

# 或构建完整 SITL 所需包（含 uav_ARD-MAV、相机、目标机等）
FULL_SITL=1 ./scripts/build_v5_2_ros.sh

source install/setup.bash
```

`build_v5_2_ros.sh` 默认使用 `ONNXRUNTIME_ROOT=/usr/local` 和
`V6_ENABLE_CUDA_EP=ON`。ONNX Runtime 安装在其他位置时可覆盖：

```bash
ONNXRUNTIME_ROOT=/path/to/onnxruntime ./scripts/build_v5_2_ros.sh
```

完成后进入每个仿真终端前先执行：

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
```

`setup_workspace.sh` 会在仓库根目录生成 `env.sh`；也可以在每个终端直接执行
`source ./env.sh` 代替上述两条命令。

### 3. 运行仿真与拦截

1. 在仓库根目录启动双机仿真：

   ```bash
   ./run_swarm.sh
   ```

   无界面运行时使用 `./run_swarm.sh --headless`。脚本会打印本次 `session.env`
   路径，其中包含 `ROS_DOMAIN_ID` 和 `GZ_PARTITION`；需要单独运行 PX4/云台检查时，
   在对应终端加载该文件。当前 `run_swarm.sh` 使用 ROS domain 0（相机、PX4 与
   云台话题均在同一 domain），`scripts/check_sitl_*.py` 也要求
   `ROS_DOMAIN_ID=0`。

2. 打开 QGroundControl，等待两架飞机通过 UDP 14550 连接；本机安装位置为：

   ```bash
   ~/Applications/QGroundControl-v5.0.8-x86_64.AppImage
   ```

   PX4 配置要求地面站连接，否则目标机会因
   `Preflight Fail: No connection to the ground control station` 无法解锁。

3. 按顺序启动目标机、检测、制导。**同一时刻只能启动一个向 PX4 发布
   `/px4_1/fmu/in/trajectory_setpoint` 的制导节点**（SVPN、BC RL、PPO RL 三选一）：

   - 目标机：

     ```bash
     # 默认圆周运动
     ros2 run uav_target_sim uav_target_sim

     # 悬停场景（V5.2 SITL 复现使用目标悬停 (5,5,-10)）
     ros2 run uav_target_sim uav_target_sim --ros-args \
       -p motion_mode:=hover -p takeoff_height:=10.0 -p hover_x:=5.0 -p hover_y:=5.0

     # 或使用 launch 文件
     ros2 launch uav_target_sim target_sim.launch.py motion_mode:=random_walk
     ```

   - 视觉检测：

     ```bash
     ros2 launch uav_ard_mav ard_mav.launch.py
     ```

   - 制导（与目标机、检测节点分终端启动）：

     ```bash
     # SVPN-TTC 基线
     ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py

     # V5.2 默认 BC RL 控制器（0.8 m）
     ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
       policy_enabled:=true fallback_svpn:=false \
       model_path:=$PWD/uav_rl_guidance/models/bc_policy_v5_2.onnx \
       execution_provider:=cpu require_gpu:=false

     # PPO 候选 RL 控制器（0.5 m；SITL run5 未通过，默认不切为部署默认）
     ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
       policy_enabled:=true fallback_svpn:=false \
       model_path:=$PWD/uav_rl_guidance/models/ppo_policy_v5_2.onnx \
       hit_radius:=0.5 execution_provider:=cpu require_gpu:=false
     ```

   无 GPU/无 CUDA EP 时必须使用 `execution_provider:=cpu require_gpu:=false`；
   有 GPU 时可改为 `execution_provider:=cuda require_gpu:=true`。`model_path` 推荐
   使用绝对路径；使用包内相对路径时需确认 ONNX 已安装到
   `install/uav_rl_guidance/share/uav_rl_guidance/models/`。

   启动 RL 前建议先用 SVPN fallback 验证相机、检测与 PX4 Offboard 链路：

   ```bash
   ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
     policy_enabled:=false fallback_svpn:=true
   ```

4. 预期日志与验收见 [部署文档](docs/V5_2_DEPLOYMENT.md)；相机与 SITL 基础检查
   见 [roc_fpv 验收](docs/roc_fpv/validation.md)。

### 4. Python 训练、评估与 ONNX 导出

V5.2 的 Python 训练/评估代码在 `guidance_rl/`，训练数据与结果默认写入 `data/`
和 `results/`。

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
python3 -m venv .venv
source .venv/bin/activate
pip install -r guidance_rl/requirements.txt
export PYTHONPATH=.

# 采集 V5.2 教师数据（约 1800 训练 + 200 验证集）
./scripts/collect_v5_2_data.sh

# 契约、数据与单元测试
./scripts/validate_v5_2.sh

# 训练 BC（默认从数据训练；可从已有 checkpoint 继续）
./scripts/train_v5_2_bc.sh

# 最终评估（BC + SVPN；seed 950000 / 1700000）
MIXED=200 PER_MODE=100 ./scripts/eval_v5_2_final.sh

# ONNX 导出与 parity 校验
pip install -r guidance_rl/requirements-export.txt
./scripts/export_v5_2_onnx.sh
```

PPO 复现入口：

```bash
# Stage-A：HG80 0.5m 数据采集 + BC warm-start + DAgger R1
./scripts/build_v5_2_hg80_warmstart.sh

# Stage-B：teacher-heavy PPO
./scripts/train_v5_2_ppo.sh

# PPO selection / final 评估
./scripts/eval_v5_2_ppo.sh
SEEDS="950000 1700000" MIXED=200 PER_MODE=100 RADII="0.5 0.8" \
  ./scripts/eval_v5_2_ppo_final.sh
```

完整数据种子、训练谱系、参数与结果解释见
[数据与训练](docs/V5_2_TRAINING.md) 和
[PPO 架构/实验](docs/V5_2_PPO_ARCHITECTURE.md)。

---

## 目录结构

```text
FPV-Intercept/
├── README.md / docs/                  # 文档入口与 V5.2 设计/训练/部署/验证/PPO 文档
├── guidance_rl/                       # Python 特征、Gym 环境、BC/DAgger/PPO、评估与导出
├── uav_rl_guidance/                   # V5.2 RL C++ 部署节点、ONNX、launch、参数
├── uav_vision_svpn_ttc/               # 独立 SVPN-TTC 加速度 + 期望 yaw 基线
├── uav_ARD-MAV/                       # 视觉检测/跟踪
├── roc_fpv_camera/ hikrobot_camera/   # 仿真/实机相机适配
├── uav_target_sim/                    # 目标机仿真
├── uav_common_msg/ px4_msgs/          # ROS 消息定义
├── configs/                           # svpn_ttc_v5_2*.yaml（基线、PPO、半径探针）
├── checkpoints/                       # BC/PPO 模型与训练谱系
├── scripts/                           # 采集、训练、评估、导出、构建与校验脚本
├── roc_fpv_urdf/ assets/              # 仿真模型与资源
└── run_swarm.sh                       # 双机 Gazebo/PX4 SITL 入口
```

`data/` 与 `results/` 可按文档重新生成；V5.1 历史资料保留在
`../FPV-Intercept-V5.1/`，V5.2 交付证据与原始数据保留在
`../FPV-Intercept-V5.2/`。

---

## 重要限制

- **SITL 不等于实飞**：当前只完成 Gazebo/PX4 仿真；Orin NX、真机相机、风扰、
  长时间飞行与实飞安全审查未完成。
- **真机相机契约未适配**：`hikrobot_camera` 当前 frame/旋转/CameraInfo 不符合
  V5.2 严格契约，实机接入前需要适配、标定与重新验证。
- **ARD-MAV 失锁问题不由 RL 修复**：检测/homography 丢失需单独处理。
- **目标分布标定**：目标框尺度/高度/方位来自 SITL 悬停场景；更换目标机、镜头或
  检测器后需重新标定。
- **默认部署仍是 BC / 0.8 m**：PPO/0.5 m 候选在 Gym final 上达到 91.3%
  （0.8 m 95.0%），但 SITL run5 未通过（本地最小 0.877 m、TRACK_LOST）；
  在完成 SITL 域适应与复测前不要将 PPO/0.5 m 设为默认。
- **安全顺序**：SVPN fallback → Python/ONNX 契约 → C++ 构建/GTest → SITL →
  台架/系留/Orin 性能 → 独立安全审查；始终保留 watchdog、限幅与人工接管。

---

> **项目维护者注**：算法推导（SVPN-TTC / RL 契约）见各功能包下的 `include/`
> 头文件及 `docs/V5_2_ARCHITECTURE.md`。

```bash

./run_swarm.sh

ros2 run uav_target_sim uav_target_sim --ros-args -p motion_mode:=hover -p takeoff_height:=5.0 -p hover_x:=5.0 -p hover_y:=5.0

ros2 launch uav_target_sim target_sim.launch.py motion_mode:=random_walk

ros2 run uav_target_sim uav_target_sim

ros2 run hikrobot_camera camera_node

ros2 launch uav_ard_mav ard_mav.launch.py

ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py

ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py policy_enabled:=true fallback_svpn:=false model_path:=$PWD/uav_rl_guidance/models/ppo_policy_v5_2.onnx execution_provider:=cpu require_gpu:=false
```
