# FPV-Intercept

## 当前版本与模型（2026-12-29 合并）

主工作区已合入 **V5.3.2 primary** 的运行所需代码、参数与模型，同时保留 V5.2 默认
链路与 2026-12-28/29 的 SVPN-TTC SITL 调参 profile。V5.3.2 的训练过程代码保留在
`guidance_rl/`；训练配置、数据、结果与证据保留在 `../FPV-Intercept-V5.3.2/`。

| 内容 | 位置 |
|---|---|
| V5.3.2 primary checkpoint | `checkpoints/ppo_policy_v5_3_2.pt` |
| V5.3.2 primary ONNX / metadata | `src/uav_rl_guidance/models/ppo_policy_v5_3_2.onnx`、`_meta.json` |
| V5.3.2 部署参数 / launch | `src/uav_rl_guidance/config/params_v5_3.yaml`、`rl_guidance_v5_3.launch.py` |
| V5.3 SVPN baseline 参数 / launch | `src/uav_vision_svpn_ttc/config/params_v5_3.yaml`、`svpn_ttc_accel_v5_3.launch.py` |
| V5.3 目标机 launch | `src/uav_target_sim/launch/target_sim_v5_3.launch.py` |

> **默认入口未切换**：`src/uav_rl_guidance/config/params.yaml` 与
> `rl_guidance_v5_2.launch.py` 仍为 V5.2（BC/0.8、HG80 fallback、20 Hz）。
> V5.3.2 primary 通过 `rl_guidance_v5_3.launch.py` + `params_v5_3.yaml` 显式启用；
> 完整部署命令见第 3 节。

## 快速上手

### 1. 环境与安装

仓库根目录就是 ROS 2 Humble 工作空间。8 个功能包都位于 `src/`，请在仓库根目录
执行以下命令。PX4 使用 `v1.16.0`，`src/px4_msgs` 是 Git 子模块，固定在
`release/1.16` 的提交 `392e831c1f659429ca83902e66820d7094591410`。

首次克隆可加 `--recurse-submodules`。已有仓库执行以下命令初始化或同步子模块。
若子模块内有本地修改，请先保存修改。

```bash
cd /home/ake/SJTU/graduation-project/FPV-Intercept
git submodule update --init -- src/px4_msgs
git submodule status
```

`scripts/setup_workspace.sh` 和 `scripts/build_v5_2_ros.sh` 也会自动初始化缺失的子模块。
已有检出与主仓库指定版本不一致时，脚本会停止并提示核对。子模块处于 detached HEAD 属于正常情况。

首次配置系统依赖和 PX4 仿真环境时执行以下步骤。环境已安装时可直接进入第 2 节。

```bash
# 安装系统包，替换旧 Gazebo/ros_gz，并安装 ONNX Runtime C++ 库。
sudo bash scripts/install_system_dependencies.sh

# 以普通用户安装源码依赖、编译消息及功能包、构建 PX4 并复制仿真资源。
bash scripts/setup_workspace.sh
```

`setup_workspace.sh` 默认使用两个编译任务，可用 `AID_BUILD_JOBS` 调整。
MicroXRCEAgent 安装到用户目录，其依赖库仅对 Agent 进程生效。

### 2. 编译

从旧平铺目录迁移时，将旧的 `build/`、`install/` 备份到工作空间外，再在新终端编译。
已完成迁移和重新编译的工作区可以直接使用。保留 `log/sitl/` 中的实验记录。

完整构建包括实机相机包，需要先安装 MVS SDK 才能生成 `camera_node`。请在新终端执行以下命令。

```bash
source /opt/ros/humble/setup.bash
colcon list --base-paths src
rosdep check --from-paths src --ignore-src --rosdistro humble
CMAKE_BUILD_PARALLEL_LEVEL=4 MAKEFLAGS=-j4 colcon build --base-paths src --symlink-install \
  --parallel-workers 2 --cmake-args -DCMAKE_BUILD_TYPE=Release
```

也可以按使用场景增量编译。开发时设置 `SYMLINK_INSTALL=1` 与上面的安装方式保持一致。

```bash
source /opt/ros/humble/setup.bash

export SYMLINK_INSTALL=1

# 仅构建 V5.2 制导相关包
./scripts/build_v5_2_ros.sh

# 或构建完整 SITL 所需包（含 uav_ard_mav、相机、目标机等）
FULL_SITL=1 ./scripts/build_v5_2_ros.sh
```

`scripts/build_v5_2_ros.sh` 使用 `--base-paths src`，其 `FULL_SITL=1` 构建同时覆盖
V5.3.2 primary 运行所需的 `uav_rl_guidance`、`uav_vision_svpn_ttc`、`uav_target_sim`。

`build_v5_2_ros.sh` 默认使用 `ONNXRUNTIME_ROOT=/usr/local` 和
`V6_ENABLE_CUDA_EP=ON`。ONNX Runtime 安装在其他位置时可覆盖：

```bash
ONNXRUNTIME_ROOT=/path/to/onnxruntime ./scripts/build_v5_2_ros.sh
```

视觉包沿用 [检测参数](src/uav_ard_mav/config/params.yaml) 的 TensorRT FP16 配置。
在 x86_64 上，CMake 检测到 `/usr/local/tensorrt-10.3.0` 和 `/usr/local/cuda-12.6`
的头文件与库后，首次配置会自动开启 TensorRT。其他位置可在 `--cmake-args` 后指定
`-DARD_MAV_TENSORRT=ON -DTENSORRT_ROOT=... -DCUDA_RUNTIME_ROOT=...`。
未启用 TensorRT 时，可在检测启动命令后追加 `provider:=cpu video_cuda:=false` 使用 ONNX。

编译后可在构建终端执行控制器回归测试。

```bash
colcon test --base-paths src --packages-select uav_rl_guidance uav_vision_svpn_ttc --return-code-on-test-failure
colcon test-result --test-result-base build/uav_rl_guidance --verbose
colcon test-result --test-result-base build/uav_vision_svpn_ttc --verbose
```

另开仿真终端，在仓库根目录加载环境。

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
```

`setup_workspace.sh` 会在仓库根目录生成 `env.sh`；也可以在每个终端直接执行
`source ./env.sh` 代替上述两条命令。

### 3. 运行仿真与拦截

`run_swarm.sh` 默认读取 `assets/roc_fpv_urdf/`。如曾手动设置 `ROC_FPV_URDF_DIR` 指向旧路径，请先执行 `unset ROC_FPV_URDF_DIR` 或更新为新的绝对路径。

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
     # SVPN-TTC（当前 params.yaml=HG80；params_new=平滑稳态；params_best=最快追击）
     ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py

     # V5.2 默认 BC RL 控制器（0.8 m）
     ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
       policy_enabled:=true fallback_svpn:=false \
       model_path:=$PWD/src/uav_rl_guidance/models/bc_policy_v5_2.onnx \
       execution_provider:=cpu require_gpu:=false

     # 上一版 PPO 候选（W5，0.5 m；SITL run5 未通过，默认不切为部署默认）
     ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
       policy_enabled:=true fallback_svpn:=false \
       model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2.onnx \
       hit_radius:=0.5 execution_provider:=cpu require_gpu:=false

     # PPO 迭代 2 候选（PPO-DR，0.5 m；SITL 本地 5/5 <0.5 m、GPS 命中 1/5；
     # 使用 deploy_hit05_params.yaml 以复现 max_jerk=25 + hit_radius=0.5 的 SITL 口径）
     ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
       params_file:=$PWD/configs/deploy_hit05_params.yaml \
       policy_enabled:=true fallback_svpn:=false \
       model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx \
       execution_provider:=cpu require_gpu:=false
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

   > **SVPN-TTC 参数现状（2026-12-29）**：`src/uav_vision_svpn_ttc/config/params.yaml`
   > 为 HG80（8/6/10，C++ 默认值同）；`params_new.yaml` 为 2026-12-28 平滑稳态
   > 组合（增益 5/4/6.5、LOS τ=0.15、jerk=15、yaw 0.20/0.6、阻尼 0.25）；
   > `params_best.yaml` 为 2026-12-29 纯追击最优（在 `params_new` 上仅去掉阻尼）。
   > 调参/抖动对比见 [SVPN-TTC 调参记录](docs/SVPN_TTC_TUNING.md)，纯追击
   > 3 场景对比见 [纯追击基准](docs/SVPN_TTC_PURSUIT_BENCHMARK.md)。
   > 训练/评估基线 `configs/svpn_ttc_v5_2.yaml` 保持原增益；`uav_rl_guidance`
   > 的 fallback/PPO/BC 参数与 `max_jerk` 等共享观测/动作契约未联动修改。
   > 历史 SITL 的 SVPN 对照（run2 0.632 m）使用旧增益 3.5/2.5/4.5。
   > V5.3/V5.3.2 使用独立的 `src/uav_vision_svpn_ttc/config/params_v5_3.yaml`
   > （增益 18/11/22、10 m/s、hit_radius 0.5）；V5.3.2 primary RL 使用
   > `src/uav_rl_guidance/config/params_v5_3.yaml`，不与上述 C10 profile 混用。

4. 预期日志与验收见 [部署文档](docs/V5_2_DEPLOYMENT.md)；相机与 SITL 基础检查
   见 [roc_fpv 验收](docs/roc_fpv/validation.md)。

### 3.1 V5.3.2 primary 部署（新增）

V5.3.2 primary 使用独立的 10/5 m/s 包络、50 Hz policy、2 s 丢目标恢复与盲恢复安全
包络；V5.2 默认参数/launch 不受影响。完整参数见
`src/uav_rl_guidance/config/params_v5_3.yaml` 与 `src/uav_vision_svpn_ttc/config/params_v5_3.yaml`。

1. 用 V5.3 包络启动仿真（拦截机 10 m/s、目标 5 m/s、相机 60 Hz）：

   ```bash
   ./run_swarm.sh --version v5_3
   ```

2. 目标机（V5.3 target profile：5 m/s、range 14 m、circle R=8.5/ω=0.58、sin 3.0/0.5/0.4、
   random_walk σ=0.55）：

   ```bash
   ros2 launch uav_target_sim target_sim_v5_3.launch.py motion_mode:=hover \
     takeoff_height:=10.0 hover_x:=5.0 hover_y:=5.0
   # 或 moving: motion_mode:=random_walk
   ```

3. 视觉检测（同 V5.2）：

   ```bash
   ros2 launch uav_ard_mav ard_mav.launch.py
   ```

4. 制导（三选一）：

   ```bash
   # V5.3.2 primary RL（推荐；验证半径 0.8 m）
   ros2 launch uav_rl_guidance rl_guidance_v5_3.launch.py \
     policy_enabled:=true fallback_svpn:=false \
     model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_3_2.onnx \
     hit_radius:=0.8 execution_provider:=cpu require_gpu:=false

   # V5.3 SVPN-TTC 基线（18/11/22；无 policy 恢复）
   ros2 launch uav_vision_svpn_ttc svpn_ttc_accel_v5_3.launch.py hit_radius:=0.8

   # V5.2 兼容默认（不变）：BC/0.8 或 C10 SVPN profile
   ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
     policy_enabled:=true fallback_svpn:=false \
     model_path:=$PWD/src/uav_rl_guidance/models/bc_policy_v5_2.onnx \
     execution_provider:=cpu require_gpu:=false
   ```

### 4. Python 训练、评估与 ONNX 导出

V5.2/V5.3.2 的 Python 训练过程代码在 `guidance_rl/`，训练数据与结果默认写入 `data/`
和 `results/`。V5.3.2 的训练配置、数据与完整评测证据保留在
`../FPV-Intercept-V5.3.2/`。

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

PPO 迭代 2（SITL 域鲁棒化，PPO-DR）复现入口（数据/日志默认在可选 `data/`、`results/`；
完整证据与 SITL 自动化脚本在 `../FPV-Intercept-V5.2/`）：

```bash
# Stage-A DR：SITL 感知损伤下采 0.5m 教师数据 + BC 预热 + 2 轮 DAgger
./scripts/build_v5_2_dr_warmstart.sh

# Stage-B：teacher-heavy DR PPO（main）+ reward-only 对照臂
./scripts/run_v5_2_ppo_dr_arms.sh

# 迭代 2 selection / final 评估（clean / DR / SITL-like）
OUT_ROOT=results/v5_2_ppo_dr ./scripts/eval_v5_2_ppo_dr.sh
```

完整数据种子、训练谱系、参数与结果解释见
[数据与训练](docs/V5_2_TRAINING.md)、
[PPO 架构/实验](docs/V5_2_PPO_ARCHITECTURE.md)、
[PPO SITL 迭代（迭代 2）](docs/V5_2_PPO_SITL_ITERATION.md) 与
[PPO-DR vs W5 对比](docs/V5_2_PPO_DR_VS_W5.md)。

---

## 目录结构

```text
FPV-Intercept/
├── src/                               # ROS 2 包源码
│   ├── px4_msgs/                       # Git 子模块，PX4 消息
│   ├── uav_common_msg/                 # 自定义消息
│   ├── roc_fpv_camera/                 # 仿真相机
│   ├── hikrobot_camera/                # 实机相机
│   ├── uav_ard_mav/                    # 视觉检测和跟踪
│   ├── uav_target_sim/                 # 目标机仿真（含 V5.3 target profile）
│   ├── uav_vision_svpn_ttc/            # SVPN-TTC 基线（V5.2/C10 profile + V5.3 参数）
│   └── uav_rl_guidance/                # RL C++ 节点、ONNX（V5.2 + V5.3.2 primary）、launch 和参数
├── assets/
│   ├── gazebo_world/                   # Gazebo 场景
│   └── roc_fpv_urdf/                   # URDF 与网格资源，由 run_swarm.sh 读取
├── guidance_rl/                        # Python 训练过程（V5.2 + V5.3.2 训练/评估代码）
├── configs/                            # 训练和实验配置（V5.2/C10）
├── checkpoints/                        # BC/PPO 权重（V5.2 + V5.3.2 primary）
├── scripts/                            # 安装、编译、训练、验证脚本（V5.2/C10）
├── docs/                               # 项目文档（V5.2/C10）
├── data/、results/                     # 可选的本地数据与实验结果
├── build/、install/、log/              # 构建、安装与日志目录
└── run_swarm.sh                        # PX4/Gazebo 双机入口
```

`data/` 与 `results/` 可按文档重新生成；V5.1 历史资料保留在
`../FPV-Intercept-V5.1/`，V5.2 交付证据与原始数据保留在
`../FPV-Intercept-V5.2/`，V5.3.2 完整数据与证据保留在
`../FPV-Intercept-V5.3.2/`。

---

## 重要限制

- **SITL 不等于实飞**：当前只完成 Gazebo/PX4 仿真；Orin NX、真机相机、风扰、
  长时间飞行与实飞安全审查未完成。
- **真机相机契约未适配**：`hikrobot_camera` 当前 frame/旋转/CameraInfo 不符合
  V5.2 严格契约，实机接入前需要适配、标定与重新验证。
- **ARD-MAV 失锁问题不由 RL 修复**：检测/homography 丢失需单独处理。
- **目标分布标定**：目标框尺度/高度/方位来自 SITL 悬停场景；更换目标机、镜头或
  检测器后需重新标定。
- **默认部署仍是 BC / 0.8 m**：上一版 W5 PPO/0.5 m 在 Gym final 达到 91.3%
  （0.8 m 95.0%），但 SITL run5 未通过（本地最小 0.877 m、TRACK_LOST）。迭代 2
  PPO-DR 候选在 clean final 达到 92.0%/circle 82.0%（0.8 m 96.5%/87.5%），
  SITL @0.5 m 本地 **5/5 <0.5 m**（0.129–0.365 m），但节点 GPS 命中仅 **1/5**
  （~0.1 s 时延、0.9 m EPH 下 0.5 m GPS 门槛不可靠；BC@0.5 2/3、PPO@0.8 PASS）；
  在解决 GPS 判据/时延或完成更多重复验证前不切默认，PPO/0.5 以显式参数启用。
  另外，DR 候选的 SITL-like 滚转/横向振荡比 W5 更大（roll 3.90° vs 2.93°），
  振荡问题未解决；详见 `docs/V5_2_PPO_SITL_ITERATION.md` 与
  `docs/V5_2_PPO_DR_VS_W5.md`。
- **V5.3.2 primary 的边界**：Gym final 0.8 m **77.3%**、0.5 m **64.3%**，真实 SITL
  hover 原始 3/3 + blackout PASS（V5.3.3 复测累计 hover 5/5、moving 5/6）；但
  5 m/s 仅约 57%（teacher 64%）、抖动未改善（roll ~9.2°、Δa² 0.262）、SITL 为小样本。
  V5.3.2 clean 候选（r0.5 65.7%、4 m/s 87%）真实 SITL hover 0/3、blackout FAIL，
  不可部署且未纳入主仓库。V5.3.2 通过 `rl_guidance_v5_3.launch.py` +
  0.8 m 验证半径启用；完整结果与证据见
  `../FPV-Intercept-V5.3.2/docs/V5_3_2_RESULTS.md`、`V5_3_2_SITL.md`。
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

# 最佳追击（悬停 + random_walk）
ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py \
  params_file:=$PWD/src/uav_vision_svpn_ttc/config/params_best.yaml

# 全场景更稳（含正弦、低过冲）
ros2 launch uav_vision_svpn_ttc svpn_ttc_accel.launch.py \
  params_file:=$PWD/src/uav_vision_svpn_ttc/config/params_new.yaml

ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py policy_enabled:=true fallback_svpn:=false model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2.onnx execution_provider:=cpu require_gpu:=false

# V5.3.2 primary（10/5 m/s 包络，50 Hz，0.8 m 验证半径）
VERSION=v5_3 ./run_swarm.sh --headless
ros2 launch uav_target_sim target_sim_v5_3.launch.py motion_mode:=hover takeoff_height:=10.0 hover_x:=5.0 hover_y:=5.0
ros2 launch uav_rl_guidance rl_guidance_v5_3.launch.py policy_enabled:=true fallback_svpn:=false model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_3_2.onnx hit_radius:=0.8 execution_provider:=cpu require_gpu:=false
```
