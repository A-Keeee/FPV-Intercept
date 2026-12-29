# V5.2 部署：ONNX、ROS 2 与 PX4 SITL

> 本文覆盖本地（Ubuntu 22.04 + ROS 2 Humble + PX4 SITL + Gazebo Harmonic）构建、
> ONNX 导出、启动与验收。真机/Jetson Orin NX 的差异与安全要求见 §6–§7。
> 未在真机验证；不得把 SITL 通过当作实飞安全证明。
>
> 主仓库当前包含代码、配置、模型与文档；`data/`、`results/` 为可选的大体积
> 训练/实验产物，当前未纳入。文中的 `results/...` 路径表示 V5.2 交付证据位置，
> 可用脚本重新生成或从 `../FPV-Intercept-V5.2/` 复制。
>
> **2026-12-29 参数现状**：独立 SVPN-TTC 节点 `params.yaml` 为 HG80
> （8/6/10、LOS τ=0.08、jerk 25、yaw 0.12/0.8、阻尼 0；C++ 默认值同）。
> 2026-12-28 的平滑稳态组合保存在
> `src/uav_vision_svpn_ttc/config/params_new.yaml`（增益 5/4/6.5、LOS τ=0.15、
> jerk 15、yaw 0.20/0.6、阻尼 0.25）；2026-12-29 的纯追击最优保存在
> `params_best.yaml`（`params_new` 仅去掉阻尼，悬停+随机游走 6/6 命中、
> 平均 6.79 s，正弦 GPS 命中 1/3）。调参/抖动见
> [`SVPN_TTC_TUNING.md`](SVPN_TTC_TUNING.md)，纯追击对比见
> [`SVPN_TTC_PURSUIT_BENCHMARK.md`](SVPN_TTC_PURSUIT_BENCHMARK.md)。
> **`uav_rl_guidance` 参数未联动修改**：其 `los_filter_tau_s`、`max_jerk`、
> `yaw_filter_tau_s` 等同时参与 Actor 观测与动作契约。训练/评估基线
> `configs/svpn_ttc_v5_2.yaml` 保持原增益。
>
> **2026-12-21 参数更新（历史）**：曾将部署端 SVPN-TTC 导航增益同步为 **HG80**
> （`8.0/6.0/10.0`，原 3.5/2.5/4.5），涉及 `uav_vision_svpn_ttc` 与
> `uav_rl_guidance` fallback 参数、两包 C++/头文件默认值并重建。HG80 是 V5.2 Gym
> PPO 教师 sweep 的最优教师，但后续 SITL 暴露了 LOS-rate 噪声放大与末端高速过冲；
> 独立 SVPN 节点已于 2026-12-28 回调（见上），RL 侧保留 HG80 参数以维持既有
> PPO/BC 验证口径。

---

## 1. 包与职责

| 包 | 版本 | 作用 |
|---|---|---|
| `uav_ard_mav` | 原工程 | 相机图像检测/ROI 跟踪，发布 `/camera_detect_result`（保留不改） |
| `roc_fpv_camera` | 原工程 | 原始横图顺时针旋转 90°，发布 1080×1440 竖图与 CameraInfo |
| `uav_rl_guidance` | 5.2.0 | RL ONNX 异步推理 + SVPN fallback + 状态机 + PX4 setpoint；**V5.2 主节点** |
| `uav_vision_svpn_ttc` | 5.2.0 | 独立 SVPN-TTC 加速度 + 期望 yaw 基线/对照 |
| `uav_target_sim` | 原工程 | 目标机运动/悬停 setpoint |
| `uav_common_msg` / `px4_msgs` | 原工程 | ROS 消息 |
| `roc_fpv_camera` / `hikrobot_camera` | 原工程 | 仿真相机 / 实机相机 |

相机与 RL 的严格契约：

- `frame_id = roc_fpv_camera_optical`；
- 图像 1080×1440、`fx=fy=1739.13043`、`cx=539.5`、`cy=719.5`；
- `camera_to_body = [[0,0,1],[1,0,0],[0,1,0]]`（正立光学→FRD）；
- 检测框必须在图像范围内；
- 模型 ONNX metadata 必须与上述契约及 `feature_version=5`、`action_contract_version=2`、
  `dataset_schema_version=8`、`gru_hidden=128` 一致。

---

## 2. 依赖与本机构建

本机已验证环境：Ubuntu 22.04、ROS 2 Humble、PX4 `v1.16.0`、Gazebo Harmonic 8.15、
Eigen 3.4、GeographicLib 1.52、ONNX Runtime C++ 1.27（`/usr/local`，CUDA EP 库存在）。

源码在 `src/`，构建产物由本机生成。首次使用先按 [工作区说明](../README.md) 初始化
`src/px4_msgs` 和依赖，再从仓库根目录选择构建范围。

```bash
# 推荐：构建 RL/SVPN + 完整 SITL 所需包，自包含 install（不加 symlink-install）
FULL_SITL=1 ./scripts/build_v5_2_ros.sh

# 只构建 RL/SVPN 部署包
./scripts/build_v5_2_ros.sh
```

`SYMLINK_INSTALL=1` 可启用 `--symlink-install`（开发迭代方便，但安装产物依赖
`build/`；交付默认关闭）。脚本默认 `ONNXRUNTIME_ROOT=/usr/local`、
`V6_ENABLE_CUDA_EP=ON`；若 ORT 在其他路径，设置 `ONNXRUNTIME_ROOT`。
`uav_rl_guidance` 的 CUDA EP 是编译选项；
运行时通过 `execution_provider:=cuda|cpu` 选择；CPU 推理已足够（本机 26-D GRU
约 0.2–0.5 ms/步，两次 SITL 实测 avg 0.183/0.514 ms），未安装 GPU 环境时用 CPU 即可。

依赖安装（若缺失）：

```bash
sudo bash scripts/install_system_dependencies.sh   # 仅 amd64/本机，按脚本说明检查
```

---

## 3. ONNX 导出、校验与安装

```bash
pip install -r guidance_rl/requirements-export.txt
./scripts/export_v5_2_onnx.sh
```

产物：

- `src/uav_rl_guidance/models/bc_policy_v5_2.onnx`
- `src/uav_rl_guidance/models/bc_policy_v5_2_meta.json`
- `src/uav_rl_guidance/models/bc_policy_v5_2.onnx` 的 metadata 字段见
  [架构](V5_2_ARCHITECTURE.md) §8.3。

`scripts/export_v5_2_onnx.sh` 会运行 `scripts/check_v5_2_onnx.py`：

- 校验 metadata 的 feature/action/schema/camera；
- 校验 ONNX 输入/输出形状；
- 在随机 64 步输入上比较 PyTorch 与 ONNX Runtime 输出（本机 max_abs_diff ≈ 6.6e-7）。

`--symlink-install` 下，构建后新增的 ONNX 可能不在 `install/`；导出脚本会在
`install/uav_rl_guidance/share/uav_rl_guidance/models/` 存在时同步 artifact
（若已是同一软链接则跳过）。也可以重新 `colcon build --packages-select uav_rl_guidance`。

---

## 4. 启动 RL 节点

### 4.1 只运行 SVPN fallback（首次验证推荐）

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=false fallback_svpn:=true
```

此时节点不加载 ONNX，只使用 SVPN-TTC 教师/基线，用于先验证相机、ARD-MAV、
PX4 Offboard 与 setpoint 链路。

### 4.2 运行 RL 策略

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=/absolute/path/to/bc_policy_v5_2.onnx \
  execution_provider:=cpu require_gpu:=false
```

- 未安装 GPU/ORT CUDA 时，必须 `execution_provider:=cpu require_gpu:=false`；
- 默认 `policy_enabled=false`；
- 默认 `policy_update_hz=20.0`、`control_hz=200.0`，节点启动时校验频率范围；
- `model_path` 传包内相对路径（`models/bc_policy_v5_2.onnx`）时，必须确保
  `install/uav_rl_guidance/share/uav_rl_guidance/models/` 中存在对应文件；
  传绝对路径最稳妥；
- 同一时刻不要启动第二个向 `/px4_1/fmu/in/trajectory_setpoint` 发布的节点
  （如 `uav_vision_svpn_ttc`、其他 `uav_rl_guidance` 副本）。

### 4.3 关键参数（`src/uav_rl_guidance/config/params.yaml`）

| 参数 | 默认 | 说明 |
|---|---:|---|
| `policy_enabled` / `fallback_svpn` | false / true | RL 显式开启；fallback 默认开 |
| `model_path` | `models/bc_policy_v5_2.onnx` | ONNX 路径；0.5m PPO 候选为 `models/ppo_policy_v5_2.onnx`（W5）或 `models/ppo_policy_v5_2_dr.onnx`（PPO-DR，均需显式覆盖） |
| `execution_provider` / `require_gpu` | cuda / true | 无 GPU 时改 cpu / false |
| `policy_update_hz` / `control_hz` | 20 / 200 | 节点强制 19.5–20.5 / 50–500 |
| `max_policy_result_age_s` | 0.15 | 观测提交到消费的总年龄上限 |
| `repeat_latest_observation` | false | 只在新检测上生成新观测 |
| `coast_thresh` / `lost_thresh` | 30 / 90 | 20 Hz 策略帧（1.5 s / 4.5 s） |
| `max_accel_xy/z/total` | 4.5 / 2.0 / 6.0 | 加速度限幅 |
| `max_jerk` | 25 | 加加速度限幅 |
| `yaw_filter_tau_s` / `max_yaw_ref_slew_rate` | 0.12 / 0.8 | yaw 参考滤波与速率上限 |
| `navigation_gain_base/min/max` | 8.0 / 6.0 / 10.0 | SVPN-TTC fallback/teacher 导航增益（HG80，2026-12-21 同步；`configs/svpn_ttc_v5_2.yaml` 训练/评估基线仍为 3.5/2.5/4.5） |
| `watchdog_latch` | 20 | 推理异常时 SVPN 回退帧数 |
| `standby_altitude` / `hit_radius` | −6.0 / 0.8 | 起飞高度 / 命中半径；launch 支持 `hit_radius:=0.5` 覆盖（2026-12-18 追加） |

---

## 5. PX4/Gazebo SITL 复现

### 5.1 启动仿真

本机 PX4 位于 `~/PX4-Autopilot`；`run_swarm.sh` 默认使用本仓库的 `assets/roc_fpv_urdf`，
也可以通过 `ROC_FPV_URDF_DIR` 显式指定：

```bash
export ROC_FPV_URDF_DIR=/home/ake/SJTU/graduation-project/FPV-Intercept/assets/roc_fpv_urdf
./run_swarm.sh --headless
```

脚本会打印本次 `run_dir` 与 `session.env`。记录之，例如：

```bash
RUN_DIR=/home/ake/SJTU/graduation-project/FPV-Intercept/log/sitl/roc_fpv.XXXXXX
```

### 5.2 启动感知、目标和制导（新终端）

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
source "$RUN_DIR/session.env"
export LD_LIBRARY_PATH=/usr/local/lib:${LD_LIBRARY_PATH:-}

# ARD-MAV（headless 下 show:=false）
ros2 launch uav_ard_mav ard_mav.launch.py show:=false &

# 目标：复现 V5.1 失败场景的悬停目标（相对拦截机约 25 m、上方约 4 m）
# 注意：目标节点需在 PX4 健康检查就绪后启动；若 Arming denied，重启目标节点
sleep 5
ros2 launch uav_target_sim target_sim.launch.py \
  motion_mode:=hover hover_x:=5.0 hover_y:=5.0 takeoff_height:=10.0 &
```

确认目标已解锁/悬停（`arming_state=2`，local position 收敛到约 `(5,5,−10)`）后启动 RL：

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/bc_policy_v5_2.onnx \
  execution_provider:=cpu require_gpu:=false
```

也可以把 `uav_rl_guidance` 换成 `uav_vision_svpn_ttc`（`ros2 launch uav_vision_svpn_ttc
svpn_ttc_accel.launch.py`）作为同场景 SVPN 对照；**不要同时启动两者**。

### 5.3 预期日志与验收

正常启动应看到：

```text
Loaded V5.2 GRU ONNX policy: ... | EP=CPU ... policy_hz=20.0 control_hz=200.0
RL-GUIDANCE-V6 ready | camera 1739.1x1739.1 px, image 1080x1440 | Vnom=3.00 m/s
[CAMERA] roc_fpv 1080x1440 fx=1739.13 fy=1739.13 cx=539.50 cy=719.50
[RL-GUIDANCE-V5.2] source=rl_cpu policy_hz=20.0 ... a_cmd=(...) yaw_ref=... valid=true
[INFER] EP=CPU rate=20.0Hz ... deadline_misses=0
[STATS] event=hit gps_distance_m=0.7182 hit_radius_m=0.800
```

V5.2 本机 SITL 记录（`results/v5_2_sitl_run3_calibrated_bc/` 与
`results/v5_2_sitl_run4_final_binary/`）：

- 目标悬停 `(5,5,−10)`、拦截机起飞 6 m；
- B2 最终模型命中：run3 `gps_distance_m=0.7182`，run4（最终二进制 + 最终 ONNX）
  `gps_distance_m=0.7166`（半径 0.8 m）；
- 策略 20 Hz；run3 CPU 推理 avg 0.183 ms / p95 0.367 ms；run4 avg 0.514 ms /
  p95 0.957 ms / max 1.692 ms；两者 deadline misses=0；
- run3 的 4585 条 / run4 的 6511 条 `/px4_1/fmu/in/trajectory_setpoint` 中 `yaw`
  全部有限、`yawspeed` 全部 NaN；
- 同场景 SVPN 基线命中距离 0.6316 m；V5.1 失败 run 最小 16.46 m。

> 采集/记录：`results/v5_2_sitl_run2_svpn_control/` 与
> `results/v5_2_sitl_run3_calibrated_bc/`、`results/v5_2_sitl_run4_final_binary/`
> 包含 detections/camera_info/p1/p2/odom/setpoint CSV；`scripts/check_sitl_camera.py`、
> `check_sitl_flight.py` 用于相机与基础飞行检查（要求 `ROS_DOMAIN_ID=0`）。

### 5.4 常见问题

| 现象 | 排查 |
|---|---|
| `RL ONNX model not found` | 使用绝对 `model_path` 或重新 `colcon build`/同步 install models |
| `ONNX metadata contract mismatch` | 模型不是 V5.2（feature 5/schema 8/action 2/正立矩阵）；重新导出 |
| 目标未被检测 | ARD-MAV 是否 ready、`/camera/image` 是否 1080×1440、目标是否在视场 |
| 目标节点 `Arming denied` | 启动过早；待 PX4 健康检查就绪后重启目标节点 |
| 节点立刻退出 | 检查 `require_gpu=true` 但机器无 CUDA EP；改 `cpu`/`false` |
| `TRACK_LOST` 后一直搜索 | 目标已出视场/检测丢失；查看 ARD-MAV 日志与 `camera_detect_result` |
| 有多个 setpoint 发布者 | 关闭独立 SVPN/其他 guidance 节点 |

---

## 6. 真机 / Jetson Orin NX

### 6.1 必须完成的适配

1. **相机契约**：当前节点只接受 `roc_fpv_camera_optical`、1080×1440 与匹配
   CameraInfo；实机 `hikrobot_camera` 目前发布 `hikrobot_camera_optical_frame`、
   逆时针旋转 90° 且不发布 CameraInfo。真机接入前需要：
   - 增加/修改相机适配节点，输出正立 1080×1440 图像；
   - 发布与模型 metadata 一致的 CameraInfo（含真实标定内参/畸变）；
   - 在台架上用已知方向目标验证图像右=机体右、图像下=机体下，并重新核对
     `camera_to_body`；
   - 若必须保留逆时针旋转/不同安装，必须按实际外参重新定义 `R_C2B` 并重新
     采集/训练（不能只改 frame 名）。
2. **时间同步**：图像、CameraInfo、检测框、里程计与 PX4 时间戳一致性。
3. **ORIN 运行时**：安装与 JetPack/L4T 匹配的 ARM64 ONNX Runtime C++，重新
   `colcon build`；实测 20 Hz 推理 P50/P95/P99、CPU/GPU、内存、功耗与温升。
4. **控制链路**：确认 PX4 Offboard 心跳、加速度/姿态内环、失效保护与遥控接管。
5. **安全审查**：在 SITL、台架、系留/限高、地理围栏与人工接管条件下逐步测试。

### 6.2 不能假设的事项

- 不能假设 SITL 的相机外参与真机相同；
- 不能假设 SITL 的检测框尺度/时延与 ARD-MAV 真机相同；
- 不能假设 26-D GRU 在 Orin 上的时延满足 20 Hz（需实测）；
- 不能把 Gym/SITL 的 hit rate 当作实飞成功率。

---

## 7. 安全顺序

1. SVPN-TTC 基线 only（`policy_enabled=false`）；
2. Python/ONNX 契约与 parity；
3. C++ 构建与 GTest；
4. PX4 SITL：相机/检测/状态机/限幅/fallback/watchdog/命中；
5. 台架/系留/Orin 性能与长时间运行；
6. 独立安全审查后再考虑受控实飞。

始终保留：SVPN fallback、watchdog、加速度/yaw 限幅、PX4 failsafe、地理围栏、
人工接管与日志记录。未经验证的 checkpoint 不得直接上真机。

---

## 8. 0.5 m PPO 候选部署与 SITL run5（2026-12-18 追加）

### 8.1 资产与默认策略

| 资产 | 路径 | 状态 |
|---|---|---|
| PPO checkpoint | `checkpoints/ppo_policy_v5_2.pt`（W5 upd6）+ `.meta.json` | Gym final @0.5m 91.3%、@0.8m 95.0% |
| PPO ONNX | `src/uav_rl_guidance/models/ppo_policy_v5_2.onnx` + `_meta.json`（已同步 `install/`） | parity `max_abs_diff=5.96e-07`；契约/加载通过 |
| 0.5m 参数模板 | `results/v5_2_ppo/analysis/deploy/templates/hit05_params.yaml` | 仅 `hit_radius: 0.5`；若该证据目录未复制，直接使用 launch 参数 |
| 默认参数 | `src/uav_rl_guidance/config/params.yaml` | **保持 BC/0.8 不变**（`policy_enabled: false`） |

**默认不切到 PPO/0.5**：SITL run5 未通过（见 §8.3）；`params.yaml` 的
`model_path`/`hit_radius` 保持 BC/0.8 配套。若只改其中一个，会出现
“PPO@0.8 提前终止”或“BC@0.5 未验证”的错配。

### 8.2 显式启用 PPO/0.5

`launch/rl_guidance_v5_2.launch.py` 已增加 `hit_radius` 参数（重建并同步 install）。

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2.onnx \
  hit_radius:=0.5 execution_provider:=cpu require_gpu:=false
```

等价的零源码模板方式：
`params_file:=$PWD/configs/deploy_hit05_params.yaml`（主仓库已包含；源自 V5.2
`results/v5_2_ppo/analysis/deploy/templates/hit05_params.yaml`，并把 fallback 增益
同步为 HG80）+ 上述其余参数。`ros2 param set /uav_rl_guidance hit_radius 0.5`
**无效**（参数只在启动时读取）。

切回 BC/0.8：

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/bc_policy_v5_2.onnx \
  hit_radius:=0.8 execution_provider:=cpu require_gpu:=false
```

### 8.3 SITL run5 结果（FAIL）

2026-12-18 03:37–03:39 在 hover `(5,5,−10)` 场景用 PPO ONNX + `hit_radius=0.5`
执行 run5：

- **口径 A（节点 GPS）**：无 `event=hit`；`summary hit=false min_distance_m=1.2988`。
- **口径 B（本地 p1/p2 真值）**：最小 **0.8769 m**；`<1.5 m` 仅约 0.6 s；未达 0.5 m。
- 过程：GPS 25.99→18.77→8.91→1.44→1.299→5.53 m；在本地约 1.8–2.3 m
  检测丢失（`lost` 12→24→69→114→308），盲飞掠过 0.877 m 后分离，
  t≈20.6 s 进入 `TRACK_LOST`；`detections=468`。
- 推理/控制正常：`EP=CPU`、`errors=0`、`deadline_misses=0`、avg 0.485 ms；
  setpoint 5950 行 yaw 有限、yawspeed NaN、限幅内；目标正常解锁悬停。
- ARD：`LOCAL_MULTI/NONE ×10`、ROI homography failed ×4（run4：×8/×4）。
- 归因：Stage-A/PPO 训练数据全为 Gym HG80 合成分布，未包含 V5.2 BC 的 SITL
  标定数据；高增益策略在真实检测抖动/延迟/近距 ROI 退化下更激进（远距即多次
  ±4.3–4.5 m/s² 切换），在 1–2 m 处丢跟踪并过冲。**不是环境/契约故障，也不是
  阈值口径问题**（本地 0.877 m > 0.5 m）。

完整证据：`results/v5_2_ppo/sitl_run5_hit05/README.md`、`sitl_analysis.txt`/`.json`、
`sitl5_rl.log`、`csv/`。默认切换到 PPO/0.5 前必须先做 SITL 域适应并复跑通过
（见 `docs/V5_2_PPO_ARCHITECTURE.md` §8.4/§9.4）。

---

## 9. PPO 迭代 2（PPO-DR，2026-12-20 追加）

迭代 2 以 SITL 感知损伤（时延、像素抖动、近距/截断 ARD 丢失 burst）做域随机化，
DR Stage-A 教师 900+150 集 + 2 轮 DAgger（1500 集 / 227,280 transitions）后训练
teacher-heavy PPO（main upd16）与 reward-only 对照臂。完整说明见
`docs/V5_2_PPO_SITL_ITERATION.md` 与 `docs/V5_2_PPO_DR_VS_W5.md`；
原始数据/证据/SITL 自动化脚本在 `../FPV-Intercept-V5.2/`。

### 9.1 资产与结果

| 资产 | 路径 | 状态 |
|---|---|---|
| PPO-DR checkpoint | `checkpoints/ppo_policy_v5_2_dr.pt`（main upd16，step 131,072）+ `.meta.json` | clean final 92.0%/circle 82.0%（r0.5）、96.5%/87.5%（r0.8） |
| PPO-DR ONNX | `src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx` + `_meta.json`（已同步 `install/`） | sha256 `b8114545…`；parity `max_abs_diff=8.94e-07`；契约/加载通过 |
| Stage-A DR BC | `checkpoints/bc_policy_v5_2_sitl_dr_dagger2.pt` + meta/metrics | clean selection 94.0%/circle 90.0%；SITL-like 99.0% |
| 0.5 m 参数模板 | `configs/deploy_hit05_params.yaml` | `max_jerk: 25`、`hit_radius: 0.5`、HG80 增益 |
| 默认参数 | `src/uav_rl_guidance/config/params.yaml` | **保持 BC/0.8 不变**（`policy_enabled: false`） |

- **SITL @0.5 m（5 次）**：本地最小 0.129–0.365 m（5/5 <0.5 m；冻结 W5 仅 1/4），
  节点 GPS 命中 **1/5**（0.404 PASS；其余 GPS min 0.539–0.737 为 FAIL_GPS_HIT_MISSED，
  TRACK_LOST 均在过靶后 ~4 s）。BC@0.5 2/3 PASS；PPO@0.8 1/1 PASS（local 0.490/
  GPS 0.608）。
- **阻塞点**：0.5 m GPS 门槛在 ~0.1 s 时延、5–6.5 m/s 接近速度、EPH 中位 0.9 m 下
  不可靠（GPS−local 0.4–0.7 m；甚至 local 0.129 m 仍 GPS 0.575 m）。默认不切换；
  若启用 0.5 m 本地口径，需部署侧时延补偿/本地 EKF 判距，或校准 `hit_radius`
  到 0.8–1.0 m 并重复验证。

### 9.2 显式启用 PPO-DR/0.5

```bash
ros2 launch uav_rl_guidance rl_guidance_v5_2.launch.py \
  params_file:=$PWD/configs/deploy_hit05_params.yaml \
  policy_enabled:=true fallback_svpn:=false \
  model_path:=$PWD/src/uav_rl_guidance/models/ppo_policy_v5_2_dr.onnx \
  execution_provider:=cpu require_gpu:=false
```

注意：`deploy_hit05_params.yaml` 的 `max_jerk=25` 与 Gym 训练一致；若改用默认
`params.yaml`（`max_jerk=10`）运行 PPO-DR，需重新做 SITL 验证。切回 BC/0.8 的
命令同 §8.2。
