# 来源与本次交付验证记录

## 参考源码版本

- SVPN-TTC 数值仿真参考：`A-Keeee/FPV-Intercept` 的 `sim` 分支，commit `8136686ec2ff92b047a70d24ed65e611b0ffd125`（commit message: `svpn-ttc`）。核心参考文件：`simulator/svpn_ttc.py`、`configs/svpn_ttc.yaml`、`simulator/svpn_engine.py`、`tests/test_svpn_ttc.py`。
- ROS/PX4 接口参考：同仓库 `main` 分支，commit `c1d3893610b296f01cd9b38b0b94b2038282cbb7`（commit message: `readme update`）。核心参考包：`uav_vision_png`。

本 ZIP 是新包，不包含对仓库原文件的覆盖，也没有向 GitHub 推送或创建提交。

## 已完成的静态检查

- `package.xml` XML 解析通过。
- `launch/svpn_ttc.launch.py` Python AST 语法解析通过。
- `config/params.yaml` YAML 解析通过；节点参数 48 项。
- 参数约束检查：`navigation_gain_min <= navigation_gain_base <= navigation_gain_max`。
- 包含 GTest 用例：球面观测器符号/切平面、时间戳间隔重置、TTC 估计、非扩张目标、FOV 不可行、加速度限幅。

## 未完成的环境验证

当前打包环境没有 `/opt/ros/humble`、`colcon` 和 Eigen3 头文件，因此没有在此环境执行 ROS 2 CMake/colcon 编译，也没有运行 PX4 SITL。GTest 源码已随包提供，但必须在用户的 Ubuntu 22.04 + ROS 2 Humble 工作区编译运行。

因此本交付不声称已经通过 ROS 编译、PX4 SITL 闭环或真实飞行验收。接入后请按 README 的编译、单元测试和 SITL 步骤验证。
