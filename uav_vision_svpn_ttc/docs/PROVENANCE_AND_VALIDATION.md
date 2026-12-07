# Provenance and validation record

## Source baselines

- Numerical SVPN-TTC reference: `A-Keeee/FPV-Intercept`, branch `sim`, commit `8136686ec2ff92b047a70d24ed65e611b0ffd125`. Relevant sources include `simulator/svpn_ttc.py`, `simulator/svpn_engine.py`, `configs/svpn_ttc.yaml`, and `docs/SVPN-TTC理论推导与仿真方案.md`.
- ROS/PX4 interface baseline: `A-Keeee/FPV-Intercept`, branch `main`, commit `c1d3893610b296f01cd9b38b0b94b2038282cbb7` for the original `uav_vision_png` interface.
- Existing velocity-interface SVPN-TTC package: `main` commit `19846f38263844aaf349541458ee338facad1a24`. This acceleration package is a separate package and does not overwrite that implementation.

## Static checks performed for this package archive

- `package.xml` parsed successfully as XML.
- `launch/svpn_ttc_accel.launch.py` parsed successfully with Python AST.
- `config/params.yaml` parsed successfully; 50 ROS parameters were found.
- C++ source/header/test files passed delimiter-balance checks.
- Static interface check confirmed `OffboardControlMode.acceleration=true`, finite `TrajectorySetpoint.acceleration`, NaN position/velocity fields, and no velocity-reference integration path.
- The included PX4 compatibility script was tested against fixture message definitions.

## Checks not performed

The packaging environment does not contain `/opt/ros/humble`, `colcon`, Eigen3 headers, PX4 SITL, or the user's PX4 firmware. Therefore this archive has **not** been compiled with ROS 2/colcon, the included GTests have **not** been executed, and PX4 SITL or real flight has **not** been tested here. The included test source and acceptance procedure must be run in the user's Ubuntu 22.04 + ROS 2 Humble + matching PX4/px4_msgs workspace.

No existing repository package is included for replacement. Copy this package beside `uav_vision_png` in the workspace.
