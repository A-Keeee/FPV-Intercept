# Local integration notes

Upstream: https://github.com/HOLYNOTBAD/ISB-NMPC
Commit: 77d0d8f70cfd1f167f607c6fbbb4ef08e725b534

All files listed in UPSTREAM.json are verbatim upstream files, verified by SHA-256.
No generated ACADO equations, qpOASES sources, or So3MpcWrapper files are patched.
The upstream README and controller sources are retained as reference, not as
instructions to install the ROS/CUDA/PX4 stack for this numerical simulator.

The local numerical adapter is ../../simulator/native/isb_bridge.cpp. It extracts
the bearing-only branch of so3_mpc_controller.cpp, keeps the output roll guard
and retry order, and omits ROS publication, wall-clock timestamps, and file logs.
The local ros/ros.h compatibility header replaces logging macros only.
Per-instance ACADO buffer snapshots and a mutex isolate the upstream globals.
The Python side supplies own state and observed camera bearing, never target truth.
The new plant executes the official thrust/body-rate model with ideal rate
tracking, not the full PX4 flight stack. Hover recovery thrust is 9.8066 m/s²,
matching model gravity rather than the hardware-calibrated 10.0 profile value.

Original project code: GPL-3.0-only; see LICENSE. Third-party components retain
their own notices; see THIRD_PARTY.md and src/isb_nmpc/externals/qpoases/LICENSE.txt.
The local derived C++ adapter is marked GPL-3.0-only.
