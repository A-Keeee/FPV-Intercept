"""Launch the V5.3.2 GRU Actor (50 Hz policy, 10/5 m/s envelope, loss recovery).

Defaults to uav_rl_guidance/config/params_v5_3.yaml. The V5.2 launch file and
params remain unchanged; pass params_file:=... to run another V5.3 parameter
variant (e.g. a navigation-gain candidate).

Examples:
  # PPO policy from the V5.3 default model path (params_v5_3.yaml)
  ros2 launch uav_rl_guidance rl_guidance_v5_3.launch.py \
    policy_enabled:=true fallback_svpn:=false hit_radius:=0.8

  # CPU-only / explicit model / navigation-gain sweep override
  ros2 launch uav_rl_guidance rl_guidance_v5_3.launch.py \
    policy_enabled:=true fallback_svpn:=false \
    model_path:=/abs/path/ppo_policy_v5_3_2.onnx   # default is models/ppo_policy_v5_3_2.onnx \
    execution_provider:=cpu require_gpu:=false \
    navigation_gain_base:=8.0 navigation_gain_min:=6.0 navigation_gain_max:=10.0
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("uav_rl_guidance"))

    argument_types = {
        "policy_enabled": bool,
        "fallback_svpn": bool,
        "model_path": str,
        "execution_provider": str,
        "require_gpu": bool,
        "cuda_device_id": int,
        "intra_op_threads": int,
        "warmup_runs": int,
        "control_hz": float,
        "policy_update_hz": float,
        "repeat_latest_observation": bool,
        "max_policy_result_age_s": float,
        "executor_threads": int,
        "hit_radius": float,
        # Interceptor speed envelope override (kept in sync with run_swarm.sh).
        "max_speed_mps": float,
        # V5.3 loss-recovery window (defaults come from params_v5_3.yaml).
        "policy_recovery_enabled": bool,
        "policy_recovery_window_s": float,
        # V5.3 blind-recovery safety envelope (negative disables a limit).
        "recovery_accel_z_limit_mps2": float,
        "recovery_accel_xy_limit_mps2": float,
        # Optional navigation-gain overrides for V5.3 sweeps; empty => YAML value.
        "navigation_gain_base": float,
        "navigation_gain_min": float,
        "navigation_gain_max": float,
    }

    def start_node(context):
        overrides = {}
        for name, value_type in argument_types.items():
            value = LaunchConfiguration(name).perform(context)
            if value != "":
                overrides[name] = ParameterValue(
                    LaunchConfiguration(name), value_type=value_type
                )
        return [
            Node(
                package="uav_rl_guidance",
                executable="uav_rl_guidance",
                name="uav_rl_guidance",
                output="screen",
                parameters=[LaunchConfiguration("params_file"), overrides],
                emulate_tty=True,
            )
        ]

    declarations = [
        DeclareLaunchArgument("params_file", default_value=str(share / "config/params_v5_3.yaml")),
        DeclareLaunchArgument("policy_enabled", default_value=""),
        DeclareLaunchArgument("fallback_svpn", default_value=""),
        DeclareLaunchArgument("model_path", default_value=""),
        DeclareLaunchArgument("execution_provider", default_value=""),
        DeclareLaunchArgument("require_gpu", default_value=""),
        DeclareLaunchArgument("cuda_device_id", default_value=""),
        DeclareLaunchArgument("intra_op_threads", default_value=""),
        DeclareLaunchArgument("warmup_runs", default_value=""),
        DeclareLaunchArgument("control_hz", default_value=""),
        DeclareLaunchArgument("policy_update_hz", default_value=""),
        DeclareLaunchArgument("repeat_latest_observation", default_value=""),
        DeclareLaunchArgument("max_policy_result_age_s", default_value=""),
        DeclareLaunchArgument("executor_threads", default_value=""),
        DeclareLaunchArgument("hit_radius", default_value=""),
        DeclareLaunchArgument("max_speed_mps", default_value=""),
        DeclareLaunchArgument("policy_recovery_enabled", default_value=""),
        DeclareLaunchArgument("policy_recovery_window_s", default_value=""),
        DeclareLaunchArgument("recovery_accel_z_limit_mps2", default_value=""),
        DeclareLaunchArgument("recovery_accel_xy_limit_mps2", default_value=""),
        DeclareLaunchArgument("navigation_gain_base", default_value=""),
        DeclareLaunchArgument("navigation_gain_min", default_value=""),
        DeclareLaunchArgument("navigation_gain_max", default_value=""),
    ]
    return LaunchDescription(declarations + [OpaqueFunction(function=start_node)])
