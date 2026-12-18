"""Launch the V5.2 GRU Actor with GPU-enabled ONNX Runtime."""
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
        DeclareLaunchArgument("params_file", default_value=str(share / "config/params.yaml")),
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
    ]
    return LaunchDescription(declarations + [OpaqueFunction(function=start_node)])
