"""Launch the V5.3 SVPN-TTC direct-acceleration baseline (10/5 m/s envelope).

Defaults to uav_vision_svpn_ttc/config/params_v5_3.yaml. The V5.2 launch and
params stay untouched. Pass params_file:=... to run another V5.3 parameter
variant, and hit_radius:=0.8 for the validation radius (default 0.5 m).
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("uav_vision_svpn_ttc"))

    argument_types = {
        "hit_radius": float,
        "navigation_gain_base": float,
        "navigation_gain_min": float,
        "navigation_gain_max": float,
        "max_speed_mps": float,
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
                package="uav_vision_svpn_ttc",
                executable="uav_vision_svpn_ttc_accel",
                name="uav_vision_svpn_ttc_accel",
                output="screen",
                parameters=[LaunchConfiguration("params_file"), overrides],
                emulate_tty=True,
            )
        ]

    declarations = [
        DeclareLaunchArgument(
            "params_file",
            default_value=str(share / "config" / "params_v5_3.yaml"),
            description="V5.3 SVPN-TTC acceleration parameters"),
        DeclareLaunchArgument("hit_radius", default_value=""),
        DeclareLaunchArgument("navigation_gain_base", default_value=""),
        DeclareLaunchArgument("navigation_gain_min", default_value=""),
        DeclareLaunchArgument("navigation_gain_max", default_value=""),
        DeclareLaunchArgument("max_speed_mps", default_value=""),
    ]
    return LaunchDescription(declarations + [OpaqueFunction(function=start_node)])
