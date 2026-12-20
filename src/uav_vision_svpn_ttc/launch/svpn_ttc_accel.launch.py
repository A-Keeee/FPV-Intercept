"""Launch the SVPN-TTC direct-acceleration guidance node."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory('uav_vision_svpn_ttc'))
    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=str(share / 'config' / 'params.yaml'),
            description='SVPN-TTC acceleration parameters'),
        Node(
            package='uav_vision_svpn_ttc',
            executable='uav_vision_svpn_ttc_accel',
            name='uav_vision_svpn_ttc_accel',
            output='screen',
            parameters=[LaunchConfiguration('params_file')],
            emulate_tty=True,
        ),
    ])
