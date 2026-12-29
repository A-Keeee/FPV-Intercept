"""Launch the target simulator with the V5.3 target profile.

Defaults mirror the V5.3 target distribution (target max speed 5 m/s):
  max_range=14.0; circle radius=8.5, omega=0.58;
  sinusoidal base=3.0, amplitude=0.5, omega=0.4;
  random_walk sigma_v=0.55; max_speed=5.0.
The Gym-only jitter terms (circle R +/-0.5 / omega +/-0.12, sinusoidal
base +/-0.2 / amplitude +/-0.2 / omega +/-0.15, sigma_v +/-0.3,
max_range +/-2.0) and the hover_escape mode (trigger_range=7.0, accel=2.2,
max_speed=5.0) are not represented by this simulator node; SITL uses the
nominal values above. Spawn/altitude/elevation defaults are unchanged from
V5.2. The V5.2 launch file keeps its 8 m/s default untouched.

All parameters can still be overridden on the command line, e.g.:

  ros2 launch uav_target_sim target_sim_v5_3.launch.py \
    motion_mode:=random_walk max_speed:=5.0 sigma_v:=0.55
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    mode_arg = DeclareLaunchArgument(
        'motion_mode',
        default_value='circle',
        description='Target motion mode: hover, spin, circle, sinusoidal, random_walk'
    )
    numeric_args = [
        DeclareLaunchArgument('max_range', default_value='14.0',
                              description='Boundary radius for sinusoidal/random_walk (m)'),
        DeclareLaunchArgument('max_speed', default_value='5.0',
                              description='Target maximum horizontal flight speed (V5.3: 5.0 m/s)'),
        DeclareLaunchArgument('sigma_v', default_value='0.55',
                              description='Random-walk velocity diffusion per 0.1 s (m/s)'),
        DeclareLaunchArgument('circle_radius', default_value='8.5',
                              description='Circle motion radius (m)'),
        DeclareLaunchArgument('circle_angular_speed', default_value='0.58',
                              description='Circle motion angular speed (rad/s)'),
        DeclareLaunchArgument('sin_base_speed', default_value='3.0',
                              description='Sinusoidal motion forward base speed (m/s)'),
        DeclareLaunchArgument('sin_amplitude', default_value='0.5',
                              description='Sinusoidal lateral acceleration amplitude (m/s^2)'),
        DeclareLaunchArgument('sin_omega', default_value='0.4',
                              description='Sinusoidal lateral acceleration angular frequency (rad/s)'),
        DeclareLaunchArgument('motion_start_delay', default_value='0.0',
                              description='Hold at the start point for this long before moving (s)'),
        DeclareLaunchArgument('takeoff_height', default_value='5.0',
                              description='Height above the local NED origin (m, positive)'),
        DeclareLaunchArgument('hover_x', default_value='0.0',
                              description='Fixed local NED x for hover/spin (m)'),
        DeclareLaunchArgument('hover_y', default_value='0.0',
                              description='Fixed local NED y for hover/spin (m)'),
        DeclareLaunchArgument('start_x', default_value='5.0',
                              description='Initial local NED north for moving modes (m)'),
        DeclareLaunchArgument('start_y', default_value='0.0',
                              description='Initial local NED east for moving modes (m)'),
        DeclareLaunchArgument('yaw_rate', default_value='0.05',
                              description='Spin yaw rate (rad/s, signed)'),
    ]

    target_node = Node(
        package='uav_target_sim',
        executable='uav_target_sim',
        name='uav_target_sim',
        output='screen',
        parameters=[{
            'motion_mode': LaunchConfiguration('motion_mode'),
            **{
                arg.name: ParameterValue(LaunchConfiguration(arg.name), value_type=float)
                for arg in numeric_args
            },
        }],
    )

    return LaunchDescription([mode_arg, *numeric_args, target_node])
