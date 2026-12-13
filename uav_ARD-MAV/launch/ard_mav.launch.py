"""Start the detector or run the separate MP4 benchmark."""

from pathlib import Path
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory("uav_ard_mav"))

    def start_node(context):
        provider = LaunchConfiguration("provider").perform(context)
        precision = LaunchConfiguration("precision").perform(context)
        video = LaunchConfiguration("video").perform(context)
        if video:
            if provider not in ("", "tensorrt"):
                raise RuntimeError("MP4 replay uses provider:=tensorrt")
            source = Path(video).expanduser().resolve()
            if source.suffix.lower() != ".mp4" or not source.is_file():
                raise RuntimeError(f"Expected a local MP4 file: {source}")
            prefix = Path(get_package_prefix("uav_ard_mav"))
            executable = prefix / "lib" / "uav_ard_mav" / "ard_mav_video"
            models = Path(LaunchConfiguration("model_dir").perform(context)).expanduser().resolve()
            if not executable.is_file():
                raise RuntimeError(f"Cannot find the installed video executable: {executable}")
            results = Path.cwd() / "results"
            results.mkdir(parents=True, exist_ok=True)
            precision = precision or "fp32"
            return [
                ExecuteProcess(
                    cmd=[
                        str(executable), str(source), str(models), "0",
                        str(results / f"ros-video-{precision}.csv"), "tensorrt",
                        "--engine-dir", str(models), "--precision", precision,
                        "--mode", "latest", "--cuda-preprocess", "--cuda-flow",
                    ],
                    output="screen",
                )
            ]

        overrides = {}
        for name, value_type in {
            "provider": str,
            "precision": str,
            "show": bool,
            "enable_local_full": bool,
            "local_full_model": str,
            "show_width": int,
            "show_height": int,
        }.items():
            value = LaunchConfiguration(name).perform(context)
            if value:
                overrides[name] = ParameterValue(
                    LaunchConfiguration(name), value_type=value_type
                )
        return [
            Node(
                package="uav_ard_mav",
                executable="uav_ard_mav",
                name="uav_ard_mav",
                output="screen",
                parameters=[LaunchConfiguration("params_file"), overrides],
            )
        ]

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file", default_value=str(share / "config/params.yaml")
            ),
            DeclareLaunchArgument(
                "provider",
                default_value="",
                description="Override YAML inference provider (cpu/cuda/tensorrt)",
            ),
            DeclareLaunchArgument("video", default_value="", description="Local MP4 for the CSV benchmark"),
            DeclareLaunchArgument(
                "precision", default_value="", choices=["", "fp32", "fp16"],
                description="Override YAML TensorRT precision (fp32/fp16)",
            ),
            DeclareLaunchArgument(
                "model_dir", default_value="models", description="Model and engine directory for MP4 replay",
            ),
            DeclareLaunchArgument(
                "show", default_value="", description="Override YAML display setting"
            ),
            DeclareLaunchArgument(
                "enable_local_full", default_value="", description="Override YAML large-target full-frame mode"
            ),
            DeclareLaunchArgument(
                "local_full_model", default_value="", description="LOCAL_FULL model: global, local or local-multi"
            ),
            DeclareLaunchArgument(
                "show_width", default_value="", description="Initial display window width"
            ),
            DeclareLaunchArgument(
                "show_height", default_value="", description="Initial display window height"
            ),
            OpaqueFunction(function=start_node),
        ]
    )
