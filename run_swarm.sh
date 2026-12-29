#!/usr/bin/env bash
# Gazebo camera output, PX4 and gimbal control all use ROS domain 0.
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
px4_dir=${PX4_DIR:-"$HOME/PX4-Autopilot"}
urdf_dir=${ROC_FPV_URDF_DIR:-"$repo_dir/assets/roc_fpv_urdf"}
airframe=roc_fpv
gui=true
# Envelope profile: VERSION=v5_2 (default, unchanged 15/8 m/s, 30 Hz sim camera)
# or VERSION=v5_3 (10/5 m/s, 60 Hz sim camera). PX4 MPC_XY_VEL_MAX is the
# horizontal speed constraint for position/velocity-controlled modes; the
# interceptor guidance nodes additionally enforce the same envelope on their
# acceleration commands.
version=${VERSION:-v5_2}
camera_update_rate=${CAMERA_UPDATE_RATE:-}
interceptor_max_speed=${INTERCEPTOR_MAX_SPEED:-}
target_max_speed=${TARGET_MAX_SPEED:-}

while (($#)); do
    case $1 in
        --airframe)
            if (($# < 2)); then echo "Missing --airframe value" >&2; exit 2; fi
            airframe=$2
            shift
            ;;
        --gui) gui=true ;;
        --headless) gui=false ;;
        --version)
            if (($# < 2)); then echo "Missing --version value" >&2; exit 2; fi
            version=$2
            shift
            ;;
        --help)
            echo "Usage: $0 [--airframe roc_fpv|x500_depth] [--version v5_2|v5_3] [--gui|--headless]"
            echo "Gazebo opens a window by default. Use --headless to run without one."
            echo "Envelope: v5_2 (default) = interceptor 15 / target 8 m/s, 30 Hz sim camera;"
            echo "          v5_3 = interceptor 10 / target 5 m/s, 60 Hz sim camera."
            echo "Env overrides: VERSION, INTERCEPTOR_MAX_SPEED, TARGET_MAX_SPEED, CAMERA_UPDATE_RATE."
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

case $version in
    v5_2|v5.2) version=v5_2 ;;
    v5_3|v5.3) version=v5_3 ;;
    *) echo "Unsupported VERSION: $version (expected v5_2 or v5_3)" >&2; exit 2 ;;
esac
case $version in
    v5_2)
        default_interceptor_max_speed=15
        default_target_max_speed=8
        default_camera_update_rate=30
        ;;
    v5_3)
        default_interceptor_max_speed=10
        default_target_max_speed=5
        default_camera_update_rate=60
        ;;
esac
interceptor_max_speed=${interceptor_max_speed:-$default_interceptor_max_speed}
target_max_speed=${target_max_speed:-$default_target_max_speed}
camera_update_rate=${camera_update_rate:-$default_camera_update_rate}
for pair in "INTERCEPTOR_MAX_SPEED=$interceptor_max_speed" "TARGET_MAX_SPEED=$target_max_speed" \
            "CAMERA_UPDATE_RATE=$camera_update_rate"; do
    key=${pair%%=*}; val=${pair#*=}
    if ! awk -v v="$val" 'BEGIN{exit !(v ~ /^[0-9]+([.][0-9]+)?$/ && v > 0)}'; then
        echo "Invalid $key value: '$val' (expected a positive number)" >&2; exit 2
    fi
done

case $airframe in
    roc_fpv) autostart=4998; spawn_pose=0,0,0.009 ;;
    x500_depth) autostart=4002; spawn_pose=0,0 ;;
    *) echo "Unsupported airframe: $airframe" >&2; exit 2 ;;
esac

build="$px4_dir/build/px4_sitl_default"
gz_assets="$px4_dir/Tools/simulation/gz"
if [[ ! -x $build/bin/px4 || ! -d $build/etc ]]; then
    echo "Build PX4 SITL first: make -C \"$px4_dir\" px4_sitl_default" >&2
    exit 1
fi
camera_rotate="$repo_dir/install/roc_fpv_camera/lib/roc_fpv_camera/rotate_sitl_camera"
if [[ $airframe == roc_fpv && ! -x $camera_rotate ]]; then
    echo "Build the portrait camera adapter first: cd '$repo_dir' && colcon build --packages-select roc_fpv_camera" >&2
    exit 1
fi

set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
set -u
export PATH="$HOME/.local/bin:$PATH"
for executable in gz MicroXRCEAgent setsid flock; do
    command -v "$executable" >/dev/null || { echo "Missing $executable" >&2; exit 1; }
done

# PX4's instance sockets are local even when the ROS domain is isolated.
runtime_base="${XDG_RUNTIME_DIR:-/tmp}/fpv-intercept-$UID"
mkdir -p -- "$runtime_base" "$repo_dir/log/sitl"
exec 9>"$runtime_base/swarm.lock"
if ! flock -n 9; then
    echo "A project simulation is already running." >&2
    exit 1
fi

run_dir=$(mktemp -d "$repo_dir/log/sitl/${airframe}.XXXXXXXX")
echo "Simulation logs: $run_dir"
export ROS_DOMAIN_ID=0
export ROS_LOCALHOST_ONLY=0
export GZ_PARTITION="fpv-quad-sim-$UID-$$"
export PX4_UXRCE_DDS_PORT=8898
export PX4_GZ_STANDALONE=1
export PX4_GZ_WORLD=grass_world
export PX4_GZ_MODELS="$run_dir/models"
export GZ_SIM_RESOURCE_PATH="$PX4_GZ_MODELS${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"

printf 'export ROS_DOMAIN_ID=%q ROS_LOCALHOST_ONLY=%q GZ_PARTITION=%q\n' \
    "$ROS_DOMAIN_ID" "$ROS_LOCALHOST_ONLY" "$GZ_PARTITION" > "$run_dir/session.env"
printf 'export VERSION=%q CAMERA_UPDATE_RATE=%q INTERCEPTOR_MAX_SPEED=%q TARGET_MAX_SPEED=%q\n' \
    "$version" "$camera_update_rate" "$interceptor_max_speed" "$target_max_speed" >> "$run_dir/session.env"
mkdir -p "$PX4_GZ_MODELS" "$run_dir/instance1" "$run_dir/instance2"
ln -s -- "$gz_assets/models/"* "$PX4_GZ_MODELS/"
cp -a -- "$build/etc" "$run_dir/etc"
world="$repo_dir/assets/gazebo_world/grass_world.sdf"

if [[ $airframe == roc_fpv ]]; then
    /usr/bin/python3 "$repo_dir/scripts/generate_roc_fpv.py" \
        --urdf-dir "$urdf_dir" --px4-models "$gz_assets/models" \
        --model-dir "$PX4_GZ_MODELS/roc_fpv" --airframe-dir "$run_dir/etc/init.d-posix/airframes" \
        --camera-update-rate "$camera_update_rate"
    camera_gz_topic=/roc_fpv/camera/image_raw
    camera_ros_topic=$camera_gz_topic
else
    camera_gz_topic=/world/grass_world/model/x500_depth_1/link/camera_link/sensor/IMX214/image
    camera_ros_topic=/camera/image
fi

pids=()
start() {
    local name=$1
    shift
    setsid "$@" > "$run_dir/$name.log" 2>&1 9>&- &
    pids+=("$!")
}
cleanup() {
    local pid
    for pid in "${pids[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null || true
    done
    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null || true
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

server_args=(-r -s)
if ! "$gui"; then server_args+=(--headless-rendering); fi
start gazebo gz sim "${server_args[@]}" "$world"
start agent MicroXRCEAgent udp4 -p "$PX4_UXRCE_DDS_PORT"
if "$gui"; then start gui gz sim -g; fi

start drone1 env PX4_SYS_AUTOSTART="$autostart" PX4_SIM_MODEL="gz_$airframe" \
    PX4_GZ_MODEL_POSE="$spawn_pose" PX4_PARAM_EKF2_HGT_REF=2 \
    PX4_PARAM_MPC_XY_VEL_MAX="$interceptor_max_speed" \
    "$build/bin/px4" -d -i 1 -w "$run_dir/instance1" "$run_dir/etc"
start drone2 env PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_MODEL_POSE=20,0 \
    PX4_PARAM_MPC_XY_VEL_MAX="$target_max_speed" \
    "$build/bin/px4" -d -i 2 -w "$run_dir/instance2" "$run_dir/etc"

# The bridge's positional interface uses the same topic on both sides. Use
# configuration for the Gazebo-to-ROS name mapping instead.
cat > "$run_dir/camera_bridge.yaml" <<YAML
- ros_topic_name: $camera_ros_topic
  gz_topic_name: $camera_gz_topic
  ros_type_name: sensor_msgs/msg/Image
  gz_type_name: gz.msgs.Image
  direction: GZ_TO_ROS
YAML
if [[ $airframe == roc_fpv ]]; then
    cat >> "$run_dir/camera_bridge.yaml" <<YAML
- ros_topic_name: /roc_fpv/camera/camera_info_raw
  gz_topic_name: /roc_fpv/camera/camera_info_raw
  ros_type_name: sensor_msgs/msg/CameraInfo
  gz_type_name: gz.msgs.CameraInfo
  direction: GZ_TO_ROS
YAML
    cat > "$run_dir/gimbal_bridge.yaml" <<YAML
- ros_topic_name: /roc_fpv/gimbal/command
  gz_topic_name: /model/roc_fpv_1/joint/gamble/0/cmd_pos
  ros_type_name: std_msgs/msg/Float64
  gz_type_name: gz.msgs.Double
  direction: ROS_TO_GZ
- ros_topic_name: /roc_fpv/joint_states
  gz_topic_name: /roc_fpv/joint_states
  ros_type_name: sensor_msgs/msg/JointState
  gz_type_name: gz.msgs.Model
  direction: GZ_TO_ROS
YAML
    start gimbal_bridge stdbuf -oL -eL ros2 run ros_gz_bridge parameter_bridge \
        --ros-args -r __node:=gimbal_bridge -p "config_file:=$run_dir/gimbal_bridge.yaml"
fi
start bridge env ROS_DOMAIN_ID=0 stdbuf -oL -eL ros2 run ros_gz_bridge parameter_bridge \
    --ros-args -p "config_file:=$run_dir/camera_bridge.yaml"
if [[ $airframe == roc_fpv ]]; then
    start camera_rotate env ROS_DOMAIN_ID=0 "$camera_rotate"
fi

echo "Camera ROS domain: 0 | PX4 1: $airframe | PX4 2: x500 | PX4 control ROS domain: $ROS_DOMAIN_ID"
echo "Version: $version | camera=${camera_update_rate} Hz | Max horizontal speeds: interceptor=${interceptor_max_speed} m/s | target=${target_max_speed} m/s"
echo "For PX4 and gimbal tools: source '$run_dir/session.env'"
# If a required child exits early, stop the other children and expose its log.
if wait -n "${pids[@]}"; then
    echo "A simulation process exited. See $run_dir." >&2
    exit 1
else
    result=$?
    echo "A simulation process failed with status $result. See $run_dir." >&2
    exit "$result"
fi
