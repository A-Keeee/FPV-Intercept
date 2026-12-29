#include <rclcpp/rclcpp.hpp>
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <onnxruntime_cxx_api.h>
#include <builtin_interfaces/msg/time.hpp>
#include <rmw/qos_profiles.h>
#include <sensor_msgs/msg/camera_info.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_status.hpp>
#include <px4_msgs/msg/vehicle_odometry.hpp>
#include <px4_msgs/msg/vehicle_local_position.hpp>
#include <px4_msgs/msg/sensor_gps.hpp>
#include <px4_msgs/msg/hover_thrust_estimate.hpp>
#include <uav_common_msg/msg/rect_msg.hpp>
#include <uav_common_msg/msg/data.hpp>
#include <GeographicLib/LocalCartesian.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <atomic>
#include <optional>
#include <deque>
#include <numeric>
#include <string>
#include <stdexcept>
#include <vector>
#include <utility>

#include "uav_rl_guidance/svpn_ttc_controller.hpp"
#include "uav_rl_guidance/acceleration_limiter.hpp"
#include "uav_rl_guidance/policy_runtime_contract.hpp"

namespace policy_contract = uav_rl_guidance;

using OffboardControlMode = px4_msgs::msg::OffboardControlMode;
using TrajectorySetpoint = px4_msgs::msg::TrajectorySetpoint;
using VehicleCommand = px4_msgs::msg::VehicleCommand;
using VehicleStatus = px4_msgs::msg::VehicleStatus;
using VehicleOdometry = px4_msgs::msg::VehicleOdometry;
using VehicleLocalPosition = px4_msgs::msg::VehicleLocalPosition;
using SensorGps = px4_msgs::msg::SensorGps;
using HoverThrustEstimate = px4_msgs::msg::HoverThrustEstimate;
using RectMsg = uav_common_msg::msg::RectMsg;
using DataMsg = uav_common_msg::msg::Data;

namespace {
constexpr char kRocFpvOpticalFrame[] = "roc_fpv_camera_optical";

enum class State : uint8_t { TAKE_OFF, SEARCHING, INTERCEPT, TRACK_LOST, DONE };

const char *stateName(State s)
{
    switch (s) {
    case State::TAKE_OFF: return "TAKE_OFF";
    case State::SEARCHING: return "SEARCHING";
    case State::INTERCEPT: return "INTERCEPT";
    case State::TRACK_LOST: return "TRACK_LOST";
    case State::DONE: return "DONE";
    }
    return "UNKNOWN";
}

double stampSeconds(const builtin_interfaces::msg::Time &stamp)
{
    return static_cast<double>(stamp.sec) + 1e-9 * static_cast<double>(stamp.nanosec);
}
}  // namespace

class RLGuidanceV6Node final : public rclcpp::Node
{
public:
    RLGuidanceV6Node() : Node("uav_rl_guidance")
    {
        declareAndLoadParameters();
        camera_ = cameraFromParameters();
        guidance_config_.validate();
        feature_config_ = guidance_config_;
        feature_config_.scale_log_residual_sigma = get_parameter("feature_scale_log_residual_sigma").as_double();
        feature_config_.scale_confidence_min = get_parameter("feature_scale_confidence_min").as_double();
        feature_config_.scale_shape_rate_sigma = get_parameter("feature_scale_shape_rate_sigma").as_double();
        feature_config_.validate();
        controller_ = std::make_unique<svpn_ttc_accel::Controller>(camera_, guidance_config_);
        feature_controller_ = std::make_unique<svpn_ttc_accel::Controller>(camera_, feature_config_);
        acceleration_limiter_.reset();
        loadPolicy();

        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        const auto px4_qos = rclcpp::QoS(
            rclcpp::QoSInitialization(qos_profile.history, 5), qos_profile);

        // Sensor callbacks may execute on executor workers. Shared guidance state is
        // protected by state_mutex_; control publication runs on its own steady-clock thread.
        sensor_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
        guidance_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        diagnostics_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions sensor_options;
        sensor_options.callback_group = sensor_callback_group_;

        // Keep the original PNG package's topic names and message types.
        offboard_pub_ = create_publisher<OffboardControlMode>(
            "/px4_1/fmu/in/offboard_control_mode", 10);
        trajectory_pub_ = create_publisher<TrajectorySetpoint>(
            "/px4_1/fmu/in/trajectory_setpoint", 10);
        command_pub_ = create_publisher<VehicleCommand>(
            "/px4_1/fmu/in/vehicle_command", 10);
        legacy_data_pub_ = create_publisher<DataMsg>("/vpng_data", 10);
        debug_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
            "/svpn_ttc_data", 10);

        camera_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
            "/camera/camera_info", rclcpp::SensorDataQoS().keep_last(1),
            std::bind(&RLGuidanceV6Node::cameraInfoCallback, this, std::placeholders::_1),
            sensor_options);
        detection_sub_ = create_subscription<RectMsg>(
            "/camera_detect_result", rclcpp::SensorDataQoS().keep_last(1),
            std::bind(&RLGuidanceV6Node::detectionCallback, this, std::placeholders::_1),
            sensor_options);
        odometry_sub_ = create_subscription<VehicleOdometry>(
            "/px4_1/fmu/out/vehicle_odometry", px4_qos,
            std::bind(&RLGuidanceV6Node::odometryCallback, this, std::placeholders::_1),
            sensor_options);
        local_position_sub_ = create_subscription<VehicleLocalPosition>(
            "/px4_1/fmu/out/vehicle_local_position", px4_qos,
            std::bind(&RLGuidanceV6Node::localPositionCallback, this, std::placeholders::_1),
            sensor_options);
        status_sub_ = create_subscription<VehicleStatus>(
            "/px4_1/fmu/out/vehicle_status_v1", px4_qos,
            std::bind(&RLGuidanceV6Node::statusCallback, this, std::placeholders::_1),
            sensor_options);
        hover_sub_ = create_subscription<HoverThrustEstimate>(
            "/px4_1/fmu/out/hover_thrust_estimate", px4_qos,
            std::bind(&RLGuidanceV6Node::hoverCallback, this, std::placeholders::_1),
            sensor_options);

        // GPS topics are retained only for the original hit/statistics path.
        // They are never passed to the SVPN-TTC observer or guidance controller.
        self_gps_sub_ = create_subscription<SensorGps>(
            "/px4_1/fmu/out/vehicle_gps_position", px4_qos,
            std::bind(&RLGuidanceV6Node::selfGpsCallback, this, std::placeholders::_1),
            sensor_options);
        target_gps_sub_ = create_subscription<SensorGps>(
            "/px4_2/fmu/out/vehicle_gps_position", px4_qos,
            std::bind(&RLGuidanceV6Node::targetGpsCallback, this, std::placeholders::_1),
            sensor_options);

        last_detection_wall_ = std::chrono::steady_clock::now();
        last_control_wall_ = std::chrono::steady_clock::now();
        last_guidance_wall_ = std::chrono::steady_clock::now();
        const auto guidance_period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / policy_update_hz_));
        guidance_timer_ = create_wall_timer(guidance_period,
            std::bind(&RLGuidanceV6Node::guidanceLoop, this), guidance_callback_group_);
        statistics_timer_ = create_wall_timer(std::chrono::seconds(1),
            std::bind(&RLGuidanceV6Node::statisticsLoop, this), diagnostics_callback_group_);

        if (ort_session_) {
            inference_stop_.store(false);
            inference_thread_ = std::thread(&RLGuidanceV6Node::inferenceWorkerLoop, this);
        }
        control_stop_.store(false);
        control_thread_ = std::thread(&RLGuidanceV6Node::controlThreadLoop, this);

        RCLCPP_INFO(get_logger(),
            "RL-GUIDANCE-V6 ready | camera %.1fx%.1f px, image %.0fx%.0f | Vnom=%.2f m/s",
            camera_.fx, camera_.fy, camera_.width, camera_.height,
            guidance_config_.nominal_forward_speed_mps);
        RCLCPP_INFO(get_logger(),
            "Runtime %s | policy_hz=%.1f control_hz=%.1f | loss recovery %s "
            "(window=%.2f s => %d policy frames; coast_thresh=%d lost_thresh=%d)",
            policy_contract::policyRuntimeLabel(policy_update_hz_),
            policy_update_hz_, control_hz_,
            recoveryStateLabel(),
            policy_recovery_window_s_, policy_recovery_frames_,
            coast_threshold_, lost_threshold_);
        if (recovery_accel_limits_.enabled()) {
            const auto limit_text = [](const std::optional<double> &value) {
                return value.has_value() ? std::to_string(*value) : std::string("off");
            };
            RCLCPP_INFO(get_logger(),
                "Blind-recovery safety envelope: |a_z| <= %s m/s^2, |a_xy| <= %s m/s^2 "
                "(Actor-owned lost frames only; yaw free)",
                limit_text(recovery_accel_limits_.z_limit_mps2).c_str(),
                limit_text(recovery_accel_limits_.xy_limit_mps2).c_str());
        }
        RCLCPP_WARN(get_logger(),
            "This node publishes acceleration setpoints. Stop uav_vision_png, "
            "uav_vision_svpn_ttc, duplicate uav_rl_guidance nodes, and all other PX4 setpoint publishers.");
    }

    ~RLGuidanceV6Node() override
    {
        control_stop_.store(true);
        if (control_thread_.joinable()) control_thread_.join();
        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            inference_stop_.store(true);
        }
        inference_cv_.notify_all();
        if (inference_thread_.joinable()) inference_thread_.join();
        if (statistics_started_) {
            RCLCPP_INFO(get_logger(),
                "[STATS] event=summary hit=%s min_distance_m=%.4f hit_time_s=%.4f detections=%d lost=%d "
                "recovery_attempts=%llu recovery_successes=%llu recovery_timeouts=%llu "
                "recovery_control_frames=%llu recovery_policy_frames=%llu "
                "recovery_envelope_frames=%llu",
                hit_recorded_ ? "true" : "false",
                min_distance_ < 1e8 ? min_distance_ : -1.0,
                hit_time_s_, total_detection_results_, lost_detection_results_,
                static_cast<unsigned long long>(recovery_attempts_),
                static_cast<unsigned long long>(recovery_successes_),
                static_cast<unsigned long long>(recovery_timeouts_),
                static_cast<unsigned long long>(recovery_control_frames_),
                static_cast<unsigned long long>(recovery_policy_frames_),
                static_cast<unsigned long long>(recovery_envelope_frames_));
        }
        if (csv_.is_open()) csv_.close();
    }

private:
    void declareAndLoadParameters()
    {
        // roc_fpv_camera portrait output (clockwise-rotated 1080x1440).
        declare_parameter<double>("focal_length", 1739.13043);
        declare_parameter<double>("focal_length_y", 1739.13043);
        declare_parameter<double>("principal_x", 539.5);
        declare_parameter<double>("principal_y", 719.5);
        declare_parameter<int>("image_width", 1080);
        declare_parameter<int>("image_height", 1440);

        // The policy is opt-in: without a trained ONNX checkpoint this node runs
        // the original SVPN-TTC teacher controller.
        declare_parameter<bool>("policy_enabled", false);
        declare_parameter<bool>("fallback_svpn", true);
        declare_parameter<std::string>("model_path", "models/bc_policy_v5_2.onnx");
        // Runtime scheduling: GPU inference worker is independent of the 200 Hz control loop.
        declare_parameter<std::string>("execution_provider", "cuda");
        declare_parameter<bool>("require_gpu", true);
        declare_parameter<int>("cuda_device_id", 0);
        declare_parameter<int>("intra_op_threads", 1);
        declare_parameter<int>("warmup_runs", 20);
        declare_parameter<double>("control_hz", 200.0);
        declare_parameter<double>("policy_update_hz", 20.0);
        declare_parameter<double>("max_policy_result_age_s", 0.15);
        declare_parameter<bool>("repeat_latest_observation", false);
        // V5.3 loss-recovery window. Disabled + 0 frames by default so the V5.2
        // coast/brake/TRACK_LOST state machine is unchanged unless enabled.
        declare_parameter<bool>("policy_recovery_enabled", false);
        declare_parameter<double>("policy_recovery_window_s", 0.0);
        // V5.3 blind-recovery safety envelope: while the Actor owns lost frames,
        // clamp its decoded acceleration before the limiter (z to +/-z_limit,
        // horizontal norm to xy_limit; yaw free). Negative disables a limit, so
        // the V5.2 defaults (-1.0/-1.0) keep the envelope off.
        declare_parameter<double>("recovery_accel_z_limit_mps2", -1.0);
        declare_parameter<double>("recovery_accel_xy_limit_mps2", -1.0);
        declare_parameter<int>("executor_threads", 3);
        declare_parameter<int>("watchdog_latch", 20);
        declare_parameter<double>("policy_accel_xy_max", 4.5);
        declare_parameter<double>("policy_accel_z_max", 2.0);
        declare_parameter<double>("policy_yaw_delta_max_rad", 3.141592653589793);
        declare_parameter<double>("feature_scale_log_residual_sigma", 0.10);
        declare_parameter<double>("feature_scale_confidence_min", 0.10);
        declare_parameter<double>("feature_scale_shape_rate_sigma", 0.75);
        declare_parameter<double>("feature_age_max_s", 2.0);

        declare_parameter<double>("standby_altitude", -6.0);
        declare_parameter<double>("detection_timeout", 0.5);
        declare_parameter<int>("coast_thresh", 30);
        declare_parameter<int>("lost_thresh", 90);
        declare_parameter<double>("hit_radius", 0.8);
        declare_parameter<bool>("record_csv", false);
        declare_parameter<std::string>("csv_path", "svpn_ttc_accel_intercept_stats.csv");

        // Direct-acceleration interface shaping; no velocity-reference integration.
        declare_parameter<double>("velocity_damping_gain_s_inv", 0.0);
        declare_parameter<double>("brake_gain", 1.8);
        declare_parameter<double>("max_accel_xy", 4.5);
        declare_parameter<double>("max_accel_z", 2.0);
        declare_parameter<double>("max_total_accel", 6.0);
        declare_parameter<double>("max_jerk", 25.0);
        declare_parameter<double>("max_speed_mps", 15.0);
        declare_parameter<double>("speed_limit_gain", 2.0);
        declare_parameter<double>("max_yaw_ref_slew_rate", 0.8);
        declare_parameter<double>("yaw_filter_tau_s", 0.12);

        declare_parameter<double>("nominal_forward_speed_mps", 3.0);
        declare_parameter<double>("cruise_acceleration_mps2", 1.5);
        declare_parameter<double>("drag_coefficient_s_inv", 0.5);
        declare_parameter<double>("max_total_acceleration_mps2", 6.0);
        declare_parameter<double>("max_lateral_acceleration_mps2", 4.5);
        declare_parameter<double>("navigation_gain_base", 3.5);
        declare_parameter<double>("navigation_gain_min", 2.5);
        declare_parameter<double>("navigation_gain_max", 4.5);
        declare_parameter<double>("ttc_gain_horizon_s", 1.5);
        declare_parameter<double>("ttc_speed_horizon_s", 2.0);
        declare_parameter<double>("min_cruise_factor", 0.55);
        declare_parameter<double>("los_filter_tau_s", 0.08);
        declare_parameter<double>("los_max_gap", 0.30);
        declare_parameter<double>("scale_window_s", 0.50);
        declare_parameter<int>("scale_min_samples", 5);
        declare_parameter<double>("scale_gamma_min", 0.02);
        declare_parameter<double>("scale_confidence_min", 0.35);
        declare_parameter<double>("scale_shape_rate_sigma", 0.50);
        declare_parameter<double>("scale_log_residual_sigma", 0.025);
        declare_parameter<double>("scale_max_age", 0.25);
        declare_parameter<double>("scale_reset_gap", 0.50);
        declare_parameter<double>("truncated_confidence_scale", 0.65);
        declare_parameter<double>("ttc_max_s", 30.0);
        declare_parameter<double>("fov_prediction_horizon_s", 0.35);
        declare_parameter<double>("fov_margin_deg", 2.0);
        declare_parameter<double>("fov_warn_deg", 10.0);
        declare_parameter<double>("fov_hard_deg", -2.0);
        declare_parameter<double>("visibility_gain", 1.0);
        declare_parameter<double>("visibility_time_constant_s", 1.0);
        declare_parameter<double>("fov_throttle_gain", 0.40);

        auto p = [this](const char *name) { return get_parameter(name).as_double(); };
        auto pi = [this](const char *name) { return get_parameter(name).as_int(); };
        guidance_config_.nominal_forward_speed_mps = p("nominal_forward_speed_mps");
        guidance_config_.cruise_acceleration_mps2 = p("cruise_acceleration_mps2");
        guidance_config_.drag_coefficient_s_inv = p("drag_coefficient_s_inv");
        guidance_config_.max_total_acceleration_mps2 = p("max_total_acceleration_mps2");
        guidance_config_.max_lateral_acceleration_mps2 = p("max_lateral_acceleration_mps2");
        guidance_config_.navigation_gain_base = p("navigation_gain_base");
        guidance_config_.navigation_gain_min = p("navigation_gain_min");
        guidance_config_.navigation_gain_max = p("navigation_gain_max");
        guidance_config_.ttc_gain_horizon_s = p("ttc_gain_horizon_s");
        guidance_config_.ttc_speed_horizon_s = p("ttc_speed_horizon_s");
        guidance_config_.min_cruise_factor = p("min_cruise_factor");
        guidance_config_.los_filter_tau_s = p("los_filter_tau_s");
        guidance_config_.los_max_gap = p("los_max_gap");
        guidance_config_.scale_window_s = p("scale_window_s");
        guidance_config_.scale_min_samples = pi("scale_min_samples");
        guidance_config_.scale_gamma_min = p("scale_gamma_min");
        guidance_config_.scale_confidence_min = p("scale_confidence_min");
        guidance_config_.scale_shape_rate_sigma = p("scale_shape_rate_sigma");
        guidance_config_.scale_log_residual_sigma = p("scale_log_residual_sigma");
        guidance_config_.scale_max_age = p("scale_max_age");
        guidance_config_.scale_reset_gap = p("scale_reset_gap");
        guidance_config_.truncated_confidence_scale = p("truncated_confidence_scale");
        guidance_config_.ttc_max_s = p("ttc_max_s");
        guidance_config_.fov_prediction_horizon_s = p("fov_prediction_horizon_s");
        guidance_config_.fov_margin_deg = p("fov_margin_deg");
        guidance_config_.fov_warn_deg = p("fov_warn_deg");
        guidance_config_.fov_hard_deg = p("fov_hard_deg");
        guidance_config_.visibility_gain = p("visibility_gain");
        guidance_config_.visibility_time_constant_s = p("visibility_time_constant_s");
        guidance_config_.fov_throttle_gain = p("fov_throttle_gain");

        standby_altitude_ = p("standby_altitude");
        detection_timeout_s_ = p("detection_timeout");
        coast_threshold_ = pi("coast_thresh");
        lost_threshold_ = pi("lost_thresh");
        hit_radius_ = p("hit_radius");
        record_csv_ = get_parameter("record_csv").as_bool();
        csv_path_ = get_parameter("csv_path").as_string();
        policy_enabled_ = get_parameter("policy_enabled").as_bool();
        fallback_svpn_ = get_parameter("fallback_svpn").as_bool();
        model_path_ = get_parameter("model_path").as_string();
        execution_provider_ = get_parameter("execution_provider").as_string();
        require_gpu_ = get_parameter("require_gpu").as_bool();
        cuda_device_id_ = pi("cuda_device_id");
        intra_op_threads_ = pi("intra_op_threads");
        warmup_runs_ = pi("warmup_runs");
        control_hz_ = p("control_hz");
        policy_update_hz_ = p("policy_update_hz");
        max_policy_result_age_s_ = p("max_policy_result_age_s");
        repeat_latest_observation_ = get_parameter("repeat_latest_observation").as_bool();
        policy_recovery_enabled_ = get_parameter("policy_recovery_enabled").as_bool();
        policy_recovery_window_s_ = p("policy_recovery_window_s");
        const int executor_threads = pi("executor_threads");
        if ((execution_provider_ != "cuda" && execution_provider_ != "cpu") ||
            cuda_device_id_ < 0 || intra_op_threads_ < 1 || warmup_runs_ < 0 ||
            control_hz_ < 50.0 || control_hz_ > 500.0 ||
            !policy_contract::isSupportedPolicyRateHz(policy_update_hz_) ||
            !std::isfinite(max_policy_result_age_s_) || max_policy_result_age_s_ <= 0.0 ||
            max_policy_result_age_s_ < 1.0 / policy_update_hz_ || executor_threads < 2) {
            throw std::invalid_argument(
                "Invalid inference provider/thread/frequency parameters "
                "(policy_update_hz supports 20, 50 or 60 Hz; max_policy_result_age_s "
                "must exceed one policy period)");
        }
        // V5.2 default: policy_recovery_enabled=false => 0-frame window, so the
        // existing coast/brake/TRACK_LOST state machine is untouched.
        policy_recovery_frames_ = policy_contract::validateRecoverySchedule(
            policy_recovery_enabled_, policy_recovery_window_s_,
            policy_update_hz_, lost_threshold_);
        recovery_accel_limits_.z_limit_mps2 = policy_contract::parseRecoveryAccelLimit(
            p("recovery_accel_z_limit_mps2"), "recovery_accel_z_limit_mps2", true);
        recovery_accel_limits_.xy_limit_mps2 = policy_contract::parseRecoveryAccelLimit(
            p("recovery_accel_xy_limit_mps2"), "recovery_accel_xy_limit_mps2", false);
        watchdog_latch_ = get_parameter("watchdog_latch").as_int();
        policy_accel_xy_max_ = p("policy_accel_xy_max");
        policy_accel_z_max_ = p("policy_accel_z_max");
        policy_yaw_delta_max_rad_ = p("policy_yaw_delta_max_rad");
        feature_age_max_s_ = p("feature_age_max_s");
        if (watchdog_latch_ < 1 || policy_accel_xy_max_ <= 0.0 ||
            policy_accel_z_max_ <= 0.0 ||
            std::abs(policy_yaw_delta_max_rad_ - 3.141592653589793) > 1e-6 ||
            feature_age_max_s_ <= 0.0) {
            throw std::invalid_argument("Invalid RL policy action/watchdog parameters");
        }
        velocity_damping_gain_s_inv_ = p("velocity_damping_gain_s_inv");
        brake_gain_ = p("brake_gain");
        acceleration_limits_.total = p("max_total_accel");
        acceleration_limits_.xy = p("max_accel_xy");
        acceleration_limits_.z = p("max_accel_z");
        acceleration_limits_.jerk = p("max_jerk");
        acceleration_limits_.max_speed_mps = p("max_speed_mps");
        acceleration_limits_.speed_limit_gain = p("speed_limit_gain");
        acceleration_limits_.yaw_ref_slew_rate = p("max_yaw_ref_slew_rate");
        acceleration_limits_.yaw_filter_tau_s = p("yaw_filter_tau_s");
        acceleration_limits_.validate();
        if (!std::isfinite(detection_timeout_s_) || detection_timeout_s_ <= 0.0 ||
            coast_threshold_ < 1 || lost_threshold_ <= coast_threshold_ ||
            hit_radius_ <= 0.0 || brake_gain_ <= 0.0 ||
            !std::isfinite(velocity_damping_gain_s_inv_) || velocity_damping_gain_s_inv_ < 0.0) {
            throw std::invalid_argument("Invalid SVPN-TTC state-machine/acceleration parameters");
        }
    }

    svpn_ttc_accel::CameraModel cameraFromParameters() const
    {
        svpn_ttc_accel::CameraModel c;
        c.fx = get_parameter("focal_length").as_double();
        c.fy = get_parameter("focal_length_y").as_double();
        c.width = get_parameter("image_width").as_int();
        c.height = get_parameter("image_height").as_int();
        c.cx = get_parameter("principal_x").as_double();
        c.cy = get_parameter("principal_y").as_double();
        if (c.fx <= 0.0 || c.fy <= 0.0 || c.width <= 0.0 || c.height <= 0.0) {
            throw std::invalid_argument("Invalid camera model parameters");
        }
        return c;
    }

    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        if (msg->header.frame_id != kRocFpvOpticalFrame) {
            have_camera_info_ = false;
            detection_.valid = false;
            resetPolicyState();
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[CAMERA] rejecting CameraInfo frame_id='%s'; expected %s",
                msg->header.frame_id.c_str(), kRocFpvOpticalFrame);
            return;
        }
        if (msg->width != 1080 || msg->height != 1440) {
            have_camera_info_ = false;
            detection_.valid = false;
            resetPolicyState();
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000,
                "[CAMERA] expected roc_fpv portrait 1080x1440, received %ux%u",
                msg->width, msg->height);
            return;
        }
        const auto &k = msg->k;
        if (policy_enabled_ && ort_session_ && have_policy_camera_signature_) {
            const std::array<double, 6> actual{
                static_cast<double>(msg->width), static_cast<double>(msg->height),
                k[0], k[4], k[2], k[5]};
            bool matches = true;
            for (std::size_t i = 0; i < actual.size(); ++i) {
                if (!std::isfinite(actual[i]) ||
                    std::abs(actual[i] - policy_camera_signature_[i]) > 0.5) {
                    matches = false;
                    break;
                }
            }
            if (!matches) {
                have_camera_info_ = false;
                detection_.valid = false;
                resetPolicyState();
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000,
                    "[CAMERA] CameraInfo does not match the ONNX training calibration; policy remains gated");
                return;
            }
        }
        if (!std::isfinite(k[0]) || !std::isfinite(k[4]) || k[0] <= 0.0 || k[4] <= 0.0 ||
            !std::isfinite(k[2]) || !std::isfinite(k[5]) ||
            k[2] < 0.0 || k[2] >= msg->width || k[5] < 0.0 || k[5] >= msg->height) {
            have_camera_info_ = false;
            detection_.valid = false;
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[CAMERA] roc_fpv CameraInfo intrinsics invalid");
            return;
        }
        if (have_camera_info_ && msg->width == camera_info_width_ &&
            msg->height == camera_info_height_ && k == camera_info_k_) return;
        camera_info_width_ = msg->width;
        camera_info_height_ = msg->height;
        camera_info_k_ = k;
        camera_.fx = k[0]; camera_.fy = k[4]; camera_.cx = k[2]; camera_.cy = k[5];
        camera_.width = msg->width; camera_.height = msg->height;
        have_camera_info_ = true;
        controller_ = std::make_unique<svpn_ttc_accel::Controller>(camera_, guidance_config_);
        feature_controller_ = std::make_unique<svpn_ttc_accel::Controller>(camera_, feature_config_);
        guidance_initialized_ = false;
        detection_fresh_ = false;
        resetPolicyState();
        watchdog_count_ = 0;
        RCLCPP_INFO(get_logger(), "[CAMERA] roc_fpv %ux%u fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
            msg->width, msg->height, camera_.fx, camera_.fy, camera_.cx, camera_.cy);
    }

    void detectionCallback(const RectMsg::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        const bool was_valid = detection_.valid;
        const bool has_box = msg->width > 0 && msg->height > 0 && msg->x >= 0 && msg->y >= 0;
        const bool portrait = msg->header.frame_id == kRocFpvOpticalFrame;
        const bool valid = has_box && portrait && have_camera_info_ &&
            (msg->x + msg->width <= static_cast<int>(camera_.width)) &&
            (msg->y + msg->height <= static_cast<int>(camera_.height));
        if (has_box && !valid) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[CAMERA] rejecting detection: require roc_fpv_camera_optical, 1080x1440 CameraInfo and in-frame bbox");
        }
        const int64_t stamp_ns = static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
                                 static_cast<int64_t>(msg->header.stamp.nanosec);
        const bool camera_changed = valid && portrait != detection_uses_camera_info_;
        const bool new_result = stamp_ns == 0 || stamp_ns != last_detection_stamp_ns_ ||
                                valid != was_valid || camera_changed;
        detection_fresh_ = detection_fresh_ || new_result;
        if (new_result && (state_ == State::INTERCEPT || state_ == State::TRACK_LOST)) {
            ++total_detection_results_;
            if (!valid) ++lost_detection_results_;
        }
        last_detection_stamp_ns_ = stamp_ns;
        detect_x_ = msg->x; detect_y_ = msg->y;
        detect_w_ = valid ? msg->width : -1;
        detect_h_ = valid ? msg->height : -1;
        last_detection_wall_ = std::chrono::steady_clock::now();

        detection_.valid = valid;
        detection_.timestamp = stamp_ns != 0 ? stampSeconds(msg->header.stamp) : now().seconds();
        detection_.width = valid ? static_cast<double>(msg->width) : 0.0;
        detection_.height = valid ? static_cast<double>(msg->height) : 0.0;
        detection_.confidence = 1.0;  // RectMsg has no confidence field.
        detection_.truncated = valid && (msg->x <= 0 || msg->y <= 0 ||
            (msg->x + msg->width) >= camera_.width || (msg->y + msg->height) >= camera_.height);

        if (valid) {
            detection_uses_camera_info_ = portrait;
            lost_frames_ = 0;
            if (!was_valid || camera_changed) {
                controller_->reset();
                feature_controller_->reset();
                guidance_initialized_ = false;
                resetPolicyState();
                watchdog_count_ = 0;
            }
            if (state_ == State::SEARCHING) {
                RCLCPP_INFO(get_logger(), "Target detected -> INTERCEPT");
                state_ = State::INTERCEPT;
            } else if (state_ == State::TRACK_LOST) {
                RCLCPP_INFO(get_logger(), "Target reacquired -> INTERCEPT");
                controller_->reset();
                feature_controller_->reset();
                guidance_initialized_ = false;
                resetPolicyState();
                watchdog_count_ = 0;
                state_ = State::INTERCEPT;
            }
        }
    }

    void odometryCallback(const VehicleOdometry::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        Eigen::Quaterniond q(msg->q[0], msg->q[1], msg->q[2], msg->q[3]);
        if (!q.coeffs().allFinite() || q.norm() < 1e-8) return;
        q.normalize();
        body_to_ned_ = q.toRotationMatrix();
        roll_ = std::atan2(body_to_ned_(2, 1), body_to_ned_(2, 2));
        pitch_ = std::asin(std::clamp(-body_to_ned_(2, 0), -1.0, 1.0));
        yaw_ = std::atan2(body_to_ned_(1, 0), body_to_ned_(0, 0));
        attitude_ready_ = true;
    }

    void localPositionCallback(const VehicleLocalPosition::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        velocity_ned_ = Eigen::Vector3d(msg->vx, msg->vy, msg->vz);
        local_z_ = msg->z;
        velocity_ready_ = velocity_ned_.allFinite();
    }

    void statusCallback(const VehicleStatus::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        offboard_active_ = (msg->nav_state == msg->NAVIGATION_STATE_OFFBOARD);
    }

    void hoverCallback(const HoverThrustEstimate::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        if (msg->hover_thrust_var < 0.0025f) {
            hover_thrust_ = msg->hover_thrust;
            hover_thrust_ok_ = true;
        }
    }

    void selfGpsCallback(const SensorGps::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        if (!stats_origin_initialized_) {
            stats_local_cartesian_ = GeographicLib::LocalCartesian(
                msg->latitude_deg, msg->longitude_deg, msg->altitude_msl_m);
            stats_origin_initialized_ = true;
        }
        double east, north, up;
        stats_local_cartesian_.Forward(msg->latitude_deg, msg->longitude_deg,
                                       msg->altitude_msl_m, east, north, up);
        self_position_stats_ = Eigen::Vector3d(north, east, -up);
    }

    void targetGpsCallback(const SensorGps::ConstSharedPtr msg)
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        if (!stats_origin_initialized_) return;
        double east, north, up;
        stats_local_cartesian_.Forward(msg->latitude_deg, msg->longitude_deg,
                                       msg->altitude_msl_m, east, north, up);
        target_position_stats_ = Eigen::Vector3d(north, east, -up);
        target_position_ok_ = true;
    }

    void controlLoop()
    {
        const auto wall_now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(wall_now - last_control_wall_).count();
        last_control_wall_ = wall_now;
        dt = std::clamp(std::isfinite(dt) ? dt : 0.005, 0.001, 0.05);

        if (state_ == State::INTERCEPT) {
            const double elapsed = std::chrono::duration<double>(wall_now - last_detection_wall_).count();
            if (elapsed > detection_timeout_s_) {
                detection_.valid = false;
                detect_w_ = detect_h_ = -1;
                detection_fresh_ = false;
                // Do not jump straight to TRACK_LOST here. Lost-frame counting
                // happens once per policy frame in guidanceLoop(), matching the
                // Gym/state-machine contract: coast 1.5 s, brake until 4.5 s,
                // TRACK_LOST at lost_thresh (V5.2: 30/90 frames at 20 Hz;
                // V5.3: 75/225 frames at 50 Hz). A configured V5.3 recovery
                // window keeps the Actor in command before this fallback.
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                    "Detection stream timed out; policy-frame coast/brake state machine is counting down");
            }
        }
        consumePolicyResult();
        if (state_ == State::INTERCEPT || state_ == State::TRACK_LOST) updateStatistics();

        switch (state_) {
        case State::TAKE_OFF: handleTakeoff(); break;
        case State::SEARCHING: handleSearching(dt); break;
        case State::INTERCEPT: handleIntercept(dt); break;
        case State::TRACK_LOST: handleTrackLost(dt); break;
        case State::DONE: handleDone(dt); break;
        }
    }

    void guidanceLoop()
    {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        if (state_ != State::INTERCEPT) return;

        const auto wall_now = std::chrono::steady_clock::now();
        double feature_dt = std::chrono::duration<double>(wall_now - last_guidance_wall_).count();
        last_guidance_wall_ = wall_now;
        feature_dt = std::clamp(std::isfinite(feature_dt) ? feature_dt : 0.02, 0.001, 0.25);

        const bool new_detection = detection_fresh_;
        detection_fresh_ = false;
        const double detection_age_s =
            std::chrono::duration<double>(wall_now - last_detection_wall_).count();
        const bool valid = detection_.valid && detection_age_s <= detection_timeout_s_;
        // Count missing detections in policy frames (policy_update_hz), not in
        // raw detection messages (ARD-MAV publishes at 60 Hz). This matches the
        // Gym state machine and the coast_thresh/lost_thresh semantics.
        if (valid) {
            lost_frames_ = 0;
        } else {
            lost_frames_ = std::min(lost_frames_ + 1, lost_threshold_ + 1);
        }
        // V5.3 loss recovery: while the Actor owns the lost frame (bounded by
        // policy_recovery_window_s), keep generating observations even without
        // a fresh detection.  V5.3 also sets repeat_latest_observation=true;
        // this explicit allowance keeps the recovery contract intact if repeat
        // is disabled.  With recovery disabled (V5.2 default) this is false.
        const bool recovery_tick = policyRecoveryActiveNow(valid);
        // Count policy frames even if attitude has not arrived yet, so a
        // missing odometry stream cannot stall the coast/brake/TRACK_LOST
        // state machine indefinitely.
        if (!attitude_ready_) return;
        if (!policy_contract::shouldRunPolicyTick(
                new_detection, repeat_latest_observation_, recovery_tick)) {
            return;
        }

        const double fx = detection_uses_camera_info_ ? camera_.fx : get_parameter("focal_length").as_double();
        const double fy = detection_uses_camera_info_ ? camera_.fy : get_parameter("focal_length_y").as_double();
        const double cx = detection_uses_camera_info_ ? camera_.cx : get_parameter("principal_x").as_double();
        const double cy = detection_uses_camera_info_ ? camera_.cy : get_parameter("principal_y").as_double();
        active_cx_ = cx;
        active_cy_ = cy;
        if (fx <= 0.0 || fy <= 0.0) return;

        double u = last_pixel_u_;
        double v = last_pixel_v_;
        if (new_detection && valid) {
            u = detect_x_ + detect_w_ * 0.5;
            v = detect_y_ + detect_h_ * 0.5;
            last_pixel_u_ = u;
            last_pixel_v_ = v;
            last_box_width_ = detection_.width;
            last_box_height_ = detection_.height;
            last_box_truncated_ = detection_.truncated;
            feature_age_s_ = 0.0;

            Eigen::Vector3d ray((u - cx) / fx, (v - cy) / fy, 1.0);
            ray.normalize();
            last_output_ = controller_->update(ray, detection_, body_to_ned_, detection_.timestamp);
            feature_output_ = feature_controller_->update(
                ray, detection_, body_to_ned_, detection_.timestamp);
            guidance_initialized_ = true;
        } else {
            feature_age_s_ += feature_dt;
        }

        const auto obs = buildObservation(valid);
        const bool use_policy = policyInControl();

        if (use_policy) {
            if (watchdog_count_ > 0) {
                --watchdog_count_;
                desired_acceleration_ = last_output_.acceleration_ned;
                desired_yaw_ref_ = teacherYawRef(last_output_.los_ned);
                updatePreviousActionFromDesired();
                last_cmd_source_ = "svpn_watchdog";
            } else {
                // Inference is asynchronous. Keep the last valid action while a new
                // observation is processed; before the first result, use the teacher.
                if (!have_policy_action_) {
                    desired_acceleration_ = last_output_.acceleration_ned;
                    desired_yaw_ref_ = teacherYawRef(last_output_.los_ned);
                    updatePreviousActionFromDesired();
                    last_cmd_source_ = "svpn_waiting";
                }
                submitPolicyObservation(obs);
            }
        } else {
            desired_acceleration_ = last_output_.acceleration_ned;
            desired_yaw_ref_ = teacherYawRef(last_output_.los_ned);
            updatePreviousActionFromDesired();
            last_cmd_source_ = "svpn";
        }

        publishLegacyDebug(u, v);
        publishSVPNDebug();
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 500,
            "[RL-GUIDANCE-%s] source=%s policy_hz=%.1f teacherTTC=%s%.2f actorTTC=%s%.2f "
            "actorConf=%.2f actorFOVrisk=%.2f a_cmd=(%.2f,%.2f,%.2f) yaw_ref=%.3f "
            "valid=%s new_detection=%s lost_frames=%d recovery=%s",
            policy_contract::policyRuntimeLabel(policy_update_hz_),
            last_cmd_source_.c_str(), policy_update_hz_,
            last_output_.ttc_valid ? "" : "invalid/", last_output_.optical_ttc_s,
            feature_output_.ttc_valid ? "" : "invalid/", feature_output_.optical_ttc_s,
            feature_output_.ttc_confidence, feature_output_.fov_risk,
            desired_acceleration_.x(), desired_acceleration_.y(), desired_acceleration_.z(),
            desired_yaw_ref_, valid ? "true" : "false", new_detection ? "true" : "false",
            lost_frames_, recovery_tick ? "true" : "false");
    }

    void loadPolicy()
    {
        if (!policy_enabled_ || fallback_svpn_) {
            RCLCPP_WARN(get_logger(),
                "RL policy disabled or fallback_svpn=true; running SVPN-TTC baseline.");
            return;
        }
        std::filesystem::path path(model_path_);
        if (path.is_relative()) {
            path = std::filesystem::path(
                ament_index_cpp::get_package_share_directory("uav_rl_guidance")) / path;
        }
        if (!std::filesystem::exists(path)) {
            throw std::runtime_error("RL ONNX model not found: " + path.string() +
                " (run scripts/export_v5_2_onnx.sh, or set policy_enabled:=false)");
        }
        ort_session_opts_.SetIntraOpNumThreads(intra_op_threads_);
        ort_session_opts_.SetInterOpNumThreads(1);
        ort_session_opts_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        ort_session_opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        ort_session_opts_.SetLogSeverityLevel(3);
        if (execution_provider_ == "cuda") {
#if V6_ENABLE_CUDA_EP
            // CUDA EP is deliberately requested explicitly. If the installed ORT
            // library is CPU-only or CUDA/cuDNN cannot be loaded, fail fast rather
            // than silently benchmarking the CPU provider.
            Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_CUDA(
                ort_session_opts_, cuda_device_id_));
            if (require_gpu_) {
                // Fail session creation if any graph node would silently fall back to CPU.
                ort_session_opts_.AddConfigEntry("session.disable_cpu_ep_fallback", "1");
            }
            inference_provider_name_ = "CUDA";
#else
            throw std::runtime_error(
                "This package was built with V6_ENABLE_CUDA_EP=OFF; rebuild with CUDA EP enabled");
#endif
        } else {
            if (require_gpu_) {
                throw std::runtime_error(
                    "require_gpu=true but execution_provider=cpu; set require_gpu:=false for CPU tests");
            }
            inference_provider_name_ = "CPU";
        }
        ort_session_ = std::make_unique<Ort::Session>(
            ort_env_, path.string().c_str(), ort_session_opts_);
        if (ort_session_->GetInputCount() != 2 || ort_session_->GetOutputCount() != 2) {
            throw std::runtime_error("ONNX actor must have exactly two inputs and two outputs");
        }
        Ort::AllocatorWithDefaultOptions allocator;
        const auto model_metadata = ort_session_->GetModelMetadata();
        const auto feature_version = model_metadata.LookupCustomMetadataMapAllocated(
            "feature_version", allocator);
        const auto action_contract_version = model_metadata.LookupCustomMetadataMapAllocated(
            "action_contract_version", allocator);
        const auto action_contract = model_metadata.LookupCustomMetadataMapAllocated(
            "action_contract", allocator);
        const auto yaw_delta_max_rad = model_metadata.LookupCustomMetadataMapAllocated(
            "yaw_delta_max_rad", allocator);
        const auto dataset_schema_version = model_metadata.LookupCustomMetadataMapAllocated(
            "dataset_schema_version", allocator);
        const auto recurrent_reset_contract_version =
            model_metadata.LookupCustomMetadataMapAllocated(
                "recurrent_reset_contract_version", allocator);
        const auto obs_dim = model_metadata.LookupCustomMetadataMapAllocated("obs_dim", allocator);
        const auto act_dim = model_metadata.LookupCustomMetadataMapAllocated("act_dim", allocator);
        const auto gru_hidden = model_metadata.LookupCustomMetadataMapAllocated("gru_hidden", allocator);
        const auto camera_frame = model_metadata.LookupCustomMetadataMapAllocated("camera_frame", allocator);
        const auto camera_signature = model_metadata.LookupCustomMetadataMapAllocated(
            "camera_signature", allocator);
        const auto camera_to_body = model_metadata.LookupCustomMetadataMapAllocated(
            "camera_to_body", allocator);
        if (!feature_version || std::string(feature_version.get()) != "5" ||
            !action_contract_version || std::string(action_contract_version.get()) != "2" ||
            !action_contract || std::string(action_contract.get()) !=
                "ned_acceleration_plus_relative_yaw_reference" ||
            !yaw_delta_max_rad || !std::isfinite(std::stod(yaw_delta_max_rad.get())) ||
            std::abs(std::stod(yaw_delta_max_rad.get()) - 3.141592653589793) > 1e-6 ||
            !dataset_schema_version || std::string(dataset_schema_version.get()) != "8" ||
            !recurrent_reset_contract_version ||
            std::string(recurrent_reset_contract_version.get()) != "2" ||
            !obs_dim || std::string(obs_dim.get()) != "26" ||
            !act_dim || std::string(act_dim.get()) != "4" ||
            !gru_hidden || std::string(gru_hidden.get()) != "128" ||
            !camera_frame || std::string(camera_frame.get()) != kRocFpvOpticalFrame ||
            !camera_signature || !camera_to_body) {
            throw std::runtime_error(
                 "ONNX metadata contract mismatch: expected feature_version=5, action_contract_version=2 "
                "(NED acceleration + relative yaw reference), dataset_schema_version=8, "
                "recurrent_reset_contract_version=2, "
                "obs_dim=26, act_dim=4, "
                "gru_hidden=128, camera_frame, camera_signature and camera_to_body");
        }
        double camera_values[6]{};
        if (std::sscanf(camera_signature.get(), "[%lf, %lf, %lf, %lf, %lf, %lf]",
                        &camera_values[0], &camera_values[1], &camera_values[2],
                        &camera_values[3], &camera_values[4], &camera_values[5]) != 6) {
            throw std::runtime_error("ONNX camera_signature metadata is malformed");
        }
        for (std::size_t i = 0; i < policy_camera_signature_.size(); ++i) {
            if (!std::isfinite(camera_values[i])) {
                throw std::runtime_error("ONNX camera_signature contains NaN/Inf");
            }
            policy_camera_signature_[i] = camera_values[i];
        }
        if (std::abs(policy_camera_signature_[0] - 1080.0) > 1e-3 ||
            std::abs(policy_camera_signature_[1] - 1440.0) > 1e-3) {
            throw std::runtime_error("ONNX camera_signature must describe a 1080x1440 portrait image");
        }
        have_policy_camera_signature_ = true;
        double camera_rotation_values[9]{};
        if (std::sscanf(camera_to_body.get(),
                        "[[%lf, %lf, %lf], [%lf, %lf, %lf], [%lf, %lf, %lf]]",
                        &camera_rotation_values[0], &camera_rotation_values[1],
                        &camera_rotation_values[2], &camera_rotation_values[3],
                        &camera_rotation_values[4], &camera_rotation_values[5],
                        &camera_rotation_values[6], &camera_rotation_values[7],
                        &camera_rotation_values[8]) != 9) {
            throw std::runtime_error("ONNX camera_to_body metadata is malformed");
        }
        const double expected_camera_rotation[9] = {
            0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0};
        for (std::size_t i = 0; i < 9; ++i) {
            if (!std::isfinite(camera_rotation_values[i]) ||
                std::abs(camera_rotation_values[i] - expected_camera_rotation[i]) > 1e-6) {
                throw std::runtime_error(
                    "ONNX camera_to_body metadata does not match the upright V5.2 portrait optical-to-FRD transform");
            }
        }
        // Optional V5.3 scheduling/recovery metadata.  V5.2 exports omit both
        // keys: policy_rate_hz then means 20 Hz and loss_recovery_window_s is
        // treated as undeclared (the node cannot cross-check it).
        const auto policy_rate_hz_metadata = model_metadata.LookupCustomMetadataMapAllocated(
            "policy_rate_hz", allocator);
        const auto loss_recovery_window_s_metadata =
            model_metadata.LookupCustomMetadataMapAllocated(
                "loss_recovery_window_s", allocator);
        std::optional<std::string> policy_rate_hz_raw;
        if (policy_rate_hz_metadata) policy_rate_hz_raw = std::string(policy_rate_hz_metadata.get());
        std::optional<std::string> loss_recovery_window_s_raw;
        if (loss_recovery_window_s_metadata) {
            loss_recovery_window_s_raw = std::string(loss_recovery_window_s_metadata.get());
        }
        const auto model_policy_metadata = policy_contract::parseOnnxPolicyMetadata(
            policy_rate_hz_raw, loss_recovery_window_s_raw);
        policy_contract::validateOnnxPolicyMetadata(
            model_policy_metadata, policy_update_hz_,
            policy_recovery_enabled_, policy_recovery_window_s_);
        if (policy_recovery_enabled_ &&
            !model_policy_metadata.loss_recovery_window_s.has_value()) {
            RCLCPP_WARN(get_logger(),
                "ONNX has no loss_recovery_window_s metadata; node recovery window %.2f s "
                "is not cross-checked against the model",
                policy_recovery_window_s_);
        } else if (!policy_recovery_enabled_ &&
                   model_policy_metadata.loss_recovery_window_s.has_value() &&
                   *model_policy_metadata.loss_recovery_window_s > 0.0) {
            RCLCPP_WARN(get_logger(),
                "ONNX declares loss_recovery_window_s=%.2f s but policy_recovery_enabled=false; "
                "running the V5.2 coast/brake/TRACK_LOST state machine",
                *model_policy_metadata.loss_recovery_window_s);
        }
        auto in0 = ort_session_->GetInputNameAllocated(0, allocator);
        auto in1 = ort_session_->GetInputNameAllocated(1, allocator);
        auto out0 = ort_session_->GetOutputNameAllocated(0, allocator);
        auto out1 = ort_session_->GetOutputNameAllocated(1, allocator);
        ort_input_name_obs_ = in0.get();
        ort_input_name_h_ = in1.get();
        ort_output_name_action_ = out0.get();
        ort_output_name_h_ = out1.get();
        if (ort_input_name_obs_ != "obs" || ort_input_name_h_ != "h_in" ||
            ort_output_name_action_ != "action" || ort_output_name_h_ != "h_out") {
            throw std::runtime_error("ONNX tensor names must be obs, h_in -> action, h_out");
        }
        const auto obs_shape = ort_session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        const auto hidden_shape = ort_session_->GetInputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
        if (obs_shape.size() != 2 || (obs_shape[1] != 26 && obs_shape[1] != -1) ||
            hidden_shape.size() != 3 || hidden_shape[0] != 1 ||
            (hidden_shape[1] != -1 && hidden_shape[1] != 1) || hidden_shape[2] != 128) {
            throw std::runtime_error("ONNX input shape mismatch; expected obs[B,26], h_in[1,B,128]");
        }
        const auto action_shape = ort_session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        const auto hidden_out_shape = ort_session_->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
        if (action_shape.size() != 2 || (action_shape[1] != 4 && action_shape[1] != -1) ||
            hidden_out_shape.size() != 3 || hidden_out_shape[0] != 1 ||
            (hidden_out_shape[1] != -1 && hidden_out_shape[1] != 1) || hidden_out_shape[2] != 128) {
            throw std::runtime_error("ONNX output shape mismatch; expected action[B,4], h_out[1,B,128]");
        }
        ort_memory_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        // Warm up the fixed [1,26] / [1,1,128] path before enabling control.
        // This pays CUDA context and kernel initialization costs at startup.
        std::array<float, 26> warm_obs{};
        std::array<float, 128> warm_hidden{};
        for (int i = 0; i < warmup_runs_; ++i) {
            const auto warm = policyInference(warm_obs, warm_hidden);
            warm_hidden = warm.second;
        }
        warm_hidden.fill(0.0f);
        RCLCPP_INFO(get_logger(),
            "Loaded %s GRU ONNX policy: %s | EP=%s device=%d warmup=%d "
            "intra_op=%d policy_hz=%.1f control_hz=%.1f | model_rate_hz=%.1f%s | "
            "recovery=%s(%.2f s => %d policy frames)",
            policy_contract::policyRuntimeLabel(policy_update_hz_),
            path.string().c_str(), inference_provider_name_.c_str(),
            cuda_device_id_, warmup_runs_, intra_op_threads_,
            policy_update_hz_, control_hz_,
            model_policy_metadata.policy_rate_hz,
            model_policy_metadata.policy_rate_present ? "" : " (default: V5.2 metadata absent)",
            policy_recovery_enabled_ ? "enabled" : "disabled",
            policy_recovery_window_s_, policy_recovery_frames_);
    }

    void resetPolicyState()
    {
        last_action_.fill(0.0f);
        search_yaw_initialized_ = false;
        have_policy_action_ = false;
        last_policy_result_wall_ = std::chrono::steady_clock::time_point{};
        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            ++inference_generation_;
            pending_policy_job_.reset();
            latest_policy_result_.reset();
        }
    }

    struct PolicyJob
    {
        std::array<float, 26> observation{};
        uint64_t sequence{0};
        uint64_t generation{0};
        double reference_yaw{0.0};  // yaw at observation creation; Actor[3] is relative to it.
        std::chrono::steady_clock::time_point submitted_at{};
    };

    struct PolicyResult
    {
        std::array<float, 4> action{};
        uint64_t sequence{0};
        uint64_t generation{0};
        double reference_yaw{0.0};
        std::chrono::steady_clock::time_point submitted_at{};
        bool ok{false};
        std::string error;
        std::chrono::steady_clock::time_point completed_at{};
        double inference_ms{0.0};
        double queue_ms{0.0};
    };

    void submitPolicyObservation(const std::array<float, 26> &observation)
    {
        std::lock_guard<std::mutex> lock(inference_mutex_);
        if (inference_stop_.load() || !ort_session_) return;
        if (pending_policy_job_) ++inference_dropped_;
        PolicyJob job;
        job.observation = observation;
        job.sequence = ++inference_submitted_;
        job.generation = inference_generation_;
        job.reference_yaw = yaw_;
        job.submitted_at = std::chrono::steady_clock::now();
        pending_policy_job_ = std::move(job);  // latest-value mailbox; never build a stale queue
        inference_cv_.notify_one();
    }

    void inferenceWorkerLoop()
    {
        std::array<float, 128> worker_hidden{};
        uint64_t worker_generation = 0;
        while (true) {
            PolicyJob job;
            {
                std::unique_lock<std::mutex> lock(inference_mutex_);
                inference_cv_.wait(lock, [this] {
                    return inference_stop_.load() || pending_policy_job_.has_value();
                });
                if (inference_stop_.load()) return;
                job = std::move(*pending_policy_job_);
                pending_policy_job_.reset();
                if (job.generation != inference_generation_) continue;
            }

            if (job.generation != worker_generation) {
                worker_hidden.fill(0.0f);
                worker_generation = job.generation;
            }

            PolicyResult result;
            result.sequence = job.sequence;
            result.generation = job.generation;
            result.reference_yaw = job.reference_yaw;
            result.submitted_at = job.submitted_at;
            result.queue_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - job.submitted_at).count();
            const auto infer_start = std::chrono::steady_clock::now();
            try {
                const auto output = policyInference(job.observation, worker_hidden);
                result.action = output.first;
                worker_hidden = output.second;
                result.ok = true;
            } catch (const std::exception &e) {
                worker_hidden.fill(0.0f);
                result.ok = false;
                result.error = e.what();
            } catch (...) {
                worker_hidden.fill(0.0f);
                result.ok = false;
                result.error = "unknown exception in ONNX Runtime";
            }
            result.completed_at = std::chrono::steady_clock::now();
            result.inference_ms = std::chrono::duration<double, std::milli>(
                result.completed_at - infer_start).count();

            {
                std::lock_guard<std::mutex> lock(inference_mutex_);
                // A reset during Run invalidates the result and its hidden state.
                if (job.generation != inference_generation_) {
                    ++inference_generation_discards_;
                    worker_hidden.fill(0.0f);
                    worker_generation = inference_generation_;
                    continue;
                }
                ++inference_completed_;
                if (result.ok) {
                    inference_latency_ms_.push_back(result.inference_ms);
                    if (inference_latency_ms_.size() > 512) inference_latency_ms_.pop_front();
                } else {
                    ++inference_errors_;
                }
                // If a newer observation is already waiting, keep the hidden-state
                // update but do not publish an action computed for the superseded frame.
                if (pending_policy_job_ && pending_policy_job_->sequence > job.sequence) {
                    if (latest_policy_result_ &&
                        latest_policy_result_->sequence <= job.sequence) {
                        latest_policy_result_.reset();
                    }
                    ++inference_superseded_;
                    continue;
                }
                latest_policy_result_ = result;
            }
        }
    }

    bool copyLatestPolicyResult(PolicyResult &out)
    {
        std::lock_guard<std::mutex> lock(inference_mutex_);
        if (!latest_policy_result_ ||
            latest_policy_result_->sequence <= last_applied_policy_sequence_) {
            return false;
        }
        out = *latest_policy_result_;
        return true;
    }

    void consumePolicyResult()
    {
        if (!policy_enabled_ || fallback_svpn_ || !ort_session_ || state_ != State::INTERCEPT) return;

        PolicyResult result;
        if (copyLatestPolicyResult(result)) {
            last_applied_policy_sequence_ = result.sequence;
            // Use the total observation age (submission -> control tick), not
            // two independent 0.15 s windows that could sum to ~0.30 s.
            const double observation_age_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - result.submitted_at).count();
            if (result.generation == currentInferenceGeneration() &&
                result.ok && observation_age_s <= max_policy_result_age_s_) {
                for (float value : result.action) {
                    if (!std::isfinite(value)) {
                        result.ok = false;
                        result.error = "policy action contains NaN/Inf";
                        break;
                    }
                }
            } else if (result.generation != currentInferenceGeneration()) {
                result.ok = false;
                result.error = "stale recurrent generation";
            } else if (observation_age_s > max_policy_result_age_s_) {
                result.ok = false;
                result.error = "policy observation exceeded max_policy_result_age_s";
            }

            if (result.ok) {
                const auto &a = result.action;
                desired_acceleration_ = Eigen::Vector3d(
                    std::clamp(a[0], -1.0f, 1.0f) * policy_accel_xy_max_,
                    std::clamp(a[1], -1.0f, 1.0f) * policy_accel_xy_max_,
                    std::clamp(a[2], -1.0f, 1.0f) * policy_accel_z_max_);
                desired_yaw_ref_ = svpn_ttc_accel::wrapAngle(
                    result.reference_yaw +
                    std::clamp(a[3], -1.0f, 1.0f) * policy_yaw_delta_max_rad_);
                last_action_ = a;
                for (float &v : last_action_) v = std::clamp(v, -1.0f, 1.0f);
                have_policy_action_ = true;
                last_policy_result_wall_ = result.completed_at;
                last_cmd_source_ = (inference_provider_name_ == "CUDA") ? "rl_cuda" : "rl_cpu";
            } else {
                ++watchdog_total_;
                watchdog_count_ = watchdog_latch_;
                have_policy_action_ = false;
                desired_acceleration_ = guidance_initialized_
                    ? last_output_.acceleration_ned : brakingAcceleration();
                desired_yaw_ref_ = guidance_initialized_
                    ? teacherYawRef(last_output_.los_ned) : static_cast<float>(yaw_);
                resetPolicyState();
                watchdog_count_ = watchdog_latch_;
                last_cmd_source_ = "svpn_watchdog";
                RCLCPP_ERROR(get_logger(),
                    "[RL watchdog] asynchronous inference rejected: %s (total=%d)",
                    result.error.c_str(), watchdog_total_);
            }
        }

        if (have_policy_action_) {
            const double age_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - last_policy_result_wall_).count();
            if (age_s > max_policy_result_age_s_) {
                have_policy_action_ = false;
                desired_acceleration_ = guidance_initialized_
                    ? last_output_.acceleration_ned : brakingAcceleration();
                desired_yaw_ref_ = guidance_initialized_
                    ? teacherYawRef(last_output_.los_ned) : static_cast<float>(yaw_);
                updatePreviousActionFromDesired();
                last_cmd_source_ = "svpn_stale";
            }
        } else if (watchdog_count_ <= 0) {
            desired_acceleration_ = guidance_initialized_
                ? last_output_.acceleration_ned : brakingAcceleration();
            desired_yaw_ref_ = guidance_initialized_
                ? teacherYawRef(last_output_.los_ned) : static_cast<float>(yaw_);
            if (last_cmd_source_ != "svpn_watchdog" && last_cmd_source_ != "svpn_stale") {
                last_cmd_source_ = "svpn_waiting";
            }
        }
    }

    uint64_t currentInferenceGeneration()
    {
        std::lock_guard<std::mutex> lock(inference_mutex_);
        return inference_generation_;
    }

    void controlThreadLoop()
    {
        const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(1.0 / control_hz_));
        auto next_deadline = std::chrono::steady_clock::now();
        while (!control_stop_.load() && rclcpp::ok()) {
            next_deadline += period;
            {
                std::lock_guard<std::mutex> state_lock(state_mutex_);
                controlLoop();
            }
            const auto now_wall = std::chrono::steady_clock::now();
            if (now_wall > next_deadline) {
                ++control_deadline_misses_;
                next_deadline = now_wall;
            }
            std::this_thread::sleep_until(next_deadline);
        }
    }


    std::pair<std::array<float, 4>, std::array<float, 128>> policyInference(
        const std::array<float, 26> &obs, const std::array<float, 128> &hidden)
    {
        const std::array<int64_t, 2> obs_shape{1, 26};
        const std::array<int64_t, 3> hidden_shape{1, 1, 128};
        auto obs_tensor = Ort::Value::CreateTensor<float>(
            ort_memory_info_, const_cast<float *>(obs.data()), obs.size(),
            obs_shape.data(), obs_shape.size());
        auto hidden_tensor = Ort::Value::CreateTensor<float>(
            ort_memory_info_, const_cast<float *>(hidden.data()), hidden.size(),
            hidden_shape.data(), hidden_shape.size());
        const char *input_names[] = {ort_input_name_obs_.c_str(), ort_input_name_h_.c_str()};
        const char *output_names[] = {ort_output_name_action_.c_str(), ort_output_name_h_.c_str()};
        Ort::Value inputs[] = {std::move(obs_tensor), std::move(hidden_tensor)};
        auto outputs = ort_session_->Run(Ort::RunOptions{nullptr}, input_names, inputs, 2,
                                         output_names, 2);
        if (outputs.size() != 2) {
            throw std::runtime_error("ONNX actor must return action and hidden tensors");
        }
        const auto action_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
        const auto hidden_out_shape = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
        if (action_shape.size() != 2 || action_shape[0] != 1 || action_shape[1] != 4 ||
            hidden_out_shape.size() != 3 || hidden_out_shape[0] != 1 ||
            hidden_out_shape[1] != 1 || hidden_out_shape[2] != 128) {
            throw std::runtime_error("ONNX actor output shape mismatch (expected [1,4], [1,1,128])");
        }
        const float *a = outputs[0].GetTensorData<float>();
        const float *h = outputs[1].GetTensorData<float>();
        std::array<float, 4> action{};
        std::array<float, 128> h_new{};
        std::memcpy(action.data(), a, action.size() * sizeof(float));
        std::memcpy(h_new.data(), h, h_new.size() * sizeof(float));
        return {action, h_new};
    }

    void updatePreviousActionFromDesired()
    {
        Eigen::Vector3d feature_acc = desired_acceleration_;
        feature_acc.z() = std::clamp(feature_acc.z(), -acceleration_limits_.z, acceleration_limits_.z);
        const double feature_xy = feature_acc.head<2>().norm();
        if (feature_xy > acceleration_limits_.xy) feature_acc.head<2>() *= acceleration_limits_.xy / feature_xy;
        const double feature_total = feature_acc.norm();
        if (feature_total > acceleration_limits_.total) feature_acc *= acceleration_limits_.total / feature_total;
        last_action_[0] = static_cast<float>(std::clamp(feature_acc.x() / policy_accel_xy_max_, -1.0, 1.0));
        last_action_[1] = static_cast<float>(std::clamp(feature_acc.y() / policy_accel_xy_max_, -1.0, 1.0));
        last_action_[2] = static_cast<float>(std::clamp(feature_acc.z() / policy_accel_z_max_, -1.0, 1.0));
        last_action_[3] = static_cast<float>(std::clamp(
            svpn_ttc_accel::wrapAngle(desired_yaw_ref_ - yaw_) / policy_yaw_delta_max_rad_, -1.0, 1.0));
    }

    float teacherYawRef(const Eigen::Vector3d &los) const
    {
        const double horizontal = std::hypot(los.x(), los.y());
        if (horizontal <= 1e-6) return static_cast<float>(yaw_);
        return static_cast<float>(std::atan2(los.y(), los.x()));
    }

    std::array<float, 26> buildObservation(bool valid)
    {
        std::array<float, 26> o{};
        auto clip = [](double x, double lo=-2.0, double hi=2.0) {
            if (!std::isfinite(x)) return static_cast<float>(lo);
            return static_cast<float>(std::clamp(x, lo, hi));
        };
        if (valid) {
            const double w = std::max(last_box_width_, 1.0);
            const double h = std::max(last_box_height_, 1.0);
            o[0] = clip((last_pixel_u_ - camera_.cx) / (camera_.width * 0.5));
            o[1] = clip((last_pixel_v_ - camera_.cy) / (camera_.height * 0.5));
            last_logw_ = (std::log(w) - std::log(20.0)) / 2.0;
            last_logh_ = (std::log(h) - std::log(20.0)) / 2.0;
            last_bbox_cx_norm_ = o[0];
            last_bbox_cy_norm_ = o[1];
        }
        o[0] = valid ? o[0] : static_cast<float>(last_bbox_cx_norm_);
        o[1] = valid ? o[1] : static_cast<float>(last_bbox_cy_norm_);
        // Compress width/height into scale-invariant log-area and log-aspect.
        // This preserves target scale and shape while removing two correlated inputs.
        o[2] = clip(last_logw_ + last_logh_);
        o[3] = clip(last_logw_ - last_logh_);

        const double alpha_x = std::atan2(camera_.width * 0.5, camera_.fx);
        const double alpha_y = std::atan2(camera_.height * 0.5, camera_.fy);
        o[4] = feature_output_.ttc_valid
            ? clip(feature_output_.optical_ttc_s / feature_config_.ttc_max_s, 0.0, 1.0)
            : 1.0f;
        o[5] = (valid && feature_output_.ttc_valid) ? 1.0f : 0.0f;
        o[6] = valid ? clip(feature_output_.ttc_confidence, 0.0, 1.0) : 0.0f;
        o[7] = clip(feature_output_.fov_margin_x_rad / std::max(alpha_x, 1e-6));
        o[8] = clip(feature_output_.fov_margin_y_rad / std::max(alpha_y, 1e-6));
        o[9] = valid ? clip(feature_output_.fov_risk, 0.0, 1.0) : 1.0f;
        o[10] = valid ? 1.0f : 0.0f;
        o[11] = clip(feature_age_s_ / feature_age_max_s_, 0.0, 1.0);

        o[12] = clip(feature_output_.los_ned.x());
        o[13] = clip(feature_output_.los_ned.y());
        o[14] = clip(feature_output_.los_ned.z());
        o[15] = clip(feature_output_.los_angular_velocity_ned.x() / 2.0);
        o[16] = clip(feature_output_.los_angular_velocity_ned.y() / 2.0);
        o[17] = clip(feature_output_.los_angular_velocity_ned.z() / 2.0);
        o[18] = clip(velocity_ned_.x() / 8.0);
        o[19] = clip(velocity_ned_.y() / 8.0);
        o[20] = clip(velocity_ned_.z() / 8.0);

        const double yaw_ref = std::atan2(feature_output_.los_ned.y(), feature_output_.los_ned.x());
        const double yaw_error = svpn_ttc_accel::wrapAngle(yaw_ref - yaw_);
        o[21] = static_cast<float>(std::sin(yaw_error));
        o[22] = static_cast<float>(std::cos(yaw_error));
        o[23] = last_action_[0];
        o[24] = last_action_[1];
        o[25] = last_action_[2];
        return o;
    }

    Eigen::Vector3d brakingAcceleration() const
    {
        if (!velocity_ready_) return Eigen::Vector3d::Zero();
        return -brake_gain_ * velocity_ned_;
    }

    bool policyInControl() const
    {
        return policy_enabled_ && !fallback_svpn_ && ort_session_ != nullptr;
    }

    // Human-readable recovery status for the startup log: "configured" is not
    // enough — the Actor session must actually be in control for lost frames
    // to stay with the policy.
    const char *recoveryStateLabel() const
    {
        if (!policy_recovery_enabled_) return "disabled (V5.2 state machine)";
        if (!policyInControl()) return "configured but inactive (policy not in control)";
        return "ENABLED (PPO owns lost frames)";
    }

    // A lost-frame recovery requires an active Actor session and a valid
    // attitude frame (the observation and NED setpoint frame depend on it).
    // Otherwise the V5.2 state machine owns the lost frame even when recovery
    // is configured.
    bool policyRecoveryReady() const
    {
        return policyInControl() && attitude_ready_;
    }

    bool policyRecoveryActiveNow(bool detection_valid) const
    {
        const bool loss_detected = !detection_valid || lost_frames_ > 0;
        return policy_contract::policyRecoveryActive(
            policy_recovery_enabled_, policyRecoveryReady(), loss_detected,
            lost_frames_, policy_recovery_frames_, lost_threshold_);
    }

    void handleTakeoff()
    {
        arm();
        setOffboardMode();
        publishOffboardPositionMode();
        publishPositionSetpoint(0.0f, 0.0f, static_cast<float>(standby_altitude_));
        if (takeoff_counter_++ < 500) return;
        const double altitude_error = std::abs(local_z_ - standby_altitude_);
        if (hover_thrust_ok_ && altitude_error < 0.5) {
            state_ = State::SEARCHING;
            acceleration_limiter_.reset();
            RCLCPP_INFO(get_logger(), "Takeoff complete z=%.2f hover_thrust=%.3f -> SEARCHING",
                local_z_, hover_thrust_);
        } else {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "[TAKEOFF] z=%.2f target=%.2f hover_ok=%s",
                local_z_, standby_altitude_, hover_thrust_ok_ ? "YES" : "NO");
        }
    }

    void handleSearching(double dt)
    {
        publishOffboardAccelerationMode();
        desired_acceleration_ = brakingAcceleration();
        desired_yaw_ref_ = yaw_;
        lost_frames_ = 0;
        search_yaw_initialized_ = false;
        publishAccelerationSetpoint(desired_acceleration_, desired_yaw_ref_, dt);
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
            "[SEARCHING] waiting for /camera_detect_result (acceleration control)");
    }

    void handleIntercept(double dt)
    {
        arm();
        setOffboardMode();
        if (!detection_.valid || lost_frames_ > 0) {
            // V5.3 loss recovery: keep the Actor's acceleration/yaw reference
            // while it still owns the lost frame.  Do not zero/brake and do not
            // feed the state-machine command back as previous_action.  Existing
            // acceleration/jerk/speed/yaw limits and the watchdog/staleness
            // fallbacks in consumePolicyResult()/publishAccelerationSetpoint()
            // still apply.  Disabled by default => V5.2 behaviour below.
            if (policyRecoveryActiveNow(detection_.valid)) {
                const bool policy_sourced =
                    last_cmd_source_ == "rl_cuda" || last_cmd_source_ == "rl_cpu";
                // V5.3 blind-recovery safety envelope: constrain Actor commands
                // derived from stale/blind observations BEFORE the acceleration
                // limiter (z to +/-limit, xy vector into the limit ball; yaw
                // stays free).  Existing watchdog/staleness fallbacks keep
                // their own commands.  Disabled by default => V5.2 unchanged.
                bool envelope_applied = false;
                if (policy_sourced && recovery_accel_limits_.enabled()) {
                    const auto clamped = policy_contract::applyRecoveryAccelLimits(
                        {desired_acceleration_.x(), desired_acceleration_.y(),
                         desired_acceleration_.z()},
                        recovery_accel_limits_);
                    desired_acceleration_ = Eigen::Vector3d(clamped[0], clamped[1], clamped[2]);
                    // Keep the next observation's previous_action (obs[23:26])
                    // consistent with the applied command, exactly as the Gym
                    // encodes action_effective from the clamped acceleration.
                    // last_action_[3] stays the Actor's raw (free) yaw action.
                    last_action_[0] = static_cast<float>(
                        std::clamp(clamped[0] / policy_accel_xy_max_, -1.0, 1.0));
                    last_action_[1] = static_cast<float>(
                        std::clamp(clamped[1] / policy_accel_xy_max_, -1.0, 1.0));
                    last_action_[2] = static_cast<float>(
                        std::clamp(clamped[2] / policy_accel_z_max_, -1.0, 1.0));
                    envelope_applied = true;
                    ++recovery_envelope_frames_;
                }
                if (!recovery_active_) {
                    recovery_active_ = true;
                    ++recovery_attempts_;
                    RCLCPP_INFO(get_logger(),
                        "[RECOVERY] Actor owns lost frames: lost_frames=%d/%d "
                        "(%.2f s at %.1f Hz) source=%s envelope=%s",
                        lost_frames_, policy_recovery_frames_,
                        policy_recovery_window_s_, policy_update_hz_,
                        last_cmd_source_.c_str(),
                        envelope_applied ? "applied" : "off");
                }
                ++recovery_control_frames_;
                if (policy_sourced) {
                    ++recovery_policy_frames_;
                }
                publishOffboardAccelerationMode();
                publishAccelerationSetpoint(desired_acceleration_, desired_yaw_ref_, dt);
                RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 500,
                    "[RECOVERY] lost_frames=%d/%d source=%s have_action=%s "
                    "env=%s a_cmd=(%.2f,%.2f,%.2f) yaw_ref=%.3f",
                    lost_frames_, policy_recovery_frames_, last_cmd_source_.c_str(),
                    have_policy_action_ ? "true" : "false",
                    envelope_applied ? "true" : "false",
                    desired_acceleration_.x(), desired_acceleration_.y(),
                    desired_acceleration_.z(), desired_yaw_ref_);
                return;
            }
            if (recovery_active_) {
                // Recovery window expired (or the Actor became unavailable
                // before the window completed): fall through to the V5.2
                // coast/brake/TRACK_LOST state machine.
                recovery_active_ = false;
                ++recovery_timeouts_;
                RCLCPP_WARN(get_logger(),
                    "[RECOVERY] window ended: Actor owned lost frames 1..%d; "
                    "falling back to coast/brake/TRACK_LOST state machine at lost_frames=%d",
                    policy_recovery_frames_, lost_frames_);
            }
            if (lost_frames_ >= lost_threshold_) {
                // Match the V4 recurrent-reset contract on every path into
                // TRACK_LOST (including a stream of explicit invalid detections,
                // not only the detection-timeout path in controlLoop()).
                resetPolicyState();
                watchdog_count_ = 0;
                state_ = State::TRACK_LOST;
                handleTrackLost(dt);
                return;
            }
            if (lost_frames_ >= coast_threshold_) {
                desired_acceleration_ = brakingAcceleration();
            } else {
                // Brief coast window: stop applying stale target-guidance acceleration.
                desired_acceleration_.setZero();
            }
            desired_yaw_ref_ = yaw_;
            search_yaw_initialized_ = false;
            // The next observation's previous_action must represent the command
            // selected by the state machine, not a discarded policy output.
            updatePreviousActionFromDesired();
        } else {
            if (recovery_active_) {
                // Target reacquired inside the recovery window.  The reacquire
                // path already reset the policy/GRU state; resume tracking.
                recovery_active_ = false;
                ++recovery_successes_;
                RCLCPP_INFO(get_logger(),
                    "[RECOVERY] target reacquired inside window "
                    "(attempts=%llu successes=%llu)",
                    static_cast<unsigned long long>(recovery_attempts_),
                    static_cast<unsigned long long>(recovery_successes_));
            }
            if (!guidance_initialized_) {
                desired_acceleration_ = brakingAcceleration();
                desired_yaw_ref_ = yaw_;
            }
        }
        publishOffboardAccelerationMode();
        publishAccelerationSetpoint(desired_acceleration_, desired_yaw_ref_, dt);
    }

    void handleTrackLost(double dt)
    {
        publishOffboardAccelerationMode();
        desired_acceleration_ = brakingAcceleration();
        if (!search_yaw_initialized_) {
            search_yaw_ref_ = yaw_;
            // Choose the search direction from the last known target bearing
            // instead of always sweeping in the +yaw direction.
            const double los_horizontal =
                std::hypot(last_output_.los_ned.x(), last_output_.los_ned.y());
            if (los_horizontal > 1e-6) {
                const double target_yaw =
                    std::atan2(last_output_.los_ned.y(), last_output_.los_ned.x());
                const double lost_bearing_error =
                    svpn_ttc_accel::wrapAngle(target_yaw - yaw_);
                if (std::abs(lost_bearing_error) > 1e-3) {
                    search_yaw_direction_ = lost_bearing_error > 0.0 ? 1.0 : -1.0;
                } else {
                    // Target was lost almost straight ahead: follow its last
                    // observed (positive = clockwise/right) LOS yaw rate.
                    const double los_yaw_rate =
                        last_output_.los_angular_velocity_ned.z();
                    search_yaw_direction_ = los_yaw_rate >= 0.0 ? 1.0 : -1.0;
                }
            } else {
                const double los_yaw_rate =
                    last_output_.los_angular_velocity_ned.z();
                search_yaw_direction_ = los_yaw_rate >= 0.0 ? 1.0 : -1.0;
            }
            search_yaw_initialized_ = true;
        }
        search_yaw_ref_ = svpn_ttc_accel::wrapAngle(
            search_yaw_ref_ + search_yaw_direction_ * 0.2 * dt);
        desired_yaw_ref_ = search_yaw_ref_;
        publishAccelerationSetpoint(desired_acceleration_, desired_yaw_ref_, dt);
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
            "[TRACK_LOST] acceleration braking and searching yaw_ref=%.3f rad dir=%s",
            desired_yaw_ref_,
            search_yaw_direction_ > 0.0 ? "right(+yaw)" : "left(-yaw)");
    }

    void handleDone(double dt)
    {
        publishOffboardAccelerationMode();
        desired_acceleration_ = brakingAcceleration();
        desired_yaw_ref_ = yaw_;
        publishAccelerationSetpoint(desired_acceleration_, desired_yaw_ref_, dt);
        RCLCPP_INFO_ONCE(get_logger(), "Intercept complete; acceleration braking/hold");
    }

    void publishOffboardPositionMode()
    {
        OffboardControlMode msg{};
        msg.position = true;
        msg.velocity = false;
        msg.acceleration = false;
        msg.attitude = false;
        msg.body_rate = false;
        msg.thrust_and_torque = false;
        msg.direct_actuator = false;
        msg.timestamp = now().nanoseconds() / 1000;
        offboard_pub_->publish(msg);
    }

    void publishOffboardAccelerationMode()
    {
        OffboardControlMode msg{};
        msg.position = false;
        msg.velocity = false;
        msg.acceleration = true;
        msg.attitude = false;
        msg.body_rate = false;
        msg.thrust_and_torque = false;
        msg.direct_actuator = false;
        msg.timestamp = now().nanoseconds() / 1000;
        offboard_pub_->publish(msg);
    }

    void publishPositionSetpoint(float x, float y, float z)
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        TrajectorySetpoint msg{};
        msg.position = {x, y, z};
        msg.velocity = {nan, nan, nan};
        msg.acceleration = {nan, nan, nan};
        msg.yaw = static_cast<float>(yaw_);
        msg.yawspeed = nan;
        msg.timestamp = now().nanoseconds() / 1000;
        trajectory_pub_->publish(msg);
    }

    void publishAccelerationSetpoint(const Eigen::Vector3d &target, double yaw_target, double dt)
    {
        acceleration_limiter_.update(
            target, yaw_target, yaw_, dt, acceleration_limits_,
            velocity_ready_ ? velocity_ned_ : Eigen::Vector3d::Zero());
        last_published_acceleration_ = acceleration_limiter_.acceleration();
        last_published_yaw_ref_ = acceleration_limiter_.yawReference();

        const float nan = std::numeric_limits<float>::quiet_NaN();
        TrajectorySetpoint msg{};
        msg.position = {nan, nan, nan};
        msg.velocity = {nan, nan, nan};
        msg.acceleration = {
            static_cast<float>(last_published_acceleration_.x()),
            static_cast<float>(last_published_acceleration_.y()),
            static_cast<float>(last_published_acceleration_.z())};
        msg.yaw = static_cast<float>(last_published_yaw_ref_);
        msg.yawspeed = nan;
        msg.timestamp = now().nanoseconds() / 1000;
        trajectory_pub_->publish(msg);
    }

    void publishVehicleCommand(uint16_t command, float p1 = 0.0f, float p2 = 0.0f)
    {
        VehicleCommand msg{};
        msg.param1 = p1;
        msg.param2 = p2;
        msg.command = command;
        msg.target_system = 2;
        msg.target_component = 1;
        msg.source_system = 1;
        msg.source_component = 1;
        msg.from_external = true;
        msg.timestamp = now().nanoseconds() / 1000;
        command_pub_->publish(msg);
    }

    void arm()
    {
        publishVehicleCommand(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f);
    }

    void setOffboardMode()
    {
        publishVehicleCommand(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f);
    }

    void publishLegacyDebug(double u, double v)
    {
        const Eigen::Vector3d los = last_output_.los_ned;
        const double los_v = std::atan2(los.z(), std::hypot(los.x(), los.y()));
        const double los_z = std::atan2(los.x(), los.y());
        const Eigen::Vector3d a = last_published_acceleration_;
        const double ref_v = std::atan2(a.z(), std::hypot(a.x(), a.y()));
        const double ref_z = std::atan2(a.x(), a.y());
        double diff_v = 0.0, diff_z = 0.0;
        if (have_previous_debug_los_) {
            diff_v = los_v - previous_debug_los_v_;
            diff_z = svpn_ttc_accel::wrapAngle(los_z - previous_debug_los_z_);
        }
        previous_debug_los_v_ = los_v;
        previous_debug_los_z_ = los_z;
        have_previous_debug_los_ = true;

        DataMsg msg{};
        // Legacy desired-angle fields now encode the direction of the published acceleration.
        msg.d_v_angle_v = static_cast<float>(ref_v);
        msg.d_v_angle_z = static_cast<float>(ref_z);
        msg.v_angle_v = static_cast<float>(std::atan2(velocity_ned_.z(), velocity_ned_.head<2>().norm()));
        msg.v_angle_z = static_cast<float>(std::atan2(velocity_ned_.x(), velocity_ned_.y()));
        msg.los_angle_v = static_cast<float>(los_v);
        msg.los_angle_z = static_cast<float>(los_z);
        msg.diff_los_angle_v = static_cast<float>(diff_v);
        msg.diff_los_angle_z = static_cast<float>(diff_z);
        msg.ex = static_cast<float>(u - active_cx_);
        msg.ey = static_cast<float>(v - active_cy_);
        msg.yaw = static_cast<float>(yaw_);
        msg.pitch = static_cast<float>(pitch_);
        msg.roll = static_cast<float>(roll_);
        msg.pixel_u = static_cast<float>(u);
        msg.pixel_v = static_cast<float>(v);
        msg.acc_normal = static_cast<float>(last_output_.pn_acceleration_ned.norm());
        msg.vel_total = static_cast<float>(velocity_ned_.norm());
        msg.vel_normal = static_cast<float>((velocity_ned_ - velocity_ned_.dot(los) * los).norm());
        legacy_data_pub_->publish(msg);
    }

    void publishSVPNDebug()
    {
        std_msgs::msg::Float64MultiArray msg;
        // Preserve baseline diagnostics and append the actor-feature observer fields.
        msg.data = {
            last_output_.optical_ttc_s,
            last_output_.ttc_valid ? 1.0 : 0.0,
            last_output_.ttc_confidence,
            last_output_.gamma_w_s_inv,
            last_output_.gamma_h_s_inv,
            last_output_.navigation_gain,
            last_output_.nominal_closing_speed_mps,
            last_output_.fov_margin_x_rad,
            last_output_.fov_margin_y_rad,
            last_output_.fov_risk,
            last_output_.fov_infeasible ? 1.0 : 0.0,
            last_output_.pn_acceleration_ned.x(),
            last_output_.pn_acceleration_ned.y(),
            last_output_.pn_acceleration_ned.z(),
            last_output_.visibility_acceleration_ned.x(),
            last_output_.visibility_acceleration_ned.y(),
            last_output_.visibility_acceleration_ned.z(),
            last_output_.acceleration_ned.x(),
            last_output_.acceleration_ned.y(),
            last_output_.acceleration_ned.z(),
            last_output_.cruise_factor,
            last_output_.bbox_width_px,
            last_output_.bbox_height_px,
            last_output_.bbox_valid ? 1.0 : 0.0,
            last_output_.bbox_truncated ? 1.0 : 0.0,
            last_published_acceleration_.x(),
            last_published_acceleration_.y(),
            last_published_acceleration_.z(),
            velocity_ned_.x(), velocity_ned_.y(), velocity_ned_.z(),
            feature_output_.optical_ttc_s,
            feature_output_.ttc_valid ? 1.0 : 0.0,
            feature_output_.ttc_confidence,
            feature_output_.gamma_w_s_inv,
            feature_output_.gamma_h_s_inv,
            feature_output_.fov_risk
        };
        debug_pub_->publish(msg);
    }

    void updateStatistics()
    {
        statistics_started_ = true;
        if (!stats_origin_initialized_ || !target_position_ok_) return;
        const double distance = (target_position_stats_ - self_position_stats_).norm();
        if (!std::isfinite(distance)) return;
        current_distance_ = distance;
        min_distance_ = std::min(min_distance_, distance);
        if (distance < hit_radius_ && !hit_recorded_) {
            hit_recorded_ = true;
            hit_time_s_ = now().seconds();
            state_ = State::DONE;
            if (recovery_active_) {
                // A GPS hit while the Actor owns a blind recovery window ends
                // the episode successfully; close the recovery episode.
                recovery_active_ = false;
                ++recovery_successes_;
            }
            RCLCPP_WARN(get_logger(),
                "[STATS] event=hit gps_distance_m=%.4f hit_radius_m=%.3f", distance, hit_radius_);
        }
    }

    void logInferenceStats(
        uint64_t recovery_attempts, uint64_t recovery_successes,
        uint64_t recovery_timeouts, uint64_t recovery_control_frames,
        uint64_t recovery_policy_frames, uint64_t recovery_envelope_frames)
    {
        if (!ort_session_) return;
        uint64_t submitted = 0, completed = 0, dropped = 0, errors = 0, discarded = 0, superseded = 0;
        std::vector<double> latency;
        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            submitted = inference_submitted_;
            completed = inference_completed_;
            dropped = inference_dropped_;
            errors = inference_errors_;
            discarded = inference_generation_discards_;
            superseded = inference_superseded_;
            latency.assign(inference_latency_ms_.begin(), inference_latency_ms_.end());
        }
        const auto wall_now = std::chrono::steady_clock::now();
        const double elapsed = std::max(1e-3, std::chrono::duration<double>(
            wall_now - last_inference_report_wall_).count());
        const double rate = static_cast<double>(completed - last_inference_report_completed_) / elapsed;
        last_inference_report_wall_ = wall_now;
        last_inference_report_completed_ = completed;

        double avg = 0.0, p95 = 0.0, last = 0.0;
        if (!latency.empty()) {
            avg = std::accumulate(latency.begin(), latency.end(), 0.0) /
                  static_cast<double>(latency.size());
            std::sort(latency.begin(), latency.end());
            const std::size_t p95_index = std::min(
                latency.size() - 1,
                static_cast<std::size_t>(std::ceil(0.95 * latency.size()) - 1.0));
            p95 = latency[p95_index];
            last = latency.back();
        }
        RCLCPP_INFO(get_logger(),
            "[INFER] EP=%s rate=%.1fHz submitted=%llu completed=%llu dropped=%llu "
            "superseded=%llu errors=%llu reset_discard=%llu latency_ms(avg=%.3f p95=%.3f max=%.3f) "
            "control_deadline_misses=%llu recovery_attempts=%llu recovery_successes=%llu "
            "recovery_timeouts=%llu recovery_control_frames=%llu recovery_policy_frames=%llu "
            "recovery_envelope_frames=%llu",
            inference_provider_name_.c_str(), rate,
            static_cast<unsigned long long>(submitted),
            static_cast<unsigned long long>(completed),
            static_cast<unsigned long long>(dropped),
            static_cast<unsigned long long>(superseded),
            static_cast<unsigned long long>(errors),
            static_cast<unsigned long long>(discarded),
            avg, p95, last,
            static_cast<unsigned long long>(control_deadline_misses_.load()),
            static_cast<unsigned long long>(recovery_attempts),
            static_cast<unsigned long long>(recovery_successes),
            static_cast<unsigned long long>(recovery_timeouts),
            static_cast<unsigned long long>(recovery_control_frames),
            static_cast<unsigned long long>(recovery_policy_frames),
            static_cast<unsigned long long>(recovery_envelope_frames));
    }

    void statisticsLoop()
    {
        State state_snapshot;
        bool started = false;
        bool write_csv = false;
        double distance = -1.0, min_distance = -1.0;
        int detections = 0, lost = 0;
        uint64_t recovery_attempts = 0, recovery_successes = 0, recovery_timeouts = 0;
        uint64_t recovery_control_frames = 0, recovery_policy_frames = 0;
        uint64_t recovery_envelope_frames = 0;
        svpn_ttc_accel::GuidanceOutput guidance_snapshot;
        Eigen::Vector3d published_acceleration = Eigen::Vector3d::Zero();
        {
            // Keep the shared-state critical section short; CSV I/O and percentile
            // calculations must not hold up the independent 200 Hz control thread.
            std::lock_guard<std::mutex> state_lock(state_mutex_);
            state_snapshot = state_;
            started = statistics_started_;
            write_csv = record_csv_;
            distance = current_distance_;
            min_distance = min_distance_ < 1e8 ? min_distance_ : -1.0;
            detections = total_detection_results_;
            lost = lost_detection_results_;
            recovery_attempts = recovery_attempts_;
            recovery_successes = recovery_successes_;
            recovery_timeouts = recovery_timeouts_;
            recovery_control_frames = recovery_control_frames_;
            recovery_policy_frames = recovery_policy_frames_;
            recovery_envelope_frames = recovery_envelope_frames_;
            guidance_snapshot = last_output_;
            published_acceleration = last_published_acceleration_;
        }

        logInferenceStats(recovery_attempts, recovery_successes, recovery_timeouts,
                          recovery_control_frames, recovery_policy_frames,
                          recovery_envelope_frames);
        if (!started) return;
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
            "[STATS] state=%s gps_distance_m=%.3f min_distance_m=%.3f detections=%d lost=%d",
            stateName(state_snapshot), distance, min_distance,
            detections, lost);
        if (!write_csv) return;

        if (!csv_.is_open()) {
            csv_.open(csv_path_, std::ios::out | std::ios::trunc);
            if (!csv_.is_open()) {
                record_csv_ = false;
                RCLCPP_ERROR(get_logger(),
                    "Cannot open CSV %s; statistics logging continues", csv_path_.c_str());
                return;
            }
            csv_ << "time_s,state,distance_m,min_distance_m,ttc_s,ttc_valid,ttc_confidence,N,fov_risk,"
                    "fov_infeasible,a_svpn_n,a_svpn_e,a_svpn_d,a_px4_n,a_px4_e,a_px4_d\n";
        }
        csv_ << std::fixed << std::setprecision(6) << now().seconds() << ','
             << stateName(state_snapshot) << ',' << distance << ',' << min_distance << ','
             << guidance_snapshot.optical_ttc_s << ',' << guidance_snapshot.ttc_valid << ','
             << guidance_snapshot.ttc_confidence << ',' << guidance_snapshot.navigation_gain << ','
             << guidance_snapshot.fov_risk << ',' << guidance_snapshot.fov_infeasible << ','
             << guidance_snapshot.acceleration_ned.x() << ','
             << guidance_snapshot.acceleration_ned.y() << ','
             << guidance_snapshot.acceleration_ned.z() << ','
             << published_acceleration.x() << ','
             << published_acceleration.y() << ','
             << published_acceleration.z() << '\n';
        csv_.flush();
    }

    // ONNX Runtime session is owned by this node; only inference_thread_ calls Run().
    // The model contract remains obs[1,26] + h_in[1,1,128] -> action[1,4] + h_out[1,1,128].
    Ort::Env ort_env_{ORT_LOGGING_LEVEL_WARNING, "uav_rl_guidance"};
    Ort::SessionOptions ort_session_opts_;
    std::unique_ptr<Ort::Session> ort_session_;
    Ort::MemoryInfo ort_memory_info_{nullptr};
    std::string ort_input_name_obs_, ort_input_name_h_;
    std::string ort_output_name_action_, ort_output_name_h_;
    std::array<float, 4> last_action_{};
    std::array<double, 6> policy_camera_signature_{};
    bool have_policy_camera_signature_{false};
    bool policy_enabled_{false}, fallback_svpn_{true}, require_gpu_{true};
    std::string model_path_{"models/bc_policy_v5_2.onnx"};
    std::string execution_provider_{"cuda"}, inference_provider_name_{"CUDA"};
    int cuda_device_id_{0}, intra_op_threads_{1}, warmup_runs_{20};
    double control_hz_{200.0}, policy_update_hz_{20.0}, max_policy_result_age_s_{0.15};
    bool repeat_latest_observation_{false};
    // V5.3 loss-recovery window (disabled by default => V5.2 behaviour).
    bool policy_recovery_enabled_{false};
    double policy_recovery_window_s_{0.0};
    int policy_recovery_frames_{0};
    policy_contract::RecoveryAccelLimits recovery_accel_limits_{};
    bool recovery_active_{false};
    uint64_t recovery_attempts_{0}, recovery_successes_{0}, recovery_timeouts_{0};
    uint64_t recovery_control_frames_{0}, recovery_policy_frames_{0};
    uint64_t recovery_envelope_frames_{0};
    int watchdog_latch_{20}, watchdog_count_{0}, watchdog_total_{0};
    double policy_accel_xy_max_{4.5}, policy_accel_z_max_{2.0}, policy_yaw_delta_max_rad_{3.141592653589793};
    double feature_age_s_{0.0};
    double feature_age_max_s_{2.0};
    double last_pixel_u_{539.5}, last_pixel_v_{719.5};
    double last_box_width_{20.0}, last_box_height_{20.0};
    double last_bbox_cx_norm_{0.0}, last_bbox_cy_norm_{0.0};
    double last_logw_{0.0}, last_logh_{0.0};
    bool last_box_truncated_{false};
    bool have_policy_action_{false};
    uint64_t last_applied_policy_sequence_{0};
    std::chrono::steady_clock::time_point last_policy_result_wall_{};
    std::string last_cmd_source_{"svpn"};

    // Latest-value inference mailbox. Pending observations are overwritten instead
    // of queued, so the worker never spends time on obsolete frames.
    std::mutex inference_mutex_;
    std::condition_variable inference_cv_;
    std::thread inference_thread_;
    std::atomic<bool> inference_stop_{false};
    std::optional<PolicyJob> pending_policy_job_;
    std::optional<PolicyResult> latest_policy_result_;
    uint64_t inference_generation_{0};
    uint64_t inference_submitted_{0}, inference_completed_{0}, inference_dropped_{0};
    uint64_t inference_errors_{0}, inference_generation_discards_{0}, inference_superseded_{0};
    std::deque<double> inference_latency_ms_;
    std::chrono::steady_clock::time_point last_inference_report_wall_{std::chrono::steady_clock::now()};
    uint64_t last_inference_report_completed_{0};

    // Real-time control thread is isolated from executor callbacks and ONNX inference.
    std::mutex state_mutex_;
    std::thread control_thread_;
    std::atomic<bool> control_stop_{false};
    std::atomic<uint64_t> control_deadline_misses_{0};

    // Publishers and subscriptions.
    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_pub_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr trajectory_pub_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr command_pub_;
    rclcpp::Publisher<DataMsg>::SharedPtr legacy_data_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr debug_pub_;
    rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr camera_info_sub_;
    rclcpp::Subscription<RectMsg>::SharedPtr detection_sub_;
    rclcpp::Subscription<VehicleOdometry>::SharedPtr odometry_sub_;
    rclcpp::Subscription<VehicleLocalPosition>::SharedPtr local_position_sub_;
    rclcpp::Subscription<VehicleStatus>::SharedPtr status_sub_;
    rclcpp::Subscription<HoverThrustEstimate>::SharedPtr hover_sub_;
    rclcpp::Subscription<SensorGps>::SharedPtr self_gps_sub_;
    rclcpp::Subscription<SensorGps>::SharedPtr target_gps_sub_;
    rclcpp::TimerBase::SharedPtr guidance_timer_, statistics_timer_;
    rclcpp::CallbackGroup::SharedPtr sensor_callback_group_;
    rclcpp::CallbackGroup::SharedPtr guidance_callback_group_;
    rclcpp::CallbackGroup::SharedPtr diagnostics_callback_group_;

    svpn_ttc_accel::CameraModel camera_;
    svpn_ttc_accel::Config guidance_config_;
    svpn_ttc_accel::Config feature_config_;
    std::unique_ptr<svpn_ttc_accel::Controller> controller_;
    std::unique_ptr<svpn_ttc_accel::Controller> feature_controller_;
    svpn_ttc_accel::GuidanceOutput last_output_{};
    svpn_ttc_accel::GuidanceOutput feature_output_{};
    svpn_ttc_accel::BoxMeasurement detection_{};
    svpn_ttc_accel_ros::AccelerationLimits acceleration_limits_{};
    svpn_ttc_accel_ros::AccelerationLimiter acceleration_limiter_{};

    Eigen::Matrix3d body_to_ned_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d velocity_ned_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d desired_acceleration_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_published_acceleration_ = Eigen::Vector3d::Zero();

    State state_{State::TAKE_OFF};
    bool have_camera_info_{false};
    uint32_t camera_info_width_{0}, camera_info_height_{0};
    std::array<double, 9> camera_info_k_{};
    bool detection_uses_camera_info_{false};
    bool detection_fresh_{false};
    bool attitude_ready_{false};
    bool velocity_ready_{false};
    bool guidance_initialized_{false};
    bool offboard_active_{false};
    bool hover_thrust_ok_{false};
    double velocity_damping_gain_s_inv_{0.0};

    int detect_x_{0}, detect_y_{0}, detect_w_{-1}, detect_h_{0};
    int lost_frames_{0}, coast_threshold_{30}, lost_threshold_{90}, takeoff_counter_{0};
    int64_t last_detection_stamp_ns_{-1};
    int total_detection_results_{0}, lost_detection_results_{0};
    double roll_{0.0}, pitch_{0.0}, yaw_{0.0};
    double local_z_{0.0}, hover_thrust_{0.5};
    double standby_altitude_{-6.0}, detection_timeout_s_{0.5}, hit_radius_{0.8};
    double brake_gain_{1.8}, desired_yaw_ref_{0.0};
    double last_published_yaw_ref_{0.0}, search_yaw_ref_{0.0};
    double search_yaw_direction_{1.0};
    bool search_yaw_initialized_{false};
    double active_cx_{539.5}, active_cy_{719.5};
    bool record_csv_{false};
    std::string csv_path_;
    std::ofstream csv_;
    bool have_previous_debug_los_{false};
    double previous_debug_los_v_{0.0}, previous_debug_los_z_{0.0};
    std::chrono::steady_clock::time_point last_detection_wall_, last_control_wall_, last_guidance_wall_;

    // GPS-only statistics; these values never enter Controller::update().
    GeographicLib::LocalCartesian stats_local_cartesian_;
    bool stats_origin_initialized_{false}, target_position_ok_{false};
    Eigen::Vector3d self_position_stats_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d target_position_stats_ = Eigen::Vector3d::Zero();
    bool statistics_started_{false}, hit_recorded_{false};
    double current_distance_{-1.0}, min_distance_{1e9}, hit_time_s_{-1.0};
};

int main(int argc, char **argv)
{
    setvbuf(stdout, nullptr, _IONBF, BUFSIZ);
    rclcpp::init(argc, argv);
    auto node = std::make_shared<RLGuidanceV6Node>();
    rclcpp::ExecutorOptions options;
    const auto thread_count = static_cast<std::size_t>(
        std::max<int64_t>(2, node->get_parameter("executor_threads").as_int()));
    rclcpp::executors::MultiThreadedExecutor executor(options, thread_count);
    executor.add_node(node);
    executor.spin();
    executor.remove_node(node);
    node.reset();  // joins the independent control and inference workers
    rclcpp::shutdown();
    return 0;
}
