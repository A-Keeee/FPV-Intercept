#include <rclcpp/rclcpp.hpp>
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
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "uav_vision_svpn_ttc_accel/svpn_ttc_controller.hpp"
#include "uav_vision_svpn_ttc_accel/acceleration_limiter.hpp"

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

class VisionSVPNTTCAccel final : public rclcpp::Node
{
public:
    VisionSVPNTTCAccel() : Node("uav_vision_svpn_ttc_accel")
    {
        declareAndLoadParameters();
        camera_ = cameraFromParameters();
        guidance_config_.validate();
        controller_ = std::make_unique<svpn_ttc_accel::Controller>(camera_, guidance_config_);
        acceleration_limiter_.reset();

        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        const auto px4_qos = rclcpp::QoS(
            rclcpp::QoSInitialization(qos_profile.history, 5), qos_profile);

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
            std::bind(&VisionSVPNTTCAccel::cameraInfoCallback, this, std::placeholders::_1));
        detection_sub_ = create_subscription<RectMsg>(
            "/camera_detect_result", 10,
            std::bind(&VisionSVPNTTCAccel::detectionCallback, this, std::placeholders::_1));
        odometry_sub_ = create_subscription<VehicleOdometry>(
            "/px4_1/fmu/out/vehicle_odometry", px4_qos,
            std::bind(&VisionSVPNTTCAccel::odometryCallback, this, std::placeholders::_1));
        local_position_sub_ = create_subscription<VehicleLocalPosition>(
            "/px4_1/fmu/out/vehicle_local_position", px4_qos,
            std::bind(&VisionSVPNTTCAccel::localPositionCallback, this, std::placeholders::_1));
        status_sub_ = create_subscription<VehicleStatus>(
            "/px4_1/fmu/out/vehicle_status_v1", px4_qos,
            std::bind(&VisionSVPNTTCAccel::statusCallback, this, std::placeholders::_1));
        hover_sub_ = create_subscription<HoverThrustEstimate>(
            "/px4_1/fmu/out/hover_thrust_estimate", px4_qos,
            std::bind(&VisionSVPNTTCAccel::hoverCallback, this, std::placeholders::_1));

        // GPS topics are retained only for the original hit/statistics path.
        // They are never passed to the SVPN-TTC observer or guidance controller.
        self_gps_sub_ = create_subscription<SensorGps>(
            "/px4_1/fmu/out/vehicle_gps_position", px4_qos,
            std::bind(&VisionSVPNTTCAccel::selfGpsCallback, this, std::placeholders::_1));
        target_gps_sub_ = create_subscription<SensorGps>(
            "/px4_2/fmu/out/vehicle_gps_position", px4_qos,
            std::bind(&VisionSVPNTTCAccel::targetGpsCallback, this, std::placeholders::_1));

        last_detection_wall_ = std::chrono::steady_clock::now();
        last_control_wall_ = std::chrono::steady_clock::now();
        control_timer_ = create_wall_timer(std::chrono::milliseconds(5),
            std::bind(&VisionSVPNTTCAccel::controlLoop, this));
        guidance_timer_ = create_wall_timer(std::chrono::milliseconds(50),
            std::bind(&VisionSVPNTTCAccel::guidanceLoop, this));
        statistics_timer_ = create_wall_timer(std::chrono::milliseconds(100),
            std::bind(&VisionSVPNTTCAccel::statisticsLoop, this));

        RCLCPP_INFO(get_logger(),
            "SVPN-TTC ACCEL ready | camera %.1fx%.1f px, image %.0fx%.0f | Vnom=%.2f m/s",
            camera_.fx, camera_.fy, camera_.width, camera_.height,
            guidance_config_.nominal_forward_speed_mps);
        RCLCPP_WARN(get_logger(),
            "This node publishes acceleration setpoints. Stop uav_vision_png, "
            "uav_vision_svpn_ttc (velocity build), uav_rl_guidance and all other PX4 setpoint publishers.");
    }

    ~VisionSVPNTTCAccel() override
    {
        if (statistics_started_) {
            RCLCPP_INFO(get_logger(),
                "[STATS] event=summary hit=%s min_distance_m=%.4f hit_time_s=%.4f detections=%d lost=%d",
                hit_recorded_ ? "true" : "false",
                min_distance_ < 1e8 ? min_distance_ : -1.0,
                hit_time_s_, total_detection_results_, lost_detection_results_);
        }
        if (csv_.is_open()) csv_.close();
    }

private:
    void declareAndLoadParameters()
    {
        // Camera defaults match uav_vision_png; roc_fpv CameraInfo overrides them.
        declare_parameter<double>("focal_length", 1739.13043);
        declare_parameter<double>("focal_length_y", 1739.13043);
        declare_parameter<int>("image_width", 1080);
        declare_parameter<int>("image_height", 1440);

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
        // Deployment defaults stay at HG80 (8/6/10) in this workspace; the
        // V5.3 YAML overrides them to 18/11/22 and the SITL-tuned profiles
        // (params_new.yaml / params_best.yaml) set their own values.
        declare_parameter<double>("navigation_gain_base", 8.0);
        declare_parameter<double>("navigation_gain_min", 6.0);
        declare_parameter<double>("navigation_gain_max", 10.0);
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
        c.cx = c.width * 0.5;
        c.cy = c.height * 0.5;
        if (c.fx <= 0.0 || c.fy <= 0.0 || c.width <= 0.0 || c.height <= 0.0) {
            throw std::invalid_argument("Invalid camera model parameters");
        }
        return c;
    }

    void cameraInfoCallback(const sensor_msgs::msg::CameraInfo::ConstSharedPtr msg)
    {
        if (msg->header.frame_id != kRocFpvOpticalFrame) return;
        const auto &k = msg->k;
        if (!std::isfinite(k[0]) || !std::isfinite(k[4]) || k[0] <= 0.0 || k[4] <= 0.0 ||
            !std::isfinite(k[2]) || !std::isfinite(k[5]) ||
            k[2] < 0.0 || k[2] >= msg->width || k[5] < 0.0 || k[5] >= msg->height) {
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
        guidance_initialized_ = false;
        detection_fresh_ = false;
        RCLCPP_INFO(get_logger(), "[CAMERA] roc_fpv %ux%u fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
            msg->width, msg->height, camera_.fx, camera_.fy, camera_.cx, camera_.cy);
    }

    void detectionCallback(const RectMsg::ConstSharedPtr msg)
    {
        const bool was_valid = detection_.valid;
        const bool has_box = msg->width > 0 && msg->height > 0 && msg->x >= 0 && msg->y >= 0;
        const bool portrait = msg->header.frame_id == kRocFpvOpticalFrame;
        const bool valid = has_box && (!portrait || have_camera_info_);
        if (has_box && !valid) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[CAMERA] waiting for roc_fpv /camera/camera_info");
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
                guidance_initialized_ = false;
            }
            if (state_ == State::SEARCHING) {
                RCLCPP_INFO(get_logger(), "Target detected -> INTERCEPT");
                state_ = State::INTERCEPT;
            } else if (state_ == State::TRACK_LOST) {
                RCLCPP_INFO(get_logger(), "Target reacquired -> INTERCEPT");
                controller_->reset();
                guidance_initialized_ = false;
                state_ = State::INTERCEPT;
            }
        }
    }

    void odometryCallback(const VehicleOdometry::ConstSharedPtr msg)
    {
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
        velocity_ned_ = Eigen::Vector3d(msg->vx, msg->vy, msg->vz);
        local_z_ = msg->z;
        velocity_ready_ = velocity_ned_.allFinite();
    }

    void statusCallback(const VehicleStatus::ConstSharedPtr msg)
    {
        offboard_active_ = (msg->nav_state == msg->NAVIGATION_STATE_OFFBOARD);
    }

    void hoverCallback(const HoverThrustEstimate::ConstSharedPtr msg)
    {
        if (msg->hover_thrust_var < 0.0025f) {
            hover_thrust_ = msg->hover_thrust;
            hover_thrust_ok_ = true;
        }
    }

    void selfGpsCallback(const SensorGps::ConstSharedPtr msg)
    {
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
                RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                    "Detection stream timed out; counting lost policy frames (coast -> brake -> TRACK_LOST)");
            }
        }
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
        // Count lost detections in 20 Hz policy frames, matching Gym
        // coast_steps=30 / lost_steps=90. ARD-MAV publishes at 60 Hz, so raw
        // message counts would switch state three times too early.
        if (state_ == State::INTERCEPT) {
            const auto wall_now = std::chrono::steady_clock::now();
            const double detection_age_s =
                std::chrono::duration<double>(wall_now - last_detection_wall_).count();
            const bool valid_observation =
                detection_.valid && detection_age_s <= detection_timeout_s_;
            lost_frames_ = valid_observation
                ? 0
                : std::min(lost_frames_ + 1, lost_threshold_ + 1);
        }
        if (state_ != State::INTERCEPT || !detection_.valid || !detection_fresh_ || !attitude_ready_) return;
        detection_fresh_ = false;
        const double fx = detection_uses_camera_info_ ? camera_.fx : get_parameter("focal_length").as_double();
        const double fy = detection_uses_camera_info_ ? camera_.fy : get_parameter("focal_length_y").as_double();
        const double cx = detection_uses_camera_info_ ? camera_.cx : get_parameter("image_width").as_int() * 0.5;
        const double cy = detection_uses_camera_info_ ? camera_.cy : get_parameter("image_height").as_int() * 0.5;
        active_cx_ = cx; active_cy_ = cy;
        if (fx <= 0.0 || fy <= 0.0) return;

        const double u = detect_x_ + detect_w_ * 0.5;
        const double v = detect_y_ + detect_h_ * 0.5;
        Eigen::Vector3d ray((u - cx) / fx, (v - cy) / fy, 1.0);
        ray.normalize();
        const double t = detection_.timestamp;
        last_output_ = controller_->update(ray, detection_, body_to_ned_, t);
        // Core SVPN-TTC acceleration is published directly by default.
        // Optional velocity damping is an outer acceleration-shaping term, not a velocity reference.
        desired_acceleration_ = last_output_.acceleration_ned;
        if (velocity_damping_gain_s_inv_ > 0.0 && velocity_ready_) {
            desired_acceleration_ -= velocity_damping_gain_s_inv_ * velocity_ned_;
        }

        const double horizontal_los = std::hypot(last_output_.los_ned.x(), last_output_.los_ned.y());
        const double yaw_reference = horizontal_los > 1e-6
            ? std::atan2(last_output_.los_ned.y(), last_output_.los_ned.x()) : yaw_;
        desired_yaw_ref_ = yaw_reference;
        guidance_initialized_ = true;
        publishLegacyDebug(u, v);
        publishSVPNDebug();

        if (last_output_.fov_infeasible) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "[SVPN-TTC] full target box is FOV-infeasible even near optical axis");
        }
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 250,
            "[SVPN-TTC ACCEL] TTC=%s%.2f N=%.2f Vc_nom=%.2f FOVrisk=%.2f "
            "a_guidance=(%.2f,%.2f,%.2f) a_px4=(%.2f,%.2f,%.2f)",
            last_output_.ttc_valid ? "" : "invalid/", last_output_.optical_ttc_s,
            last_output_.navigation_gain, last_output_.nominal_closing_speed_mps,
            last_output_.fov_risk, last_output_.acceleration_ned.x(),
            last_output_.acceleration_ned.y(), last_output_.acceleration_ned.z(),
            desired_acceleration_.x(), desired_acceleration_.y(), desired_acceleration_.z());
    }

    Eigen::Vector3d brakingAcceleration() const
    {
        if (!velocity_ready_) return Eigen::Vector3d::Zero();
        return -brake_gain_ * velocity_ned_;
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
            if (lost_frames_ >= lost_threshold_) {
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
        } else if (!guidance_initialized_) {
            desired_acceleration_ = brakingAcceleration();
            desired_yaw_ref_ = yaw_;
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
        // Preserve the original 25 diagnostic fields and append the final PX4 command and own velocity.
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
            velocity_ned_.x(), velocity_ned_.y(), velocity_ned_.z()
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
            RCLCPP_WARN(get_logger(),
                "[STATS] event=hit gps_distance_m=%.4f hit_radius_m=%.3f", distance, hit_radius_);
        }
    }

    void statisticsLoop()
    {
        if (!statistics_started_) return;
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
            "[STATS] state=%s gps_distance_m=%.3f min_distance_m=%.3f detections=%d lost=%d",
            stateName(state_), current_distance_, min_distance_ < 1e8 ? min_distance_ : -1.0,
            total_detection_results_, lost_detection_results_);
        if (!record_csv_) return;
        if (!csv_.is_open()) {
            csv_.open(csv_path_, std::ios::out | std::ios::trunc);
            if (!csv_.is_open()) {
                record_csv_ = false;
                RCLCPP_ERROR(get_logger(), "Cannot open CSV %s; statistics logging continues", csv_path_.c_str());
                return;
            }
            csv_ << "time_s,state,distance_m,min_distance_m,ttc_s,ttc_valid,ttc_confidence,N,fov_risk,"
                    "fov_infeasible,a_svpn_n,a_svpn_e,a_svpn_d,a_px4_n,a_px4_e,a_px4_d\n";
        }
        csv_ << std::fixed << std::setprecision(6) << now().seconds() << ','
             << stateName(state_) << ',' << current_distance_ << ',' << min_distance_ << ','
             << last_output_.optical_ttc_s << ',' << last_output_.ttc_valid << ','
             << last_output_.ttc_confidence << ',' << last_output_.navigation_gain << ','
             << last_output_.fov_risk << ',' << last_output_.fov_infeasible << ','
             << last_output_.acceleration_ned.x() << ',' << last_output_.acceleration_ned.y() << ','
             << last_output_.acceleration_ned.z() << ',' << last_published_acceleration_.x() << ','
             << last_published_acceleration_.y() << ',' << last_published_acceleration_.z() << '\n';
        csv_.flush();
    }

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
    rclcpp::TimerBase::SharedPtr control_timer_, guidance_timer_, statistics_timer_;

    svpn_ttc_accel::CameraModel camera_;
    svpn_ttc_accel::Config guidance_config_;
    std::unique_ptr<svpn_ttc_accel::Controller> controller_;
    svpn_ttc_accel::GuidanceOutput last_output_{};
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
    std::chrono::steady_clock::time_point last_detection_wall_, last_control_wall_;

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
    rclcpp::spin(std::make_shared<VisionSVPNTTCAccel>());
    rclcpp::shutdown();
    return 0;
}
