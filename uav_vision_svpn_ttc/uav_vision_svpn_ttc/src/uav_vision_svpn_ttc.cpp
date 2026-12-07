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
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "uav_vision_svpn_ttc/svpn_ttc_controller.hpp"
#include "uav_vision_svpn_ttc/setpoint_limiter.hpp"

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

class VisionSVPNTTC final : public rclcpp::Node
{
public:
    VisionSVPNTTC() : Node("uav_vision_svpn_ttc")
    {
        declareAndLoadParameters();
        camera_ = cameraFromParameters();
        guidance_config_.validate();
        controller_ = std::make_unique<svpn_ttc::Controller>(camera_, guidance_config_);

        rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
        auto px4_qos = rclcpp::QoS(
            rclcpp::QoSInitialization(qos_profile.history, 5), qos_profile);

        // PX4 command publishers: deliberately identical to uav_vision_png.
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
            std::bind(&VisionSVPNTTC::cameraInfoCallback, this, std::placeholders::_1));
        detection_sub_ = create_subscription<RectMsg>(
            "/camera_detect_result", 10,
            std::bind(&VisionSVPNTTC::detectionCallback, this, std::placeholders::_1));
        odometry_sub_ = create_subscription<VehicleOdometry>(
            "/px4_1/fmu/out/vehicle_odometry", px4_qos,
            std::bind(&VisionSVPNTTC::odometryCallback, this, std::placeholders::_1));
        local_position_sub_ = create_subscription<VehicleLocalPosition>(
            "/px4_1/fmu/out/vehicle_local_position", px4_qos,
            std::bind(&VisionSVPNTTC::localPositionCallback, this, std::placeholders::_1));
        status_sub_ = create_subscription<VehicleStatus>(
            "/px4_1/fmu/out/vehicle_status_v1", px4_qos,
            std::bind(&VisionSVPNTTC::statusCallback, this, std::placeholders::_1));
        hover_sub_ = create_subscription<HoverThrustEstimate>(
            "/px4_1/fmu/out/hover_thrust_estimate", px4_qos,
            std::bind(&VisionSVPNTTC::hoverCallback, this, std::placeholders::_1));

        // GPS is used only by the legacy hit/statistics path; it is never passed to SVPN-TTC.
        self_gps_sub_ = create_subscription<SensorGps>(
            "/px4_1/fmu/out/vehicle_gps_position", px4_qos,
            std::bind(&VisionSVPNTTC::selfGpsCallback, this, std::placeholders::_1));
        target_gps_sub_ = create_subscription<SensorGps>(
            "/px4_2/fmu/out/vehicle_gps_position", px4_qos,
            std::bind(&VisionSVPNTTC::targetGpsCallback, this, std::placeholders::_1));

        last_detection_wall_ = std::chrono::steady_clock::now();
        control_timer_ = create_wall_timer(std::chrono::milliseconds(5),
            std::bind(&VisionSVPNTTC::controlLoop, this));
        guidance_timer_ = create_wall_timer(std::chrono::milliseconds(50),
            std::bind(&VisionSVPNTTC::guidanceLoop, this));
        statistics_timer_ = create_wall_timer(std::chrono::milliseconds(100),
            std::bind(&VisionSVPNTTC::statisticsLoop, this));

        RCLCPP_INFO(get_logger(),
            "SVPN-TTC ready | camera %.1fx%.1f px, image %.0fx%.0f | Vnom=%.2f m/s, N=[%.2f, %.2f]",
            camera_.fx, camera_.fy, camera_.width, camera_.height,
            guidance_config_.nominal_forward_speed_mps,
            guidance_config_.navigation_gain_min, guidance_config_.navigation_gain_max);
        RCLCPP_WARN(get_logger(),
            "Do not run uav_vision_png or another PX4 setpoint publisher at the same time.");
    }

    ~VisionSVPNTTC() override
    {
        if (statistics_started_) {
            RCLCPP_INFO(get_logger(),
                "[STATS] event=summary hit=%s min_distance_m=%.4f hit_time_s=%.4f source_results=%d lost_results=%d",
                hit_recorded_ ? "true" : "false",
                min_distance_ < 1e8 ? min_distance_ : -1.0,
                hit_time_s_, total_detection_results_, lost_detection_results_);
        }
        if (csv_.is_open()) csv_.close();
    }

private:
    void declareAndLoadParameters()
    {
        // Camera defaults are the same as the original visual PNG package.
        declare_parameter<double>("focal_length", 1397.2);
        declare_parameter<double>("focal_length_y", 1397.2);
        declare_parameter<int>("image_width", 1920);
        declare_parameter<int>("image_height", 1080);
        declare_parameter<double>("standby_altitude", -6.0);
        declare_parameter<double>("detection_timeout", 0.5);
        declare_parameter<int>("coast_thresh", 30);
        declare_parameter<int>("lost_thresh", 90);
        declare_parameter<double>("hit_radius", 0.8);
        declare_parameter<bool>("record_csv", false);
        declare_parameter<std::string>("csv_path", "svpn_ttc_intercept_stats.csv");

        declare_parameter<double>("max_speed", 3.0);
        declare_parameter<double>("max_vertical_speed", 1.0);
        declare_parameter<double>("max_accel_xy", 4.5);
        declare_parameter<double>("max_accel_z", 2.0);
        declare_parameter<double>("max_yaw_rate", 0.8);
        declare_parameter<double>("max_yaw_accel", 1.0);
        declare_parameter<double>("yaw_track_gain", 1.2);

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
        max_speed_ = p("max_speed");
        yaw_track_gain_ = p("yaw_track_gain");
        setpoint_limits_.speed = max_speed_;
        setpoint_limits_.vertical_speed = p("max_vertical_speed");
        setpoint_limits_.accel_xy = p("max_accel_xy");
        setpoint_limits_.accel_z = p("max_accel_z");
        setpoint_limits_.yaw_rate = p("max_yaw_rate");
        setpoint_limits_.yaw_accel = p("max_yaw_accel");
        setpoint_limits_.validate();
        if (!std::isfinite(detection_timeout_s_) || detection_timeout_s_ <= 0.0 ||
            coast_threshold_ < 1 || lost_threshold_ <= coast_threshold_ ||
            hit_radius_ <= 0.0 || yaw_track_gain_ <= 0.0)
            throw std::invalid_argument("Invalid state-machine or setpoint parameters");
    }

    svpn_ttc::CameraModel cameraFromParameters() const
    {
        svpn_ttc::CameraModel c;
        c.fx = get_parameter("focal_length").as_double();
        c.fy = get_parameter("focal_length_y").as_double();
        c.width = get_parameter("image_width").as_int();
        c.height = get_parameter("image_height").as_int();
        c.cx = c.width * 0.5;
        c.cy = c.height * 0.5;
        if (c.fx <= 0.0 || c.fy <= 0.0 || c.width <= 0.0 || c.height <= 0.0)
            throw std::invalid_argument("Invalid camera model parameters");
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
        if (have_portrait_camera_info_ && msg->width == portrait_width_ &&
            msg->height == portrait_height_ && k == portrait_k_) return;
        portrait_width_ = msg->width;
        portrait_height_ = msg->height;
        portrait_k_ = k;
        camera_.fx = k[0]; camera_.fy = k[4]; camera_.cx = k[2]; camera_.cy = k[5];
        camera_.width = msg->width; camera_.height = msg->height;
        have_portrait_camera_info_ = true;
        controller_ = std::make_unique<svpn_ttc::Controller>(camera_, guidance_config_);
        guidance_initialized_ = false;
        detect_fresh_ = false;
        RCLCPP_INFO(get_logger(), "[CAMERA] roc_fpv %ux%u fx=%.2f fy=%.2f cx=%.2f cy=%.2f",
            msg->width, msg->height, camera_.fx, camera_.fy, camera_.cx, camera_.cy);
    }

    void detectionCallback(const RectMsg::ConstSharedPtr msg)
    {
        const bool was_valid = detection_.valid;
        const bool has_box = msg->width > 0 && msg->height > 0 && msg->x >= 0 && msg->y >= 0;
        const bool portrait = msg->header.frame_id == kRocFpvOpticalFrame;
        const bool valid = has_box && (!portrait || have_portrait_camera_info_);
        if (has_box && !valid) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
                "[CAMERA] waiting for roc_fpv /camera/camera_info");
        }
        const int64_t source_stamp_ns = static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
                                        static_cast<int64_t>(msg->header.stamp.nanosec);
        const bool camera_changed = valid && portrait != detect_uses_portrait_camera_;
        const bool new_result = source_stamp_ns == 0 || source_stamp_ns != last_detect_stamp_ns_ ||
                                valid != was_valid || camera_changed;
        detect_fresh_ = detect_fresh_ || new_result;
        if (new_result && (state_ == State::INTERCEPT || state_ == State::TRACK_LOST)) {
            ++total_detection_results_;
            if (!valid) ++lost_detection_results_;
        }
        last_detect_stamp_ns_ = source_stamp_ns;
        detect_x_ = msg->x; detect_y_ = msg->y;
        detect_w_ = valid ? msg->width : -1;
        detect_h_ = valid ? msg->height : -1;
        last_detection_wall_ = std::chrono::steady_clock::now();

        detection_.valid = valid;
        detection_.timestamp = (source_stamp_ns != 0) ? stampSeconds(msg->header.stamp) : now().seconds();
        detection_.width = valid ? static_cast<double>(msg->width) : 0.0;
        detection_.height = valid ? static_cast<double>(msg->height) : 0.0;
        // RectMsg has no confidence/truncation fields. Preserve compatibility:
        // confidence defaults to 1 and truncation is inferred from image-border contact.
        detection_.confidence = 1.0;
        const double image_w = camera_.width;
        const double image_h = camera_.height;
        detection_.truncated = valid && (msg->x <= 0 || msg->y <= 0 ||
            (msg->x + msg->width) >= image_w || (msg->y + msg->height) >= image_h);

        if (!valid) {
            ++lost_frames_;
        } else {
            detect_uses_portrait_camera_ = portrait;
            lost_frames_ = 0;
            if (!was_valid || camera_changed) {
                controller_->reset();
                guidance_initialized_ = false;
                last_guidance_timestamp_ = std::numeric_limits<double>::quiet_NaN();
            }
            if (state_ == State::SEARCHING) {
                RCLCPP_INFO(get_logger(), "Target detected -> INTERCEPT");
                state_ = State::INTERCEPT;
            } else if (state_ == State::TRACK_LOST) {
                RCLCPP_INFO(get_logger(), "Target reacquired -> INTERCEPT");
                controller_->reset();
                guidance_initialized_ = false;
                last_guidance_timestamp_ = std::numeric_limits<double>::quiet_NaN();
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
        vx_ = msg->vx; vy_ = msg->vy; vz_ = msg->vz; local_z_ = msg->z;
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
        if (state_ == State::INTERCEPT) {
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - last_detection_wall_).count();
            if (elapsed > detection_timeout_s_) {
                detection_.valid = false;
                detect_w_ = detect_h_ = -1;
                detect_fresh_ = false;
                guidance_initialized_ = false;
                state_ = State::TRACK_LOST;
                RCLCPP_WARN(get_logger(), "Detection stream timed out; braking/searching");
            }
        }
        if (state_ == State::INTERCEPT || state_ == State::TRACK_LOST) updateStatistics();
        switch (state_) {
        case State::TAKE_OFF: handleTakeoff(); break;
        case State::SEARCHING: handleSearching(); break;
        case State::INTERCEPT: handleIntercept(); break;
        case State::TRACK_LOST: handleTrackLost(); break;
        case State::DONE: handleDone(); break;
        }
    }

    void guidanceLoop()
    {
        if (state_ != State::INTERCEPT || !detection_.valid || !detect_fresh_ || !attitude_ready_) return;
        detect_fresh_ = false;
        const double fx = detect_uses_portrait_camera_ ? camera_.fx : get_parameter("focal_length").as_double();
        const double fy = detect_uses_portrait_camera_ ? camera_.fy : get_parameter("focal_length_y").as_double();
        const double cx = detect_uses_portrait_camera_ ? camera_.cx : get_parameter("image_width").as_int() * 0.5;
        const double cy = detect_uses_portrait_camera_ ? camera_.cy : get_parameter("image_height").as_int() * 0.5;
        active_cx_ = cx; active_cy_ = cy;
        if (fx <= 0.0 || fy <= 0.0) return;
        const double u = detect_x_ + detect_w_ * 0.5;
        const double v = detect_y_ + detect_h_ * 0.5;
        Eigen::Vector3d ray((u - cx) / fx, (v - cy) / fy, 1.0);
        ray.normalize();

        const double t = detection_.timestamp;
        last_output_ = controller_->update(ray, detection_, body_to_ned_, t);
        double dt = 0.05;
        if (std::isfinite(last_guidance_timestamp_))
            dt = std::clamp(t - last_guidance_timestamp_, 0.01, 0.10);
        last_guidance_timestamp_ = t;

        // PX4 compatibility adapter: the SVPN core outputs acceleration, while
        // the original visual-PNG package commands TrajectorySetpoint.velocity.
        // Integrate the same first-order drag model used by the SVPN simulator:
        // v_ref_dot = a_guidance - drag * v_ref. Guidance itself never reads
        // measured own velocity, target range, or target velocity.
        velocity_reference_ += (last_output_.acceleration_ned -
            guidance_config_.drag_coefficient_s_inv * velocity_reference_) * dt;
        const double speed = velocity_reference_.norm();
        if (speed > max_speed_) velocity_reference_ *= max_speed_ / speed;
        velocity_reference_.z() = std::clamp(velocity_reference_.z(),
            -setpoint_limits_.vertical_speed, setpoint_limits_.vertical_speed);

        const double horizontal_los = std::hypot(last_output_.los_ned.x(), last_output_.los_ned.y());
        const double yaw_reference = horizontal_los > 1e-6
            ? std::atan2(last_output_.los_ned.y(), last_output_.los_ned.x()) : yaw_;
        yaw_rate_reference_ = std::clamp(yaw_track_gain_ * svpn_ttc::wrapAngle(yaw_reference - yaw_),
            -setpoint_limits_.yaw_rate, setpoint_limits_.yaw_rate);
        guidance_initialized_ = true;
        publishLegacyDebug(ray, u, v);
        publishSVPNDebug();
        if (last_output_.fov_infeasible) {
            RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                "[SVPN-TTC] full target box is FOV-infeasible even near optical axis");
        }
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 250,
            "[SVPN-TTC] TTC=%s%.2f N=%.2f Vc_nom=%.2f FOVrisk=%.2f a=(%.2f,%.2f,%.2f)",
            last_output_.ttc_valid ? "" : "invalid/", last_output_.optical_ttc_s,
            last_output_.navigation_gain, last_output_.nominal_closing_speed_mps,
            last_output_.fov_risk, last_output_.acceleration_ned.x(),
            last_output_.acceleration_ned.y(), last_output_.acceleration_ned.z());
    }

    void handleTakeoff()
    {
        arm(); setOffboardMode(); publishOffboardPositionMode();
        publishPositionSetpoint(0.0f, 0.0f, static_cast<float>(standby_altitude_));
        if (takeoff_counter_++ < 500) return;
        const double altitude_error = std::abs(local_z_ - standby_altitude_);
        if (hover_thrust_ok_ && altitude_error < 0.5) {
            state_ = State::SEARCHING;
            RCLCPP_INFO(get_logger(), "Takeoff complete z=%.2f hover_thrust=%.3f -> SEARCHING",
                local_z_, hover_thrust_);
        } else {
            RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 1000,
                "[TAKEOFF] z=%.2f target=%.2f hover_ok=%s",
                local_z_, standby_altitude_, hover_thrust_ok_ ? "YES" : "NO");
        }
    }

    void handleSearching()
    {
        publishOffboardVelocityMode();
        publishVelocitySetpoint(Eigen::Vector3d::Zero(), 0.0);
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 2000,
            "[SEARCHING] waiting for /camera_detect_result");
    }

    void handleIntercept()
    {
        arm(); setOffboardMode();
        if (!detection_.valid || lost_frames_ > 0) {
            if (lost_frames_ >= lost_threshold_) {
                state_ = State::TRACK_LOST;
                handleTrackLost();
                return;
            }
            publishOffboardVelocityMode();
            if (lost_frames_ >= coast_threshold_) {
                publishVelocitySetpoint(Eigen::Vector3d::Zero(), 0.0);
            } else {
                publishVelocitySetpoint(last_published_velocity_, last_published_yaw_rate_);
            }
            return;
        }
        if (!guidance_initialized_) {
            publishOffboardVelocityMode();
            publishVelocitySetpoint(last_published_velocity_, last_published_yaw_rate_);
            return;
        }
        publishOffboardVelocityMode();
        publishVelocitySetpoint(velocity_reference_, yaw_rate_reference_);
    }

    void handleTrackLost()
    {
        publishOffboardVelocityMode();
        const double search_yaw = std::abs(yaw_rate_reference_) > 0.01 ? yaw_rate_reference_ : 0.2;
        publishVelocitySetpoint(Eigen::Vector3d::Zero(), search_yaw);
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
            "[TRACK_LOST] braking and rotating search yaw_rate=%.2f", search_yaw);
    }

    void handleDone()
    {
        publishOffboardVelocityMode();
        publishVelocitySetpoint(Eigen::Vector3d::Zero(), 0.0);
        RCLCPP_INFO_ONCE(get_logger(), "Intercept complete; holding position");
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
        if (record_csv_) {
            if (!csv_.is_open()) {
                csv_.open(csv_path_, std::ios::out | std::ios::trunc);
                if (!csv_.is_open()) {
                    record_csv_ = false;
                    RCLCPP_ERROR(get_logger(), "Cannot open CSV %s; statistics logging continues", csv_path_.c_str());
                    return;
                }
                csv_ << "time_s,state,distance_m,min_distance_m,ttc_s,ttc_valid,ttc_confidence,N,fov_risk,fov_infeasible,bbox_width,bbox_height\n";
            }
            csv_ << std::fixed << std::setprecision(6) << now().seconds() << ','
                 << stateName(state_) << ',' << current_distance_ << ',' << min_distance_ << ','
                 << last_output_.optical_ttc_s << ',' << last_output_.ttc_valid << ','
                 << last_output_.ttc_confidence << ',' << last_output_.navigation_gain << ','
                 << last_output_.fov_risk << ',' << last_output_.fov_infeasible << ','
                 << last_output_.bbox_width_px << ',' << last_output_.bbox_height_px << '\n';
            csv_.flush();
        }
    }

    void arm() { publishVehicleCommand(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0f); }
    void setOffboardMode() { publishVehicleCommand(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1.0f, 6.0f); }

    void publishOffboardPositionMode()
    {
        OffboardControlMode msg{};
        msg.position = true; msg.velocity = false;
        msg.timestamp = now().nanoseconds() / 1000;
        offboard_pub_->publish(msg);
    }

    void publishOffboardVelocityMode()
    {
        OffboardControlMode msg{};
        msg.position = false; msg.velocity = true;
        msg.timestamp = now().nanoseconds() / 1000;
        offboard_pub_->publish(msg);
    }

    void publishPositionSetpoint(float x, float y, float z)
    {
        velocity_setpoint_initialized_ = false;
        TrajectorySetpoint msg{};
        msg.position = {x, y, z};
        msg.yaw = static_cast<float>(yaw_);
        msg.timestamp = now().nanoseconds() / 1000;
        trajectory_pub_->publish(msg);
    }

    void publishVelocitySetpoint(const Eigen::Vector3d &target, double yaw_target)
    {
        const auto wall_now = std::chrono::steady_clock::now();
        double dt = 0.005;
        if (!velocity_setpoint_initialized_) {
            setpoint_limiter_.reset(Eigen::Vector3d(vx_, vy_, vz_));
            velocity_setpoint_initialized_ = true;
        } else {
            dt = std::chrono::duration<double>(wall_now - last_setpoint_wall_).count();
        }
        last_setpoint_wall_ = wall_now;
        setpoint_limiter_.update(target, yaw_target, dt, setpoint_limits_);
        last_published_velocity_ = setpoint_limiter_.velocity();
        last_published_yaw_rate_ = setpoint_limiter_.yawRate();
        TrajectorySetpoint msg{};
        const float nan = std::numeric_limits<float>::quiet_NaN();
        msg.position = {nan, nan, nan};
        msg.velocity = {static_cast<float>(last_published_velocity_.x()),
                        static_cast<float>(last_published_velocity_.y()),
                        static_cast<float>(last_published_velocity_.z())};
        msg.yaw = nan;
        msg.yawspeed = static_cast<float>(last_published_yaw_rate_);
        msg.acceleration = {nan, nan, nan};
        msg.timestamp = now().nanoseconds() / 1000;
        trajectory_pub_->publish(msg);
    }

    void publishVehicleCommand(uint16_t command, float p1 = 0.0f, float p2 = 0.0f)
    {
        VehicleCommand msg{};
        msg.param1 = p1; msg.param2 = p2; msg.command = command;
        msg.target_system = 2; msg.target_component = 1;
        msg.source_system = 1; msg.source_component = 1;
        msg.from_external = true;
        msg.timestamp = now().nanoseconds() / 1000;
        command_pub_->publish(msg);
    }

    void publishLegacyDebug(const Eigen::Vector3d &, double u, double v)
    {
        const Eigen::Vector3d vel(vx_, vy_, vz_);
        const Eigen::Vector3d los = last_output_.los_ned;
        const double los_v = std::atan2(los.z(), std::hypot(los.x(), los.y()));
        const double los_z = std::atan2(los.x(), los.y());
        const double ref_v = std::atan2(velocity_reference_.z(),
            std::hypot(velocity_reference_.x(), velocity_reference_.y()));
        const double ref_z = std::atan2(velocity_reference_.x(), velocity_reference_.y());
        double diff_v = 0.0, diff_z = 0.0;
        if (have_previous_debug_los_) {
            diff_v = los_v - previous_debug_los_v_;
            diff_z = svpn_ttc::wrapAngle(los_z - previous_debug_los_z_);
        }
        previous_debug_los_v_ = los_v; previous_debug_los_z_ = los_z;
        have_previous_debug_los_ = true;
        DataMsg msg{};
        msg.d_v_angle_v = static_cast<float>(ref_v);
        msg.d_v_angle_z = static_cast<float>(ref_z);
        msg.v_angle_v = static_cast<float>(std::atan2(vel.z(), std::hypot(vel.x(), vel.y())));
        msg.v_angle_z = static_cast<float>(std::atan2(vel.x(), vel.y()));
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
        msg.vel_total = static_cast<float>(vel.norm());
        msg.vel_normal = static_cast<float>((velocity_reference_ -
            velocity_reference_.dot(los) * los).norm());
        legacy_data_pub_->publish(msg);
    }

    void publishSVPNDebug()
    {
        std_msgs::msg::Float64MultiArray msg;
        // Stable field order documented in README.md.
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
            last_output_.bbox_truncated ? 1.0 : 0.0
        };
        debug_pub_->publish(msg);
    }

    // ROS interfaces and state.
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

    svpn_ttc::CameraModel camera_;
    svpn_ttc::Config guidance_config_;
    std::unique_ptr<svpn_ttc::Controller> controller_;
    svpn_ttc::GuidanceOutput last_output_{};
    svpn_ttc::BoxMeasurement detection_{};
    svpn_ttc_ros::SetpointLimits setpoint_limits_{};
    svpn_ttc_ros::SetpointLimiter setpoint_limiter_{};
    Eigen::Matrix3d body_to_ned_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d velocity_reference_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d last_published_velocity_ = Eigen::Vector3d::Zero();

    State state_{State::TAKE_OFF};
    bool have_portrait_camera_info_{false};
    uint32_t portrait_width_{0}, portrait_height_{0};
    std::array<double, 9> portrait_k_{};
    bool detect_uses_portrait_camera_{false};
    bool detect_fresh_{false};
    bool attitude_ready_{false};
    bool guidance_initialized_{false};
    bool velocity_setpoint_initialized_{false};
    bool offboard_active_{false};
    bool hover_thrust_ok_{false};
    double hover_thrust_{0.5};
    int detect_x_{0}, detect_y_{0}, detect_w_{-1}, detect_h_{0};
    int lost_frames_{0}, coast_threshold_{30}, lost_threshold_{90}, takeoff_counter_{0};
    int64_t last_detect_stamp_ns_{-1};
    int total_detection_results_{0}, lost_detection_results_{0};
    double roll_{0.0}, pitch_{0.0}, yaw_{0.0};
    float vx_{0.0f}, vy_{0.0f}, vz_{0.0f}, local_z_{0.0f};
    double standby_altitude_{-6.0}, detection_timeout_s_{0.5}, hit_radius_{0.8};
    double max_speed_{3.0}, yaw_track_gain_{1.2}, yaw_rate_reference_{0.0};
    double last_guidance_timestamp_{std::numeric_limits<double>::quiet_NaN()};
    double last_published_yaw_rate_{0.0};
    std::chrono::steady_clock::time_point last_detection_wall_, last_setpoint_wall_;

    // GPS-only statistics; never passed into Controller::update().
    GeographicLib::LocalCartesian stats_local_cartesian_;
    bool stats_origin_initialized_{false}, target_position_ok_{false};
    Eigen::Vector3d self_position_stats_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d target_position_stats_ = Eigen::Vector3d::Zero();
    bool statistics_started_{false}, hit_recorded_{false};
    double current_distance_{-1.0}, min_distance_{1e9}, hit_time_s_{-1.0};
    bool record_csv_{false};
    std::string csv_path_;
    std::ofstream csv_;
    bool have_previous_debug_los_{false};
    double previous_debug_los_v_{0.0}, previous_debug_los_z_{0.0};
    double active_cx_{960.0}, active_cy_{540.0};
};

int main(int argc, char **argv)
{
    setvbuf(stdout, nullptr, _IONBF, BUFSIZ);
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<VisionSVPNTTC>());
    rclcpp::shutdown();
    return 0;
}
