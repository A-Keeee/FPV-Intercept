#include "uav_target_sim.hpp"

#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/vehicle_control_mode.hpp>
#include <GeographicLib/LocalCartesian.hpp>
#include "px4_msgs/msg/vehicle_rates_setpoint.hpp"

#include <rclcpp/rclcpp.hpp>
#include <stdint.h>

#include <chrono>
#include <iostream>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <px4_msgs/msg/sensor_gps.hpp>

using namespace std::chrono;
using namespace std::chrono_literals;
using namespace px4_msgs::msg;


UavTargetControl::UavTargetControl() : Node("uav_target_sim")
{
    // --- 参数声明与解析 ---
    this->declare_parameter<std::string>("motion_mode", "circle");
    this->declare_parameter<double>("max_range", 10.0);
    this->declare_parameter<double>("takeoff_height", 5.0);
    this->declare_parameter<double>("hover_x", 0.0);
    this->declare_parameter<double>("hover_y", 0.0);
    this->declare_parameter<double>("start_x", 5.0);
    this->declare_parameter<double>("start_y", 0.0);
    this->declare_parameter<double>("yaw_rate", 0.05);
    this->declare_parameter<double>("max_speed", 8.0);
    this->declare_parameter<double>("sigma_v", 0.2);
    this->declare_parameter<double>("circle_radius", 5.0);
    this->declare_parameter<double>("circle_angular_speed", 0.5);
    this->declare_parameter<double>("sin_base_speed", 1.0);
    this->declare_parameter<double>("sin_amplitude", 0.5);
    this->declare_parameter<double>("sin_omega", 0.5);
    this->declare_parameter<double>("motion_start_delay", 0.0);

    std::string mode_str = this->get_parameter("motion_mode").as_string();
    max_range_ = static_cast<float>(this->get_parameter("max_range").as_double());
    const float max_speed = static_cast<float>(this->get_parameter("max_speed").as_double());
    const float sigma_v = static_cast<float>(this->get_parameter("sigma_v").as_double());
    const float circle_radius = static_cast<float>(this->get_parameter("circle_radius").as_double());
    const float circle_angular_speed =
        static_cast<float>(this->get_parameter("circle_angular_speed").as_double());
    const float sin_base_speed = static_cast<float>(this->get_parameter("sin_base_speed").as_double());
    const float sin_amplitude = static_cast<float>(this->get_parameter("sin_amplitude").as_double());
    const float sin_omega = static_cast<float>(this->get_parameter("sin_omega").as_double());
    const float motion_start_delay =
        static_cast<float>(this->get_parameter("motion_start_delay").as_double());
    if (!std::isfinite(max_speed) || max_speed <= 0.0f ||
        !std::isfinite(sigma_v) || sigma_v < 0.0f ||
        !std::isfinite(circle_radius) || circle_radius <= 0.0f ||
        !std::isfinite(circle_angular_speed) || circle_angular_speed == 0.0f ||
        !std::isfinite(sin_base_speed) || sin_base_speed < 0.0f ||
        !std::isfinite(sin_amplitude) || sin_amplitude < 0.0f ||
        !std::isfinite(sin_omega) || sin_omega <= 0.0f ||
        !std::isfinite(motion_start_delay) || motion_start_delay < 0.0f) {
        throw std::invalid_argument(
            "max_speed must be positive; sigma_v/sin_base_speed/sin_amplitude non-negative; "
            "circle_radius/sin_omega positive; circle_angular_speed non-zero; "
            "motion_start_delay non-negative");
    }

    if (mode_str == "hover")            motion_mode_ = MotionMode::HOVER;
    else if (mode_str == "spin")        motion_mode_ = MotionMode::SPIN;
    else if (mode_str == "circle")     motion_mode_ = MotionMode::CIRCLE;
    else if (mode_str == "sinusoidal")  motion_mode_ = MotionMode::SINUSOIDAL;
    else if (mode_str == "random_walk") motion_mode_ = MotionMode::RANDOM_WALK;
    else {
        RCLCPP_WARN(this->get_logger(),
            "Unknown motion_mode '%s', defaulting to 'circle'", mode_str.c_str());
        motion_mode_ = MotionMode::CIRCLE;
        mode_str = "circle";
    }

    const float takeoff_height = static_cast<float>(
        this->get_parameter("takeoff_height").as_double());
    const float hover_x = static_cast<float>(this->get_parameter("hover_x").as_double());
    const float hover_y = static_cast<float>(this->get_parameter("hover_y").as_double());
    const float start_x = static_cast<float>(this->get_parameter("start_x").as_double());
    const float start_y = static_cast<float>(this->get_parameter("start_y").as_double());
    yaw_rate_ = static_cast<float>(this->get_parameter("yaw_rate").as_double());
    if (!std::isfinite(takeoff_height) || takeoff_height <= 0.0f ||
        !std::isfinite(hover_x) || !std::isfinite(hover_y) ||
        !std::isfinite(start_x) || !std::isfinite(start_y) || !std::isfinite(yaw_rate_)) {
        throw std::invalid_argument(
            "takeoff_height must be positive and finite; hover_x, hover_y, start_x, start_y and yaw_rate must be finite");
    }

    RCLCPP_INFO(this->get_logger(), "=== Motion mode: %s | max_range: %.1fm ===",
        mode_str.c_str(), max_range_);
    RCLCPP_INFO(this->get_logger(),
        "=== Target limits: max_speed=%.2f m/s | sigma_v=%.2f | circle R=%.2f omega=%.2f | "
        "sin v0=%.2f A=%.2f omega=%.2f | motion_start_delay=%.1fs ===",
        max_speed, sigma_v, circle_radius, circle_angular_speed,
        sin_base_speed, sin_amplitude, sin_omega, motion_start_delay);

    // --- 发布者配置 ---
    offboard_control_mode_publisher_ =
        this->create_publisher<OffboardControlMode>("/px4_2/fmu/in/offboard_control_mode", 10);
    trajectory_setpoint_publisher_ =
        this->create_publisher<TrajectorySetpoint>("/px4_2/fmu/in/trajectory_setpoint", 10);
    vehicle_command_publisher_ =
        this->create_publisher<VehicleCommand>("/px4_2/fmu/in/vehicle_command", 10);

    // --- 订阅者配置 ---
    rmw_qos_profile_t qos_profile = rmw_qos_profile_sensor_data;
    auto qos = rclcpp::QoS(rclcpp::QoSInitialization(qos_profile.history, 5), qos_profile);

    vehicle_rates_setpoint_subscription_ = this->create_subscription<VehicleRatesSetpoint>(
        "/px4_2/fmu/out/vehicle_rates_setpoint", qos,
        [this](const VehicleRatesSetpoint::SharedPtr msg) { (void)msg; });

    global_position_sub_ = this->create_subscription<SensorGps>(
        "/px4_2/fmu/out/vehicle_gps_position", qos,
        std::bind(&UavTargetControl::global_position_callback, this, std::placeholders::_1));

    // --- 状态变量初始化 ---
    offboard_setpoint_counter_ = 0;
    theta_ = 0.0f;
    max_speed_ = max_speed;
    sigma_v_ = sigma_v;
    radius_ = circle_radius;
    angular_speed_ = circle_angular_speed;
    // Enforce the target maximum flight speed on the kinematic circle mode.
    if (std::fabs(angular_speed_) * radius_ > max_speed_) {
        angular_speed_ = std::copysign(max_speed_ / radius_, angular_speed_);
    }
    sin_amplitude_ = sin_amplitude;
    sin_omega_ = sin_omega;
    base_speed_ = std::min(sin_base_speed, max_speed_);
    motion_start_delay_ = motion_start_delay;
    motion_elapsed_s_ = 0.0f;

    pos_x_ = start_x;
    pos_y_ = start_y;
    pos_z_ = -takeoff_height;  // PX4 NED 坐标：向上为负
    vel_x_ = 0.0f;
    vel_y_ = 0.0f;
    sim_time_ = 0.0f;

    if (motion_mode_ == MotionMode::HOVER || motion_mode_ == MotionMode::SPIN) {
        pos_x_ = hover_x;
        pos_y_ = hover_y;
    }

    if (motion_mode_ == MotionMode::SINUSOIDAL) {
        vel_x_ = base_speed_;
    }

    // --- 定时器 ---
    timer_ = this->create_wall_timer(100ms, [this]() {
        publish_offboard_control_mode();

        if (offboard_setpoint_counter_ < 15) {
            publish_trajectory_setpoint(pos_x_, pos_y_, pos_z_);
            offboard_setpoint_counter_++;
        }
        else if (offboard_setpoint_counter_ == 15) {
            RCLCPP_INFO(this->get_logger(), "Switching to Offboard and Arming...");
            this->publish_vehicle_command(VehicleCommand::VEHICLE_CMD_DO_SET_MODE, 1, 6);
            this->arm();
            offboard_setpoint_counter_++;
        }
        else {
            if (motion_elapsed_s_ < motion_start_delay_) {
                motion_elapsed_s_ += dt_;
                publish_trajectory_setpoint(pos_x_, pos_y_, pos_z_);
            } else {
                execute_motion();
            }
        }
    });
}

void UavTargetControl::arm() {
    publish_vehicle_command(VehicleCommand::VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0);
    RCLCPP_INFO(this->get_logger(), "Arm command sent");
}

void UavTargetControl::publish_offboard_control_mode() {
    OffboardControlMode msg{};
    msg.position = true;
    msg.velocity = false;
    msg.acceleration = false;
    msg.attitude = false;
    msg.body_rate = false;
    msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
    offboard_control_mode_publisher_->publish(msg);
}

void UavTargetControl::publish_trajectory_setpoint(float x, float y, float z,
                                                 float yaw, float yaw_rate) {
    TrajectorySetpoint msg{};
    msg.position = {x, y, z};
    msg.yaw = yaw;
    msg.yawspeed = yaw_rate;
    msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
    trajectory_setpoint_publisher_->publish(msg);
}

// ============================================================
//  边界约束：超出 max_range_ 时施加回复力
//  目标靠近边界会被平滑拉回，保证不飞出拦截机视野
// ============================================================
void UavTargetControl::apply_boundary() {
    float dx = pos_x_ - boundary_center_x_;
    float dy = pos_y_ - boundary_center_y_;
    float dist = std::sqrt(dx * dx + dy * dy);

    if (dist > max_range_ * 0.8f && dist > 0.01f) {
        // 从80%处开始施加渐进回复力
        float overshoot = (dist - max_range_ * 0.8f) / (max_range_ * 0.2f);
        float restore = 3.0f * overshoot * overshoot;
        float nx = dx / dist;
        float ny = dy / dist;
        vel_x_ -= restore * nx * dt_;
        vel_y_ -= restore * ny * dt_;
    }
}

// ============================================================
//  目标机最大速度限制（所有带速度的运动模式共用）
// ============================================================
void UavTargetControl::limit_horizontal_speed() {
    const float speed = std::sqrt(vel_x_ * vel_x_ + vel_y_ * vel_y_);
    if (speed > max_speed_ && speed > 1e-6f) {
        vel_x_ *= max_speed_ / speed;
        vel_y_ *= max_speed_ / speed;
    }
}

// ============================================================
//  运动模式调度
// ============================================================
void UavTargetControl::execute_motion() {
    switch (motion_mode_) {
        case MotionMode::HOVER:
            publish_trajectory_setpoint(pos_x_, pos_y_, pos_z_);
            break;
        case MotionMode::SPIN:         spin_in_place();    break;
        case MotionMode::CIRCLE:       move_in_circle();    break;
        case MotionMode::SINUSOIDAL:   move_sinusoidal();   break;
        case MotionMode::RANDOM_WALK:  move_random_walk();  break;
    }
}

// 固定位置，仅改变偏航角；yaw_rate 的正负控制自旋方向。
void UavTargetControl::spin_in_place() {
    yaw_ = std::remainder(yaw_ + yaw_rate_ * dt_, 2.0f * static_cast<float>(M_PI));
    publish_trajectory_setpoint(pos_x_, pos_y_, pos_z_, yaw_, yaw_rate_);
}

// ============================================================
//  1. 匀速圆周运动 (原有, 天然有界无需约束)
// ============================================================
void UavTargetControl::move_in_circle() {
    // angular_speed_ is in rad/s; the timer runs at 10 Hz (dt_=0.1 s).
    theta_ += angular_speed_ * dt_;
    if (theta_ > 2 * M_PI) theta_ -= 2 * M_PI;

    float x = radius_ * std::cos(theta_);
    float y = radius_ * std::sin(theta_);

    TrajectorySetpoint msg{};
    msg.position = {x, y, pos_z_};
    msg.yaw = theta_;
    msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
    trajectory_setpoint_publisher_->publish(msg);
}

// ============================================================
//  2. 正弦机动: a_T = A*sin(ωt), A=0.5m/s², ω=0.5rad/s
//     前向匀速 + 侧向正弦加速度 + 边界约束
// ============================================================
void UavTargetControl::move_sinusoidal() {
    sim_time_ += dt_;

    float a_y = sin_amplitude_ * std::sin(sin_omega_ * sim_time_);
    vel_y_ += a_y * dt_;

    apply_boundary();
    limit_horizontal_speed();

    pos_x_ += vel_x_ * dt_;
    pos_y_ += vel_y_ * dt_;

    TrajectorySetpoint msg{};
    msg.position = {pos_x_, pos_y_, pos_z_};
    msg.yaw = std::atan2(vel_y_, vel_x_);
    msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
    trajectory_setpoint_publisher_->publish(msg);
}

// ============================================================
//  3. 随机游走: v_T(t+Δt) = v_T(t) + N(0, σ_v), σ_v=0.2m/s
//     无规律逃逸 + 边界约束
// ============================================================
void UavTargetControl::move_random_walk() {
    vel_x_ += sigma_v_ * normal_dist_(rng_);
    vel_y_ += sigma_v_ * normal_dist_(rng_);

    float speed = std::sqrt(vel_x_ * vel_x_ + vel_y_ * vel_y_);
    if (speed > max_speed_) {
        vel_x_ *= max_speed_ / speed;
        vel_y_ *= max_speed_ / speed;
    }

    apply_boundary();
    limit_horizontal_speed();

    pos_x_ += vel_x_ * dt_;
    pos_y_ += vel_y_ * dt_;

    TrajectorySetpoint msg{};
    msg.position = {pos_x_, pos_y_, pos_z_};
    msg.yaw = std::atan2(vel_y_, vel_x_);
    msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
    trajectory_setpoint_publisher_->publish(msg);
}

// ============================================================
//  Vehicle command & GPS callback
// ============================================================
void UavTargetControl::publish_vehicle_command(uint16_t command, float param1, float param2)
{
    VehicleCommand msg{};
    msg.param1 = param1;
    msg.param2 = param2;
    msg.command = command;
    msg.target_system = 3;
    msg.target_component = 1;
    msg.source_system = 1;
    msg.source_component = 1;
    msg.from_external = true;
    msg.timestamp = this->get_clock()->now().nanoseconds() / 1000;
    vehicle_command_publisher_->publish(msg);
}

void UavTargetControl::global_position_callback(const px4_msgs::msg::SensorGps::SharedPtr msg)
{
    (void)msg;
    if (!msg) {
        RCLCPP_WARN(this->get_logger(), "Received null GPS message");
        return;
    }
}
