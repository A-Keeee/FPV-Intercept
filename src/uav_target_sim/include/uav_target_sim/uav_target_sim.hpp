//
// Created by verse on 24-10-16.
//

#ifndef UAV_TARGET_SIM_H
#define UAV_TARGET_SIM_H

#pragma once

#include <rclcpp/rclcpp.hpp>
#include <stdint.h>
#include <cmath>
#include <random>

#include <px4_msgs/msg/offboard_control_mode.hpp>
#include <px4_msgs/msg/trajectory_setpoint.hpp>
#include <px4_msgs/msg/vehicle_command.hpp>
#include <px4_msgs/msg/sensor_gps.hpp>
#include <px4_msgs/msg/vehicle_rates_setpoint.hpp>
#include <px4_msgs/msg/vehicle_control_mode.hpp>
#include <GeographicLib/LocalCartesian.hpp>

#include <chrono>
#include <iostream>

using namespace std::chrono;
using namespace std::chrono_literals;
using namespace px4_msgs::msg;
using namespace GeographicLib;

enum class MotionMode {
    HOVER,          // 定点悬停
    SPIN,           // 定点偏航自旋
    CIRCLE,         // 匀速圆周运动
    SINUSOIDAL,     // 正弦机动 (周期性规避)
    RANDOM_WALK,    // 随机游走 (无规律逃逸)
};

class UavTargetControl : public rclcpp::Node
{
public:
    UavTargetControl();

    void arm();
    void disarm();

private:
    rclcpp::TimerBase::SharedPtr timer_;

    rclcpp::Publisher<OffboardControlMode>::SharedPtr offboard_control_mode_publisher_;
    rclcpp::Publisher<TrajectorySetpoint>::SharedPtr trajectory_setpoint_publisher_;
    rclcpp::Publisher<VehicleCommand>::SharedPtr vehicle_command_publisher_;

    rclcpp::Subscription<VehicleRatesSetpoint>::SharedPtr vehicle_rates_setpoint_subscription_;
    rclcpp::Subscription<SensorGps>::SharedPtr global_position_sub_;

    std::vector<double> enu_xyz = {0, 0, 0};
    std::vector<double> init_enu_xyz = {0, 0, 0};

    MotionMode motion_mode_ = MotionMode::CIRCLE;

    // ---- 圆周运动参数 ----
    float radius_ = 5.0f;
    float angular_speed_ = 0.5f;    // rad/s (clamped by max_speed)
    float theta_ = 0.0f;

    // ---- 通用运动状态 ----
    float pos_x_ = 5.0f;
    float pos_y_ = 0.0f;
    float pos_z_ = -5.0f;
    float vel_x_ = 0.0f;
    float vel_y_ = 0.0f;
    float yaw_ = 0.0f;
    float yaw_rate_ = 0.05f;       // 自旋角速度 (rad/s)
    float sim_time_ = 0.0f;
    float motion_start_delay_ = 0.0f;  // Hold at the start point before moving (s).
    float motion_elapsed_s_ = 0.0f;
    static constexpr float dt_ = 0.1f;

    // ---- 活动范围约束 ----
    float max_range_ = 10.0f;       // 最大活动半径 (m), 可通过参数调节
    float boundary_center_x_ = 0.0f;
    float boundary_center_y_ = 0.0f;

    // ---- 正弦机动: a_T = A*sin(ωt) ----
    float sin_amplitude_ = 0.5f;   // A = 0.5 m/s²
    float sin_omega_ = 0.5f;       // ω = 0.5 rad/s
    float base_speed_ = 1.0f;      // 前向基础速度 m/s

    // ---- 随机游走: v_T(t+Δt) = v_T(t) + N(0, σ_v) ----
    float sigma_v_ = 0.2f;
    // Target maximum flight speed (m/s). V5.2 high-speed requirement: 8 m/s.
    // Enforced for every motion mode (circle / sinusoidal / random walk).
    float max_speed_ = 8.0f;
    std::mt19937 rng_{std::random_device{}()};
    std::normal_distribution<float> normal_dist_{0.0f, 1.0f};

    std::atomic<uint64_t> timestamp_;
    uint64_t offboard_setpoint_counter_;

    void publish_offboard_control_mode();
    void publish_trajectory_setpoint(float x, float y, float z,
                                     float yaw = 0.0f, float yaw_rate = 0.0f);
    void execute_motion();
    void spin_in_place();
    void move_in_circle();
    void move_sinusoidal();
    void move_random_walk();
    void apply_boundary();
    void limit_horizontal_speed();

    void publish_vehicle_command(uint16_t command, float param1 = 0.0, float param2 = 0.0);
    void global_position_callback(const SensorGps::SharedPtr msg);
};

#endif //UAV_TARGET_SIM_H
