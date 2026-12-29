#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace svpn_ttc_accel_ros {

struct AccelerationLimits {
    double total{6.0};
    double xy{4.5};
    double z{2.0};
    double jerk{25.0};
    double yaw_ref_slew_rate{0.8};          // Maximum yaw-reference slew rate (rad/s).
    double yaw_filter_tau_s{0.12}; // First-order yaw-reference low-pass time constant.
    // Interceptor maximum flight speed. PX4 offboard acceleration mode does
    // not enforce MPC_XY_VEL_MAX (velocity setpoints are NaN), so the
    // deployment nodes enforce the speed envelope on the acceleration command.
    double max_speed_mps{15.0};
    double speed_limit_gain{2.0};   // Overspeed braking gain (1/s).

    void validate() const
    {
        for (double v : {total, xy, z, jerk, yaw_ref_slew_rate, yaw_filter_tau_s,
                         max_speed_mps, speed_limit_gain}) {
            if (!std::isfinite(v) || v <= 0.0) {
                throw std::invalid_argument(
                    "Acceleration/yaw-reference/speed limits must be finite and positive");
            }
        }
    }
};

inline double wrapAngle(double angle)
{
    return std::remainder(angle, 2.0 * 3.14159265358979323846);
}

class AccelerationLimiter {
public:
    void reset(const Eigen::Vector3d &acceleration = Eigen::Vector3d::Zero())
    {
        acceleration_ = acceleration.allFinite() ? acceleration : Eigen::Vector3d::Zero();
        yaw_reference_ = 0.0;
        yaw_initialized_ = false;
    }

    void update(Eigen::Vector3d target, double yaw_reference_target,
                double current_yaw, double dt, const AccelerationLimits &limits,
                const Eigen::Vector3d &velocity_ned = Eigen::Vector3d::Zero())
    {
        if (!target.allFinite()) target.setZero();
        if (!std::isfinite(yaw_reference_target)) yaw_reference_target = current_yaw;
        target.z() = std::clamp(target.z(), -limits.z, limits.z);
        const double xy_norm = target.head<2>().norm();
        if (xy_norm > limits.xy) target.head<2>() *= limits.xy / xy_norm;
        const double total_norm = target.norm();
        if (total_norm > limits.total) target *= limits.total / total_norm;

        dt = std::isfinite(dt) ? std::clamp(dt, 0.0, 0.05) : 0.0;
        // Enforce the interceptor maximum flight speed at the acceleration
        // command level. With finite-difference prediction over one control
        // tick, positive along-velocity acceleration is clipped so that the
        // predicted speed does not exceed max_speed_mps; when already at or
        // above the envelope, only braking/holding along-track acceleration
        // is allowed. Lateral acceleration is left free (subject to the
        // acceleration caps below).
        if (dt > 0.0 && limits.max_speed_mps > 0.0 && velocity_ned.allFinite()) {
            const double speed = velocity_ned.norm();
            if (speed > 1e-6) {
                const Eigen::Vector3d dir = velocity_ned / speed;
                const double a_parallel = target.dot(dir);
                double allowed_parallel = a_parallel;
                if (speed >= limits.max_speed_mps) {
                    const double brake =
                        -limits.speed_limit_gain * (speed - limits.max_speed_mps);
                    allowed_parallel = std::min(a_parallel, brake);
                } else {
                    const double remaining = (limits.max_speed_mps - speed) / dt;
                    allowed_parallel = std::min(a_parallel, remaining);
                }
                if (allowed_parallel < a_parallel) {
                    target += (allowed_parallel - a_parallel) * dir;
                }
                target.z() = std::clamp(target.z(), -limits.z, limits.z);
                const double xy_after = target.head<2>().norm();
                if (xy_after > limits.xy) target.head<2>() *= limits.xy / xy_after;
                const double total_after = target.norm();
                if (total_after > limits.total) target *= limits.total / total_after;
            }
        }
        Eigen::Vector3d delta = target - acceleration_;
        const double max_delta = limits.jerk * dt;
        const double delta_norm = delta.norm();
        if (delta_norm > max_delta && delta_norm > 1e-12) delta *= max_delta / delta_norm;
        acceleration_ += delta;

        if (!yaw_initialized_) {
            yaw_reference_ = std::isfinite(current_yaw) ? current_yaw : 0.0;
            yaw_initialized_ = true;
        }
        const double error = wrapAngle(yaw_reference_target - yaw_reference_);
        const double alpha = dt / (limits.yaw_filter_tau_s + dt);
        const double filtered_step = alpha * error;
        const double max_step = limits.yaw_ref_slew_rate * dt;
        yaw_reference_ = wrapAngle(
            yaw_reference_ + std::clamp(filtered_step, -max_step, max_step));
    }

    const Eigen::Vector3d &acceleration() const { return acceleration_; }
    double yawReference() const { return yaw_reference_; }

private:
    Eigen::Vector3d acceleration_ = Eigen::Vector3d::Zero();
    double yaw_reference_{0.0};
    bool yaw_initialized_{false};
};

}  // namespace svpn_ttc_accel_ros
