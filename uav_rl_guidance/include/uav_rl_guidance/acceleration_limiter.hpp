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

    void validate() const
    {
        for (double v : {total, xy, z, jerk, yaw_ref_slew_rate, yaw_filter_tau_s}) {
            if (!std::isfinite(v) || v <= 0.0) {
                throw std::invalid_argument("Acceleration/yaw-reference limits must be finite and positive");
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
                double current_yaw, double dt, const AccelerationLimits &limits)
    {
        if (!target.allFinite()) target.setZero();
        if (!std::isfinite(yaw_reference_target)) yaw_reference_target = current_yaw;
        target.z() = std::clamp(target.z(), -limits.z, limits.z);
        const double xy_norm = target.head<2>().norm();
        if (xy_norm > limits.xy) target.head<2>() *= limits.xy / xy_norm;
        const double total_norm = target.norm();
        if (total_norm > limits.total) target *= limits.total / total_norm;

        dt = std::isfinite(dt) ? std::clamp(dt, 0.0, 0.05) : 0.0;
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
