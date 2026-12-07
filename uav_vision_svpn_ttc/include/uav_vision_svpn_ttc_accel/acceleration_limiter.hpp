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
    double yaw_rate{0.8};
    double yaw_accel{1.0};

    void validate() const
    {
        for (double v : {total, xy, z, jerk, yaw_rate, yaw_accel}) {
            if (!std::isfinite(v) || v <= 0.0) {
                throw std::invalid_argument("Acceleration/yaw limits must be finite and positive");
            }
        }
    }
};

class AccelerationLimiter {
public:
    void reset(const Eigen::Vector3d &acceleration = Eigen::Vector3d::Zero(),
               double yaw_rate = 0.0)
    {
        acceleration_ = acceleration.allFinite() ? acceleration : Eigen::Vector3d::Zero();
        yaw_rate_ = std::isfinite(yaw_rate) ? yaw_rate : 0.0;
    }

    void update(Eigen::Vector3d target, double yaw_target, double dt,
                const AccelerationLimits &limits)
    {
        if (!target.allFinite()) target.setZero();
        if (!std::isfinite(yaw_target)) yaw_target = 0.0;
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

        yaw_target = std::clamp(yaw_target, -limits.yaw_rate, limits.yaw_rate);
        yaw_rate_ += std::clamp(yaw_target - yaw_rate_,
                                -limits.yaw_accel * dt, limits.yaw_accel * dt);
    }

    const Eigen::Vector3d &acceleration() const { return acceleration_; }
    double yawRate() const { return yaw_rate_; }

private:
    Eigen::Vector3d acceleration_ = Eigen::Vector3d::Zero();
    double yaw_rate_{0.0};
};

}  // namespace svpn_ttc_accel_ros
