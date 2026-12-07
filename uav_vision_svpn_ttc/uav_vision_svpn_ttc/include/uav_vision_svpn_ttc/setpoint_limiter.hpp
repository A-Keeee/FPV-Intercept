#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace svpn_ttc_ros {

struct SetpointLimits {
    double speed{3.0};
    double vertical_speed{1.0};
    double accel_xy{4.5};
    double accel_z{2.0};
    double yaw_rate{0.8};
    double yaw_accel{1.0};

    void validate() const
    {
        for (double v : {speed, vertical_speed, accel_xy, accel_z, yaw_rate, yaw_accel})
            if (!std::isfinite(v) || v <= 0.0)
                throw std::invalid_argument("Setpoint limits must be finite and positive");
    }
};

class SetpointLimiter {
public:
    void reset(const Eigen::Vector3d &velocity, double yaw_rate = 0.0)
    {
        velocity_ = velocity.allFinite() ? velocity : Eigen::Vector3d::Zero();
        yaw_rate_ = std::isfinite(yaw_rate) ? yaw_rate : 0.0;
    }

    void update(Eigen::Vector3d target, double yaw_target, double dt,
                const SetpointLimits &limits)
    {
        if (!target.allFinite()) target.setZero();
        if (!std::isfinite(yaw_target)) yaw_target = 0.0;
        target.z() = std::clamp(target.z(), -limits.vertical_speed, limits.vertical_speed);
        if (target.norm() > limits.speed) target *= limits.speed / target.norm();
        yaw_target = std::clamp(yaw_target, -limits.yaw_rate, limits.yaw_rate);
        dt = std::isfinite(dt) ? std::clamp(dt, 0.0, 0.05) : 0.0;
        const Eigen::Vector3d delta = target - velocity_;
        double fraction = 1.0;
        const double horizontal = delta.head<2>().norm();
        if (horizontal > 0.0) fraction = std::min(fraction, limits.accel_xy * dt / horizontal);
        if (std::abs(delta.z()) > 0.0)
            fraction = std::min(fraction, limits.accel_z * dt / std::abs(delta.z()));
        velocity_ += std::clamp(fraction, 0.0, 1.0) * delta;
        yaw_rate_ += std::clamp(yaw_target - yaw_rate_,
                                -limits.yaw_accel * dt, limits.yaw_accel * dt);
    }

    const Eigen::Vector3d &velocity() const { return velocity_; }
    double yawRate() const { return yaw_rate_; }

private:
    Eigen::Vector3d velocity_ = Eigen::Vector3d::Zero();
    double yaw_rate_{0.0};
};

}  // namespace svpn_ttc_ros
