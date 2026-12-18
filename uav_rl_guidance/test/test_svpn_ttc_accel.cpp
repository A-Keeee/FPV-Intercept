#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <cmath>

#include "uav_rl_guidance/svpn_ttc_controller.hpp"
#include "uav_rl_guidance/acceleration_limiter.hpp"

using namespace svpn_ttc_accel;

namespace {
CameraModel testCamera()
{
    return CameraModel{};  // V4 roc_fpv 1080x1440 portrait calibration.
}

Config testConfig()
{
    Config c;
    c.los_filter_tau_s = 0.001;
    c.scale_window_s = 0.6;
    c.scale_min_samples = 5;
    c.validate();
    return c;
}
}  // namespace

TEST(CameraFrame, PortraitClockwiseRotationMapsIntoBodyFRD)
{
    const CameraModel camera = testCamera();
    EXPECT_DOUBLE_EQ(camera.width, 1080.0);
    EXPECT_DOUBLE_EQ(camera.height, 1440.0);
    EXPECT_NEAR(camera.fx, 1739.13043, 1e-6);
    EXPECT_NEAR(camera.fy, 1739.13043, 1e-6);
    EXPECT_DOUBLE_EQ(camera.cx, 539.5);
    EXPECT_DOUBLE_EQ(camera.cy, 719.5);
    const Eigen::Matrix3d r = cameraToBody();
    EXPECT_TRUE(r.allFinite());
    EXPECT_NEAR(r.determinant(), 1.0, 1e-12);
    // Upright portrait optical frame: image right is body right, image down is
    // body down, optical forward is body forward.
    EXPECT_TRUE((r * Eigen::Vector3d::UnitX()).isApprox(Eigen::Vector3d(0.0, 1.0, 0.0), 1e-12));
    EXPECT_TRUE((r * Eigen::Vector3d::UnitY()).isApprox(Eigen::Vector3d(0.0, 0.0, 1.0), 1e-12));
    EXPECT_TRUE((r * Eigen::Vector3d::UnitZ()).isApprox(Eigen::Vector3d(1.0, 0.0, 0.0), 1e-12));
}

TEST(SphericalObserver, EstimatesTangentAngularVelocityWithCorrectSign)
{
    SphericalBearingObserver observer(0.001, 0.5);
    const double rate = 0.4, dt = 0.05;
    observer.update(Eigen::Vector3d(1.0, 0.0, 0.0), 0.0);
    const Eigen::Vector3d n1(std::cos(rate * dt), std::sin(rate * dt), 0.0);
    const Eigen::Vector3d omega = observer.update(n1, dt);
    EXPECT_GT(omega.z(), 0.0);
    EXPECT_NEAR(omega.z(), rate, 0.02);
    EXPECT_NEAR(omega.dot(n1), 0.0, 1e-8);
}

TEST(SphericalObserver, ResetsAfterLargeTimestampGap)
{
    SphericalBearingObserver observer(0.05, 0.2);
    observer.update(Eigen::Vector3d(1.0, 0.0, 0.0), 0.0);
    observer.update(Eigen::Vector3d(0.99, 0.1, 0.0), 0.05);
    const Eigen::Vector3d omega = observer.update(Eigen::Vector3d(0.0, 1.0, 0.0), 1.0);
    EXPECT_NEAR(omega.norm(), 0.0, 1e-12);
}

TEST(OpticalTTC, EstimatesInverseLogScaleExpansion)
{
    OpticalTTCObserver observer(testCamera(), testConfig());
    TTCEstimate result;
    for (int k = 0; k < 20; ++k) {
        const double t = k / 30.0;
        BoxMeasurement box;
        box.timestamp = t;
        box.width = 40.0 * std::exp(0.5 * t);
        box.height = 20.0 * std::exp(0.5 * t);
        box.valid = true;
        result = observer.update(box, t);
    }
    ASSERT_TRUE(result.valid);
    EXPECT_NEAR(result.ttc_s, 2.0, 0.03);
}

TEST(OpticalTTC, NonExpandingBoxHasNoPositiveTTC)
{
    OpticalTTCObserver observer(testCamera(), testConfig());
    TTCEstimate result;
    for (int k = 0; k < 12; ++k) {
        BoxMeasurement box;
        box.timestamp = k / 30.0;
        box.width = 30.0; box.height = 15.0;
        box.valid = true;
        result = observer.update(box, box.timestamp);
    }
    EXPECT_FALSE(result.valid);
    EXPECT_TRUE(std::isinf(result.ttc_s));
}

TEST(BoxFOV, CentredOversizedBoxIsInfeasible)
{
    BoxFOVPredictor predictor(testCamera(), testConfig());
    TTCEstimate scale;
    scale.confidence = 1.0;
    BoxMeasurement box;
    box.timestamp = 0.0; box.width = 1900.0; box.height = 200.0;
    box.valid = true;
    const FOVEstimate fov = predictor.update(Eigen::Vector3d(0.0, 0.0, 1.0), box, scale);
    EXPECT_LT(fov.margin_x_rad, 0.0);
    EXPECT_TRUE(fov.infeasible);
}

TEST(Controller, AccelerationIsFiniteAndBounded)
{
    Controller controller(testCamera(), testConfig());
    GuidanceOutput out;
    for (int k = 0; k < 12; ++k) {
        const double t = k / 30.0;
        BoxMeasurement box;
        box.timestamp = t; box.width = 40.0 + 0.5 * k; box.height = 20.0 + 0.25 * k;
        box.valid = true;
        out = controller.update(Eigen::Vector3d(0.1, 0.0, 1.0), box,
                                Eigen::Matrix3d::Identity(), t);
    }
    EXPECT_TRUE(out.acceleration_ned.allFinite());
    EXPECT_LE(out.acceleration_ned.norm(), testConfig().max_total_acceleration_mps2 + 1e-9);
}

TEST(AccelerationLimiter, AppliesJerkLimitAndAccelerationSaturation)
{
    svpn_ttc_accel_ros::AccelerationLimiter limiter;
    svpn_ttc_accel_ros::AccelerationLimits limits;
    limits.jerk = 10.0;
    limits.total = 3.0;
    limits.xy = 2.0;
    limits.z = 1.0;
    limits.validate();
    limiter.reset();
    limiter.update(Eigen::Vector3d(10.0, 0.0, 0.0), 0.0, 0.0, 0.01, limits);
    EXPECT_NEAR(limiter.acceleration().norm(), 0.1, 1e-9);
    for (int i = 0; i < 100; ++i) {
        limiter.update(Eigen::Vector3d(10.0, 0.0, 0.0), 0.0, 0.0, 0.05, limits);
    }
    EXPECT_LE(limiter.acceleration().norm(), 2.0 + 1e-9);
}

TEST(OpticalTTC, ExplicitResetClearsPreviousScaleWindow)
{
    OpticalTTCObserver observer(testCamera(), testConfig());
    TTCEstimate result;
    for (int k = 0; k < 20; ++k) {
        const double t = k * 0.05;
        BoxMeasurement box;
        box.timestamp = t;
        box.width = 30.0 * std::exp(0.45 * t);
        box.height = 18.0 * std::exp(0.45 * t);
        box.valid = true;
        result = observer.update(box, t);
    }
    ASSERT_TRUE(result.valid);
    observer.reset();
    BoxMeasurement reacquired;
    reacquired.timestamp = 2.0;
    reacquired.width = 50.0;
    reacquired.height = 30.0;
    reacquired.valid = true;
    result = observer.update(reacquired, 2.0);
    EXPECT_FALSE(result.valid);
}

TEST(AccelerationLimiter, FiveMillisecondJerkIncrementMatchesDeploymentLoop)
{
    svpn_ttc_accel_ros::AccelerationLimiter limiter;
    svpn_ttc_accel_ros::AccelerationLimits limits;
    limits.jerk = 25.0;
    limits.total = 6.0;
    limits.xy = 4.5;
    limits.z = 2.0;
    limits.validate();
    limiter.reset();
    limiter.update(Eigen::Vector3d(4.5, 0.0, 0.0), 0.0, 0.0, 0.005, limits);
    EXPECT_NEAR(limiter.acceleration().norm(), 0.125, 1e-9);
}

TEST(AccelerationLimiter, FiltersAbsoluteYawReferenceAndBoundsSlew)
{
    svpn_ttc_accel_ros::AccelerationLimiter limiter;
    svpn_ttc_accel_ros::AccelerationLimits limits;
    limits.yaw_ref_slew_rate = 0.8;
    limits.yaw_filter_tau_s = 0.12;
    limits.validate();
    limiter.reset();
    limiter.update(Eigen::Vector3d::Zero(), 1.0, 0.0, 0.01, limits);
    EXPECT_NEAR(limiter.yawReference(), 0.008, 1e-9);
    for (int i = 0; i < 1000; ++i) {
        limiter.update(Eigen::Vector3d::Zero(), 1.0, 0.0, 0.01, limits);
    }
    EXPECT_NEAR(limiter.yawReference(), 1.0, 1e-3);
}
