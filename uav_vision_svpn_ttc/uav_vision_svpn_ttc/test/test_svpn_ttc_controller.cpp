#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <cmath>
#include "uav_vision_svpn_ttc/svpn_ttc_controller.hpp"

using namespace svpn_ttc;

namespace {
CameraModel testCamera()
{
    CameraModel c;
    c.fx = 1000.0; c.fy = 1000.0;
    c.width = 1600.0; c.height = 900.0;
    c.cx = 800.0; c.cy = 450.0;
    return c;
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

TEST(SphericalObserver, ResetsOnLargeTimestampGap)
{
    SphericalBearingObserver observer(0.05, 0.2);
    observer.update(Eigen::Vector3d(1.0, 0.0, 0.0), 0.0);
    observer.update(Eigen::Vector3d(0.99, 0.1, 0.0), 0.05);
    const Eigen::Vector3d omega = observer.update(Eigen::Vector3d(0.0, 1.0, 0.0), 1.0);
    EXPECT_NEAR(omega.norm(), 0.0, 1e-12);
}

TEST(OpticalTTC, EstimatesInverseLogScaleExpansionWithoutPhysicalSize)
{
    const auto camera = testCamera();
    const auto config = testConfig();
    OpticalTTCObserver observer(camera, config);
    TTCEstimate result;
    for (int k = 0; k < 20; ++k) {
        const double t = k / 30.0;
        BoxMeasurement box;
        box.timestamp = t;
        box.width = 40.0 * std::exp(0.5 * t);
        box.height = 20.0 * std::exp(0.5 * t);
        box.confidence = 1.0;
        box.valid = true;
        result = observer.update(box, t);
    }
    ASSERT_TRUE(result.valid);
    EXPECT_NEAR(result.ttc_s, 2.0, 0.03);
}


TEST(OpticalTTC, UnknownPhysicalSizeScaleDoesNotChangeTTC)
{
    const auto camera = testCamera();
    const auto config = testConfig();
    OpticalTTCObserver small(camera, config);
    OpticalTTCObserver large(camera, config);
    TTCEstimate a, b;
    for (int k = 0; k < 20; ++k) {
        const double t = k / 30.0;
        const double depth = 20.0 - 2.0 * t;
        BoxMeasurement box_a;
        box_a.timestamp = t; box_a.width = 1000.0 * 0.4 / depth;
        box_a.height = 1000.0 * 0.12 / depth;
        box_a.valid = true; box_a.confidence = 1.0;
        BoxMeasurement box_b = box_a;
        box_b.width *= 3.0; box_b.height *= 3.0;
        a = small.update(box_a, t);
        b = large.update(box_b, t);
    }
    ASSERT_TRUE(a.valid);
    ASSERT_TRUE(b.valid);
    EXPECT_NEAR(a.ttc_s, b.ttc_s, 1e-9);
}

TEST(OpticalTTC, TruncationReducesConfidence)
{
    const auto camera = testCamera();
    const auto config = testConfig();
    OpticalTTCObserver full(camera, config);
    OpticalTTCObserver clipped(camera, config);
    TTCEstimate a, b;
    for (int k = 0; k < 15; ++k) {
        const double t = k / 30.0;
        BoxMeasurement box;
        box.timestamp = t; box.width = 50.0 * std::exp(0.3 * t);
        box.height = 25.0 * std::exp(0.3 * t);
        box.valid = true; box.confidence = 1.0;
        a = full.update(box, t);
        box.truncated = true;
        b = clipped.update(box, t);
    }
    EXPECT_LT(b.confidence, a.confidence);
}

TEST(OpticalTTC, NonExpandingBoxDoesNotProducePositiveTTC)
{
    OpticalTTCObserver observer(testCamera(), testConfig());
    TTCEstimate result;
    for (int k = 0; k < 12; ++k) {
        BoxMeasurement box;
        box.timestamp = k / 30.0;
        box.width = 30.0; box.height = 15.0;
        box.valid = true; box.confidence = 1.0;
        result = observer.update(box, box.timestamp);
    }
    EXPECT_FALSE(result.valid);
    EXPECT_TRUE(std::isinf(result.ttc_s));
}

TEST(BoxFOV, CentredButOversizedBoxIsInfeasible)
{
    BoxFOVPredictor predictor(testCamera(), testConfig());
    TTCEstimate scale;
    scale.confidence = 1.0;
    BoxMeasurement box;
    box.timestamp = 0.0; box.width = 1900.0; box.height = 200.0;
    box.valid = true; box.confidence = 1.0;
    const FOVEstimate fov = predictor.update(Eigen::Vector3d(0.0, 0.0, 1.0), box, scale);
    EXPECT_LT(fov.margin_x_rad, 0.0);
    EXPECT_TRUE(fov.infeasible);
}


TEST(BoxFOV, TruncatedBoxForcesMaximumRisk)
{
    BoxFOVPredictor predictor(testCamera(), testConfig());
    TTCEstimate scale;
    scale.confidence = 1.0;
    BoxMeasurement box;
    box.timestamp = 0.0; box.width = 200.0; box.height = 80.0;
    box.valid = true; box.confidence = 1.0; box.truncated = true;
    const FOVEstimate fov = predictor.update(Eigen::Vector3d(0.2, 0.0, 1.0), box, scale);
    EXPECT_DOUBLE_EQ(fov.risk, 1.0);
}

TEST(Controller, AccelerationRemainsFiniteAndBounded)
{
    auto camera = testCamera();
    auto config = testConfig();
    Controller controller(camera, config);
    GuidanceOutput out;
    for (int k = 0; k < 12; ++k) {
        const double t = k / 30.0;
        BoxMeasurement box;
        box.timestamp = t;
        box.width = 40.0 + 0.5 * k;
        box.height = 20.0 + 0.25 * k;
        box.valid = true; box.confidence = 1.0;
        out = controller.update(Eigen::Vector3d(0.1, 0.0, 1.0), box,
                                 Eigen::Matrix3d::Identity(), t);
    }
    EXPECT_TRUE(out.acceleration_ned.allFinite());
    EXPECT_LE(out.acceleration_ned.norm(), config.max_total_acceleration_mps2 + 1e-9);
    EXPECT_GE(out.navigation_gain, config.navigation_gain_min);
    EXPECT_LE(out.navigation_gain, config.navigation_gain_max);
}
