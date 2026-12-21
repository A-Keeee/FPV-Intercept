#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace svpn_ttc_accel {

constexpr double kPi = 3.14159265358979323846;

inline double wrapAngle(double a)
{
    return std::remainder(a, 2.0 * kPi);
}

inline Eigen::Vector3d unit(const Eigen::Vector3d &v)
{
    const double n = v.norm();
    if (!v.allFinite() || !std::isfinite(n) || n < 1e-12) {
        throw std::invalid_argument("SVPN-TTC received a zero/non-finite vector");
    }
    return v / n;
}

inline Eigen::Matrix3d cameraToBody()
{
    // roc_fpv_camera publishes an upright 1080x1440 portrait image after the
    // clockwise pixel rotation and recomputes CameraInfo in frame
    // `roc_fpv_camera_optical`. The upright optical frame (right, down,
    // forward) maps to body FRD (forward, right, down) by the standard optical
    // to FRD transform. See docs/V5_2_DIAGNOSIS.md for the V5.1 90-degree roll
    // error that this replaces.
    Eigen::Matrix3d r;
    r << 0.0, 0.0, 1.0,
         1.0, 0.0, 0.0,
         0.0, 1.0, 0.0;
    return r;
}

struct CameraModel {
    double fx{1739.13043};
    double fy{1739.13043};
    double cx{539.5};
    double cy{719.5};
    double width{1080.0};
    double height{1440.0};
};

struct Config {
    double nominal_forward_speed_mps{3.0};
    double cruise_acceleration_mps2{1.5};
    double drag_coefficient_s_inv{0.5};
    double max_total_acceleration_mps2{6.0};
    double max_lateral_acceleration_mps2{4.5};
    double navigation_gain_base{8.0};
    double navigation_gain_min{6.0};
    double navigation_gain_max{10.0};
    double ttc_gain_horizon_s{1.5};
    double ttc_speed_horizon_s{2.0};
    double min_cruise_factor{0.55};
    double los_filter_tau_s{0.08};
    double los_max_gap{0.30};
    double scale_window_s{0.50};
    int scale_min_samples{5};
    double scale_gamma_min{0.02};
    double scale_confidence_min{0.35};
    double scale_shape_rate_sigma{0.50};
    double scale_log_residual_sigma{0.025};
    double scale_max_age{0.25};
    double scale_reset_gap{0.50};
    double truncated_confidence_scale{0.65};
    double ttc_max_s{30.0};
    double fov_prediction_horizon_s{0.35};
    double fov_margin_deg{2.0};
    double fov_warn_deg{10.0};
    double fov_hard_deg{-2.0};
    double visibility_gain{1.0};
    double visibility_time_constant_s{1.0};
    double fov_throttle_gain{0.40};

    void validate() const
    {
        const double positive[] = {
            nominal_forward_speed_mps, cruise_acceleration_mps2,
            drag_coefficient_s_inv, max_total_acceleration_mps2,
            max_lateral_acceleration_mps2, navigation_gain_base,
            navigation_gain_min, navigation_gain_max, ttc_gain_horizon_s,
            ttc_speed_horizon_s, min_cruise_factor, los_filter_tau_s,
            los_max_gap, scale_window_s, scale_gamma_min,
            scale_shape_rate_sigma, scale_log_residual_sigma, scale_max_age,
            scale_reset_gap, ttc_max_s, fov_prediction_horizon_s,
            visibility_gain, visibility_time_constant_s
        };
        for (double x : positive) {
            if (!std::isfinite(x) || x <= 0.0) {
                throw std::invalid_argument("SVPN-TTC parameters must be finite and positive");
            }
        }
        if (!(navigation_gain_min <= navigation_gain_base &&
              navigation_gain_base <= navigation_gain_max)) {
            throw std::invalid_argument("Require N_min <= N_base <= N_max");
        }
        const double steady_speed = cruise_acceleration_mps2 / drag_coefficient_s_inv;
        if (std::abs(nominal_forward_speed_mps - steady_speed) >
            0.05 * nominal_forward_speed_mps) {
            throw std::invalid_argument(
                "nominal_forward_speed must approximately equal cruise_acceleration / drag_coefficient");
        }
        if (min_cruise_factor > 1.0 || fov_throttle_gain < 0.0 || fov_throttle_gain > 1.0 ||
            scale_confidence_min < 0.0 || scale_confidence_min > 1.0 ||
            truncated_confidence_scale < 0.0 || truncated_confidence_scale > 1.0 ||
            scale_min_samples < 3 || fov_hard_deg >= fov_warn_deg ||
            !std::isfinite(fov_warn_deg) || !std::isfinite(fov_hard_deg) ||
            !std::isfinite(fov_margin_deg)) {
            throw std::invalid_argument("Invalid SVPN-TTC confidence/FOV/sample parameters");
        }
    }
};

struct BoxMeasurement {
    double timestamp{0.0};
    double width{0.0};
    double height{0.0};
    double confidence{1.0};
    bool valid{false};
    bool truncated{false};
};

struct TTCEstimate {
    double gamma_w{0.0};
    double gamma_h{0.0};
    double gamma{0.0};
    double ttc_s{std::numeric_limits<double>::infinity()};
    double confidence{0.0};
    bool valid{false};
    int sample_count{0};
    double residual{std::numeric_limits<double>::infinity()};
};

struct FOVEstimate {
    double margin_x_rad{-std::numeric_limits<double>::infinity()};
    double margin_y_rad{-std::numeric_limits<double>::infinity()};
    double predicted_margin_rad{-std::numeric_limits<double>::infinity()};
    double risk{1.0};
    double theta_x_rad{0.0};
    double theta_y_rad{0.0};
    double theta_dot_x_radps{0.0};
    double theta_dot_y_radps{0.0};
    double half_width_rad{0.0};
    double half_height_rad{0.0};
    bool infeasible{true};
};

struct GuidanceOutput {
    Eigen::Vector3d acceleration_ned = Eigen::Vector3d::Zero();
    Eigen::Vector3d los_ned = Eigen::Vector3d::UnitX();
    Eigen::Vector3d los_angular_velocity_ned = Eigen::Vector3d::Zero();
    Eigen::Vector3d pn_acceleration_ned = Eigen::Vector3d::Zero();
    Eigen::Vector3d visibility_acceleration_ned = Eigen::Vector3d::Zero();
    double nominal_closing_speed_mps{0.0};
    double navigation_gain{0.0};
    double optical_ttc_s{std::numeric_limits<double>::infinity()};
    bool ttc_valid{false};
    double ttc_confidence{0.0};
    double gamma_w_s_inv{0.0};
    double gamma_h_s_inv{0.0};
    double cruise_factor{1.0};
    double fov_margin_x_rad{-std::numeric_limits<double>::infinity()};
    double fov_margin_y_rad{-std::numeric_limits<double>::infinity()};
    double fov_risk{1.0};
    bool fov_infeasible{true};
    double bbox_width_px{0.0};
    double bbox_height_px{0.0};
    bool bbox_valid{false};
    bool bbox_truncated{false};
};

class SphericalBearingObserver {
public:
    explicit SphericalBearingObserver(double filter_tau = 0.08, double max_gap = 0.30)
        : filter_tau_(filter_tau), max_gap_(max_gap) {}

    void reset()
    {
        have_previous_ = false;
        previous_time_ = 0.0;
        omega_.setZero();
    }

    Eigen::Vector3d update(const Eigen::Vector3d &bearing, double timestamp)
    {
        const Eigen::Vector3d n = unit(bearing);
        if (!have_previous_) {
            previous_n_ = n;
            previous_time_ = timestamp;
            omega_.setZero();
            have_previous_ = true;
            return omega_;
        }
        const double dt = timestamp - previous_time_;
        if (!std::isfinite(dt) || dt <= 1e-6 || dt > max_gap_) {
            previous_n_ = n;
            previous_time_ = timestamp;
            omega_.setZero();
            return omega_;
        }
        const Eigen::Vector3d cross = previous_n_.cross(n);
        const double sine = cross.norm();
        const double cosine = std::clamp(previous_n_.dot(n), -1.0, 1.0);
        const double angle = std::atan2(sine, cosine);
        // Eigen expression templates on the two sides of ?: have different
        // types. Materialize the vector first, then assign in an if/else.
        Eigen::Vector3d measured = Eigen::Vector3d::Zero();
        if (sine > 1e-9) {
            measured = cross * (angle / (sine * dt));
        } else {
            measured = cross / dt;
        }
        const double alpha = dt / (filter_tau_ + dt);
        omega_ = (1.0 - alpha) * omega_ + alpha * measured;
        omega_ -= n * omega_.dot(n);  // remove numerical spin about LOS
        previous_n_ = n;
        previous_time_ = timestamp;
        return omega_;
    }

private:
    double filter_tau_;
    double max_gap_;
    bool have_previous_{false};
    double previous_time_{0.0};
    Eigen::Vector3d previous_n_ = Eigen::Vector3d::UnitX();
    Eigen::Vector3d omega_ = Eigen::Vector3d::Zero();
};

class OpticalTTCObserver {
public:
    OpticalTTCObserver(const CameraModel &camera, const Config &config)
        : camera_(camera), c_(config) {}

    void reset()
    {
        samples_.clear();
        last_time_ = std::numeric_limits<double>::quiet_NaN();
        estimate_ = TTCEstimate{};
    }

    TTCEstimate update(const BoxMeasurement &m, double query_time)
    {
        const double t = m.timestamp;
        if (std::isfinite(last_time_) && (t <= last_time_ || t - last_time_ > c_.scale_reset_gap)) {
            samples_.clear();
        }
        last_time_ = t;
        if (!m.valid || m.width <= 1.0 || m.height <= 1.0 || !std::isfinite(t)) {
            estimate_ = TTCEstimate{};
            estimate_.sample_count = static_cast<int>(samples_.size());
            return estimate_;
        }
        samples_.push_back({t, std::log(m.width / camera_.fx), std::log(m.height / camera_.fy)});
        while (!samples_.empty() && t - samples_.front().t > c_.scale_window_s) {
            samples_.pop_front();
        }
        const int count = static_cast<int>(samples_.size());
        if (count < c_.scale_min_samples) {
            estimate_ = TTCEstimate{};
            estimate_.sample_count = count;
            return estimate_;
        }

        std::vector<double> ts, yw, yh;
        ts.reserve(samples_.size()); yw.reserve(samples_.size()); yh.reserve(samples_.size());
        for (const auto &s : samples_) {
            ts.push_back(s.t); yw.push_back(s.log_w); yh.push_back(s.log_h);
        }
        const double gw = theilSen(ts, yw);
        const double gh = theilSen(ts, yh);
        const double gamma = 0.5 * (gw + gh);
        std::vector<double> iw, ih;
        for (std::size_t i = 0; i < ts.size(); ++i) {
            iw.push_back(yw[i] - gw * ts[i]);
            ih.push_back(yh[i] - gh * ts[i]);
        }
        const double bw = median(iw), bh = median(ih);
        std::vector<double> rw, rh;
        for (std::size_t i = 0; i < ts.size(); ++i) {
            rw.push_back(std::abs(yw[i] - (bw + gw * ts[i])));
            rh.push_back(std::abs(yh[i] - (bh + gh * ts[i])));
        }
        const double residual = 0.5 * (median(rw) + median(rh));
        const double fit_quality = std::exp(-residual / std::max(c_.scale_log_residual_sigma, 1e-6));
        const double shape_quality = std::exp(-std::abs(gw - gh) / c_.scale_shape_rate_sigma);
        double confidence = std::clamp(m.confidence, 0.0, 1.0) * fit_quality * shape_quality;
        if (m.truncated) confidence *= c_.truncated_confidence_scale;
        const bool fresh = (query_time - samples_.back().t) <= c_.scale_max_age;
        const bool valid = fresh && gamma > c_.scale_gamma_min &&
                           confidence >= c_.scale_confidence_min;
        estimate_.gamma_w = gw;
        estimate_.gamma_h = gh;
        estimate_.gamma = gamma;
        estimate_.ttc_s = valid ? std::min(1.0 / gamma, c_.ttc_max_s)
                                : std::numeric_limits<double>::infinity();
        estimate_.confidence = std::clamp(confidence, 0.0, 1.0);
        estimate_.valid = valid;
        estimate_.sample_count = count;
        estimate_.residual = residual;
        return estimate_;
    }

private:
    struct Sample { double t; double log_w; double log_h; };
    CameraModel camera_;
    Config c_;
    std::deque<Sample> samples_;
    double last_time_{std::numeric_limits<double>::quiet_NaN()};
    TTCEstimate estimate_{};

    static double median(std::vector<double> v)
    {
        if (v.empty()) return 0.0;
        const std::size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        const double upper = v[mid];
        if (v.size() % 2 != 0) return upper;
        std::nth_element(v.begin(), v.begin() + mid - 1, v.end());
        return 0.5 * (v[mid - 1] + upper);
    }

    static double theilSen(const std::vector<double> &t, const std::vector<double> &y)
    {
        std::vector<double> slopes;
        for (std::size_t i = 0; i + 1 < t.size(); ++i) {
            for (std::size_t j = i + 1; j < t.size(); ++j) {
                const double dt = t[j] - t[i];
                if (std::abs(dt) > 1e-6) slopes.push_back((y[j] - y[i]) / dt);
            }
        }
        return median(std::move(slopes));
    }
};

class BoxFOVPredictor {
public:
    BoxFOVPredictor(const CameraModel &camera, const Config &config)
        : camera_(camera), c_(config),
          alpha_x_(std::atan2(camera.width * 0.5, camera.fx)),
          alpha_y_(std::atan2(camera.height * 0.5, camera.fy)) {}

    void reset() { have_previous_ = false; previous_time_ = 0.0; }

    FOVEstimate update(const Eigen::Vector3d &camera_ray, const BoxMeasurement &m,
                       const TTCEstimate &scale)
    {
        const Eigen::Vector3d ray = unit(camera_ray);
        if (!m.valid || ray.z() <= 1e-8) {
            reset();
            return FOVEstimate{};
        }
        const Eigen::Vector2d theta(std::atan2(ray.x(), ray.z()),
                                    std::atan2(ray.y(), ray.z()));
        Eigen::Vector2d theta_dot = Eigen::Vector2d::Zero();
        if (have_previous_) {
            const double dt = m.timestamp - previous_time_;
            if (dt > 1e-6 && dt <= c_.los_max_gap) {
                theta_dot.x() = wrapAngle(theta.x() - previous_theta_.x()) / dt;
                theta_dot.y() = wrapAngle(theta.y() - previous_theta_.y()) / dt;
            }
        }
        previous_theta_ = theta;
        previous_time_ = m.timestamp;
        have_previous_ = true;

        const double beta_x = std::atan2(std::max(m.width, 0.0), 2.0 * camera_.fx);
        const double beta_y = std::atan2(std::max(m.height, 0.0), 2.0 * camera_.fy);
        const double gw = scale.confidence >= c_.scale_confidence_min ? std::max(0.0, scale.gamma_w) : 0.0;
        const double gh = scale.confidence >= c_.scale_confidence_min ? std::max(0.0, scale.gamma_h) : 0.0;
        const double horizon = c_.fov_prediction_horizon_s;
        const double beta_x_pred = std::atan(std::tan(beta_x) * std::exp(std::min(20.0, gw * horizon)));
        const double beta_y_pred = std::atan(std::tan(beta_y) * std::exp(std::min(20.0, gh * horizon)));
        const double theta_x_pred = theta.x() + theta_dot.x() * horizon;
        const double theta_y_pred = theta.y() + theta_dot.y() * horizon;
        const double margin = c_.fov_margin_deg * kPi / 180.0;
        const double mx = alpha_x_ - std::abs(theta_x_pred) - beta_x_pred - margin;
        const double my = alpha_y_ - std::abs(theta_y_pred) - beta_y_pred - margin;
        double minimum = std::min(mx, my);
        const double warn = c_.fov_warn_deg * kPi / 180.0;
        const double hard = c_.fov_hard_deg * kPi / 180.0;
        double risk = std::clamp((warn - minimum) / std::max(warn - hard, 1e-6), 0.0, 1.0);
        if (m.truncated) { risk = 1.0; minimum = std::min(minimum, -1e-6); }
        const bool centred = std::abs(theta_x_pred) < 3.0 * kPi / 180.0 &&
                             std::abs(theta_y_pred) < 3.0 * kPi / 180.0;
        FOVEstimate out;
        out.margin_x_rad = mx; out.margin_y_rad = my; out.predicted_margin_rad = minimum;
        out.risk = risk; out.theta_x_rad = theta.x(); out.theta_y_rad = theta.y();
        out.theta_dot_x_radps = theta_dot.x(); out.theta_dot_y_radps = theta_dot.y();
        out.half_width_rad = beta_x; out.half_height_rad = beta_y;
        out.infeasible = minimum < 0.0 && centred;
        return out;
    }

private:
    CameraModel camera_;
    Config c_;
    double alpha_x_;
    double alpha_y_;
    bool have_previous_{false};
    double previous_time_{0.0};
    Eigen::Vector2d previous_theta_ = Eigen::Vector2d::Zero();
};

class Controller {
public:
    Controller(const CameraModel &camera, const Config &config)
        : camera_(camera), c_(config),
          bearing_(config.los_filter_tau_s, config.los_max_gap),
          ttc_(camera, config), fov_(camera, config)
    {
        c_.validate();
        if (!std::isfinite(camera_.fx) || !std::isfinite(camera_.fy) ||
            !std::isfinite(camera_.width) || !std::isfinite(camera_.height) ||
            camera_.fx <= 0.0 || camera_.fy <= 0.0 ||
            camera_.width <= 0.0 || camera_.height <= 0.0) {
            throw std::invalid_argument("Invalid SVPN-TTC camera model");
        }
    }

    void reset() { bearing_.reset(); ttc_.reset(); fov_.reset(); }

    GuidanceOutput update(const Eigen::Vector3d &camera_ray, const BoxMeasurement &box,
                          const Eigen::Matrix3d &body_to_ned, double timestamp)
    {
        const Eigen::Vector3d ray = unit(camera_ray);
        const Eigen::Vector3d los = unit(body_to_ned * cameraToBody() * ray);
        const Eigen::Vector3d omega = bearing_.update(los, timestamp);
        const TTCEstimate scale = ttc_.update(box, timestamp);
        const FOVEstimate fov = fov_.update(ray, box, scale);
        const Eigen::Vector3d forward = unit(body_to_ned.col(0));
        const double cosine = std::clamp(forward.dot(los), -1.0, 1.0);
        const double v_nom = c_.nominal_forward_speed_mps;
        const double v_closing_nom = v_nom * std::max(0.0, cosine);

        double n_gain = c_.navigation_gain_base;
        double tau = std::numeric_limits<double>::infinity();
        double cruise_factor = 1.0;
        if (scale.valid) {
            tau = scale.ttc_s;
            n_gain = c_.navigation_gain_min +
                (c_.navigation_gain_max - c_.navigation_gain_min) * tau /
                (tau + c_.ttc_gain_horizon_s);
            cruise_factor = std::clamp(tau / c_.ttc_speed_horizon_s,
                                       c_.min_cruise_factor, 1.0);
        }

        Eigen::Vector3d a_pn = n_gain * v_closing_nom * omega.cross(forward);
        a_pn -= forward * a_pn.dot(forward);
        const Eigen::Vector3d los_tangent = los - cosine * forward;
        const Eigen::Vector3d a_vis = c_.visibility_gain * v_nom /
            c_.visibility_time_constant_s * fov.risk * los_tangent;
        const double throttle = std::max(c_.min_cruise_factor,
            cruise_factor * (1.0 - c_.fov_throttle_gain * fov.risk));
        const Eigen::Vector3d a_forward = c_.cruise_acceleration_mps2 * throttle * forward;
        Eigen::Vector3d acceleration = a_forward + a_pn + a_vis;

        const double longitudinal = acceleration.dot(forward);
        Eigen::Vector3d lateral = acceleration - longitudinal * forward;
        const double lateral_norm = lateral.norm();
        if (lateral_norm > c_.max_lateral_acceleration_mps2) {
            lateral *= c_.max_lateral_acceleration_mps2 / lateral_norm;
        }
        acceleration = longitudinal * forward + lateral;
        const double total_norm = acceleration.norm();
        if (total_norm > c_.max_total_acceleration_mps2) {
            acceleration *= c_.max_total_acceleration_mps2 / total_norm;
        }

        GuidanceOutput out;
        out.acceleration_ned = acceleration;
        out.los_ned = los;
        out.los_angular_velocity_ned = omega;
        out.pn_acceleration_ned = a_pn;
        out.visibility_acceleration_ned = a_vis;
        out.nominal_closing_speed_mps = v_closing_nom;
        out.navigation_gain = n_gain;
        out.optical_ttc_s = tau;
        out.ttc_valid = scale.valid;
        out.ttc_confidence = scale.confidence;
        out.gamma_w_s_inv = scale.gamma_w;
        out.gamma_h_s_inv = scale.gamma_h;
        out.cruise_factor = throttle;
        out.fov_margin_x_rad = fov.margin_x_rad;
        out.fov_margin_y_rad = fov.margin_y_rad;
        out.fov_risk = fov.risk;
        out.fov_infeasible = fov.infeasible;
        out.bbox_width_px = box.width;
        out.bbox_height_px = box.height;
        out.bbox_valid = box.valid;
        out.bbox_truncated = box.truncated;
        return out;
    }

private:
    CameraModel camera_;
    Config c_;
    SphericalBearingObserver bearing_;
    OpticalTTCObserver ttc_;
    BoxFOVPredictor fov_;
};

}  // namespace svpn_ttc_accel
