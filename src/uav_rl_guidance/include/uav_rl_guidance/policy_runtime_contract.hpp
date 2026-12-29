#pragma once

// Pure runtime-contract helpers shared by the V5.2/V5.3 deployment node and
// its unit tests.  No ROS or ONNX Runtime dependencies: this header keeps the
// scheduling, ONNX-metadata and loss-recovery ownership rules in one place so
// they can be verified without a simulator, GPU or trained checkpoint.
//
// Contract summary
// ----------------
// * V5.2 trained/deployed at 20 Hz; V5.3 adds 50 Hz (default) and 60 Hz.
//   The node accepts 19.5-20.5 Hz (20 Hz), 49-51 Hz (50 Hz) and 59-61 Hz
//   (60 Hz); values outside those windows are rejected at startup.
// * ONNX `policy_rate_hz` metadata is optional.  V5.2 exports predate it and
//   are treated as 20 Hz; V5.3 exports carry the trained rate ("50"/"50.0").
//   When present it must match the configured `policy_update_hz` within
//   0.05 Hz (same tolerance as the Python checkpoint/export contract).
// * ONNX `loss_recovery_window_s` metadata is optional (V5.2 exports lack it).
//   V5.3 exports carry the recovery window in seconds ("2.0", or "0.0" for a
//   policy trained without recovery).  When recovery is enabled in the node,
//   a present value must match `policy_recovery_window_s`.
// * Loss-recovery ownership: while `state == INTERCEPT`, the target is lost and
//   `lost_frames <= round(policy_update_hz * policy_recovery_window_s)`, the
//   Actor keeps command ownership instead of the V5.2 coast/brake override.
//   Frame `recovery_frames + 1` falls back to the existing state machine and
//   `lost_thresh` still governs TRACK_LOST entry.  When recovery is disabled
//   the V5.2 behaviour is unchanged.
// * Blind-recovery safety envelope (V5.3): while the Actor owns a lost frame it
//   may not command large accelerations from stale observations.  The decoded
//   acceleration is clamped (z to +/-z_limit, horizontal norm to xy_limit)
//   before the acceleration limiter; yaw stays free.  Both limits are optional
//   (negative sentinel = disabled) so V5.2 keeps its original behaviour.

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>

namespace uav_rl_guidance {

inline constexpr double kPolicyRate20Hz = 20.0;
inline constexpr double kPolicyRate50Hz = 50.0;
inline constexpr double kPolicyRate60Hz = 60.0;
// Accepted configuration windows (V5.2 20 Hz: +/-0.5 Hz; V5.3 50/60 Hz: +/-1 Hz).
inline constexpr double kPolicyRate20HzMin = 19.5;
inline constexpr double kPolicyRate20HzMax = 20.5;
inline constexpr double kPolicyRate50HzMin = 49.0;
inline constexpr double kPolicyRate50HzMax = 51.0;
inline constexpr double kPolicyRate60HzMin = 59.0;
inline constexpr double kPolicyRate60HzMax = 61.0;
// Model-metadata vs configured-rate mismatch tolerance (mirrors
// guidance_rl.models.policy.validate_checkpoint_for_config).
inline constexpr double kPolicyRateMismatchToleranceHz = 0.05;
// ONNX loss_recovery_window_s vs node policy_recovery_window_s tolerance.
inline constexpr double kRecoveryWindowMetadataToleranceS = 1e-3;

// True for the three supported policy-rate windows:
//   20 Hz: [19.5, 20.5], 50 Hz: [49, 51], 60 Hz: [59, 61].
inline bool isSupportedPolicyRateHz(double policy_update_hz)
{
    if (!std::isfinite(policy_update_hz)) return false;
    return (policy_update_hz >= kPolicyRate20HzMin && policy_update_hz <= kPolicyRate20HzMax) ||
           (policy_update_hz >= kPolicyRate50HzMin && policy_update_hz <= kPolicyRate50HzMax) ||
           (policy_update_hz >= kPolicyRate60HzMin && policy_update_hz <= kPolicyRate60HzMax);
}

// Runtime label used in ready/loaded/guidance log lines.  V5.2 remains the
// 20 Hz deployment so existing V5.2 log consumers keep working unchanged.
inline const char *policyRuntimeLabel(double policy_update_hz)
{
    return policy_update_hz <= kPolicyRate20HzMax ? "V5.2" : "V5.3";
}

// Trim ASCII whitespace so "50" and " 50.0 " parse identically.
inline std::string trimPolicyMetadata(const std::string &raw)
{
    std::size_t begin = 0;
    std::size_t end = raw.size();
    auto is_space = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (begin < end && is_space(static_cast<unsigned char>(raw[begin]))) ++begin;
    while (end > begin && is_space(static_cast<unsigned char>(raw[end - 1]))) --end;
    return raw.substr(begin, end - begin);
}

struct OnnxPolicyMetadata
{
    // V5.2 exports omit policy_rate_hz; treat them as a 20 Hz policy.
    double policy_rate_hz{kPolicyRate20Hz};
    bool policy_rate_present{false};
    std::optional<double> loss_recovery_window_s;
};

// Parse an optional numeric ONNX metadata entry.  Returns nullopt when the
// entry is absent.  Throws std::runtime_error on malformed values so the node
// fails fast instead of silently running with a guessed contract.
inline std::optional<double> parseOnnxMetadataDouble(
    const std::optional<std::string> &raw, const char *key, bool allow_zero)
{
    if (!raw.has_value()) return std::nullopt;
    const std::string text = trimPolicyMetadata(*raw);
    if (text.empty()) {
        throw std::runtime_error(std::string("ONNX ") + key + " metadata is empty");
    }
    std::size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::exception &) {
        throw std::runtime_error(
            std::string("ONNX ") + key + " metadata is not a number: '" + *raw + "'");
    }
    if (consumed != text.size() || !std::isfinite(value)) {
        throw std::runtime_error(
            std::string("ONNX ") + key + " metadata is malformed: '" + *raw + "'");
    }
    if (value < 0.0 || (!allow_zero && value == 0.0)) {
        throw std::runtime_error(
            std::string("ONNX ") + key + " metadata must be " +
            (allow_zero ? "non-negative" : "positive") + ": '" + *raw + "'");
    }
    return value;
}

// Parse the optional V5.3 ONNX scheduling/recovery metadata.
inline OnnxPolicyMetadata parseOnnxPolicyMetadata(
    const std::optional<std::string> &policy_rate_hz_raw,
    const std::optional<std::string> &loss_recovery_window_s_raw)
{
    OnnxPolicyMetadata metadata;
    if (policy_rate_hz_raw.has_value()) {
        const auto parsed = parseOnnxMetadataDouble(policy_rate_hz_raw, "policy_rate_hz", false);
        if (parsed.has_value()) {
            if (!isSupportedPolicyRateHz(*parsed)) {
                throw std::runtime_error(
                    "ONNX policy_rate_hz=" + trimPolicyMetadata(*policy_rate_hz_raw) +
                    " is not a supported rate (20, 50 or 60 Hz)");
            }
            metadata.policy_rate_hz = *parsed;
            metadata.policy_rate_present = true;
        }
    }
    metadata.loss_recovery_window_s = parseOnnxMetadataDouble(
        loss_recovery_window_s_raw, "loss_recovery_window_s", true);
    return metadata;
}

// Cross-check ONNX scheduling/recovery metadata against the node parameters.
// Throws std::runtime_error on a mismatch (not on absent V5.2 metadata).
inline void validateOnnxPolicyMetadata(
    const OnnxPolicyMetadata &metadata,
    double configured_policy_update_hz,
    bool recovery_enabled,
    double configured_recovery_window_s)
{
    if (!isSupportedPolicyRateHz(configured_policy_update_hz)) {
        throw std::invalid_argument("Configured policy_update_hz is not a supported rate");
    }
    if (std::abs(metadata.policy_rate_hz - configured_policy_update_hz) >
        kPolicyRateMismatchToleranceHz) {
        throw std::runtime_error(
            "ONNX policy_rate_hz=" + std::to_string(metadata.policy_rate_hz) +
            " Hz does not match node policy_update_hz=" +
            std::to_string(configured_policy_update_hz) + " Hz" +
            (metadata.policy_rate_present
                 ? ""
                 : " (V5.2 export without policy_rate_hz metadata implies 20 Hz)"));
    }
    if (recovery_enabled && metadata.loss_recovery_window_s.has_value() &&
        std::abs(*metadata.loss_recovery_window_s - configured_recovery_window_s) >
            kRecoveryWindowMetadataToleranceS) {
        throw std::runtime_error(
            "ONNX loss_recovery_window_s=" +
            std::to_string(*metadata.loss_recovery_window_s) +
            " s does not match node policy_recovery_window_s=" +
            std::to_string(configured_recovery_window_s) + " s");
    }
}

// Number of policy frames in the recovery window: round(rate * window).
inline int recoveryWindowFrames(double policy_update_hz, double window_s)
{
    if (!std::isfinite(policy_update_hz) || policy_update_hz <= 0.0 ||
        !std::isfinite(window_s) || window_s < 0.0) {
        return 0;
    }
    return static_cast<int>(std::lround(policy_update_hz * window_s));
}

// Validate the recovery schedule and return its frame count.
// A disabled recovery accepts any finite window >= 0 (V5.2 default: 0 frames).
// An enabled recovery must be positive and expire before TRACK_LOST so that
// the bounded blind window can never delay or replace the lost_thresh entry.
inline int validateRecoverySchedule(
    bool recovery_enabled, double window_s, double policy_update_hz, int lost_threshold)
{
    if (!std::isfinite(window_s) || window_s < 0.0) {
        throw std::invalid_argument(
            "policy_recovery_window_s must be finite and non-negative");
    }
    const int frames = recoveryWindowFrames(policy_update_hz, window_s);
    if (!recovery_enabled) return frames;
    if (window_s <= 0.0 || frames < 1) {
        throw std::invalid_argument(
            "policy_recovery_enabled=true requires policy_recovery_window_s > 0 "
            "(at least one policy frame)");
    }
    if (frames >= lost_threshold) {
        throw std::invalid_argument(
            "policy_recovery_window_s must expire before lost_thresh: recovery frames=" +
            std::to_string(frames) + " >= lost_thresh=" + std::to_string(lost_threshold));
    }
    return frames;
}

// True while the Actor keeps command ownership during a target-loss episode.
// `loss_detected` is the state-machine loss condition already evaluated by the
// caller (!detection_valid || lost_frames > 0).  `policy_can_control` requires
// an active policy session (policy_enabled && !fallback_svpn && ONNX loaded)
// and a valid attitude frame; if the policy is unavailable the V5.2 state
// machine keeps ownership even when recovery is configured.
inline bool policyRecoveryActive(
    bool recovery_enabled, bool policy_can_control, bool loss_detected,
    int lost_frames, int recovery_frames, int lost_threshold)
{
    if (!recovery_enabled || !policy_can_control || !loss_detected) return false;
    if (recovery_frames < 1 || lost_frames < 0 || lost_frames >= lost_threshold) return false;
    return lost_frames <= recovery_frames;
}

// Whether guidanceLoop() must generate a policy observation on this tick.
// V5.2 only acts on a newly arrived detection (repeat_latest_observation=false);
// V5.3 uses repeat_latest_observation=true and additionally keeps ticking
// through a loss-recovery window so the Actor can reacquire blind.
inline bool shouldRunPolicyTick(
    bool new_detection, bool repeat_latest_observation, bool recovery_owns_frame)
{
    return new_detection || repeat_latest_observation || recovery_owns_frame;
}

// ---------------------------------------------------------------------------
// Blind-recovery acceleration safety envelope (V5.3)
// ---------------------------------------------------------------------------
// Parameter sentinel: a negative value (default -1.0) disables that limit.
inline constexpr double kRecoveryAccelLimitDisabled = -1.0;

struct RecoveryAccelLimits
{
    std::optional<double> z_limit_mps2;
    std::optional<double> xy_limit_mps2;

    bool enabled() const
    {
        return z_limit_mps2.has_value() || xy_limit_mps2.has_value();
    }
};

// Parse an optional acceleration-limit parameter.  Negative values disable the
// limit (V5.2 default); enabled limits must be finite.  A zero z limit is valid
// (V5.3 default: no vertical acceleration while blind); a zero xy limit is not.
inline std::optional<double> parseRecoveryAccelLimit(
    double raw_value, const char *key, bool allow_zero)
{
    if (std::isnan(raw_value)) {
        throw std::invalid_argument(
            std::string(key) + " must be a finite number (or negative to disable)");
    }
    if (raw_value < 0.0) return std::nullopt;
    if (!std::isfinite(raw_value)) {
        throw std::invalid_argument(
            std::string(key) + " must be a finite number (or negative to disable)");
    }
    if (!allow_zero && raw_value == 0.0) {
        throw std::invalid_argument(std::string(key) + " must be positive when enabled");
    }
    return raw_value;
}

// Apply the blind-recovery envelope to a decoded NED acceleration command.
// Mirrors the Gym V5.3 protocol exactly: clamp z to +/-z_limit first, then scale
// the horizontal vector into the xy_limit ball (direction preserved).  Non-finite
// commands collapse to zero.  With no limits configured the input is unchanged.
inline std::array<double, 3> applyRecoveryAccelLimits(
    std::array<double, 3> acceleration_ned, const RecoveryAccelLimits &limits)
{
    if (!std::isfinite(acceleration_ned[0]) || !std::isfinite(acceleration_ned[1]) ||
        !std::isfinite(acceleration_ned[2])) {
        return {0.0, 0.0, 0.0};
    }
    if (limits.z_limit_mps2.has_value()) {
        const double z_limit = std::max(0.0, *limits.z_limit_mps2);
        acceleration_ned[2] = std::clamp(acceleration_ned[2], -z_limit, z_limit);
    }
    if (limits.xy_limit_mps2.has_value()) {
        const double xy_limit = std::max(0.0, *limits.xy_limit_mps2);
        const double xy_norm = std::hypot(acceleration_ned[0], acceleration_ned[1]);
        if (xy_norm > xy_limit && xy_norm > 1e-12) {
            const double scale = xy_limit / xy_norm;
            acceleration_ned[0] *= scale;
            acceleration_ned[1] *= scale;
        }
    }
    return acceleration_ned;
}

}  // namespace uav_rl_guidance
