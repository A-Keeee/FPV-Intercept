"""Optional SITL-domain perception impairments for the V5.2 intercept env.

The delivered Gym environment models a nearly ideal perception pipeline:
independent per-frame pixel/size noise, a small constant miss probability, no
latency and no ARD-like close-range tracker loss.  SITL evidence (V5.2 SITL
run4/run5, see ``results/v5_2_ppo/analysis/domain_gap/``) shows a different
failure structure:

* total visual lag of ~0.06-0.10 s (1-2 policy frames at 20 Hz);
* a small absolute pixel-noise floor at long range (bbox jitter is not purely
  proportional to bbox width);
* persistent ARD tracking loss gated by close range / bbox truncation, not by
  random misses: both runs tracked validly down to 6 m, then lost the target at
  2.9-3.2 m (run4 recovered after a 0.32 s burst; run5 never reacquired after
  the target left the top of the FOV);
* possible residual LOS/yaw bias during tracking (a few degrees).

This module implements those effects as an *opt-in* impairment profile.  When
the ``env.impairment`` config section is absent (or ``enabled: false``) the
environment is bit-for-bit identical to the delivered V5.2 baseline: no RNG is
consumed and every scale defaults to 1.0 / latency 0 / burst probability 0.

Only the perception path is changed (raw detector output -> bbox delivered to
the policy).  The plant, target motion, state machine (coast / lost / search)
and reward are unchanged, so a model trained under impairment still satisfies
the same V5.2 observation/action contract.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np

# Keys accepted in `env.impairment`; unknown keys are rejected to catch typos.
DEFAULT_IMPAIRMENT = {
    # Master switch.  Absent section == disabled == clean V5.2 baseline.
    "enabled": False,
    # Probability that an episode uses a sampled impairment profile.  Episodes
    # that are not selected use a clean profile.
    "episode_prob": 1.0,
    # Total perception/transport latency in 20 Hz policy frames (0 = no delay).
    # Scalar or inclusive [lo, hi] range sampled per impaired episode.
    # SITL evidence: visual lag ~0.06-0.10 s => 1-2 frames.
    "latency_frames": 0,
    # ARD close-range loss hazard ramps linearly from 0 at `start` to the full
    # `close_burst_prob` at `full` (metres).  SITL: valid down to 6 m, loss at
    # ~2.9-3.2 m; start 3.5 m / full 2.5 m gives a graded hazard approaching
    # the target.
    "close_range_start_m": 3.5,
    "close_range_full_m": 2.5,
    # Full per-valid-frame hazard of starting a close-range loss burst.
    "close_burst_prob": 0.0,
    # Short burst duration in 20 Hz frames, inclusive [lo, hi] (scalar allowed).
    # SITL run4: 7-frame burst that recovered.  Typical 0.2-0.6 s.
    "close_burst_steps": [5, 12],
    # With this probability a burst uses the long-duration range instead.
    # SITL: 1-4 s losses / near-terminal failures.
    "close_burst_long_prob": 0.0,
    "close_burst_long_steps": [20, 80],
    # V5.3 recovery training: full-range log/ARD outage hazard.  Used to train
    # the PPO-owned 2 s recovery window on losses that are not caused by the
    # close-range/truncated detector failure modes below (e.g. SITL blackout).
    "mid_range_burst_prob": 0.0,
    "mid_range_burst_steps": [25, 75],
    # Extra per-frame hazard when the raw bbox is truncated by the image border.
    # SITL run5 lost the target with a top-truncated bbox (y=0) at 3.2 m.
    "truncated_burst_prob": 0.0,
    # After a burst ends, wait this many policy frames (sampled per burst) before
    # accepting a visible target again (ARD reacquisition delay ~0.3-0.5 s).
    "reacquire_delay_steps": [0, 0],
    # Scale applied to the baseline camera miss model.  SITL random misses are
    # much rarer than Gym's 2% per frame (run4: 0 pre-loss invalid frames).
    "transient_miss_scale": 1.0,
    # Pixel-noise model: sigma_px = max(1, pixel_noise_frac * bbox_w *
    # pixel_noise_scale, pixel_noise_floor_px).  SITL centre jitter is ~6-14 px
    # even for ~50 px far-range boxes.
    "pixel_noise_scale": 1.0,
    "pixel_noise_floor_px": 0.0,
    "size_noise_scale": 1.0,
    # AR(1) correlation for pixel jitter (0 = independent white noise).
    "pixel_ar1_rho": 0.0,
    # Per-episode constant LOS bias in degrees (applied to bbox centre).
    # SITL tracking residual bias is a few degrees; used optionally.
    "angular_bias_u_deg": [0.0, 0.0],
    "angular_bias_v_deg": [0.0, 0.0],
}

_INT_PAIR_FIELDS = ("latency_frames", "close_burst_steps", "close_burst_long_steps",
                    "mid_range_burst_steps", "reacquire_delay_steps")
_FLOAT_FIELDS = (
    "episode_prob", "close_range_start_m", "close_range_full_m",
    "close_burst_prob", "close_burst_long_prob", "truncated_burst_prob",
    "mid_range_burst_prob", "transient_miss_scale",
    "pixel_noise_scale", "pixel_noise_floor_px",
    "size_noise_scale", "pixel_ar1_rho",
)
_DEG_PAIR_FIELDS = ("angular_bias_u_deg", "angular_bias_v_deg")


def _as_mapping(section):
    if section is None:
        return None
    if isinstance(section, dict):
        return dict(section)
    if hasattr(section, "__dict__"):
        return dict(vars(section))
    raise TypeError(
        "env.impairment must be a mapping or namespace; got "
        f"{type(section).__name__}.")


def _int_pair(value, name):
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"env.impairment.{name} must be a scalar or [lo, hi].")
        lo, hi = value
    else:
        lo = hi = value
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"env.impairment.{name} must contain integers.")
    lo_i, hi_i = int(lo), int(hi)
    if float(lo_i) != float(lo) or float(hi_i) != float(hi):
        raise ValueError(f"env.impairment.{name} must contain integers.")
    if lo_i > hi_i:
        raise ValueError(f"env.impairment.{name} requires lo <= hi; got [{lo_i}, {hi_i}].")
    if lo_i < 0:
        raise ValueError(f"env.impairment.{name} must be non-negative.")
    return lo_i, hi_i


def _float_pair(value, name, *, low=None, high=None):
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise ValueError(f"env.impairment.{name} must be a scalar or [lo, hi].")
        lo, hi = value
    else:
        lo = hi = value
    if isinstance(lo, bool) or isinstance(hi, bool):
        raise ValueError(f"env.impairment.{name} must be numeric.")
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"env.impairment.{name} must be finite.")
    if lo > hi:
        raise ValueError(f"env.impairment.{name} requires lo <= hi; got [{lo}, {hi}].")
    if low is not None and lo < low:
        raise ValueError(f"env.impairment.{name} must be >= {low}.")
    if high is not None and hi > high:
        raise ValueError(f"env.impairment.{name} must be <= {high}.")
    return lo, hi


def validate_impairment_section(section):
    """Validate and normalize ``env.impairment``; returns a plain dict.

    Partial sections are allowed (missing keys take defaults).  Raises
    ValueError on unknown keys or out-of-range values so a typo cannot silently
    disable the domain randomization.
    """
    mapping = _as_mapping(section)
    if mapping is None:
        mapping = {}
    # Backwards-compatible alias: `close_range_m` sets both ramp endpoints.
    if "close_range_m" in mapping:
        legacy = mapping.pop("close_range_m")
        mapping.setdefault("close_range_start_m", legacy)
        mapping.setdefault("close_range_full_m", legacy)
        mapping["close_range_full_m"] = legacy
    unknown = sorted(set(mapping) - set(DEFAULT_IMPAIRMENT))
    if unknown:
        raise ValueError(
            "Unknown env.impairment keys: " + ", ".join(unknown) +
            ". Allowed: " + ", ".join(sorted(DEFAULT_IMPAIRMENT)) + ".")
    raw = dict(DEFAULT_IMPAIRMENT)
    raw.update(mapping)

    enabled = raw["enabled"]
    if not isinstance(enabled, bool):
        raise ValueError("env.impairment.enabled must be a boolean.")
    for name in _FLOAT_FIELDS:
        value = raw[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"env.impairment.{name} must be numeric.")
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"env.impairment.{name} must be finite.")
        raw[name] = value
    for name in ("episode_prob", "close_burst_prob", "close_burst_long_prob",
                 "truncated_burst_prob", "mid_range_burst_prob"):
        if not (0.0 <= raw[name] <= 1.0):
            raise ValueError(f"env.impairment.{name} must be in [0, 1].")
    for name in ("transient_miss_scale", "pixel_noise_scale", "pixel_noise_floor_px",
                 "size_noise_scale"):
        if raw[name] < 0.0:
            raise ValueError(f"env.impairment.{name} must be non-negative.")
    if raw["close_range_full_m"] <= 0.0:
        raise ValueError("env.impairment.close_range_full_m must be positive.")
    if raw["close_range_start_m"] < raw["close_range_full_m"]:
        raise ValueError(
            "env.impairment.close_range_start_m must be >= close_range_full_m.")
    if not (0.0 <= raw["pixel_ar1_rho"] < 1.0):
        raise ValueError("env.impairment.pixel_ar1_rho must be in [0, 1).")
    for name in _INT_PAIR_FIELDS:
        lo, hi = _int_pair(raw[name], name)
        if name == "latency_frames" and hi > 10:
            raise ValueError("env.impairment.latency_frames must be <= 10 frames (0.5 s).")
        if name in ("close_burst_steps", "close_burst_long_steps",
                    "mid_range_burst_steps") and lo < 1:
            raise ValueError(f"env.impairment.{name} must be >= 1 frame.")
        if name == "mid_range_burst_steps" and hi > 250:
            raise ValueError("env.impairment.mid_range_burst_steps must be <= 250 frames.")
        if name == "reacquire_delay_steps" and hi > 60:
            raise ValueError("env.impairment.reacquire_delay_steps must be <= 60 frames.")
        raw[name] = (lo, hi)
    for name in _DEG_PAIR_FIELDS:
        raw[name] = _float_pair(raw[name], name, low=-30.0, high=30.0)
    return raw


def clean_profile():
    """Profile with every impairment disabled (identical to the baseline)."""
    return {
        "active": False,
        "latency_frames": 0,
        "close_range_start_m": 0.0,
        "close_range_full_m": 0.0,
        "close_burst_prob": 0.0,
        "close_burst_steps": (1, 1),
        "close_burst_long_prob": 0.0,
        "close_burst_long_steps": (1, 1),
        "mid_range_burst_prob": 0.0,
        "mid_range_burst_steps": (1, 1),
        "truncated_burst_prob": 0.0,
        "reacquire_delay_steps": (0, 0),
        "transient_miss_scale": 1.0,
        "pixel_noise_scale": 1.0,
        "pixel_noise_floor_px": 0.0,
        "size_noise_scale": 1.0,
        "pixel_ar1_rho": 0.0,
        "angular_bias_u_deg": 0.0,
        "angular_bias_v_deg": 0.0,
    }


class DetectionImpairment:
    """Per-environment SITL-domain perception model (latency/burst/noise).

    One instance belongs to one ``SVPNTTCInterceptEnv``.  ``reset(rng)`` samples
    an episode profile and clears all queues/state.  ``apply`` maps the raw
    detection produced at time ``t`` to the bbox delivered to the policy.
    """

    def __init__(self, section=None):
        mapping = _as_mapping(section)
        if mapping is None:
            self.params = validate_impairment_section({})
            self.configured = False
        else:
            # Validate a copy so the legacy alias handling does not mutate the
            # caller's dict/namespace.
            mapping = dict(mapping)
            if "close_range_m" in mapping:
                legacy = mapping.pop("close_range_m")
                mapping.setdefault("close_range_start_m", legacy)
                mapping["close_range_full_m"] = legacy
            self.params = validate_impairment_section(mapping)
            self.configured = True
        self.enabled = bool(self.params["enabled"])
        self._rng = None
        self.profile = clean_profile()
        self._queue = deque()
        self._primed = False
        self._drop_remaining = 0
        self._reacquire_wait = 0
        self._pixel_ar1 = np.zeros(2, dtype=np.float64)
        # Counters (per episode) for diagnostics/tests.
        self.dropped_raw_frames = 0
        self.bursts = 0

    # -- profile sampling -------------------------------------------------
    def _sample_profile(self, rng):
        profile = clean_profile()
        if not self.enabled:
            return profile
        p = self.params
        if p["episode_prob"] <= 0.0:
            return profile
        if p["episode_prob"] < 1.0 and rng.random() >= p["episode_prob"]:
            return profile
        profile.update({
            "active": True,
            "close_range_start_m": float(p["close_range_start_m"]),
            "close_range_full_m": float(p["close_range_full_m"]),
            "close_burst_prob": float(p["close_burst_prob"]),
            "close_burst_steps": p["close_burst_steps"],
            "close_burst_long_prob": float(p["close_burst_long_prob"]),
            "close_burst_long_steps": p["close_burst_long_steps"],
            "mid_range_burst_prob": float(p["mid_range_burst_prob"]),
            "mid_range_burst_steps": p["mid_range_burst_steps"],
            "truncated_burst_prob": float(p["truncated_burst_prob"]),
            "reacquire_delay_steps": p["reacquire_delay_steps"],
            "transient_miss_scale": float(p["transient_miss_scale"]),
            "pixel_noise_scale": float(p["pixel_noise_scale"]),
            "pixel_noise_floor_px": float(p["pixel_noise_floor_px"]),
            "size_noise_scale": float(p["size_noise_scale"]),
            "pixel_ar1_rho": float(p["pixel_ar1_rho"]),
        })
        lat_lo, lat_hi = p["latency_frames"]
        profile["latency_frames"] = int(rng.integers(lat_lo, lat_hi + 1))
        bu_lo, bu_hi = p["angular_bias_u_deg"]
        bv_lo, bv_hi = p["angular_bias_v_deg"]
        profile["angular_bias_u_deg"] = float(rng.uniform(bu_lo, bu_hi))
        profile["angular_bias_v_deg"] = float(rng.uniform(bv_lo, bv_hi))
        return profile

    def reset(self, rng):
        self._rng = rng
        self.profile = self._sample_profile(rng) if rng is not None else clean_profile()
        self._queue = deque()
        self._primed = False
        self._drop_remaining = 0
        self._reacquire_wait = 0
        self._pixel_ar1 = np.zeros(2, dtype=np.float64)
        self.dropped_raw_frames = 0
        self.bursts = 0

    # -- profile accessors used by the raw detector ------------------------
    @property
    def active(self):
        return bool(self.profile["active"])

    @property
    def latency_frames(self):
        return int(self.profile["latency_frames"])

    @property
    def miss_scale(self):
        return float(self.profile["transient_miss_scale"])

    @property
    def pixel_noise_scale(self):
        return float(self.profile["pixel_noise_scale"])

    @property
    def pixel_noise_floor_px(self):
        return float(self.profile["pixel_noise_floor_px"])

    @property
    def size_noise_scale(self):
        return float(self.profile["size_noise_scale"])

    @property
    def uses_ar1(self):
        return bool(self.profile["active"] and self.profile["pixel_ar1_rho"] > 0.0)

    def pixel_bias(self, fx, fy):
        """Per-episode constant angular bias converted to pixel offsets (u, v)."""
        if not self.active:
            return 0.0, 0.0
        bu = math.tan(math.radians(float(self.profile["angular_bias_u_deg"])))
        bv = math.tan(math.radians(float(self.profile["angular_bias_v_deg"])))
        return float(fx) * bu, float(fy) * bv

    def sample_pixel_noise(self, sigma):
        """Return (du, dv) pixel jitter with optional AR(1) temporal correlation.

        Only called when ``uses_ar1`` is true; otherwise the environment keeps
        the baseline white-noise RNG sequence untouched.
        """
        rho = float(self.profile["pixel_ar1_rho"])
        sigma = float(sigma)
        eps = self._rng.normal(0.0, sigma, size=2)
        self._pixel_ar1 = rho * self._pixel_ar1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps
        return float(self._pixel_ar1[0]), float(self._pixel_ar1[1])

    # -- perception path ---------------------------------------------------
    def _close_range_factor(self, distance):
        start = float(self.profile["close_range_start_m"])
        full = float(self.profile["close_range_full_m"])
        d = float(distance)
        if d >= start:
            return 0.0
        if d <= full:
            return 1.0
        return (start - d) / max(start - full, 1e-9)

    def apply(self, raw_det, raw_truncated, t, distance):
        """Map raw detection at time ``t`` to the delivered observation.

        Ordering follows the physical pipeline: ARD first produces (or drops) a
        detection, then the bbox traverses the transport/perception delay line.

        Returns ``(det, truncated)`` where ``det`` is ``None`` when the target
        is unavailable to the policy on this 20 Hz frame.
        """
        del t  # timestamps are stamped at delivery time by the env
        if not self.active:
            return raw_det, raw_truncated

        # 1) ARD loss bursts on the raw detection stream.
        if self._drop_remaining > 0:
            self._drop_remaining -= 1
            self.dropped_raw_frames += 1
            observation = (None, False)
            if self._drop_remaining == 0:
                lo, hi = self.profile["reacquire_delay_steps"]
                if hi > 0:
                    self._reacquire_wait = int(self._rng.integers(lo, hi + 1))
        elif self._reacquire_wait > 0 and raw_det is not None:
            self._reacquire_wait -= 1
            self.dropped_raw_frames += 1
            observation = (None, False)
        else:
            observation = (raw_det, raw_truncated)
            if raw_det is not None:
                close_hazard = (float(self.profile["close_burst_prob"]) *
                                self._close_range_factor(distance))
                mid_hazard = float(self.profile.get("mid_range_burst_prob", 0.0))
                hazard = close_hazard + mid_hazard
                if raw_truncated:
                    hazard += float(self.profile["truncated_burst_prob"])
                if hazard > 0.0 and self._rng.random() < min(1.0, hazard):
                    self.bursts += 1
                    use_mid = bool(
                        mid_hazard > 0.0 and
                        (close_hazard <= 0.0 or
                         self._rng.random() < mid_hazard / max(close_hazard + mid_hazard, 1e-12)))
                    if use_mid:
                        lo, hi = self.profile["mid_range_burst_steps"]
                    else:
                        long_prob = float(self.profile["close_burst_long_prob"])
                        if long_prob > 0.0 and self._rng.random() < long_prob:
                            lo, hi = self.profile["close_burst_long_steps"]
                        else:
                            lo, hi = self.profile["close_burst_steps"]
                    steps = max(1, int(self._rng.integers(lo, hi + 1)))
                    # Current frame is the first dropped frame of the burst.
                    self._drop_remaining = steps - 1
                    self.dropped_raw_frames += 1
                    observation = (None, False)

        # 2) Perception/transport latency in 20 Hz frames.
        latency = self.latency_frames
        if latency <= 0:
            return observation
        if not self._primed:
            # Assume the target was already being tracked before the episode
            # started: prefill the delay line so startup does not create
            # artificial invalid frames.
            self._queue = deque([observation] * latency)
            self._primed = True
            return observation
        self._queue.append(observation)
        if len(self._queue) <= latency:
            return observation
        return self._queue.popleft()
