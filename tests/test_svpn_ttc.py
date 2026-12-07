import math
import tempfile
import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from simulator.config import load_config
from simulator.svpn_ttc import (
    R_C2B, BoxFOVPredictor, OpticalTTCObserver, SVPNTTCController,
    SphericalBearingObserver
)


def config():
    observer = {
        "focal_length": 1000.0, "image_width": 1600, "image_height": 900
    }
    svpn = {
        "nominal_forward_speed_mps": 3.0,
        "cruise_acceleration_mps2": 1.5,
        "drag_coefficient_s_inv": 0.5,
        "max_total_acceleration_mps2": 6.0,
        "max_lateral_acceleration_mps2": 4.5,
        "navigation_gain_base": 3.5,
        "navigation_gain_min": 2.5,
        "navigation_gain_max": 4.5,
        "ttc_gain_horizon_s": 1.5,
        "ttc_speed_horizon_s": 2.0,
        "min_cruise_factor": 0.55,
        "los_filter_tau_s": 0.01,
        "los_max_gap": 0.30,
        "scale_window_s": 0.6,
        "scale_min_samples": 5,
        "scale_gamma_min": 0.02,
        "scale_confidence_min": 0.35,
        "scale_shape_rate_sigma": 0.5,
        "scale_log_residual_sigma": 0.025,
        "scale_max_age": 0.25,
        "scale_reset_gap": 0.5,
        "truncated_confidence_scale": 0.65,
        "ttc_max_s": 30.0,
        "fov_prediction_horizon_s": 0.35,
        "fov_margin_deg": 2.0,
        "fov_warn_deg": 10.0,
        "fov_hard_deg": -2.0,
        "visibility_gain": 1.0,
        "visibility_time_constant_s": 1.0,
        "fov_throttle_gain": 0.4,
        "attitude_gain": 4.0
    }
    return {"observer": observer, "svpn_ttc": svpn}


def box(t, w, h, valid=True, confidence=0.99, truncated=False):
    return SimpleNamespace(
        timestamp=t, width=w, height=h, valid=valid,
        confidence=confidence, truncated=truncated,
        u=800.0, v=450.0
    )


class SphericalObserverTests(unittest.TestCase):
    def test_constant_azimuth_rate_has_correct_sign_and_axis(self):
        obs = SphericalBearingObserver(filter_tau=0.001, max_gap=0.5)
        omega = 0.4
        dt = 0.05
        n0 = np.array([1.0, 0.0, 0.0])
        n1 = np.array([math.cos(omega*dt), math.sin(omega*dt), 0.0])
        obs.update(n0, 0.0)
        estimate = obs.update(n1, dt)
        self.assertGreater(estimate[2], 0.0)
        self.assertAlmostEqual(estimate[2], omega, delta=0.02)
        self.assertAlmostEqual(float(estimate @ n1), 0.0, places=8)

    def test_gap_resets_rate_instead_of_differentiating_stale_bearings(self):
        obs = SphericalBearingObserver(filter_tau=0.05, max_gap=0.2)
        obs.update([1, 0, 0], 0.0)
        obs.update([0.99, 0.1, 0], 0.05)
        reset = obs.update([0, 1, 0], 1.0)
        np.testing.assert_allclose(reset, np.zeros(3), atol=1e-12)


class OpticalTtcTests(unittest.TestCase):
    def test_ttc_is_invariant_to_unknown_physical_target_size(self):
        c = config()
        obs_a = OpticalTTCObserver(c["observer"], c["svpn_ttc"])
        obs_b = OpticalTTCObserver(c["observer"], c["svpn_ttc"])
        fx = c["observer"]["focal_length"]
        results_a, results_b = None, None
        for k in range(20):
            t = k / 30.0
            depth = 20.0 - 2.0*t
            results_a = obs_a.update(box(t, fx*0.4/depth, fx*0.12/depth))
            results_b = obs_b.update(box(t, fx*1.2/depth, fx*0.36/depth))
        self.assertTrue(results_a.valid)
        self.assertTrue(results_b.valid)
        self.assertAlmostEqual(results_a.ttc_s, results_b.ttc_s, delta=1e-6)
        midpoint_depth = 20.0 - 2.0*(t - 0.25)
        self.assertAlmostEqual(results_a.ttc_s, midpoint_depth/2.0, delta=0.15)

    def test_stale_box_measurement_cannot_produce_valid_ttc(self):
        c = config()
        obs = OpticalTTCObserver(c["observer"], c["svpn_ttc"])
        result = None
        for k in range(12):
            t = k/30.0
            depth = 20.0 - 2.0*t
            result = obs.update(box(t, 1000*0.5/depth, 1000*0.2/depth), query_time=t)
        stale = obs.update(box(0.366, 30.0, 12.0),
                           query_time=1.0)
        self.assertFalse(stale.valid)

    def test_receding_or_nonexpanding_target_has_no_positive_ttc(self):
        c = config()
        obs = OpticalTTCObserver(c["observer"], c["svpn_ttc"])
        result = None
        for k in range(15):
            t = k/30.0
            result = obs.update(box(t, 20.0, 10.0))
        self.assertFalse(result.valid)
        self.assertTrue(math.isinf(result.ttc_s))

    def test_truncated_box_reduces_confidence(self):
        c = config()
        a = OpticalTTCObserver(c["observer"], c["svpn_ttc"])
        b = OpticalTTCObserver(c["observer"], c["svpn_ttc"])
        ra = rb = None
        for k in range(15):
            t = k/30.0
            depth = 20.0 - 2*t
            w, h = 1000*0.5/depth, 1000*0.2/depth
            ra = a.update(box(t, w, h, truncated=False))
            rb = b.update(box(t, w, h, truncated=True))
        self.assertLess(rb.confidence, ra.confidence)


class FovAndControllerTests(unittest.TestCase):
    def test_centered_box_can_be_fov_infeasible_due_to_its_own_size(self):
        c = config()
        fov = BoxFOVPredictor(c["observer"], c["svpn_ttc"])
        # Camera ray is centred, but a 1900 px wide box exceeds a 1600 px image.
        result = fov.update([0, 0, 1], box(0.0, 1900.0, 200.0), type(
            "Scale", (), {"gamma_w": 0.0, "gamma_h": 0.0, "confidence": 0.99}
        )())
        self.assertLess(result.margin_x_rad, 0.0)
        self.assertTrue(result.infeasible)

    def test_truncated_box_forces_maximum_visibility_risk(self):
        c = config()
        fov = BoxFOVPredictor(c["observer"], c["svpn_ttc"])
        scale = type("Scale", (), {"gamma_w": 0.0, "gamma_h": 0.0,
                                   "confidence": 0.99})()
        result = fov.update([0.2, 0.0, 1.0], box(0.0, 200.0, 80.0, truncated=True), scale)
        self.assertEqual(result.risk, 1.0)

    def test_pn_sign_is_consistent_with_lateral_intercept_correction(self):
        c = config()
        controller = SVPNTTCController(c)
        # Camera ray corresponding to a target whose world azimuth increases.
        n0 = np.array([1.0, 0.0, 0.0])
        n1 = np.array([math.cos(0.01), math.sin(0.01), 0.0])
        ray0 = R_C2B.T @ n0
        ray1 = R_C2B.T @ n1
        m0 = box(0.0, 20.0, 10.0)
        m1 = box(0.05, 20.0, 10.0)
        controller.update(ray0, m0, np.eye(3), 0.0)
        out = controller.update(ray1, m1, np.eye(3), 0.05)
        self.assertGreater(out.pn_acceleration_ned[1], 0.0)

    def test_controller_interface_contains_no_target_range_or_velocity(self):
        import inspect
        params = set(inspect.signature(SVPNTTCController.update).parameters)
        self.assertEqual(
            params,
            {"self", "camera_ray", "box_measurement", "own_attitude", "timestamp"}
        )

    def test_controller_outputs_finite_bounded_acceleration(self):
        c = config()
        controller = SVPNTTCController(c)
        n = np.array([1.0, 0.05, 0.0])
        ray = R_C2B.T @ n
        out = None
        for k in range(12):
            t = k/30.0
            out = controller.update(ray, box(t, 40.0+k*0.5, 20.0+k*0.25),
                                    np.eye(3), t)
        self.assertTrue(np.all(np.isfinite(out.acceleration_ned)))
        self.assertLessEqual(np.linalg.norm(out.acceleration_ned),
                             c["svpn_ttc"]["max_total_acceleration_mps2"]+1e-9)
        self.assertGreaterEqual(out.navigation_gain,
                                c["svpn_ttc"]["navigation_gain_min"])
        self.assertLessEqual(out.navigation_gain,
                             c["svpn_ttc"]["navigation_gain_max"])


class SVPNTTCLiveTests(unittest.TestCase):
    def test_select_edit_and_apply_svpn_parameters(self):
        from simulator.live import LiveWindow

        try:
            root = tk.Tk()
        except tk.TclError:
            self.skipTest("No display")
        root.withdraw()
        initial = load_config(overrides=["source.sync=false", "controller.method=png",
                                         "simulation.duration=0.10"])
        with tempfile.TemporaryDirectory() as directory:
            window = LiveWindow(initial, directory, root=root)
            try:
                keys = {f"svpn_ttc.{name}" for name in initial["svpn_ttc"]}
                self.assertTrue(keys.issubset(window.entries))
                self.assertTrue(all(window.entry_widgets[key].instate(["disabled"]) for key in keys))

                window.method.set("svpn_ttc")
                self.assertEqual(window.parameters.tab("current", "text"), "SVPN-TTC")
                self.assertTrue(all(window.entry_widgets[key].instate(["!disabled"]) for key in keys))
                self.assertTrue(window.entry_widgets["isb_nmpc.control_period"].instate(["disabled"]))
                self.assertTrue(window.entry_widgets["isb_nmpc.max_thrust"].instate(["!disabled"]))
                self.assertTrue(window.shape_widget.instate(["readonly", "!disabled"]))
                samples = window.entry_widgets["svpn_ttc.scale_min_samples"]
                samples.delete(0, "end")
                samples.insert(0, "7")
                window.entries["svpn_ttc.scale_window_s"].set("0.7")
                window.sensor_shape.set("billboard")
                window.restart()
                self.assertEqual(window.config["svpn_ttc"]["scale_min_samples"], 7)
                self.assertIsInstance(window.config["svpn_ttc"]["scale_min_samples"], int)
                self.assertEqual(window.config["svpn_ttc"]["scale_window_s"], 0.7)
                self.assertEqual(window.config["scale_sensor"]["shape"], "billboard")
                self.assertIn("SVPN-TTC", window.parity_text.get())
                window.advance_to(1.0)
                self.assertEqual(window.result.summary["controller_method"], "svpn_ttc")

                window.entries["svpn_ttc.scale_min_samples"].set("7.5")
                with patch("simulator.live.messagebox.showerror") as show_error:
                    window.restart()
                    show_error.assert_called_once()
                    self.assertIn("svpn_ttc.scale_min_samples", show_error.call_args.args[1])
                self.assertEqual(window.config["svpn_ttc"]["scale_min_samples"], 7)

                window.method.set("png")
                self.assertTrue(samples.instate(["disabled"]))
                window.restart()
                self.assertEqual(window.config["controller"]["method"], "png")
            finally:
                window.close()


if __name__ == "__main__":
    unittest.main()
