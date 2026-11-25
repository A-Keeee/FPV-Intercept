"""Numerical and port-regression checks; no ROS or live vehicle connections."""
import math
import unittest

import numpy as np
from numpy.testing import assert_allclose

from simulator.config import load_config as _load_config, modified
from simulator.controller import SetpointLimiter, VisualPNG
from simulator.engine import segment_event, simulate
from simulator.geometry import Observation, observe, rotation, wrap
from simulator.plant import State, advance
from simulator.targets import MODES, Target


def ray(elevation, azimuth):
    return np.array([math.cos(elevation)*math.sin(azimuth),
                     math.cos(elevation)*math.cos(azimuth), math.sin(elevation)])


def load_config(path=None, overrides=()):
    """These regression cases exercise the preserved original PNG path."""
    args = {} if path is None else {"path": path}
    return _load_config(**args, overrides=["controller.method=png", *overrides])


class Trajectories(unittest.TestCase):
    def setUp(self):
        self.c = load_config()["target"]

    def test_every_mode_has_same_initial_position(self):
        for mode in MODES:
            c = dict(self.c, mode=mode)
            target = Target(c, 40., 42)
            assert_allclose(target.state(0)[0], c["position"], err_msg=mode)

    def test_translation_is_analytic_without_hidden_boundary_or_speed_clip(self):
        t = 100.
        for mode in ("constant_velocity", "constant_acceleration"):
            c = dict(self.c, mode=mode, translation_frame="world_vector")
            p, v, a = Target(c, t, 42).state(t)
            acc = np.array(c["acceleration"]) if mode == "constant_acceleration" else np.zeros(3)
            assert_allclose(p, np.array(c["position"])+np.array(c["velocity"])*t+.5*acc*t*t)
            assert_allclose(v, np.array(c["velocity"])+acc*t)
            assert_allclose(a, acc)

    def test_velocity_and_acceleration_are_derivatives(self):
        for mode in MODES:
            c = dict(self.c, mode=mode, velocity=[.8, .4, -.15])
            target = Target(c, 40., 42)
            t, h = 1.234, 1e-5  # away from zigzag and random-interval transitions
            p0, v0, _ = target.state(t-h)
            p1, v1, _ = target.state(t+h)
            _, v, a = target.state(t)
            assert_allclose((p1-p0)/(2*h), v, atol=1e-8, err_msg=mode)
            assert_allclose((v1-v0)/(2*h), a, atol=1e-8, err_msg=mode)

    def test_random_trajectory_is_reproducible_and_bounded(self):
        c = dict(self.c, mode="random_walk")
        a, b, other = [Target(c, 40., seed) for seed in (42, 42, 43)]
        for t in np.linspace(0, 40, 401):
            assert_allclose(a.state(t), b.state(t), atol=0)
            self.assertLessEqual(np.linalg.norm(a.state(t)[1][:2]), c["random_speed_limit"]+1e-12)
        self.assertGreater(np.linalg.norm(a.state(4)[0]-other.state(4)[0]), .01)

    def test_zigzag_position_is_continuous_at_turns(self):
        c = dict(self.c, mode="zigzag")
        target = Target(c, 40., 42)
        for t in (2., 4., 6.):
            assert_allclose(target.state(t-1e-9)[0], target.state(t+1e-9)[0], atol=1e-7)


class CameraAndController(unittest.TestCase):
    def test_camera_roundtrip_with_rotated_vehicle(self):
        c = load_config()["observer"]
        c["camera_offset_body"] = [0., 0., 0.]
        attitude = (.12, -.25, .8)
        body = np.array([10., 1., -.5])
        r = rotation(*attitude) @ body
        ob = observe(np.zeros(3), r, attitude, c)
        assert_allclose(ob.los_ned, r/np.linalg.norm(r), atol=1e-14)
        assert_allclose([ob.ex, ob.ey], [c["focal_length"]*.1, -c["focal_length"]*.05])
        self.assertTrue(ob.in_fov)

    def test_fov_and_perfect_observations_are_separate(self):
        c = load_config()["observer"]
        c.update(mode="ideal", camera_offset_body=[0., 0., 0.])
        for r in ([1., 2., 0.], [-1., 0., 0.]):
            ob = observe(np.zeros(3), r, (0, 0, 0), c)
            self.assertTrue(ob.valid)
            self.assertFalse(ob.in_fov)
            self.assertFalse(observe(np.zeros(3), r, (0, 0, 0), dict(c, mode="fov")).valid)
            self.assertTrue(np.all(np.isfinite([ob.ex, ob.ey])))

    def test_cpp_equations_fixture(self):
        # Hand-computed fixture from original png_calculate/handle_intercept.
        c = load_config()["controller"]
        png = VisualPNG(c)
        png.update(Observation(ray(.1, 1.2), 20., -10., True, True))
        assert_allclose(png.angles, [.1, 1.2], atol=1e-14)
        self.assertAlmostEqual(png.yaw_rate, .04)
        png.update(Observation(ray(.13, 1.16), 25., -8., True, True))
        assert_allclose(png.angles, [.22, 1.04], atol=1e-14)
        self.assertAlmostEqual(png.yaw_rate, .051)
        v, _ = png.command(np.array([1., 0., 0.]))
        assert_allclose(v, (2*ray(.22, 1.04)).astype(np.float32), atol=1e-14)

    def test_threshold_accumulates_and_angle_wrap_is_shortest(self):
        c = load_config()["controller"]
        png = VisualPNG(c)
        for az in (3.13, 3.14):
            png.update(Observation(ray(0., az), 0., 0., True, True))
        self.assertAlmostEqual(png.angles[1], 3.13)
        png.update(Observation(ray(0., -3.13), 0., 0., True, True))
        self.assertAlmostEqual(png.angles[1], 3.13+4*(2*math.pi-6.26))

    def test_exact_pi_preserves_original_cpp_boundary_sign(self):
        self.assertEqual(wrap(math.pi), math.pi)
        self.assertEqual(wrap(-math.pi), -math.pi)
        self.assertEqual(wrap(3*math.pi), math.pi)

    def test_limiter_invalid_input_and_delayed_step_match_cpp(self):
        c = load_config()["controller"]
        limiter = SetpointLimiter(c, [float("nan"), 1., 2.], float("inf"))
        v, yaw = limiter.update([float("nan"), 3., 4.], float("inf"), float("nan"))
        assert_allclose(v, [0., 0., 0.])
        self.assertEqual(yaw, 0.)
        v, yaw = limiter.update([3., 0., 0.], 1., 5.)
        assert_allclose(v, [c["max_accel_xy"]*.05, 0., 0.])
        self.assertAlmostEqual(yaw, c["max_yaw_accel"]*.05)

    def test_command_norm_and_slew_constraints_during_large_turns(self):
        c = load_config()["controller"]
        limiter = SetpointLimiter(c, np.zeros(3))
        rng = np.random.default_rng(10)
        for _ in range(500):
            old_v, old_yaw = limiter.velocity.copy(), limiter.yaw_rate
            v, yaw = limiter.update(rng.normal(0., 10., 3), rng.normal(0., 10.), .005)
            self.assertLessEqual(np.linalg.norm(v), c["speed_cmd"]+1e-12)
            self.assertLessEqual(abs(v[2]), c["max_vertical_speed"]+1e-12)
            self.assertLessEqual(np.linalg.norm((v-old_v)[:2]), c["max_accel_xy"]*.005+1e-12)
            self.assertLessEqual(abs(v[2]-old_v[2]), c["max_accel_z"]*.005+1e-12)
            self.assertLessEqual(abs(yaw-old_yaw), c["max_yaw_accel"]*.005+1e-12)
            self.assertLessEqual(abs(yaw), c["max_yaw_rate"]+1e-12)


class NumericalLoop(unittest.TestCase):
    def test_first_order_plant_matches_analytic_step_response(self):
        c = load_config()["plant"]
        c.update(max_accel_xy=1e6, max_accel_z=1e6, attitude_from_accel=False)
        state = State(np.zeros(3), np.zeros(3), 0.)
        for _ in range(100):
            advance(state, np.array([2., 1., .5]), .4, .01, c)
        tau = c["velocity_tau"]
        assert_allclose(state.velocity, np.array([2., 1., .5])*(1-math.exp(-1/tau)), atol=1e-13)
        assert_allclose(state.position, np.array([2., 1., .5])*(1-tau*(1-math.exp(-1/tau))), atol=1e-13)
        self.assertAlmostEqual(state.yaw, .4*(1-c["yaw_tau"]*(1-math.exp(-1/c["yaw_tau"]))))

    def test_segment_detects_crossing_with_both_endpoints_outside(self):
        minimum, entry = segment_event(np.array([2., 0, 0]), np.array([-2., 0, 0]), .8)
        self.assertAlmostEqual(minimum, 0.)
        self.assertAlmostEqual(entry, .3)

    def test_analytic_straight_line_success_time(self):
        c = load_config()
        c["plant"].update(model="ideal", attitude_from_accel=False)
        c["target"].update(mode="hover", position=[10., 0., 0.])
        c["initial"].update(self_position=[0., 0., 0.], self_velocity=[2., 0., 0.])
        c["controller"].update(speed_cmd=2., d_gain=0.)
        c["observer"]["camera_offset_body"] = [0., 0., 0.]
        r = simulate(c)
        self.assertTrue(r.summary["hit"])
        self.assertAlmostEqual(r.summary["hit_time_s"], 4.6, places=10)
        self.assertAlmostEqual(r.column("distance_m")[-1], .8, places=10)

    def test_initial_success_has_no_integration_step(self):
        c = load_config()
        c["target"]["position"] = c["initial"]["self_position"].copy()
        r = simulate(c)
        self.assertEqual(r.summary["hit_time_s"], 0.)
        self.assertEqual(len(r.data), 1)

    def test_closed_loop_converges_when_dt_is_halved(self):
        c = load_config()
        coarse = simulate(c)
        fine = simulate(modified(c, "simulation.dt", .0025))
        self.assertTrue(coarse.summary["hit"] and fine.summary["hit"])
        self.assertLess(abs(coarse.summary["hit_time_s"]-fine.summary["hit_time_s"]), .02)

    def test_seeded_closed_loop_repeatability(self):
        c = load_config(overrides=["target.mode=random_walk", "simulation.duration=2.0"])
        assert_allclose(simulate(c).data, simulate(c).data, atol=0)

    def test_impossible_faster_receding_target_is_reported_as_failure(self):
        c = load_config(overrides=["target.translation_frame=world_vector", "target.velocity=[10,0,0]", "simulation.duration=2.0"])
        r = simulate(c)
        self.assertFalse(r.summary["hit"])
        self.assertIsNone(r.summary["hit_time_s"])
        self.assertGreater(r.summary["final_distance_m"], r.column("distance_m")[0])

    def test_fov_loss_brakes_then_searches(self):
        c = load_config(overrides=["observer.mode=fov", "simulation.duration=4.0",
                                   "target.mode=constant_velocity", "target.speed=10",
                                   "controller.max_yaw_rate=0.01", "controller.max_yaw_accel=0.01"])
        r = simulate(c)
        phases = set(r.column("phase"))
        self.assertTrue({1., 2., 3., 4.}.issubset(phases))

    def test_all_target_modes_produce_finite_logs(self):
        c = load_config(overrides=["simulation.duration=2.0"])
        for mode in MODES:
            c["target"]["mode"] = mode
            r = simulate(c)
            self.assertTrue(np.all(np.isfinite(r.data)), mode)

    def test_invalid_configuration_is_rejected(self):
        for override in ("simulation.dt=0.003", "controller.speed_cmd=-1", "controller.unknown=4",
                         "simulation.seed=-2", "observer.mode=unknown"):
            with self.assertRaises(ValueError, msg=override):
                load_config(overrides=[override])


if __name__ == "__main__":
    unittest.main()
