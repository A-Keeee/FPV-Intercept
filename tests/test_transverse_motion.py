"""Horizontal transverse geometry and configurable motion/vehicle limits."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from numpy.testing import assert_allclose

from simulator.config import get_value, load_config as _load_config, set_value
from simulator.engine import simulate
from simulator.plant import State, advance
from simulator.ros_source import parameter_audit
from simulator.targets import Target


def load_config(path=None, overrides=()):
    """These regression cases exercise the preserved original PNG path."""
    args = {} if path is None else {"path": path}
    return _load_config(**args, overrides=["controller.method=png", *overrides])


class TransverseMotion(unittest.TestCase):
    def test_both_translation_modes_remain_horizontal_and_perpendicular(self):
        own = np.array([4., -3., -8.])
        position = np.array([17., 6., -5.])
        separation = position-own
        for mode in ("constant_velocity", "constant_acceleration"):
            c = load_config()["target"]
            c.update(mode=mode, position=position.tolist(), speed=1.7, accel=.3)
            target = Target(c, 40., 42, own)
            for t in (0., 1., 7.25, 30.):
                p, v, a = target.state(t)
                self.assertAlmostEqual(p[2], position[2])
                self.assertAlmostEqual(float(v@separation), 0., places=11)
                self.assertAlmostEqual(float(a@separation), 0., places=11)
                self.assertAlmostEqual(float((p-position)@separation), 0., places=10)
                n = target.transverse_direction
                actual_accel = .3 if mode == "constant_acceleration" else 0.
                assert_allclose(p, position+n*(1.7*t+.5*actual_accel*t*t))
                assert_allclose(v, n*(1.7+actual_accel*t))
                assert_allclose(a, n*actual_accel)

    def test_default_geometry_is_east_west_translation(self):
        c = load_config()
        for mode in ("constant_velocity", "constant_acceleration"):
            c["target"].update(mode=mode, speed=2., accel=.5)
            target = Target(c["target"], 40., 42, c["initial"]["self_position"])
            assert_allclose(target.transverse_direction, [0., 1., 0.])
            p, v, _ = target.state(4.)
            self.assertEqual(p[0], 20.)
            self.assertEqual(p[2], -5.)
            self.assertEqual(p[1], 12. if mode == "constant_acceleration" else 8.)
            self.assertEqual(v[1], 4. if mode == "constant_acceleration" else 2.)

    def test_signed_acceleration_can_brake_stop_and_reverse(self):
        c = load_config()["target"]
        c.update(mode="constant_acceleration", speed=2., accel=-.5)
        target = Target(c, 40., 42)
        self.assertEqual(target.state(4.)[1][1], 0.)
        self.assertLess(target.state(5.)[1][1], 0.)
        c["speed"] = -2.
        self.assertLess(Target(c, 40., 42).state(0.)[1][1], 0.)

    def test_zero_initial_speed_still_has_defined_acceleration_direction(self):
        c = load_config()["target"]
        c.update(mode="constant_acceleration", speed=0., accel=.5)
        target = Target(c, 40., 42)
        assert_allclose(target.state(2.)[0], np.array(c["position"])+[0., 1., 0.])
        assert_allclose(target.state(2.)[1], [0., 1., 0.])

    def test_vertical_initial_separation_has_deterministic_fallback(self):
        c = load_config()["target"]
        c["position"] = [2., 3., -5.]
        target = Target(c, 40., 42, [2., 3., -9.])
        assert_allclose(target.transverse_direction, [0., 1., 0.])
        self.assertTrue(np.all(np.isfinite(target.state(10.))))

    def test_engine_uses_actual_initial_self_position(self):
        c = load_config(overrides=["source.sync_camera_resolution=true", "initial.self_position=[5,-7,-6]", "target.position=[17,2,-5]",
                                   "target.speed=2", "simulation.duration=1.0"])
        result = simulate(c)
        separation = np.array(c["target"]["position"])-c["initial"]["self_position"]
        velocity = result.vector("target_v")
        assert_allclose(velocity@separation, 0., atol=1e-12)
        assert_allclose(np.linalg.norm(velocity, axis=1), 2., atol=1e-12)
        self.assertTrue(parameter_audit(c)["identical"])

    def test_model_acceleration_limit_is_independent_of_command_slew(self):
        c = load_config()["plant"]
        c.update(max_accel_xy=.4, max_accel_z=.2)
        state = State(np.zeros(3), np.zeros(3), 0.)
        acceleration = advance(state, np.array([20., 10., 10.]), 0., .005, c)
        self.assertAlmostEqual(np.linalg.norm(acceleration[:2]), .4)
        self.assertAlmostEqual(acceleration[2], .2)

    def test_vector_components_are_editable_without_overwriting_other_axes(self):
        c = load_config(overrides=["initial.self_velocity.0=1.5", "initial.self_velocity.2=-0.2"])
        assert_allclose(c["initial"]["self_velocity"], [1.5, 0., -.2])
        set_value(c, "target.velocity.1", 2.)
        self.assertEqual(get_value(c, "target.velocity.1"), 2.)
        self.assertEqual(c["target"]["velocity"][0], .8)

    def test_old_vector_configuration_retains_its_explicit_world_trajectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"old.yaml"
            path.write_text("target:\n  velocity: [2, 0, 0]\n")
            c = load_config(path)
            self.assertEqual(c["target"]["translation_frame"], "world_vector")
            assert_allclose(Target(c["target"], 40., 42).state(1.)[1], [2., 0., 0.])


if __name__ == "__main__":
    unittest.main()
