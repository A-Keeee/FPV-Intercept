import math
from types import SimpleNamespace
import numpy as np

from guidance_rl.features import (
    OBS_DIM, FEATURE_NAMES, OBS_INDEX, FeatureBuilder, wrap_angle,
)
from guidance_rl.svpn_ttc import CameraModel


def _output():
    return SimpleNamespace(
        los_ned=np.array([0.0, 2.0, 0.0]),
        los_angular_velocity_ned=np.array([1.0, -1.0, 0.5]),
        optical_ttc_s=4.0,
        ttc_valid=True,
        ttc_confidence=0.8,
        fov_margin_x_rad=0.1,
        fov_margin_y_rad=0.2,
        fov_risk=0.4,
    )


def test_v4_feature_contract_exactly_26_dimensions_and_unique_names():
    assert OBS_DIM == 26
    assert len(FEATURE_NAMES) == 26
    assert len(set(FEATURE_NAMES)) == 26
    assert OBS_INDEX["detection_valid"] == 10
    assert OBS_INDEX["los_n"] == 12
    assert OBS_INDEX["sin_yaw_error"] == 21
    assert OBS_INDEX["previous_accel_d_norm"] == 25


def test_bbox_area_aspect_ttc_los_yaw_and_action_history_features():
    cam = CameraModel()
    builder = FeatureBuilder(cam)
    obs = builder.build(
        (500, 700, 40, 20), _output(),
        velocity=np.array([4.0, -2.0, 1.0]),
        roll=0.4, pitch=-0.2, yaw=0.0, dt=0.05,
        previous_action=np.array([0.1, -0.2, 0.3, -0.4]),
    )
    assert obs.shape == (26,)
    assert np.isfinite(obs).all()
    logw = (math.log(40.0) - math.log(20.0)) / 2.0
    logh = (math.log(20.0) - math.log(20.0)) / 2.0
    assert np.isclose(obs[2], logw + logh)
    assert np.isclose(obs[3], logw - logh)
    assert np.isclose(obs[4], 4.0 / 30.0)
    assert obs[5] == 1.0 and np.isclose(obs[6], 0.8)
    assert np.allclose(obs[12:15], [0.0, 1.0, 0.0])
    assert np.allclose(obs[15:18], [0.5, -0.5, 0.25])
    assert np.allclose(obs[18:21], [0.5, -0.25, 0.125])
    assert np.isclose(obs[21], 1.0, atol=1e-6)
    assert np.isclose(obs[22], 0.0, atol=1e-6)
    assert np.allclose(obs[23:26], [0.1, -0.2, 0.3])


def test_invalid_detection_marks_visibility_and_ttc_invalid_but_keeps_context():
    builder = FeatureBuilder(CameraModel())
    first = builder.build((500, 700, 40, 20), _output(), [1, 0, 0], 0, 0, 0, 0.05)
    second = builder.build(None, _output(), [1, 0, 0], 0, 0, 0, 0.30)
    assert first[10] == 1.0
    assert second[10] == 0.0
    assert second[11] > first[11]
    assert second[5] == 0.0
    assert second[6] == 0.0
    assert np.allclose(second[:4], first[:4])


def test_wrap_angle_range():
    assert -math.pi <= wrap_angle(8.0) < math.pi
