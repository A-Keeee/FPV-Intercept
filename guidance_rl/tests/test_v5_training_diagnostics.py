import numpy as np

from guidance_rl.config import load_config
from guidance_rl.features import OBS_DIM, OBS_INDEX
from guidance_rl.envs.intercept_env import fov_risk_penalty
from guidance_rl.train.train_bc import make_random_candidates


def test_fov_reward_uses_fov_risk_not_detection_age():
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[OBS_INDEX["fov_risk"]] = 0.8
    obs[OBS_INDEX["detection_age_norm"]] = 0.0
    assert np.isclose(fov_risk_penalty(obs, 0.2), -0.128)

    obs[OBS_INDEX["fov_risk"]] = 0.1
    obs[OBS_INDEX["detection_age_norm"]] = 1.0
    assert np.isclose(fov_risk_penalty(obs, 0.2), -0.002)


def test_risk_aware_candidate_priority_uses_fov_and_urgent_ttc():
    cfg = load_config()
    obs = np.zeros((8, OBS_DIM), dtype=np.float32)
    obs[:, OBS_INDEX["detection_valid"]] = 1.0
    obs[:, OBS_INDEX["fov_risk"]] = 0.1
    obs[:, OBS_INDEX["ttc_norm"]] = 0.8
    obs[:, OBS_INDEX["ttc_valid"]] = 0.0
    obs[4:, OBS_INDEX["ttc_norm"]] = 0.02
    obs[4:, OBS_INDEX["ttc_valid"]] = 1.0
    candidates = make_random_candidates(
        np.asarray([8]), 4, np.asarray([1,0,0,0,1,0,0,0], dtype=np.float32),
        np.asarray(["circle"]), obs, np.ones(8, dtype=np.float32),
        fov_risk_threshold=cfg.bc.fov_risk_threshold,
        ttc_urgent_threshold=cfg.bc.ttc_urgent_threshold)
    assert len(candidates) >= 2
    assert max(c["risk"] for c in candidates) > 0.0
