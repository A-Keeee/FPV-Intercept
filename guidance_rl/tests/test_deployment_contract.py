from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_ros_node_enforces_v5_2_onnx_action_and_reset_contract():
    source = (ROOT / "src/uav_rl_guidance/src/rl_guidance_v6_node.cpp").read_text(encoding="utf-8")
    assert '"recurrent_reset_contract_version"' in source
    assert 'std::string(recurrent_reset_contract_version.get()) != "2"' in source
    assert '"feature_version"' in source
    assert 'std::string(feature_version.get()) != "5"' in source
    assert '"dataset_schema_version"' in source
    assert 'std::string(dataset_schema_version.get()) != "8"' in source
    assert '"action_contract_version"' in source
    assert 'std::string(action_contract_version.get()) != "2"' in source
    assert '"ned_acceleration_plus_relative_yaw_reference"' in source
    assert 'std::array<float, 26> buildObservation(bool valid)' in source
    assert 'msg.yaw = static_cast<float>(last_published_yaw_ref_)' in source
    assert 'msg.yawspeed = nan' in source
    assert 'double reference_yaw' in source
    assert 'job.reference_yaw = yaw_' in source
    assert 'result.reference_yaw +' in source
    assert "0.0, 1.0, 0.0};" in source
    assert "1.0, 0.0, 0.0, 0.0, 1.0, 0.0" in source


def test_camera_geometry_contract_is_upright_optical_to_frd():
    from guidance_rl.geometry import R_C2B
    import numpy as np
    assert np.allclose(R_C2B, [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    for package, header in (
        ("uav_rl_guidance", ROOT / "src/uav_rl_guidance/include/uav_rl_guidance/svpn_ttc_controller.hpp"),
        ("uav_vision_svpn_ttc", ROOT / "src/uav_vision_svpn_ttc/include/uav_vision_svpn_ttc_accel/svpn_ttc_controller.hpp"),
    ):
        text = header.read_text(encoding="utf-8")
        block = text.split("inline Eigen::Matrix3d cameraToBody()", 1)[1].split("return r;", 1)[0]
        assert "r << 0.0, 0.0, 1.0," in block, package
        assert "1.0, 0.0, 0.0," in block, package
        assert "0.0, 1.0, 0.0;" in block, package
        assert "-1.0, 0.0, 0.0" not in block, package


def test_ros_node_resets_gru_on_explicit_track_lost_entry_and_reacquisition():
    source = (ROOT / "src/uav_rl_guidance/src/rl_guidance_v6_node.cpp").read_text(encoding="utf-8")
    intercept = source.split("void handleIntercept(double dt)", 1)[1].split(
        "void handleTrackLost(double dt)", 1)[0]
    lost_branch = intercept.split("if (lost_frames_ >= lost_threshold_)", 1)[1].split(
        "if (lost_frames_ >= coast_threshold_)", 1)[0]
    assert "resetPolicyState();" in lost_branch
    assert "search_yaw_initialized_" in source


def test_ros_parameters_match_python_v5_2_state_machine_and_rates():
    params = (ROOT / "src/uav_rl_guidance/config/params.yaml").read_text(encoding="utf-8")
    gym_config = (ROOT / "configs/svpn_ttc_v5_2.yaml").read_text(encoding="utf-8")
    assert "policy_update_hz: 20.0" in params
    assert "repeat_latest_observation: false" in params
    assert "control_hz: 200.0" in params
    assert "policy_yaw_delta_max_rad: 3.141592653589793" in params
    assert "coast_thresh: 30" in params
    assert "lost_thresh: 90" in params
    assert "coast_steps: 30" in gym_config
    assert "lost_steps: 90" in gym_config


def test_lost_frames_are_counted_once_per_20hz_policy_frame():
    source = (ROOT / "src/uav_rl_guidance/src/rl_guidance_v6_node.cpp").read_text(encoding="utf-8")
    assert "++lost_frames_" not in source
    assert "lost_frames_ = std::max(lost_frames_, lost_threshold_)" not in source
    assert "lost_frames_ = std::min(lost_frames_ + 1, lost_threshold_ + 1);" in source
    assert "lost_frames_ = 0;" in source
    assert source.index("lost_frames_ = std::min(lost_frames_ + 1, lost_threshold_ + 1);") < source.index(
        "if (!attitude_ready_) return;")
    svpn_source = (ROOT / "src/uav_vision_svpn_ttc/src/uav_vision_svpn_ttc_accel.cpp").read_text(encoding="utf-8")
    assert "++lost_frames_" not in svpn_source
    assert "std::min(lost_frames_ + 1, lost_threshold_ + 1)" in svpn_source


def test_async_policy_result_age_uses_observation_submission_time():
    source = (ROOT / "src/uav_rl_guidance/src/rl_guidance_v6_node.cpp").read_text(encoding="utf-8")
    assert "result.submitted_at = job.submitted_at;" in source
    assert "observation_age_s <= max_policy_result_age_s_" in source
    assert "policy observation exceeded max_policy_result_age_s" in source
