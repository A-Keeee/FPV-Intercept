"""Export a V5.2 GRU Actor (NED acceleration + relative yaw-reference offset) to ONNX."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from .config import load_config
from .features import (FEATURE_VERSION, OBS_DIM, ACT_DIM, FEATURE_NAMES,
                       ACTION_CONTRACT_VERSION, ACTION_CONTRACT, YAW_DELTA_MAX_RAD)
from .data_contract import RECURRENT_RESET_CONTRACT_VERSION, DATASET_SCHEMA_VERSION
from .geometry import R_C2B
from .models.policy import (ActorCritic, load_actor_checkpoint,
                            checkpoint_policy_rate_hz, validate_checkpoint_for_config)

class ActorStep(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs, h_in):
        raw, h_out = self.actor.forward_raw(obs.unsqueeze(1), h_in)
        return torch.tanh(raw[:, 0, :]), h_out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="src/uav_rl_guidance/models/bc_policy_v5_2.onnx")
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()

    cfg = load_config(a.config)
    model = ActorCritic(cfg.model).cpu().eval()
    ckpt = load_actor_checkpoint(model, a.ckpt, map_location="cpu")
    policy_rate_hz = validate_checkpoint_for_config(ckpt, cfg)
    wrapper = ActorStep(model.actor).eval()
    training_pipeline_version = int(ckpt.get("training_pipeline_version", 0))
    dataset_schema_version = int(ckpt.get("dataset_schema_version", -1))
    if training_pipeline_version < 7:
        raise ValueError(
            f"Checkpoint training_pipeline_version={training_pipeline_version}; expected >= 7 for V5.2.")
    if dataset_schema_version != DATASET_SCHEMA_VERSION:
        raise ValueError(
            f"Checkpoint dataset_schema_version={dataset_schema_version}; "
            f"expected {DATASET_SCHEMA_VERSION}.")
    obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    h = torch.zeros(1, 1, cfg.model.gru_hidden, dtype=torch.float32)
    with torch.no_grad():
        action, h2 = wrapper(obs, h)
    if action.shape != (1, ACT_DIM) or h2.shape != (1, 1, cfg.model.gru_hidden):
        raise RuntimeError("Actor ONNX input/output contract mismatch.")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, (obs, h), str(out),
        input_names=["obs", "h_in"], output_names=["action", "h_out"],
        opset_version=a.opset,
        dynamic_axes={
            "obs": {0: "batch"},
            "h_in": {1: "batch"},
            "action": {0: "batch"},
            "h_out": {1: "batch"},
        },
        do_constant_folding=True,
        dynamo=False,
    )
    camera_signature = [float(cfg.camera.width), float(cfg.camera.height),
                        float(cfg.camera.fx), float(cfg.camera.fy),
                        float(cfg.camera.cx), float(cfg.camera.cy)]
    camera_to_body = np.asarray(R_C2B, dtype=np.float64).tolist()
    meta = {
        "artifact": "V5 SVPN-TTC-conditioned GRU Actor",
        "training_pipeline_version": training_pipeline_version,
        "dataset_schema_version": dataset_schema_version,
        "feature_version": FEATURE_VERSION,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT,
        "yaw_delta_max_rad": YAW_DELTA_MAX_RAD,
        "recurrent_reset_contract_version": RECURRENT_RESET_CONTRACT_VERSION,
        "camera_frame": "roc_fpv_camera_optical",
        "camera_signature": camera_signature,
        "camera_to_body": camera_to_body,
        "obs_dim": OBS_DIM,
        "act_dim": ACT_DIM,
        "gru_hidden": int(cfg.model.gru_hidden),
        "policy_rate_hz": float(policy_rate_hz),
        "loss_recovery_steps": int(getattr(cfg.loss, "policy_recovery_steps", 0)),
        "loss_recovery_window_s": float(
            int(getattr(cfg.loss, "policy_recovery_steps", 0)) * float(cfg.dynamics.dt)),
        "recovery_accel_z_limit_mps2": getattr(
            cfg.loss, "recovery_accel_z_limit_mps2", None),
        "recovery_accel_xy_limit_mps2": getattr(
            cfg.loss, "recovery_accel_xy_limit_mps2", None),
        "feature_names": FEATURE_NAMES,
        "onnx_inputs": {"obs": [1, OBS_DIM], "h_in": [1, 1, int(cfg.model.gru_hidden)]},
        "onnx_outputs": {"action": [1, ACT_DIM], "h_out": [1, 1, int(cfg.model.gru_hidden)]},
        "action_decode": {
            "accel_xy_max": float(cfg.action.accel_xy_max),
            "accel_z_max": float(cfg.action.accel_z_max),
            "yaw_delta_max_rad": float(cfg.action.yaw_delta_max_rad),
            "yaw_reference": "wrap(current_yaw + action[3] * yaw_delta_max_rad)",
            "frame": "NED",
            "units": ["m/s^2", "m/s^2", "m/s^2", "rad_relative_to_current_yaw"],
        },
        "teacher_ttc_observer": vars(cfg.svpn_ttc),
        "actor_feature_ttc_observer": vars(cfg.feature_ttc),
        "feature_config": {
            "age_max_s": float(cfg.features.age_max_s),
            "camera": {
                "fx": float(cfg.camera.fx), "fy": float(cfg.camera.fy),
                "cx": float(cfg.camera.cx), "cy": float(cfg.camera.cy),
                "width": float(cfg.camera.width), "height": float(cfg.camera.height),
            },
        },
        "recurrent_reset": {
            "contract_version": RECURRENT_RESET_CONTRACT_VERSION,
            "semantics": "reset hidden before episode_start, TRACK_LOST entry, reacquired observation, and camera contract changes",
            "dataset_field": "recurrent_reset",
            "dataset_reason_field": "recurrent_reset_reason",
        },
        "source_checkpoint": str(Path(a.ckpt).resolve()),
        "training_global_step": ckpt.get("global_step"),
        "evaluation_summary": ckpt.get("eval_summary"),
        "bc_validation_mse": ckpt.get("bc_val_loss"),
        "note": "Export success is not a flight-readiness certificate. Validate Python/C++ parity and PX4 SITL first.",
    }
    # Embed the feature/camera contract in the ONNX file itself. The C++ node
    # refuses to load an artifact with a missing or mismatched feature version.
    import onnx
    onnx_model = onnx.load(str(out))
    onnx.helper.set_model_props(onnx_model, {
        "feature_version": str(FEATURE_VERSION),
        "action_contract_version": str(ACTION_CONTRACT_VERSION),
        "action_contract": ACTION_CONTRACT,
        "yaw_delta_max_rad": str(YAW_DELTA_MAX_RAD),
        "training_pipeline_version": str(training_pipeline_version),
        "dataset_schema_version": str(dataset_schema_version),
        "recurrent_reset_contract_version": str(RECURRENT_RESET_CONTRACT_VERSION),
        "obs_dim": str(OBS_DIM),
        "act_dim": str(ACT_DIM),
        "gru_hidden": str(int(cfg.model.gru_hidden)),
        "camera_frame": "roc_fpv_camera_optical",
        "camera_signature": json.dumps(camera_signature),
        "camera_to_body": json.dumps(camera_to_body),
        "policy_rate_hz": str(policy_rate_hz),
        "loss_recovery_window_s": str(float(
            int(getattr(cfg.loss, "policy_recovery_steps", 0)) * float(cfg.dynamics.dt))),
        "recovery_accel_z_limit_mps2": str(getattr(
            cfg.loss, "recovery_accel_z_limit_mps2", None)),
        "recovery_accel_xy_limit_mps2": str(getattr(
            cfg.loss, "recovery_accel_xy_limit_mps2", None)),
    })
    onnx.save(onnx_model, str(out))
    meta_path = out.with_name(out.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ONNX exported: {out}")
    print(f"Metadata: {meta_path}")

    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        result = session.run(None, {"obs": obs.numpy(), "h_in": h.numpy()})
        if result[0].shape != (1, ACT_DIM) or result[1].shape != (1, 1, cfg.model.gru_hidden):
            raise RuntimeError("ONNX Runtime returned unexpected tensor shapes.")
        print("ONNX Runtime CPU smoke test passed.")
    except ImportError:
        print("onnxruntime Python not installed; skipped Python Runtime smoke test.")

if __name__ == "__main__":
    main()
