#!/usr/bin/env python3
"""ONNX/PyTorch parity and metadata check for the V5.2 Actor."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from guidance_rl.config import load_config
from guidance_rl.features import OBS_DIM, ACT_DIM, FEATURE_VERSION, ACTION_CONTRACT_VERSION, ACTION_CONTRACT, YAW_DELTA_MAX_RAD
from guidance_rl.data_contract import DATASET_SCHEMA_VERSION
from guidance_rl.geometry import R_C2B
from guidance_rl.models.policy import ActorCritic, load_actor_checkpoint
from guidance_rl.export import ActorStep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/svpn_ttc_v5_2.yaml")
    ap.add_argument("--ckpt", default="checkpoints/bc_policy_v5_2.pt")
    ap.add_argument("--onnx", default="src/uav_rl_guidance/models/bc_policy_v5_2.onnx")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--atol", type=float, default=2e-5)
    a = ap.parse_args()
    cfg = load_config(a.config)
    model = ActorCritic(cfg.model).cpu().eval()
    load_actor_checkpoint(model, a.ckpt, map_location="cpu")
    wrapper = ActorStep(model.actor).eval()
    rng = np.random.default_rng(5202)
    obs_np = rng.normal(0.0, 0.5, size=(1, OBS_DIM)).astype(np.float32)
    h = torch.zeros(1, 1, cfg.model.gru_hidden, dtype=torch.float32)
    obs = torch.from_numpy(obs_np)
    torch_actions, torch_h = [], []
    with torch.no_grad():
        for _ in range(a.steps):
            act, h = wrapper(obs, h)
            torch_actions.append(act.numpy().copy())
            torch_h.append(h.numpy().copy())
    torch_actions = np.concatenate(torch_actions, axis=0)
    torch_h = np.concatenate(torch_h, axis=1)

    import onnx
    onnx_model = onnx.load(a.onnx)
    props = {p.key: p.value for p in onnx_model.metadata_props}
    expected = {
        "feature_version": str(FEATURE_VERSION),
        "action_contract_version": str(ACTION_CONTRACT_VERSION),
        "action_contract": ACTION_CONTRACT,
        "yaw_delta_max_rad": str(YAW_DELTA_MAX_RAD),
        "dataset_schema_version": str(DATASET_SCHEMA_VERSION),
    }
    for key, want in expected.items():
        got = props.get(key)
        if got != want:
            raise SystemExit(f"ONNX metadata mismatch {key}: got {got!r}, expected {want!r}")
    if json.loads(props["camera_to_body"]) != np.asarray(R_C2B).tolist():
        raise SystemExit("ONNX camera_to_body metadata mismatch")
    if int(props.get("training_pipeline_version", "0")) < 7:
        raise SystemExit("ONNX training_pipeline_version must be >= 7 for V5.2")
    if int(props["obs_dim"]) != OBS_DIM or int(props["act_dim"]) != ACT_DIM:
        raise SystemExit("ONNX obs/act dim mismatch")

    import onnxruntime as ort
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    h2 = np.zeros((1, 1, cfg.model.gru_hidden), dtype=np.float32)
    ort_actions = []
    for i in range(a.steps):
        act, h2 = sess.run(None, {"obs": obs_np, "h_in": h2})
        ort_actions.append(act.copy())
    ort_actions = np.concatenate(ort_actions, axis=0)
    diff = np.abs(torch_actions - ort_actions)
    print(f"steps={a.steps} action shape={ort_actions.shape} max_abs_diff={diff.max():.3e} mean_abs_diff={diff.mean():.3e}")
    if diff.max() > a.atol:
        raise SystemExit(f"ONNX/PyTorch parity failed: max_abs_diff={diff.max():.3e} > {a.atol}")
    print("PASS: ONNX metadata, shape and PyTorch/ONNX Runtime parity")


if __name__ == "__main__":
    main()
