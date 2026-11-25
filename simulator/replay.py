"""Small offline playback with a time slider; no server or network dependencies."""
import json
from pathlib import Path
import numpy as np


def save_replay(result, directory):
    # Keep the final entry event; draw at about 15 Hz, independently of integration dt.
    stride = max(1, round(1 / (15*result.config["simulation"]["dt"])))
    indices = np.unique(np.r_[np.arange(0, len(result.data), stride), len(result.data)-1])
    names = ["time_s", "self_x", "self_y", "self_z", "target_x", "target_y", "target_z",
             "distance_m", "bearing_error_deg", "in_fov"]
    samples = np.column_stack([result.column(n)[indices] for n in names]).round(5).tolist()
    payload = json.dumps({"samples": samples, "summary": result.summary}, ensure_ascii=False, allow_nan=False)
    template = Path(__file__).with_name("replay_template.html").read_text(encoding="utf-8")
    path = Path(directory) / "replay.html"
    path.write_text(template.replace("__SIMULATION_DATA__", payload), encoding="utf-8")
    return path
