"""Validate a V5 schema-8 dataset (20 Hz V5.2 or 50 Hz V5.3) and audit seed disjointness."""
import argparse
from collections import Counter
import numpy as np

from ..config import load_config
from ..data_contract import validate_dataset, assert_disjoint_episode_seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--compare-data", default=None,
                    help="Optional second dataset; fail if episode seeds overlap.")
    a = ap.parse_args()
    cfg = load_config(a.config)
    with np.load(a.data, allow_pickle=False) as raw:
        arrays = validate_dataset(raw, cfg)
    n = len(arrays["obs"])
    episodes = len(arrays["episode_ends"])
    mask_rate = float(arrays["policy_action_mask"].mean())
    reset_count = int(arrays["recurrent_reset"].sum())
    print(f"VALID V5 dataset: {a.data}")
    print(f"schema={arrays['dataset_schema_version']} feature_version={arrays['feature_version']} "
          f"policy_rate_hz={arrays.get('policy_rate_hz', 20.0):g} "
          f"episodes={episodes} transitions={n:,} "
          f"actor_owned_frames={int(arrays['policy_action_mask'].sum()):,}")
    print(f"policy_action_mask_rate={mask_rate:.3%} recurrent_resets={reset_count}")
    print(f"episode_seed_count={len(np.unique(arrays['episode_seeds']))} "
          f"seed_min={int(arrays['episode_seeds'].min())} "
          f"seed_max={int(arrays['episode_seeds'].max())}")
    print("behavior sources:", dict(Counter(arrays["behavior_source"].tolist())))
    print("outcomes by mode:")
    for mode in sorted(set(arrays["episode_modes"].tolist())):
        outcomes = [o for m, o in zip(arrays["episode_modes"], arrays["episode_outcomes"])
                    if m == mode]
        print(f"  {mode}: {dict(Counter(outcomes))}")
    if a.compare_data:
        with np.load(a.compare_data, allow_pickle=False) as raw:
            other = validate_dataset(raw, cfg)
        assert_disjoint_episode_seeds(arrays, other, label="dataset comparison")
        print(f"PASS: episode seeds are disjoint from {a.compare_data}")


if __name__ == "__main__":
    main()
