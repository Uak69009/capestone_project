import numpy as np
import pandas as pd

WINDOW_SUFFIXES = ["L5", "L3", "L1", "L0.1", "L0.01"]  # largest -> smallest decay factor

def get_feature_base_names(columns):
    """Extracts unique base feature names (stripped of window suffix)."""
    bases = set()
    for col in columns:
        for suf in WINDOW_SUFFIXES:
            if col.endswith(f"_{suf}"):
                bases.add(col[: -(len(suf) + 1)])
                break
    return sorted(bases)

def reshape_to_sequence(df, feature_cols=None):
    """
    Converts flat N-BaIoT feature row into (n_samples, 5, n_base_features) tensor,
    where axis=1 is the time-window dimension (100ms -> 1min).
    """
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in ("label", "device")]

    base_names = get_feature_base_names(feature_cols)
    n_samples = len(df)
    n_windows = len(WINDOW_SUFFIXES)
    n_features = len(base_names)

    seq = np.zeros((n_samples, n_windows, n_features), dtype=np.float32)
    for w_idx, suf in enumerate(WINDOW_SUFFIXES):
        cols = [f"{b}_{suf}" for b in base_names]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for window {suf}: {missing[:3]}...")
        seq[:, w_idx, :] = df[cols].values

    return seq, base_names
