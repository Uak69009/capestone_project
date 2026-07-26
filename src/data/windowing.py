import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from sklearn.preprocessing import LabelEncoder, StandardScaler


# N-BaIoT features are organized by statistic and time-window.
# The 5 time-window suffixes that appear in column names:
TIME_WINDOWS = ["100ms", "500ms", "1.5s", "10s", "1min"]

# Number of time-window groups that become sequence steps
NUM_WINDOWS = len(TIME_WINDOWS)


def _identify_window_columns(
    columns: List[str],
) -> List[List[str]]:
    """
    Groups N-BaIoT feature columns by their time-window suffix.
    Returns a list of 5 lists, one per window in chronological order.
    Columns that don't match any window go into all groups equally
    (they are dropped from the sequence representation).

    Parameters:
        columns (List[str]): DataFrame column names.

    Returns:
        List[List[str]]: 5 lists of column names, ordered by window.
    """
    window_groups: List[List[str]] = [[] for _ in TIME_WINDOWS]

    for col in columns:
        col_lower = col.lower().strip()
        matched = False
        for idx, window in enumerate(TIME_WINDOWS):
            # N-BaIoT columns contain the window label
            # e.g. "MI_dir_L0.1_weight_100ms"
            if window.lower() in col_lower:
                window_groups[idx].append(col)
                matched = True
                break
        if not matched:
            # Non-window columns (metadata, labels) are skipped
            pass

    return window_groups


def transform_to_sequence_tensors(
    df: pd.DataFrame,
    label_col: str = "is_attack",
    scale: bool = True,
    sequence_length: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforms flat windowed N-BaIoT features into sequence tensors.
    N-BaIoT's 115 features are statistics computed over 5 time windows
    (100ms, 500ms, 1.5s, 10s, 1min). This function groups them
    chronologically so each sample becomes a (seq_len, features)
    matrix suitable for LSTM/Transformer input.

    Parameters:
        df (pd.DataFrame): Preprocessed flat N-BaIoT DataFrame.
        label_col (str): Name of the label column (default "is_attack").
        scale (bool): Whether to standard-scale features (default True).
        sequence_length (int): Expected number of time-windows (5).

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - X_seq: shape (num_samples, sequence_length, features_per_step)
            - y_seq: shape (num_samples,)
    """
    # Separate labels from features
    if label_col not in df.columns:
        raise KeyError(
            f"Label column '{label_col}' not found. "
            f"Available: {list(df.columns)[:10]}..."
        )
    y = df[label_col].values.astype(np.int64)

    # Identify feature columns (exclude metadata / labels)
    meta_cols = [
        "traffic_type", "device_id", "is_attack",
        "label", "label_encoded"
    ]
    feature_cols = [
        c for c in df.columns if c not in meta_cols
    ]

    # Group feature columns by time-window
    window_groups = _identify_window_columns(feature_cols)

    # Ensure we have features in every window
    non_empty = [g for g in window_groups if len(g) > 0]
    if len(non_empty) == 0:
        raise ValueError(
            "No time-window features detected. "
            "Check that input DataFrame has N-BaIoT columns."
        )

    # Find the minimum feature count across windows
    # so each step has the same dimension (pad shorter ones)
    features_per_window = [len(g) for g in window_groups]
    max_features = max(features_per_window)

    num_samples = len(df)
    X_seq = np.zeros(
        (num_samples, sequence_length, max_features),
        dtype=np.float32
    )

    for step_idx, group_cols in enumerate(window_groups):
        if step_idx >= sequence_length:
            break
        if len(group_cols) == 0:
            continue

        step_data = df[group_cols].values.astype(np.float32)

        if scale:
            scaler = StandardScaler()
            step_data = scaler.fit_transform(step_data)

        # Place into the sequence tensor (zero-padded if fewer
        # features than max_features)
        n_feats = step_data.shape[1]
        X_seq[:, step_idx, :n_feats] = step_data

    print(
        f"[INFO] Built sequence tensors: "
        f"X={X_seq.shape}, y={y.shape}"
    )
    return X_seq, y


def prepare_nbaiot_sequences(
    df: pd.DataFrame,
    label_col: str = "is_attack",
    test_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True,
) -> dict:
    """
    End-to-end helper: transforms N-BaIoT DataFrame into train/test
    sequence tensors ready for PyTorch DataLoader.

    Parameters:
        df (pd.DataFrame): Combined N-BaIoT DataFrame.
        label_col (str): Label column name.
        test_size (float): Fraction held out for testing.
        random_state (int): Random seed for reproducibility.
        scale (bool): Whether to standard-scale features.

    Returns:
        dict with keys:
            X_train, X_test, y_train, y_test (np.ndarray)
    """
    from sklearn.model_selection import train_test_split

    X_seq, y_seq = transform_to_sequence_tensors(
        df, label_col=label_col, scale=scale
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X_seq, y_seq,
        test_size=test_size,
        random_state=random_state,
        stratify=y_seq
    )

    print(
        f"[INFO] Train: {X_train.shape[0]} samples | "
        f"Test: {X_test.shape[0]} samples"
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }
