import numpy as np
import pandas as pd
from typing import Tuple


def transform_to_sequence_tensors(
    df: pd.DataFrame,
    sequence_length: int = 5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforms the flat windowed features of N-BaIoT into sequence tensors.
    N-BaIoT features represent statistics computed over 5 time windows
    (100ms, 500ms, 1.5s, 10s, 1min).
    This function groups those metrics chronologically to feed into
    LSTM/Transformer models.

    Parameters:
        df (pd.DataFrame): Preprocessed flat N-BaIoT DataFrame.
        sequence_length (int): Sequence steps to construct (default 5).

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - X_seq (np.ndarray): Shape (num_samples, seq_len, num_features)
            - y_seq (np.ndarray): Shape (num_samples,)
    """
    # TODO: Map features corresponding to the 5 time-windows.
    # TODO: Reshape the features chronologically for each sample sequence.
    # TODO: Extract target labels for each sequenced window.
    # TODO: Handle sequence padding if some windows are missing.
    pass
