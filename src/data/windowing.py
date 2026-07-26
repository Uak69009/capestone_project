import numpy as np
import pandas as pd
from typing import Tuple

def transform_to_sequence_tensors(df: pd.DataFrame, sequence_length: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforms the flat windowed features of N-BaIoT into sequence tensors for sequence models.
    N-BaIoT features represent statistics computed over 5 time windows (100ms, 500ms, 1.5s, 10s, 1min).
    This function groups those metrics chronologically to feed into LSTM/Transformer models.
    
    Parameters:
        df (pd.DataFrame): The preprocessed flat N-BaIoT DataFrame.
        sequence_length (int): The number of sequence steps to construct (typically 5, mapping to the 5 time windows).
        
    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - X_seq (np.ndarray): Tensor of shape (num_samples, sequence_length, features_per_step)
            - y_seq (np.ndarray): Labels of shape (num_samples,)
    """
    # TODO: Map features corresponding to the 5 time-windows (100ms, 500ms, 1.5s, 10s, 1min).
    # TODO: Reshape the features chronologically for each sample sequence.
    # TODO: Extract target labels for each sequenced window.
    # TODO: Handle sequence padding if some windows are missing.
    pass
