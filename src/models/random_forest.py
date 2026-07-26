import joblib  # noqa: F401
import pandas as pd  # noqa: F401
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from typing import Tuple, Any  # noqa: F401


def train_rf_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: int = None
) -> RandomForestClassifier:
    """
    Trains a Random Forest classifier baseline.

    Parameters:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels.
        n_estimators (int): The number of trees in the forest.
        max_depth (int): The maximum depth of the trees.

    Returns:
        RandomForestClassifier: Trained sklearn Random Forest model.
    """
    # TODO: Initialize RandomForestClassifier with hyperparameters.
    # TODO: Fit the model on training data.
    # TODO: Return the trained model object.
    pass


def predict_rf_model(
    model: RandomForestClassifier,
    X: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates class predictions and probabilities using the trained model.

    Parameters:
        model (RandomForestClassifier): Trained model.
        X (np.ndarray): Inference features.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Predicted classes and probabilities.
    """
    # TODO: Run model.predict() and model.predict_proba().
    # TODO: Return prediction arrays.
    pass


def save_rf_model(model: RandomForestClassifier, filepath: str) -> None:
    """
    Saves the Random Forest model weights to disk.

    Parameters:
        model (RandomForestClassifier): Model to save.
        filepath (str): Destination file path (e.g. models/rf.joblib).
    """
    # TODO: Use joblib to serialize and save the model object.
    pass


def load_rf_model(filepath: str) -> RandomForestClassifier:
    """
    Loads the Random Forest model weights from disk.

    Parameters:
        filepath (str): Path to the saved model file.

    Returns:
        RandomForestClassifier: Loaded model object.
    """
    # TODO: Use joblib to load and return the serialized model object.
    pass
