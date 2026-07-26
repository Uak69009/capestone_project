import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
)
from typing import Tuple, Optional


def train_rf_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestClassifier:
    """
    Trains a Random Forest classifier baseline.

    Parameters:
        X_train (np.ndarray): Training features.
        y_train (np.ndarray): Training labels.
        n_estimators (int): Number of trees in the forest.
        max_depth (int): Maximum depth of the trees.
        random_state (int): Random seed for reproducibility.
        n_jobs (int): Parallel workers (-1 = all cores).

    Returns:
        RandomForestClassifier: Trained sklearn Random Forest model.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
        class_weight="balanced",
    )
    print(
        f"[INFO] Training Random Forest "
        f"(n_estimators={n_estimators}, max_depth={max_depth})..."
    )
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    print(f"[INFO] Training accuracy: {train_acc:.4f}")
    return model


def predict_rf_model(
    model: RandomForestClassifier,
    X: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates predictions and class probabilities.

    Parameters:
        model (RandomForestClassifier): Trained model.
        X (np.ndarray): Inference features.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - predictions: predicted class labels
            - probabilities: class probability matrix
    """
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    return predictions, probabilities


def evaluate_rf_model(
    model: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[list] = None,
) -> dict:
    """
    Evaluates the Random Forest model and prints a report.

    Parameters:
        model (RandomForestClassifier): Trained model.
        X_test (np.ndarray): Test features.
        y_test (np.ndarray): True test labels.
        class_names (list): Optional list of class name strings.

    Returns:
        dict: Dictionary with accuracy and classification report.
    """
    preds, _ = predict_rf_model(model, X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(
        y_test, preds,
        target_names=class_names,
        output_dict=True,
    )
    print(f"[INFO] Test accuracy: {acc:.4f}")
    print(
        classification_report(
            y_test, preds,
            target_names=class_names,
        )
    )
    return {"accuracy": acc, "report": report}


def save_rf_model(
    model: RandomForestClassifier,
    filepath: str,
) -> None:
    """
    Saves the Random Forest model weights to disk.

    Parameters:
        model (RandomForestClassifier): Model to save.
        filepath (str): Destination path (e.g. models/rf.joblib).
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"[INFO] Model saved to {filepath}")


def load_rf_model(filepath: str) -> RandomForestClassifier:
    """
    Loads the Random Forest model weights from disk.

    Parameters:
        filepath (str): Path to the saved model file.

    Returns:
        RandomForestClassifier: Loaded model object.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Model file not found: {filepath}"
        )
    model = joblib.load(filepath)
    print(f"[INFO] Model loaded from {filepath}")
    return model
