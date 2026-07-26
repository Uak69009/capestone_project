import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    classification_report,
    accuracy_score,
)
from typing import Optional, Dict


class LSTMClassifier(nn.Module):
    """
    LSTMClassifier processes sequential features from N-BaIoT's
    windowed metrics to classify IoT network anomalies.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.2,
    ):
        """
        Initializes the LSTM model architecture.

        Parameters:
            input_dim (int): Features per sequence step.
            hidden_dim (int): LSTM hidden state dimension.
            num_layers (int): Number of recurrent layers.
            num_classes (int): Number of output classes.
            dropout (float): Dropout between LSTM layers.
        """
        super(LSTMClassifier, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the LSTM classifier.

        Parameters:
            x (torch.Tensor): Shape
                (batch_size, sequence_length, input_dim).

        Returns:
            torch.Tensor: Logits of shape (batch_size, num_classes).
        """
        # lstm_out: (batch, seq_len, hidden_dim)
        lstm_out, (h_n, _) = self.lstm(x)

        # Use the hidden state of the last layer at the final step
        last_hidden = h_n[-1]  # (batch, hidden_dim)
        out = self.dropout(last_hidden)
        logits = self.fc(out)
        return logits


def train_lstm(
    model: LSTMClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: str = "auto",
) -> Dict:
    """
    Trains the LSTMClassifier on sequence data.

    Parameters:
        model (LSTMClassifier): Model instance.
        X_train (np.ndarray): Training sequences
                              (N, seq_len, features).
        y_train (np.ndarray): Training labels (N,).
        X_val (np.ndarray): Optional validation sequences.
        y_val (np.ndarray): Optional validation labels.
        epochs (int): Number of training epochs.
        batch_size (int): Mini-batch size.
        lr (float): Learning rate.
        device (str): "auto", "cuda", or "cpu".

    Returns:
        Dict with training history (loss, accuracy per epoch).
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": []}
    if X_val is not None:
        history["val_loss"] = []
        history["val_acc"] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)

        msg = (
            f"Epoch {epoch}/{epochs} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Acc: {epoch_acc:.4f}"
        )

        # Validation
        if X_val is not None and y_val is not None:
            val_loss, val_acc = _evaluate(
                model, X_val, y_val,
                criterion, batch_size, device
            )
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            msg += f" | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"

        print(msg)

    return history


def _evaluate(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    criterion: nn.Module,
    batch_size: int,
    device: str,
):
    """Internal helper to compute loss and accuracy."""
    model.eval()
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=batch_size)
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_b, y_b in loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            logits = model(X_b)
            loss = criterion(logits, y_b)
            running_loss += loss.item() * X_b.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == y_b).sum().item()
            total += X_b.size(0)

    return running_loss / total, correct / total


def predict_lstm(
    model: LSTMClassifier,
    X: np.ndarray,
    batch_size: int = 256,
    device: str = "auto",
) -> np.ndarray:
    """
    Runs inference and returns predicted class labels.

    Parameters:
        model (LSTMClassifier): Trained model.
        X (np.ndarray): Input sequences.
        batch_size (int): Batch size.
        device (str): Device to use.

    Returns:
        np.ndarray: Predicted class indices.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model.to(device)
    model.eval()
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32)
    )
    loader = DataLoader(ds, batch_size=batch_size)
    all_preds = []

    with torch.no_grad():
        for (X_b,) in loader:
            X_b = X_b.to(device)
            logits = model(X_b)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)

    return np.concatenate(all_preds)


def save_lstm(
    model: LSTMClassifier, filepath: str
) -> None:
    """Saves model state dict to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"[INFO] LSTM model saved to {filepath}")


def load_lstm(
    model: LSTMClassifier, filepath: str,
    device: str = "auto",
) -> LSTMClassifier:
    """Loads model state dict from disk."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(
        torch.load(filepath, map_location=device)
    )
    model = model.to(device)
    print(f"[INFO] LSTM model loaded from {filepath}")
    return model
