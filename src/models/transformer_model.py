import os
import math
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, Dict


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding injected into the sequence
    embeddings before the Transformer encoder.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(
            0, max_len, dtype=torch.float
        ).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(
                position * div_term[: d_model // 2]
            )
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Adds positional encoding to input embeddings."""
        return x + self.pe[:, : x.size(1), :]


class TransformerClassifier(nn.Module):
    """
    TransformerClassifier uses self-attention to process
    chronological sequences of windowed traffic metrics from
    the N-BaIoT dataset.
    """

    def __init__(
        self,
        input_dim: int,
        num_heads: int,
        num_layers: int,
        dim_feedforward: int,
        num_classes: int,
        sequence_length: int,
        dropout: float = 0.1,
    ):
        """
        Initializes the Transformer model architecture.

        Parameters:
            input_dim (int): Features per sequence step.
            num_heads (int): Attention heads.
            num_layers (int): TransformerEncoderLayer count.
            dim_feedforward (int): FFN hidden dimension.
            num_classes (int): Output classes.
            sequence_length (int): Sequence length.
            dropout (float): Dropout probability.
        """
        super(TransformerClassifier, self).__init__()

        # d_model must be divisible by num_heads; use a
        # projection to guarantee this.
        self.d_model = (
            (input_dim // num_heads + 1) * num_heads
            if input_dim % num_heads != 0
            else input_dim
        )
        self.input_proj = nn.Linear(input_dim, self.d_model)
        self.pos_encoder = PositionalEncoding(
            self.d_model, max_len=sequence_length
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Transformer classifier.

        Parameters:
            x (torch.Tensor): Shape
                (batch_size, sequence_length, input_dim).

        Returns:
            torch.Tensor: Logits (batch_size, num_classes).
        """
        # Project input features to d_model dimension
        x = self.input_proj(x)
        x = self.pos_encoder(x)

        # Transformer encoder
        x = self.transformer_encoder(x)

        # Global average pooling across the sequence
        x = x.mean(dim=1)  # (batch, d_model)

        x = self.dropout(x)
        logits = self.fc(x)
        return logits


def train_transformer(
    model: TransformerClassifier,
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
    Trains the TransformerClassifier on sequence data.

    Parameters:
        model: TransformerClassifier instance.
        X_train: Training sequences (N, seq_len, feats).
        y_train: Training labels (N,).
        X_val: Optional validation sequences.
        y_val: Optional validation labels.
        epochs: Training epochs.
        batch_size: Mini-batch size.
        lr: Learning rate.
        device: "auto", "cuda", or "cpu".

    Returns:
        Dict with training history.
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

        if X_val is not None and y_val is not None:
            val_loss, val_acc = _evaluate(
                model, X_val, y_val,
                criterion, batch_size, device,
            )
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            msg += (
                f" | Val Loss: {val_loss:.4f}"
                f" | Val Acc: {val_acc:.4f}"
            )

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


def predict_transformer(
    model: TransformerClassifier,
    X: np.ndarray,
    batch_size: int = 256,
    device: str = "auto",
) -> np.ndarray:
    """
    Runs inference and returns predicted class labels.

    Parameters:
        model: Trained TransformerClassifier.
        X: Input sequences.
        batch_size: Batch size.
        device: Device to use.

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


def save_transformer(
    model: TransformerClassifier, filepath: str
) -> None:
    """Saves model state dict to disk."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(model.state_dict(), filepath)
    print(f"[INFO] Transformer model saved to {filepath}")


def load_transformer(
    model: TransformerClassifier,
    filepath: str,
    device: str = "auto",
) -> TransformerClassifier:
    """Loads model state dict from disk."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(
        torch.load(filepath, map_location=device)
    )
    model = model.to(device)
    print(f"[INFO] Transformer model loaded from {filepath}")
    return model
