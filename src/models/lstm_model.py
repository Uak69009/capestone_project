import torch
import torch.nn as nn


class LSTMClassifier(nn.Module):
    """
    LSTMClassifier processes sequential features constructed from N-BaIoT's
    windowed metrics to classify IoT network anomalies.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        dropout: float = 0.2
    ):
        """
        Initializes the LSTM model architecture.

        Parameters:
            input_dim (int): Number of features per sequence step.
            hidden_dim (int): Number of features in the LSTM hidden state.
            num_layers (int): Number of recurrent layers.
            num_classes (int): Number of output attack classes.
            dropout (float): Dropout probability between LSTM layers.
        """
        super(LSTMClassifier, self).__init__()
        # TODO: Define nn.LSTM layer.
        # TODO: Define fully connected linear classification head.
        # TODO: Define dropout and activation layers.
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the LSTM classifier.

        Parameters:
            x (torch.Tensor): Tensor of shape
                              (batch_size, sequence_length, input_dim).

        Returns:
            torch.Tensor: Output class logits of shape
                          (batch_size, num_classes).
        """
        # TODO: Pass the input through LSTM layers.
        # TODO: Apply classification head to the final sequence step state.
        # TODO: Return predictions as unnormalized logits.
        pass
