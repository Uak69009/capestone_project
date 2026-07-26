import torch
import torch.nn as nn

class TransformerClassifier(nn.Module):
    """
    TransformerClassifier implements self-attention to process chronological sequences of
    windowed traffic metrics from the N-BaIoT dataset.
    """
    def __init__(self, input_dim: int, num_heads: int, num_layers: int, dim_feedforward: int, num_classes: int, sequence_length: int, dropout: float = 0.1):
        """
        Initializes the Transformer model architecture.
        
        Parameters:
            input_dim (int): Number of features per sequence step.
            num_heads (int): Number of attention heads in multi-head attention.
            num_layers (int): Number of TransformerEncoderLayers.
            dim_feedforward (int): Dimension of feedforward network model in EncoderLayer.
            num_classes (int): Number of output attack classes.
            sequence_length (int): The length of the sequences.
            dropout (float): Dropout probability.
        """
        super(TransformerClassifier, self).__init__()
        # TODO: Define linear input projection layer to map input_dim to Transformer d_model.
        # TODO: Define positional encoding or learnable positional embeddings.
        # TODO: Define nn.TransformerEncoder and nn.TransformerEncoderLayer.
        # TODO: Define fully connected linear classification head.
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Transformer classifier.
        
        Parameters:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, input_dim).
            
        Returns:
            torch.Tensor: Output class logits of shape (batch_size, num_classes).
        """
        # TODO: Apply feature projection and add positional embeddings.
        # TODO: Pass sequence tokens through the Transformer Encoder.
        # TODO: Pool sequence representations (e.g. global average pool or use first token state).
        # TODO: Apply classification head and return logits.
        pass
