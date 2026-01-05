"""
Transformer-based Sentiment Analysis Model with Attention Visualization.

This module implements a custom transformer encoder for sentiment classification
with full attention weight extraction for visualization and interpretation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict
import math


class PositionalEncoding(nn.Module):
    """Positional encoding using sine and cosine functions."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        """
        Args:
            d_model: Dimension of the model
            max_len: Maximum sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (seq_len, batch_size, d_model)
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism with attention weight extraction."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None  # Store for visualization

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: Query tensor (batch_size, seq_len, d_model)
            key: Key tensor (batch_size, seq_len, d_model)
            value: Value tensor (batch_size, seq_len, d_model)
            mask: Attention mask (batch_size, seq_len)
        Returns:
            Tuple of (output tensor, attention weights)
        """
        batch_size = query.size(0)

        # Linear projections
        Q = (
            self.W_q(query)
            .view(batch_size, -1, self.num_heads, self.d_k)
            .transpose(1, 2)
        )
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = (
            self.W_v(value)
            .view(batch_size, -1, self.num_heads, self.d_k)
            .transpose(1, 2)
        )

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # (batch_size, 1, 1, seq_len)
            scores = scores.masked_fill(mask == 0, -1e9)

        # Attention weights
        attention_weights = F.softmax(scores, dim=-1)
        self.attention_weights = attention_weights.detach()  # Store for visualization
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        context = torch.matmul(attention_weights, V)

        # Concatenate heads and apply final linear layer
        context = (
            context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        )
        output = self.W_o(context)

        return output, self.attention_weights


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimension
            d_ff: Feed-forward dimension
            dropout: Dropout probability
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEncoderLayer(nn.Module):
    """Single transformer encoder layer with residual connections and layer norm."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            dropout: Dropout probability
        """
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Attention mask (batch_size, seq_len)
        Returns:
            Tuple of (output tensor, attention weights)
        """
        # Multi-head attention with residual connection
        attn_output, attention_weights = self.attention(x, x, x, mask)
        x = x + self.dropout1(attn_output)
        x = self.norm1(x)

        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = x + self.dropout2(ff_output)
        x = self.norm2(x)

        return x, attention_weights


class SentimentTransformer(nn.Module):
    """
    Transformer-based sentiment analysis model with attention visualization.

    This model uses a custom transformer encoder architecture for binary or
    multi-class sentiment classification with full attention weight extraction.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        d_ff: int = 1024,
        num_classes: int = 2,
        max_seq_length: int = 512,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        """
        Args:
            vocab_size: Size of vocabulary
            d_model: Model dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            num_classes: Number of output classes
            max_seq_length: Maximum sequence length
            dropout: Dropout probability
            pad_idx: Padding token index
        """
        super().__init__()

        # Validate parameters
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
            )

        self.d_model = d_model
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_length, dropout)

        # Transformer encoder layers
        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderLayer(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes),
        )

        self.dropout = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def create_padding_mask(self, x: torch.Tensor) -> torch.Tensor:
        """
        Create mask for padding tokens.

        Args:
            x: Input tensor (batch_size, seq_len)
        Returns:
            Mask tensor (batch_size, seq_len)
        """
        return (x != self.pad_idx).float()

    def forward(
        self, input_ids: torch.Tensor, return_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            input_ids: Input token IDs (batch_size, seq_len)
            return_attention: Whether to return attention weights
        Returns:
            Dictionary containing:
                - logits: Classification logits (batch_size, num_classes)
                - attention_weights: List of attention weights per layer (optional)
        """
        # Input validation
        if input_ids.dim() != 2:
            raise ValueError(
                f"Expected 2D input (batch_size, seq_len), got shape {input_ids.shape}"
            )

        # Create padding mask
        mask = self.create_padding_mask(input_ids)

        # Embedding and positional encoding
        x = self.embedding(input_ids) * math.sqrt(self.d_model)
        x = x.transpose(0, 1)  # (seq_len, batch_size, d_model)
        x = self.pos_encoding(x)
        x = x.transpose(0, 1)  # (batch_size, seq_len, d_model)

        # Pass through encoder layers
        attention_weights_list = []
        for layer in self.encoder_layers:
            x, attention_weights = layer(x, mask)
            if return_attention:
                attention_weights_list.append(attention_weights)

        # Global average pooling over sequence (ignoring padding)
        mask_expanded = mask.unsqueeze(-1).expand_as(x)
        sum_embeddings = torch.sum(x * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        x = sum_embeddings / sum_mask

        # Classification
        logits = self.classifier(x)

        result = {"logits": logits}
        if return_attention:
            result["attention_weights"] = attention_weights_list

        return result

    def get_attention_weights(self) -> list:
        """
        Extract attention weights from all layers.

        Returns:
            List of attention weight tensors from each layer
        """
        return [layer.attention.attention_weights for layer in self.encoder_layers]


def create_model(config: dict) -> SentimentTransformer:
    """
    Factory function to create model from configuration.

    Args:
        config: Configuration dictionary
    Returns:
        Initialized SentimentTransformer model
    """
    model_config = config["model"]

    model = SentimentTransformer(
        vocab_size=model_config["vocab_size"],
        d_model=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        num_heads=model_config["num_heads"],
        d_ff=model_config["feedforward_dim"],
        num_classes=model_config["num_classes"],
        max_seq_length=model_config["max_seq_length"],
        dropout=model_config["dropout"],
    )

    return model


if __name__ == "__main__":
    # Test the model
    config = {
        "model": {
            "vocab_size": 30000,
            "hidden_dim": 256,
            "num_layers": 4,
            "num_heads": 8,
            "feedforward_dim": 1024,
            "num_classes": 2,
            "max_seq_length": 512,
            "dropout": 0.1,
        }
    }

    model = create_model(config)
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Test forward pass
    batch_size = 4
    seq_len = 128
    input_ids = torch.randint(0, 30000, (batch_size, seq_len))

    output = model(input_ids, return_attention=True)
    print(f"Logits shape: {output['logits'].shape}")
    print(f"Number of attention weight tensors: {len(output['attention_weights'])}")
