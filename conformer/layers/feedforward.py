"""
conformer/layers/feedforward.py

Feed-Forward Module for Conformer.

Architecture:
    LayerNorm -> Linear (expand) -> Swish -> Dropout -> Linear (compress) -> Dropout

The caller applies the half-step residual: output = x + 0.5 * FFN(x)
"""

import torch
import torch.nn as nn


class FeedForwardModule(nn.Module):
    """
    Feed-Forward module with expansion, Swish activation, and compression.

    Uses pre-layer normalization and half-step residual connection.

    Args:
        d_model: Model dimension (input and output size)
        expansion_factor: How much to expand in hidden layer (default: 4)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        d_model: int,
        expansion_factor: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        d_ff = d_model * expansion_factor  # Hidden dimension

        # TODO: Initialize the layers
        # 1. Layer normalization - normalizes across the feature dimension
        self.layer_norm = nn.LayerNorm(d_model)

        # 2. First linear layer (expand: d_model -> d_ff)
        self.linear1 = nn.Linear(d_model, d_ff)

        # 3. Swish activation (also known as SiLU)
        #    swish(x) = x * sigmoid(x)
        self.activation = nn.SiLU()

        # 4. First dropout
        self.dropout1 = nn.Dropout(dropout)

        # 5. Second linear layer (compress: d_ff -> d_model)
        self.linear2 = nn.Linear(d_ff, d_model)

        # 6. Second dropout
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass (without residual - caller applies half-step residual).

        Args:
            x: Input tensor of shape (batch, time, d_model)

        Returns:
            Output tensor of shape (batch, time, d_model)
            Note: Caller should apply: x + 0.5 * FFN(x)
        """
        # TODO: Implement forward pass

        # Step 1: Layer normalization
        x = self.layer_norm(x)

        # Step 2: First linear (expand)
        x = self.linear1(x)

        # Step 3: Activation (Swish)
        x = self.activation(x)

        # Step 4: Dropout
        x = self.dropout1(x)

        # Step 5: Second linear (compress)
        x = self.linear2(x)

        # Step 6: Dropout
        x = self.dropout2(x)

        return x


# =============================================================================
# Testing
# =============================================================================

def test_feedforward():
    """Test FeedForwardModule shapes and residual."""
    batch_size, seq_len, d_model = 2, 100, 256

    ffn = FeedForwardModule(d_model=d_model)
    x = torch.randn(batch_size, seq_len, d_model)

    # Test forward pass
    output = ffn(x)
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"

    # Test with half-step residual (as used in Conformer)
    residual_output = x + 0.5 * output
    assert residual_output.shape == x.shape

    # Test gradient flow
    loss = output.sum()
    loss.backward()

    print("✓ FeedForwardModule test passed!")
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")


if __name__ == "__main__":
    test_feedforward()
