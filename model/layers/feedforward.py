import torch
import torch.nn as nn


class FeedForwardModule(nn.Module):
    """
    Feed-Forward module with expansion, activation, and compression.

    Uses pre-layer normalization and half-step residual connection.

    Args:
        d_model: Model dimension (input and output size)
        expansion_factor: How much to expand the dimension of the FF layer (default: 4)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(self, d_model: int, expansion_factor: int = 4, dropout: float = 0.1):
        super().__init__()
        d_ff = d_model * expansion_factor

        # Input is (batch, time, d_model (256))
        # First linear layer, linear1, expands it to 1024
        self.linear1 = nn.Linear(d_model, d_ff)
        # This is just x * sigmoid(x), instead of ReLU which has no gradient at 0
        self.activation = nn.SiLU()
        self.linear2 = nn.Linear(d_ff, d_model)

        self.layer_norm = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        """Apply feed-forward transformation with expansion and compression.

        Args:
            x: Input tensor of shape (batch, time, d_model).

        Returns:
            Transformed tensor of shape (batch, time, d_model).
        """

        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


if __name__ == "__main__":
    import torch

    # Test parameters
    batch_size = 2
    time_steps = 100
    d_model = 256

    # Create module
    ffn = FeedForwardModule(d_model=d_model)

    # Create random input
    x = torch.randn(batch_size, time_steps, d_model)

    # Forward pass
    output = ffn(x)

    # Test 1: Output shape matches input shape
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == x.shape, "Shape mismatch!"
    print("✓ Shape test passed")

    # Test 2: Gradients flow (backprop works)
    loss = output.sum()
    loss.backward()
    print("✓ Backward pass works")

    # Test 3: Parameters exist
    num_params = sum(p.numel() for p in ffn.parameters())
    print(f"✓ Total parameters: {num_params:,}")

    print("\n✅ All tests passed!")
