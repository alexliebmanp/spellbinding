"""
conformer/layers/conformer_block.py

Conformer Block combining FFN, Attention, and Convolution.

The "Macaron" structure:
    x = x + 0.5 * FFN(x)      # First half-step FFN
    x = x + MHSA(x)           # Multi-head self-attention
    x = x + Conv(x)           # Convolution module
    x = x + 0.5 * FFN(x)      # Second half-step FFN
    x = LayerNorm(x)          # Final normalization

Why this order?
1. FFN first: Pre-process features before attention
2. Attention before Conv: Gather global context, then refine locally
3. FFN last: Post-process the combined representation
4. Half-step FFNs: Two 0.5-weighted FFNs ≈ one full FFN
"""

import torch
import torch.nn as nn

from .feedforward import FeedForwardModule
from .attention import MultiHeadSelfAttention
from .convolution import ConvolutionModule


class ConformerBlock(nn.Module):
    """
    Single Conformer block with Macaron structure.

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        conv_kernel_size: Kernel size for convolution module
        ffn_expansion_factor: Expansion factor for feed-forward
        dropout: Dropout probability
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        conv_kernel_size: int = 31,
        ffn_expansion_factor: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Two FFN modules (separate weights, same architecture)
        self.ffn1 = FeedForwardModule(d_model, ffn_expansion_factor, dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_expansion_factor, dropout)

        # Attention module
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)

        # Convolution module
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)

        # Final layer norm
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass with Macaron structure.

        Args:
            x: Input of shape (batch, time, d_model)
            mask: Optional attention mask

        Returns:
            Output of shape (batch, time, d_model)
        """
        # Step 1: First FFN with HALF residual
        x = x + 0.5 * self.ffn1(x)

        # Step 2: Multi-head self-attention with FULL residual
        x = x + self.attention(x, mask)

        # Step 3: Convolution with FULL residual
        x = x + self.conv(x)

        # Step 4: Second FFN with HALF residual
        x = x + 0.5 * self.ffn2(x)

        # Step 5: Final layer normalization
        x = self.layer_norm(x)

        return x


# =============================================================================
# Testing
# =============================================================================

def test_conformer_block():
    """Test ConformerBlock."""
    batch_size, seq_len, d_model = 2, 100, 256

    block = ConformerBlock(d_model=d_model, num_heads=4)
    x = torch.randn(batch_size, seq_len, d_model)

    output = block(x)
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"

    # Test gradient flow
    loss = output.sum()
    loss.backward()

    # Check all parameters have gradients
    for name, param in block.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"

    # Count parameters
    num_params = sum(p.numel() for p in block.parameters())

    print("✓ ConformerBlock test passed!")
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Parameters: {num_params:,}")


if __name__ == "__main__":
    test_conformer_block()
