"""
Part 4: Conformer Block

Key concepts to learn:
- Module composition: Combining FFN, Attention, and Conv modules
- "Macaron" architecture: FFN-Attention-Conv-FFN sandwich
- Half-step residuals: 0.5 * FFN for the feed-forward modules
- Full residuals: 1.0 * Attention and Conv
- Final LayerNorm: Stabilizes output before next block

The Conformer block is where everything comes together. Each block:
1. Refines representations with local context (FFN)
2. Captures global dependencies (Attention)
3. Models local patterns efficiently (Conv)
4. Refines again (FFN)

Why this order? Empirically found to work best. The "Macaron" name comes
from the symmetric FFN-...-FFN pattern, like a sandwich cookie.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

# Support both direct execution and module import
try:
    from .feedforward import FeedForwardModule
    from .convolution import ConvolutionModule
    from .attention import MultiHeadSelfAttention
except ImportError:
    from feedforward import FeedForwardModule
    from convolution import ConvolutionModule
    from attention import MultiHeadSelfAttention


class ConformerBlock(nn.Module):
    """
    Single Conformer block with Macaron-style architecture.

    Architecture:
        x = x + 0.5 * FFN(x)           # First half-step
        x = x + MHSA(x)                # Full attention
        x = x + Conv(x)                # Full convolution
        x = x + 0.5 * FFN(x)           # Second half-step
        x = LayerNorm(x)               # Final normalization

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        conv_kernel_size: Kernel size for convolution module (default: 31)
        ff_expansion_factor: Expansion factor for FFN (default: 4)
        dropout: Dropout probability (default: 0.1)
        causal: Whether to use causal masking (default: False)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        conv_kernel_size: int = 31,
        ff_expansion_factor: int = 4,
        dropout: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()

        # HINTS:
        # 1. Two FeedForwardModule instances (ffn1 and ffn2)
        #    - Same config, but they have separate weights
        #
        # 2. One MultiHeadSelfAttention instance
        #    - Pass causal=causal for streaming support
        #
        # 3. One ConvolutionModule instance
        #    - Pass causal=causal for streaming support
        #
        # 4. Final LayerNorm

        self.d_model = d_model
        self.num_heads = num_heads
        self.conv_kernel_size = conv_kernel_size
        self.ff_expansion_factor = ff_expansion_factor
        self.dropout = dropout
        self.causal = causal

        self.ffn1 = FeedForwardModule(d_model, ff_expansion_factor, dropout)
        self.ffn2 = FeedForwardModule(d_model, ff_expansion_factor, dropout)

        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout, causal)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout, causal)

        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through Conformer block.

        Args:
            x: Input tensor of shape (batch, time, d_model)
            mask: Optional attention mask
            kv_cache: Optional KV cache for incremental decoding
            use_cache: Whether to return updated KV cache

        Returns:
            output: Output tensor of shape (batch, time, d_model)
            new_cache: Updated KV cache if use_cache=True, else None
        """
        # TODO: Implement the Macaron forward pass
        #
        # Step 1: First FFN with half-step residual
        # Step 2: Attention with full residual
        # Step 3: Convolution with full residual
        #
        # Step 4: Second FFN with half-step residual
        # Step 5: Final LayerNorm
        # Return: (x, new_cache)

        # FFN 1
        x = x + 0.5 * self.ffn1(x)

        # Multi-head attention
        attn_out, new_cache = self.attn(x, mask, kv_cache, use_cache)
        x = x + attn_out

        # Convolution
        x = x + self.conv(x)

        # FFN 2
        x = x + 0.5 * self.ffn2(x)

        # Norm
        x = self.norm(x)

        return x, new_cache


if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    time_steps = 100
    d_model = 256
    num_heads = 4

    print("Testing ConformerBlock...")

    # Test 1: Non-causal mode
    print("\n1. Testing non-causal mode...")
    block = ConformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        conv_kernel_size=31,
        causal=False,
    )
    x = torch.randn(batch_size, time_steps, d_model)
    output, _ = block(x)
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"   Input:  {x.shape}")
    print(f"   Output: {output.shape}")
    print("   ✓ Non-causal shape test passed")

    # Test 2: Causal mode
    print("\n2. Testing causal mode...")
    block_causal = ConformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        conv_kernel_size=31,
        causal=True,
    )
    output_causal, _ = block_causal(x)
    assert output_causal.shape == x.shape
    print("   ✓ Causal shape test passed")

    # Test 3: With attention mask
    print("\n3. Testing with attention mask...")
    mask = torch.zeros(batch_size, time_steps, dtype=torch.bool)
    mask[:, 50:] = True  # Mask second half
    output_masked, _ = block(x, mask=mask)
    assert output_masked.shape == x.shape
    print("   ✓ Masked attention test passed")

    # Test 4: Gradients flow
    print("\n4. Testing gradients...")
    loss = output.sum()
    loss.backward()
    print("   ✓ Backward pass works")

    # Test 5: Verify sub-modules exist
    print("\n5. Checking sub-modules...")
    assert hasattr(block, "ffn1"), "Missing ffn1"
    assert hasattr(block, "ffn2"), "Missing ffn2"
    assert hasattr(block, "attn"), "Missing attn"
    assert hasattr(block, "conv"), "Missing conv"
    assert hasattr(block, "norm"), "Missing norm"
    print("   ✓ All sub-modules present")

    # Test 6: FFN1 and FFN2 have different weights
    print("\n6. Checking FFN weights are independent...")
    ffn1_weight = list(block.ffn1.parameters())[0]
    ffn2_weight = list(block.ffn2.parameters())[0]
    assert not torch.equal(
        ffn1_weight, ffn2_weight
    ), "FFN1 and FFN2 should have different weights"
    print("   ✓ FFN1 and FFN2 have separate weights")

    # Test 7: Parameter count
    print("\n7. Parameter count...")
    num_params = sum(p.numel() for p in block.parameters())
    print(f"   ✓ Total parameters: {num_params:,}")

    # Test 8: Check output is normalized (final LayerNorm)
    print("\n8. Checking final LayerNorm effect...")
    # After LayerNorm, mean should be ~0 and std ~1 along last dim
    output_mean = output.mean(dim=-1).abs().mean()
    output_std = output.std(dim=-1).mean()
    print(f"   Output mean (should be ~0): {output_mean:.4f}")
    print(f"   Output std (should be ~1): {output_std:.4f}")
    assert output_mean < 0.1, "Mean should be close to 0"
    assert 0.9 < output_std < 1.1, "Std should be close to 1"
    print("   ✓ Final LayerNorm working correctly")

    print("\n✅ All tests passed!")
