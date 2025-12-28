"""
Part 2: Convolution Module

Key concepts to learn:
- nn.Conv1d: 1D convolution over time dimension
- Tensor transpose: Conv1d expects (batch, channels, time), we have (batch, time, channels)
- Pointwise convolution: kernel_size=1, mixes channels without looking at neighbors
- Depthwise convolution: groups=d_model, each channel processed separately
- GLU (Gated Linear Unit): learned gating mechanism
- nn.BatchNorm1d: normalization after convolution
"""

# Add Causal, add batchnorm

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvolutionModule(nn.Module):
    """
    Convolution module with depthwise separable convolution and GLU gating.

    Architecture:
        LayerNorm → Pointwise Conv (expand) → GLU → Depthwise Conv →
        BatchNorm → Activation → Pointwise Conv (project) → Dropout

    Args:
        d_model: Model dimension (input and output size)
        kernel_size: Kernel size for depthwise convolution (default: 31)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 31,
        dropout: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()

        self.d_model = d_model
        self.causal = causal

        if causal:
            # Causal: no padding in conv, we'll pad manually
            conv_padding = 0
            self.left_pad = kernel_size - 1
        else:
            # Non-causal: symmetric padding in conv
            conv_padding = (kernel_size - 1) // 2
            self.left_pad = 0

        self.norm1 = nn.LayerNorm(d_model)

        # I guess this would be 1 time-step short, so if it started with 100 time it would be 99.
        # I realize that Claude slightly misled, this is just to upproject so you can GLU. So it's just a Linear layer, or a Conv1d with kernel=1
        self.linear1 = nn.Linear(d_model, 2 * d_model)

        # Could I switch this out with a SwiGLU?
        # The dimension is 1 because we transpose it into (batch, d_model, time) and we want to GLU over d_model
        self.gated_activation = nn.GLU(dim=-1)

        # This convolution doesn't mix inter-channel, just convolution across single channel
        # We need to transpose here since we want to convolve over the final dimension, but that should be T
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=conv_padding,  # Pad later to account for causal/non-causal
            groups=d_model,
        )

        if not self.causal:
            # So, in Conformer this norm is a BatchNorm.
            self.norm2 = nn.BatchNorm1d(d_model)

        self.activation2 = nn.SiLU()

        # Conv1d expects: [B, C, T]
        # Linear expects: [B, T, C]

        # I'm not sure why this second linear layer is here. Maybe it's unnecessary?
        # Claude says removing this would be reasonable
        self.linear2 = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply convolution module.

        Args:
            x: Input tensor of shape (batch, time, d_model)

        Returns:
            Output tensor of shape (batch, time, d_model)
        """

        # CRITICAL: Conv1d expects (batch, channels, time)
        #           Our input is (batch, time, channels)
        #
        # Step 1: LayerNorm (works on last dim, so before transpose)
        # Step 2: Transpose to (batch, d_model, time) for Conv1d
        # Step 3: First pointwise conv (expand for GLU)
        # Step 4: GLU (splits and gates, halves the channels)
        # Step 5: Depthwise conv
        # Step 6: BatchNorm
        # Step 7: Activation
        # Step 8: Second pointwise conv
        # Step 9: Transpose back to (batch, time, d_model)
        # Step 10: Dropout

        # x comes in as [B, T, C]
        x = self.norm1(x)
        x = self.linear1(x)  # Now is [B, T, 2 * C]
        x = self.gated_activation(x)  # Now is [B, T, C]
        x = x.transpose(1, 2)  # Now is [B, C, T]
        if self.causal:
            x = F.pad(x, (self.left_pad, 0))  # Now is [B, C, T-padded]
        x = self.depthwise_conv(x)
        if not self.causal:
            x = self.norm2(x)  # Batchnorm expects [B, C, T]
        x = x.transpose(1, 2)  # Now is [B, T, C]
        x = self.activation2(x)
        x = self.linear2(x)  # Still [B, T, C]
        x = self.dropout(x)

        return x


if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    time_steps = 100
    d_model = 256

    print("Testing ConvolutionModule...")

    # Test 1: Non-causal mode
    print("\n1. Testing non-causal mode...")
    conv = ConvolutionModule(d_model=d_model, kernel_size=31, causal=False)
    x = torch.randn(batch_size, time_steps, d_model)
    output = conv(x)
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"   Input:  {x.shape}")
    print(f"   Output: {output.shape}")
    print("   ✓ Non-causal shape test passed")

    # Test 2: Causal mode
    print("\n2. Testing causal mode...")
    conv_causal = ConvolutionModule(d_model=d_model, kernel_size=31, causal=True)
    output_causal = conv_causal(x)
    assert (
        output_causal.shape == x.shape
    ), f"Shape mismatch: {output_causal.shape} vs {x.shape}"
    print(f"   Input:  {x.shape}")
    print(f"   Output: {output_causal.shape}")
    print("   ✓ Causal shape test passed")

    # Test 3: Verify norm types
    print("\n3. Checking norm types...")
    assert isinstance(conv.norm2, nn.BatchNorm1d), "Non-causal should use BatchNorm"
    assert not hasattr(conv_causal, "norm2"), "Causal should not have norm2"
    print("   ✓ Non-causal uses BatchNorm1d")
    print("   ✓ Causal skips norm2")

    # Test 4: Gradients flow
    print("\n4. Testing gradients...")
    loss = output.sum()
    loss.backward()
    print("   ✓ Non-causal backward pass works")

    x_causal = torch.randn(batch_size, time_steps, d_model)
    output_causal = conv_causal(x_causal)
    loss_causal = output_causal.sum()
    loss_causal.backward()
    print("   ✓ Causal backward pass works")

    # Test 5: Check depthwise conv has correct groups
    print("\n5. Checking depthwise conv config...")
    assert conv.depthwise_conv.groups == d_model, "Should have groups=d_model"
    assert conv_causal.depthwise_conv.groups == d_model, "Should have groups=d_model"
    print(f"   ✓ Depthwise conv groups: {conv.depthwise_conv.groups}")

    # Test 6: Parameter count
    print("\n6. Parameter count...")
    num_params = sum(p.numel() for p in conv.parameters())
    num_params_causal = sum(p.numel() for p in conv_causal.parameters())
    print(f"   ✓ Non-causal parameters: {num_params:,}")
    print(f"   ✓ Causal parameters: {num_params_causal:,} (fewer - no BatchNorm)")

    print("\n✅ All tests passed!")
