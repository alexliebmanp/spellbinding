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

import torch
import torch.nn as nn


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

    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()

        # TODO: Implement the layers
        #
        # HINTS:
        # 1. LayerNorm operates on last dim (d_model)
        #
        # 2. First pointwise conv expands d_model → 2*d_model (for GLU)
        #    Use nn.Conv1d(d_model, 2*d_model, kernel_size=1)
        #
        # 3. GLU splits in half and gates: nn.GLU(dim=1)
        #    Note: dim=1 because after transpose we're (batch, channels, time)
        #
        # 4. Depthwise conv: each channel processed separately
        #    Use nn.Conv1d(d_model, d_model, kernel_size, padding=?, groups=d_model)
        #    Padding should be (kernel_size - 1) // 2 for "same" output length
        #
        # 5. BatchNorm1d expects (batch, channels, time)
        #
        # 6. Activation: nn.SiLU()
        #
        # 7. Second pointwise conv: d_model → d_model
        #
        # 8. Dropout

        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply convolution module.

        Args:
            x: Input tensor of shape (batch, time, d_model)

        Returns:
            Output tensor of shape (batch, time, d_model)
        """
        # TODO: Implement forward pass
        #
        # CRITICAL: Conv1d expects (batch, channels, time)
        #           Our input is (batch, time, channels)
        #           You need to transpose!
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

        pass  # Replace with your implementation


if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    time_steps = 100
    d_model = 256

    # Create module
    conv = ConvolutionModule(d_model=d_model, kernel_size=31)

    # Create random input
    x = torch.randn(batch_size, time_steps, d_model)

    # Forward pass
    output = conv(x)

    # Test 1: Output shape matches input shape
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")
    assert (
        output.shape == x.shape
    ), f"Shape mismatch! Expected {x.shape}, got {output.shape}"
    print("✓ Shape test passed")

    # Test 2: Gradients flow
    loss = output.sum()
    loss.backward()
    print("✓ Backward pass works")

    # Test 3: Check depthwise conv has correct groups
    assert (
        conv.depthwise_conv.groups == d_model
    ), "Depthwise conv should have groups=d_model"
    print("✓ Depthwise conv configured correctly")

    # Test 4: Parameters exist
    num_params = sum(p.numel() for p in conv.parameters())
    print(f"✓ Total parameters: {num_params:,}")

    print("\n✅ All tests passed!")
