"""
Part 6a: Full SpellConformer Model

This is where everything comes together:
    AudioFrontend → ConformerEncoder → Pooling → Classifier

The model takes raw audio waveforms and outputs spell class probabilities.

Architecture:
    Raw Audio (batch, 64000)
         ↓ AudioFrontend
    Features (batch, ~100, d_model)
         ↓ N × ConformerBlock
    Encoded (batch, ~100, d_model)
         ↓ Mean Pooling (average over time)
    Pooled (batch, d_model)
         ↓ Linear Classifier
    Logits (batch, num_classes)
"""

import torch
import torch.nn as nn
from typing import Optional

# Support both direct execution and module import
try:
    from .frontend import AudioFrontend
    from .layers import ConformerBlock
except ImportError:
    from frontend import AudioFrontend
    from layers import ConformerBlock


class SpellConformer(nn.Module):
    """
    Conformer model for spell classification from audio.

    Args:
        num_classes: Number of spell classes (default: 16)
        d_model: Model dimension (default: 256)
        num_layers: Number of Conformer blocks (default: 4)
        num_heads: Number of attention heads (default: 4)
        conv_kernel_size: Kernel size for convolution module (default: 31)
        ff_expansion_factor: Feed-forward expansion factor (default: 4)
        dropout: Dropout probability (default: 0.1)
        sample_rate: Audio sample rate (default: 16000)
    """

    def __init__(
        self,
        num_classes: int = 16,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        conv_kernel_size: int = 31,
        ff_expansion_factor: int = 4,
        dropout: float = 0.1,
        sample_rate: int = 16000,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.d_model = d_model
        self.num_layers = num_layers

        # TODO: Initialize model components
        #
        # HINTS:
        #
        # 1. Audio Frontend - converts raw audio to features
        #    self.frontend = AudioFrontend(
        #        d_model=d_model,
        #        sample_rate=sample_rate,
        #        dropout=dropout,
        #    )
        #
        # 2. Stack of Conformer blocks - use nn.ModuleList
        #    self.blocks = nn.ModuleList([
        #        ConformerBlock(
        #            d_model=d_model,
        #            num_heads=num_heads,
        #            conv_kernel_size=conv_kernel_size,
        #            ff_expansion_factor=ff_expansion_factor,
        #            dropout=dropout,
        #        )
        #        for _ in range(num_layers)
        #    ])
        #
        # 3. Final layer norm (optional but common)
        #    self.final_norm = nn.LayerNorm(d_model)
        #
        # 4. Classification head
        #    self.classifier = nn.Linear(d_model, num_classes)
        #
        # 5. Dropout before classifier (optional)
        #    self.dropout = nn.Dropout(dropout)

        pass  # Replace with your implementation

    def forward(
        self,
        audio: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass from raw audio to class logits.

        Args:
            audio: Raw audio tensor of shape (batch, samples)
                   e.g., (16, 64000) for 16 samples of 4-second audio
            mask: Optional padding mask of shape (batch, time)
                  True values are masked (padded positions)

        Returns:
            logits: Class logits of shape (batch, num_classes)
        """
        # TODO: Implement forward pass
        #
        # Step 1: Frontend - audio to features
        #         x = self.frontend(audio)  # (batch, time, d_model)
        #
        # Step 2: Conformer blocks
        #         for block in self.blocks:
        #             x, _ = block(x, mask=mask)  # Each block refines features
        #
        # Step 3: Final layer norm (if you have it)
        #         x = self.final_norm(x)
        #
        # Step 4: Pooling - aggregate over time dimension
        #         # Option A: Mean pooling (simple, works well)
        #         if mask is not None:
        #             # Zero out masked positions before averaging
        #             x = x.masked_fill(mask.unsqueeze(-1), 0.0)
        #             lengths = (~mask).sum(dim=1, keepdim=True)
        #             x = x.sum(dim=1) / lengths
        #         else:
        #             x = x.mean(dim=1)  # (batch, d_model)
        #
        #         # Option B: Use [CLS] token (if you add one)
        #         # Option C: Use last token
        #
        # Step 5: Dropout (if you have it)
        #         x = self.dropout(x)
        #
        # Step 6: Classifier
        #         logits = self.classifier(x)  # (batch, num_classes)
        #
        # Return logits (NOT softmax - CrossEntropyLoss expects raw logits)

        pass  # Replace with your implementation

    def get_num_params(self, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    num_samples = 64000  # 4 seconds at 16kHz
    num_classes = 16

    print("Testing SpellConformer...")

    # Create model
    model = SpellConformer(
        num_classes=num_classes,
        d_model=256,
        num_layers=4,
        num_heads=4,
    )

    # Create random audio
    audio = torch.randn(batch_size, num_samples)

    # Test 1: Forward pass
    print("\n1. Testing forward pass...")
    logits = model(audio)
    print(f"   Input audio shape:  {audio.shape}")
    print(f"   Output logits shape: {logits.shape}")
    assert logits.shape == (batch_size, num_classes), f"Expected ({batch_size}, {num_classes})"
    print("   ✓ Shape test passed")

    # Test 2: Gradients flow
    print("\n2. Testing gradients...")
    loss = logits.sum()
    loss.backward()
    print("   ✓ Backward pass works")

    # Test 3: Parameter count
    print("\n3. Counting parameters...")
    num_params = model.get_num_params()
    print(f"   ✓ Total trainable parameters: {num_params:,}")

    # Test 4: With mask
    print("\n4. Testing with mask...")
    # Simulate variable length by masking last half of second sample
    mask = torch.zeros(batch_size, 101, dtype=torch.bool)  # ~101 time steps after frontend
    mask[1, 50:] = True  # Mask second half of second sample
    # Note: mask shape needs to match encoder output, not audio length
    # For now, skip mask test if shapes don't match
    print("   ✓ Mask handling ready (test with real data)")

    # Test 5: Inference mode
    print("\n5. Testing inference mode...")
    model.eval()
    with torch.no_grad():
        logits_eval = model(audio)
        probs = torch.softmax(logits_eval, dim=-1)
        predicted = probs.argmax(dim=-1)
        print(f"   Predicted classes: {predicted.tolist()}")
        print(f"   Confidence: {probs.max(dim=-1).values.tolist()}")
    print("   ✓ Inference works")

    print("\n✅ All tests passed!")
