"""
conformer/model.py

Complete Conformer model for spell classification.

Pipeline:
    Waveform -> Frontend -> Encoder -> Mean Pooling -> Classifier

This is the top-level model that combines all components.
"""

import torch
import torch.nn as nn

from .frontend import AudioFrontend
from .encoder import ConformerEncoder


class SpellConformer(nn.Module):
    """
    Complete Conformer model for spell classification.

    Args:
        num_classes: Number of spell classes (default: 16)
        d_model: Model dimension (default: 256)
        num_layers: Number of Conformer blocks (default: 4)
        num_heads: Attention heads (default: 4)
        conv_kernel_size: Convolution kernel size (default: 31)
        ffn_expansion_factor: FFN expansion factor (default: 4)
        sample_rate: Audio sample rate (default: 16000)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        num_classes: int = 16,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        conv_kernel_size: int = 31,
        ffn_expansion_factor: int = 4,
        sample_rate: int = 16000,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.frontend = AudioFrontend(
            d_model=d_model,
            sample_rate=sample_rate,
        )

        self.encoder = ConformerEncoder(
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            conv_kernel_size=conv_kernel_size,
            ffn_expansion_factor=ffn_expansion_factor,
            dropout=dropout,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Classify audio waveform.

        Args:
            waveform: Raw audio of shape (batch, samples)

        Returns:
            Logits of shape (batch, num_classes)
        """
        # Frontend: waveform -> features
        x = self.frontend(waveform)  # (batch, time, d_model)

        # Encoder: process features through Conformer blocks
        x = self.encoder(x)  # (batch, time, d_model)

        # Mean pooling over time dimension
        # This aggregates the entire sequence into a single vector
        x = x.mean(dim=1)  # (batch, d_model)

        # Classify
        logits = self.classifier(x)  # (batch, num_classes)

        return logits


# =============================================================================
# Testing
# =============================================================================

def test_model():
    """Test SpellConformer end-to-end."""
    try:
        import torchaudio
    except ImportError:
        print("⚠ Skipping test: torchaudio not installed")
        return

    batch_size = 2
    num_samples = 64000  # 4 seconds at 16kHz
    num_classes = 16

    model = SpellConformer(num_classes=num_classes)
    waveform = torch.randn(batch_size, num_samples)

    logits = model(waveform)

    assert logits.shape == (batch_size, num_classes), \
        f"Expected {(batch_size, num_classes)}, got {logits.shape}"

    # Test gradient flow
    loss = logits.sum()
    loss.backward()

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())

    print("✓ SpellConformer test passed!")
    print(f"  Input shape:  {waveform.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Parameters: {num_params:,}")


if __name__ == "__main__":
    test_model()
