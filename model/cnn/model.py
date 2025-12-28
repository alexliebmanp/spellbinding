"""
CNN Audio Classifier

A straightforward CNN architecture for audio classification that operates
directly on mel spectrograms.

Architecture:
    Raw Audio (batch, samples)
         ↓ MelSpectrogram + Log
    Spectrogram (batch, 1, n_mels, time)
         ↓ Conv2D layers
    Features (batch, 128, 1, 1)
         ↓ Classifier
    Logits (batch, num_classes)
"""

import torch
import torch.nn as nn
import torchaudio
from typing import Optional


class CNNForClassification(nn.Module):
    """
    CNN classifier operating directly on mel spectrograms.

    Args:
        num_classes: Number of output classes
        n_mels: Number of mel frequency bands (default: 80)
        sample_rate: Audio sample rate (default: 16000)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        num_classes: int,
        n_mels: int = 80,
        sample_rate: int = 16000,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.n_mels = n_mels
        self.sample_rate = sample_rate

        # Mel spectrogram transform
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=400,
            hop_length=160,
            n_mels=n_mels,
        )

        # 2D CNN on mel spectrogram
        self.conv_layers = nn.Sequential(
            # Block 1: (1, 80, ~401) -> (32, 40, ~200)
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
            # Block 2: (32, 40, ~200) -> (64, 20, ~100)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
            # Block 3: (64, 20, ~100) -> (128, 10, ~50)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout),
            # Global pooling: (128, 10, ~50) -> (128, 1, 1)
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        audio: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass from raw audio to class logits.

        Args:
            audio: Raw audio tensor of shape (batch, samples)
            mask: Optional padding mask (unused, for API compatibility)

        Returns:
            logits: Class logits of shape (batch, num_classes)
        """
        # Mel spectrogram: (batch, samples) -> (batch, n_mels, time)
        x = self.mel_spec(audio)

        # Log compression for numerical stability
        x = torch.log(x + 1e-6)

        # Add channel dimension: (batch, n_mels, time) -> (batch, 1, n_mels, time)
        x = x.unsqueeze(1)

        # CNN layers
        x = self.conv_layers(x)

        # Classifier
        return self.classifier(x)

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

    print("Testing CNNForClassification...")

    # Create model
    model = CNNForClassification(
        num_classes=num_classes,
        n_mels=80,
        sample_rate=16000,
    )

    # Create random audio
    audio = torch.randn(batch_size, num_samples)

    # Test 1: Forward pass
    print("\n1. Testing forward pass...")
    logits = model(audio)
    print(f"   Input audio shape:  {audio.shape}")
    print(f"   Output logits shape: {logits.shape}")
    assert logits.shape == (
        batch_size,
        num_classes,
    ), f"Expected ({batch_size}, {num_classes})"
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

    # Test 4: Inference mode
    print("\n4. Testing inference mode...")
    model.eval()
    with torch.no_grad():
        logits_eval = model(audio)
        probs = torch.softmax(logits_eval, dim=-1)
        predicted = probs.argmax(dim=-1)
        print(f"   Predicted classes: {predicted.tolist()}")
        print(f"   Confidence: {probs.max(dim=-1).values.tolist()}")
    print("   ✓ Inference works")

    print("\n✅ All CNNForClassification tests passed!")
