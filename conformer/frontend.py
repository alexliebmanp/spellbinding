"""
conformer/frontend.py

Audio Frontend: converts raw waveform to Conformer-ready features.

Pipeline:
    Waveform -> Mel Spectrogram -> Log -> Conv Subsampling -> Linear Projection

Key concepts:
- Mel Spectrogram: Time-frequency representation on perceptually-relevant scale
- Log compression: Compresses huge dynamic range of audio power
- Subsampling: Reduces sequence length for efficient attention (4x reduction)
"""

import torch
import torch.nn as nn

# Try to import torchaudio for MelSpectrogram
try:
    import torchaudio.transforms as T
    HAS_TORCHAUDIO = True
except ImportError:
    HAS_TORCHAUDIO = False
    print("Warning: torchaudio not found. Install with: uv add torchaudio")


class AudioFrontend(nn.Module):
    """
    Audio frontend that converts waveform to subsampled features.

    Args:
        d_model: Output dimension
        sample_rate: Audio sample rate (default: 16000)
        n_mels: Number of mel bins (default: 80)
        n_fft: FFT window size (default: 400, ~25ms at 16kHz)
        hop_length: FFT hop size (default: 160, ~10ms at 16kHz)
    """

    def __init__(
        self,
        d_model: int,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_mels = n_mels

        # Mel spectrogram transform
        if HAS_TORCHAUDIO:
            self.mel_transform = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
            )
        else:
            raise ImportError(
                "torchaudio required for MelSpectrogram. "
                "Install with: uv add torchaudio"
            )

        # Conv subsampling (2 layers, each with stride 2 = 4x total reduction)
        # Input: (batch, 1, n_mels, time)
        # After conv1: (batch, 32, n_mels/2, time/2)
        # After conv2: (batch, 32, n_mels/4, time/4)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1)
        self.activation = nn.ReLU()

        # Linear projection to d_model
        # After subsampling, we have 32 * (n_mels // 4) features per time step
        subsampled_freq = n_mels // 4
        self.linear = nn.Linear(32 * subsampled_freq, d_model)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Convert waveform to Conformer features.

        Args:
            waveform: Raw audio of shape (batch, samples)

        Returns:
            Features of shape (batch, time // 4, d_model)
        """
        # Step 1: Compute mel spectrogram
        # Shape: (batch, n_mels, time)
        mel = self.mel_transform(waveform)

        # Step 2: Log compression (add epsilon to avoid log(0))
        log_mel = torch.log(mel + 1e-9)

        # Step 3: Add channel dimension for Conv2d
        # Shape: (batch, 1, n_mels, time)
        x = log_mel.unsqueeze(1)

        # Step 4: Conv subsampling
        x = self.activation(self.conv1(x))  # (batch, 32, n_mels/2, time/2)
        x = self.activation(self.conv2(x))  # (batch, 32, n_mels/4, time/4)

        # Step 5: Reshape for linear projection
        batch, channels, freq, time = x.shape
        # (batch, 32, freq, time) -> (batch, time, 32 * freq)
        x = x.permute(0, 3, 1, 2).contiguous()  # (batch, time, 32, freq)
        x = x.view(batch, time, channels * freq)  # (batch, time, 32 * freq)

        # Step 6: Linear projection to d_model
        x = self.linear(x)  # (batch, time, d_model)

        return x


# =============================================================================
# Testing
# =============================================================================

def test_frontend():
    """Test AudioFrontend."""
    if not HAS_TORCHAUDIO:
        print("⚠ Skipping test: torchaudio not installed")
        return

    batch_size = 2
    num_samples = 64000  # 4 seconds at 16kHz
    d_model = 256

    frontend = AudioFrontend(d_model=d_model)
    waveform = torch.randn(batch_size, num_samples)

    features = frontend(waveform)

    # Check output shape
    print(f"  Input shape:  {waveform.shape}")
    print(f"  Output shape: {features.shape}")

    assert features.shape[0] == batch_size
    assert features.shape[2] == d_model
    assert features.shape[1] > 50  # Should have reasonable number of frames

    # Test gradient flow
    loss = features.sum()
    loss.backward()

    print("✓ AudioFrontend test passed!")


if __name__ == "__main__":
    test_frontend()
