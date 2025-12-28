"""
Part 5: Audio Frontend

Key concepts to learn:
- Mel spectrogram: Frequency representation weighted like human hearing
- Log compression: Compresses dynamic range (like human perception)
- Strided convolution: Downsamples while extracting features
- Subsampling: Reduces sequence length for efficient attention (4x here)

The frontend transforms raw audio waveforms into a sequence of feature vectors
that the Conformer encoder can process. This is crucial because:
1. Raw audio at 16kHz = 64,000 samples for 4 seconds (way too long for attention)
2. Mel spectrograms capture frequency content in a perceptually meaningful way
3. Subsampling reduces sequence length from ~400 to ~100 (attention is O(n²)!)

Pipeline:
    Raw Audio (batch, 64000)
         ↓
    Mel Spectrogram (batch, n_mels=80, time≈400)
         ↓
    Log compression (batch, 80, 400)
         ↓
    Conv2D subsampling (batch, channels, freq', time')
         ↓
    Reshape + Linear (batch, time', d_model)
"""

import torch
import torch.nn as nn
import torchaudio


class AudioFrontend(nn.Module):
    """
    Audio frontend that converts raw waveforms to subsampled features.

    Architecture:
        MelSpectrogram → Log → Conv2D (stride 2) → Conv2D (stride 2) → Linear

    The two Conv2D layers with stride 2 give 4x downsampling in time.
    This reduces a 400-frame spectrogram to ~100 frames.

    Args:
        d_model: Output dimension (default: 256)
        n_mels: Number of mel filterbank bins (default: 80)
        sample_rate: Audio sample rate in Hz (default: 16000)
        n_fft: FFT window size (default: 400, = 25ms at 16kHz)
        hop_length: Hop between FFT windows (default: 160, = 10ms at 16kHz)
        causal: Whether the audio frontend is causal (default: False)
        conv_channels: Channels in subsampling convs (default: d_model)
    """

    def __init__(
        self,
        d_model: int = 256,
        n_mels: int = 80,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        conv_channels: int = None,  # Defaults to d_model if not specified
        causal: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()

        if conv_channels is None:
            conv_channels = d_model  # Scale with model size

        self.d_model = d_model
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.conv_channels = conv_channels
        self.causal = causal

        # The audio default sample rate is 16 kHz
        # We want to turn it into a spectrogram with n_mels number of frequency bins

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
        )

        # Padding = 1 so that you go from N inputs to N/2 inputs.

        # Conv2d subsampling layer 1
        #
        #   nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        #   nn.Conv2d(1,           256,          3,           2,      1)
        #             │            │             │            │       │
        #             │            │             │            │       └── Pad input by 1 on each side
        #             │            │             │            │           (keeps output = input/stride)
        #             │            │             │            │
        #             │            │             │            └── Move kernel by 2 each step
        #             │            │             │                (downsamples by 2x)
        #             │            │             │
        #             │            │             └── 3×3 kernel (looks at 3×3 patch)
        #             │            │
        #             │            └── Output: 256 feature channels
        #             │
        #             └── Input: 1 channel (mel spectrogram = grayscale)
        #
        #   Input:  (batch, 1,   80,  401)  →  (batch, 256, 40, 200)
        #   Output shrinks by 2x:  80→40, 401→200
        #
        #   Why padding=1? Formula: out = floor((in + 2*pad - kernel) / stride) + 1
        #                           40  =       (80 + 2     - 3     ) / 2       + 1  ✓
        self.conv1 = nn.Conv2d(1, conv_channels, kernel_size=3, stride=2, padding=1)

        self.activation = (
            nn.SiLU()
        )  # Just using 1 activation without parameters for both conv activations. If you add parameters to this activation, you need 2.

        self.conv2 = nn.Conv2d(
            conv_channels, conv_channels, kernel_size=3, stride=2, padding=1
        )

        self.proj = nn.Linear(conv_channels * (n_mels // 4), d_model)

        self.dropout = nn.Dropout(dropout)

        # HINTS:
        #
        # 1. Mel spectrogram transform (use torchaudio)
        #    self.mel_spec = torchaudio.transforms.MelSpectrogram(
        #        sample_rate=sample_rate,
        #        n_fft=n_fft,
        #        hop_length=hop_length,
        #        n_mels=n_mels,
        #    )
        #
        # 2. First subsampling conv: (batch, 1, n_mels, time) → (batch, conv_channels, n_mels/2, time/2)
        #    nn.Conv2d(1, conv_channels, kernel_size=3, stride=2, padding=1)
        #
        # 3. Second subsampling conv: further 2x reduction
        #    nn.Conv2d(conv_channels, conv_channels, kernel_size=3, stride=2, padding=1)
        #
        # 4. Activation between convs: nn.ReLU() or nn.GELU()
        #
        # 5. Linear projection: flattened conv output → d_model
        #    After 2 stride-2 convs on n_mels=80: freq_dim = 80 // 4 = 20
        #    Input to linear: conv_channels * 20
        #    nn.Linear(conv_channels * (n_mels // 4), d_model)
        #
        # 6. Optional: Dropout after projection

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Convert raw audio to subsampled features.

        Args:
            audio: Raw audio tensor of shape (batch, samples)
                   e.g., (16, 64000) for batch of 16, 4-second clips at 16kHz

        Returns:
            features: Feature tensor of shape (batch, time, d_model)
                      e.g., (16, ~100, 256)
        """

        # audio starts out as (B, T) where T can be considered 64000 samples of data in a 4-second clip
        x = self.mel_spec(audio)  # (B, Frequency [80], Time Bins [~401])

        # Use log space because human hearing is logarithmic, and better for gradients
        x = torch.log(x + 1e-6)

        # Create dimension for channel (d_model)
        x = x.unsqueeze(1)  # (B, 1, Frequency, Time)

        # VGGNet insight (2014): Two 3×3 convs are better than one 7×7 conv. Thus we do 2 passes of Conv2d.

        x = self.conv1(x)  # (B, 256, F//2, T//2)
        x = self.activation(x)

        # Conv2d(256, 256, kernel=3) ≈ Linear(2304, 256) applied at every (x, y) position
        x = self.conv2(x)  # (B, 256, F//4, T//4)
        x = self.activation(x)

        # Now we have (B, C, F//4, T//4). However, we want (B, T//4, d_model). Thus we need a linear layer to concat those two different domains into a single embedding.
        batch, channels, freq, time = x.shape
        x = x.permute(0, 3, 1, 2)  # (B, T//4, C, F//4)
        x = x.contiguous().view(batch, time, channels * freq)

        x = self.proj(x)  # (B, T', d_model)

        x = self.dropout(x)

        return x

        # Step 1: Mel spectrogram
        #         x = self.mel_spec(audio)  # (batch, n_mels, time)
        #
        # Step 2: Log compression (add small epsilon for numerical stability)
        #         x = torch.log(x + 1e-6)
        #
        # Step 3: Add channel dimension for Conv2d
        #         x = x.unsqueeze(1)  # (batch, 1, n_mels, time)
        #
        # Step 4: First conv + activation
        #         x = self.activation(self.conv1(x))
        #
        # Step 5: Second conv + activation
        #         x = self.activation(self.conv2(x))
        #
        # Step 6: Reshape for linear projection
        #         # x is (batch, conv_channels, freq', time')
        #         batch, channels, freq, time = x.shape
        #         # Merge channels and freq, transpose to (batch, time, features)
        #         x = x.permute(0, 3, 1, 2)  # (batch, time, channels, freq)
        #         x = x.reshape(batch, time, channels * freq)
        #
        # Step 7: Linear projection
        #         x = self.projection(x)  # (batch, time, d_model)
        #
        # Return x

        pass  # Replace with your implementation

    def get_output_length(self, input_length: int) -> int:
        """
        Calculate output sequence length given input audio length.

        Useful for understanding the downsampling ratio.

        Args:
            input_length: Number of audio samples

        Returns:
            Output sequence length after frontend processing
        """
        # Mel spectrogram length
        mel_length = input_length // self.mel_spec.hop_length + 1

        # After 2 stride-2 convolutions
        # Each conv with stride=2, kernel=3, padding=1: output = (input + 1) // 2
        conv1_length = (mel_length + 1) // 2
        conv2_length = (conv1_length + 1) // 2

        return conv2_length


if __name__ == "__main__":
    # Test parameters matching the project
    batch_size = 2
    sample_rate = 16000
    duration_seconds = 4
    num_samples = sample_rate * duration_seconds  # 64000
    d_model = 256

    print("Testing AudioFrontend...")

    # Create frontend
    frontend = AudioFrontend(d_model=d_model, sample_rate=sample_rate)

    # Create random audio (simulating batch of 4-second clips)
    audio = torch.randn(batch_size, num_samples)

    # Test 1: Forward pass shape
    print("\n1. Testing forward pass...")
    output = frontend(audio)
    print(f"   Input audio shape:  {audio.shape}")
    print(f"   Output features shape: {output.shape}")
    assert output.ndim == 3, "Output should be 3D (batch, time, d_model)"
    assert output.shape[0] == batch_size, "Batch size mismatch"
    assert (
        output.shape[2] == d_model
    ), f"d_model mismatch: {output.shape[2]} vs {d_model}"
    print("   ✓ Shape test passed")

    # Test 2: Output length calculation
    print("\n2. Testing output length calculation...")
    expected_length = frontend.get_output_length(num_samples)
    actual_length = output.shape[1]
    print(f"   Expected time steps: {expected_length}")
    print(f"   Actual time steps: {actual_length}")
    # Allow small difference due to edge effects
    assert (
        abs(expected_length - actual_length) <= 2
    ), "Length calculation off by too much"
    print("   ✓ Length calculation test passed")

    # Test 3: Downsampling ratio
    print("\n3. Checking downsampling ratio...")
    # 4 seconds at 16kHz with 10ms hop = 400 frames
    # After 4x downsampling ≈ 100 frames
    mel_frames = num_samples // 160 + 1  # ~401 frames
    downsample_ratio = mel_frames / actual_length
    print(f"   Mel spectrogram frames: ~{mel_frames}")
    print(f"   After frontend: {actual_length}")
    print(f"   Downsampling ratio: ~{downsample_ratio:.1f}x")
    assert 3 < downsample_ratio < 5, "Downsampling should be ~4x"
    print("   ✓ Downsampling ratio is approximately 4x")

    # Test 4: Gradients flow
    print("\n4. Testing gradients...")
    loss = output.sum()
    loss.backward()
    print("   ✓ Backward pass works")

    # Test 5: Different audio lengths
    print("\n5. Testing different audio lengths...")
    short_audio = torch.randn(batch_size, num_samples // 2)  # 2 seconds
    short_output = frontend(short_audio)
    print(f"   2-second audio → {short_output.shape[1]} frames")
    long_audio = torch.randn(batch_size, num_samples * 2)  # 8 seconds
    long_output = frontend(long_audio)
    print(f"   8-second audio → {long_output.shape[1]} frames")
    print("   ✓ Handles variable length audio")

    # Test 6: Parameter count
    print("\n6. Parameter count...")
    num_params = sum(p.numel() for p in frontend.parameters())
    print(f"   ✓ Total parameters: {num_params:,}")

    # Test 7: Mel spectrogram output (intermediate check)
    print("\n7. Checking mel spectrogram...")
    with torch.no_grad():
        mel = frontend.mel_spec(audio)
        print(f"   Mel spectrogram shape: {mel.shape}")
        assert mel.shape[1] == 80, "Should have 80 mel bins"
    print("   ✓ Mel spectrogram has correct dimensions")

    print("\n✅ All tests passed!")
    print("\nSummary:")
    print(f"  - Input: {num_samples} samples ({duration_seconds}s @ {sample_rate}Hz)")
    print(f"  - Output: {actual_length} frames × {d_model} dimensions")
    print(
        f"  - Compression: {num_samples} → {actual_length} ({num_samples / actual_length:.0f}x)"
    )
