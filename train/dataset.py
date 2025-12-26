"""
Part 6b: Dataset for Audio Classification

Supports multiple datasets:
1. SpeechCommands (torchaudio built-in) - for development
2. Custom spell dataset - your goal
3. LibriSpeech - future ASR work

SpeechCommands downloads to:
    ./data/SpeechCommands/speech_commands_v0.02/
    ├── zero/
    │   ├── abc123.wav
    │   └── ...
    ├── one/
    └── ...
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from typing import Optional, Tuple, List
import os


# The 10 digit classes (subset of full 35 SpeechCommands classes)
DIGIT_CLASSES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
]

# Full SpeechCommands classes (35 total)
ALL_COMMANDS = [
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "bed",
    "bird",
    "cat",
    "dog",
    "happy",
    "house",
    "marvin",
    "sheila",
    "tree",
    "wow",
    "backward",
    "forward",
    "follow",
    "learn",
    "visual",
]


class SpeechCommandsDataset(Dataset):
    """
    Wrapper around torchaudio.datasets.SPEECHCOMMANDS for classification.

    Args:
        root: Root directory for data (default: "./data")
        subset: "training", "validation", or "testing"
        classes: List of classes to use (default: digits only)
        target_sample_rate: Resample audio to this rate (default: 16000)
        target_length: Pad/trim audio to this many samples (default: 16000 = 1 second)
        download: Whether to download if not present (default: True)
    """

    def __init__(
        self,
        root: str = "./data",
        subset: str = "training",
        classes: Optional[List[str]] = None,
        target_sample_rate: int = 16000,
        target_length: int = 16000,  # 1 second at 16kHz
        download: bool = True,
    ):
        super().__init__()

        self.target_sample_rate = target_sample_rate
        self.target_length = target_length
        self.classes = classes or DIGIT_CLASSES

        # Create label mapping
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}

        # Load SpeechCommands dataset
        self._dataset = torchaudio.datasets.SPEECHCOMMANDS(
            root=root,
            download=download,
            subset=subset,
        )

        # Filter to only the classes we want (using internal metadata to avoid loading audio)
        self._class_set = set(self.classes)
        self._indices = []
        for i, file_path in enumerate(self._dataset._walker):
            # Label is the parent directory name (e.g., ".../zero/abc123.wav" -> "zero")
            label = os.path.basename(os.path.dirname(file_path))
            if label in self._class_set:
                self._indices.append(i)

        # Resampler (SpeechCommands is 16kHz, so usually not needed)
        self.resampler = None

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a single sample.

        Returns:
            audio: Tensor of shape (target_length,) - 1D audio waveform
            label: Integer class label
        """
        # Get the actual index and load the sample
        actual_idx = self._indices[idx]
        waveform, sample_rate, label, *_ = self._dataset[actual_idx]

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)  # Remove channel dim -> (samples,)

        # Resample if needed
        if sample_rate != self.target_sample_rate:
            if self.resampler is None:
                self.resampler = torchaudio.transforms.Resample(
                    orig_freq=sample_rate,
                    new_freq=self.target_sample_rate,
                )
            waveform = self.resampler(waveform)

        # Pad or trim to target_length
        if waveform.shape[0] < self.target_length:
            padding = self.target_length - waveform.shape[0]
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        else:
            waveform = waveform[: self.target_length]

        # Get label index
        label_idx = self.class_to_idx[label]

        return waveform, label_idx

    @property
    def num_classes(self) -> int:
        return len(self.classes)


def get_dataloaders(
    root: str = "./data",
    batch_size: int = 32,
    num_workers: int = 4,
    target_length: int = 16000,
    classes: Optional[List[str]] = None,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Returns:
        train_loader, val_loader, test_loader
    """
    classes = classes or DIGIT_CLASSES

    train_dataset = SpeechCommandsDataset(
        root=root,
        subset="training",
        classes=classes,
        target_length=target_length,
        download=download,
    )
    val_dataset = SpeechCommandsDataset(
        root=root,
        subset="validation",
        classes=classes,
        target_length=target_length,
        download=download,
    )
    test_dataset = SpeechCommandsDataset(
        root=root,
        subset="testing",
        classes=classes,
        target_length=target_length,
        download=download,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("Testing SpeechCommandsDataset...")

    # Test 1: Create dataset (will download if needed)
    print("\n1. Loading dataset (may download ~2GB on first run)...")
    dataset = SpeechCommandsDataset(
        root="./data",
        subset="training",
        classes=DIGIT_CLASSES,
        download=True,
    )
    print(f"   ✓ Dataset loaded: {len(dataset)} samples")
    print(f"   ✓ Classes: {dataset.classes}")

    # Test 2: Get a sample
    print("\n2. Testing __getitem__...")
    audio, label = dataset[0]
    print(f"   Audio shape: {audio.shape}")
    print(f"   Label: {label} ({dataset.idx_to_class[label]})")
    assert audio.shape == (dataset.target_length,), (
        f"Expected ({dataset.target_length},)"
    )
    assert 0 <= label < dataset.num_classes
    print("   ✓ Sample retrieval works")

    # Test 3: DataLoader
    print("\n3. Testing DataLoader...")
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    batch_audio, batch_labels = next(iter(loader))
    print(f"   Batch audio shape: {batch_audio.shape}")
    print(f"   Batch labels shape: {batch_labels.shape}")
    assert batch_audio.shape == (16, dataset.target_length)
    print("   ✓ Batching works")

    # Test 4: Check class distribution
    print("\n4. Checking class distribution (first 1000 samples)...")
    from collections import Counter

    labels = [dataset[i][1] for i in range(min(1000, len(dataset)))]
    dist = Counter(labels)
    for cls_idx, count in sorted(dist.items()):
        print(f"   {dataset.idx_to_class[cls_idx]}: {count}")
    print("   ✓ Classes are present")

    print("\n✅ All tests passed!")
