"""
Simple CNN Training Script for HuggingFace Audio Datasets

Usage:
    uv run python -m train.train_cnn
    uv run python -m train.train_cnn --dataset Spellbindings/alex_spells --epochs 30
    uv run python -m train.train_cnn --plot  # Show evaluation plots after training
"""

import argparse
import io
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from model.cnn import CNNForClassification


class HuggingFaceAudioDataset(Dataset):
    """Simple dataset for HuggingFace audio datasets."""

    def __init__(
        self,
        dataset_name: str = "Spellbindings/alex_spells",
        split: str = "train",
        target_length: int = 64000,  # 4 seconds at 16kHz
        sample_rate: int = 16000,
    ):
        from datasets import load_dataset, Audio

        self.target_length = target_length
        self.sample_rate = sample_rate

        # Load and prepare dataset
        print(f"Loading {dataset_name}...")
        dataset = load_dataset(dataset_name, split=split)
        dataset = dataset.cast_column("audio", Audio(decode=False))
        self._data = dataset

        # Build label mapping
        self.classes = sorted(set(dataset["label"]))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        print(f"Loaded {len(self)} samples, {len(self.classes)} classes: {self.classes}")

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        import soundfile as sf
        item = self._data[idx]

        # Decode audio
        audio, sr = sf.read(io.BytesIO(item["audio"]["bytes"]))
        waveform = torch.from_numpy(audio.astype(np.float32))

        # Mono conversion
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=-1)

        # Pad or trim
        if len(waveform) < self.target_length:
            waveform = torch.nn.functional.pad(waveform, (0, self.target_length - len(waveform)))
        else:
            waveform = waveform[:self.target_length]

        label = self.class_to_idx[item["label"]]
        return waveform, label

    @property
    def num_classes(self):
        return len(self.classes)


def train_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss, correct, total = 0, 0, 0

    for audio, labels in loader:
        audio, labels = audio.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(audio)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)

    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []

    for audio, labels in loader:
        audio, labels = audio.to(device), labels.to(device)
        logits = model(audio)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        preds = logits.argmax(1)
        correct += (preds == labels).sum().item()
        total += len(labels)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / len(loader), correct / total, all_preds, all_labels


def plot_training_curves(history, save_path=None):
    """Plot training and validation curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curves")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["val_acc"], label="Val")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy Curves")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved training curves to {save_path}")
    plt.show()


def plot_confusion_matrix(y_true, y_pred, classes, save_path=None):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))

    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title("Confusion Matrix")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved confusion matrix to {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Train CNN on HuggingFace audio dataset")
    parser.add_argument("--dataset", type=str, default="Spellbindings/alex_spells")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--target-length", type=int, default=64000, help="Audio length in samples (64000=4s)")
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--plot", action="store_true", help="Show plots after training")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load dataset
    full_dataset = HuggingFaceAudioDataset(
        dataset_name=args.dataset,
        target_length=args.target_length,
    )

    # Split into train/val
    val_size = int(len(full_dataset) * args.val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"Train: {train_size}, Val: {val_size}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = CNNForClassification(
        num_classes=full_dataset.num_classes,
        sample_rate=16000,
    ).to(device)
    print(f"Model parameters: {model.get_num_params():,}")

    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0

    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)

    print(f"\nTraining for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        start = time.time()

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start
        print(f"Epoch {epoch+1:2d}/{args.epochs} | "
              f"Train: {train_loss:.4f} / {train_acc:.1%} | "
              f"Val: {val_loss:.4f} / {val_acc:.1%} | "
              f"{elapsed:.1f}s")

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "classes": full_dataset.classes,
                "val_acc": val_acc,
                "epoch": epoch,
            }, save_dir / "best_cnn.pt")
            print(f"  -> Saved best model (acc={val_acc:.1%})")

    print(f"\nTraining complete! Best val accuracy: {best_val_acc:.1%}")

    # Final evaluation with plots
    if args.plot:
        print("\nGenerating evaluation plots...")
        _, _, preds, labels = evaluate(model, val_loader, criterion, device)
        plot_training_curves(history, save_path=save_dir / "training_curves.png")
        plot_confusion_matrix(labels, preds, full_dataset.classes, save_path=save_dir / "confusion_matrix.png")


if __name__ == "__main__":
    main()
