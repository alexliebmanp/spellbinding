"""
conformer/train.py

Training script for the SpellConformer model.

Usage:
    python -m conformer.train data/alex_spells_combined_audio.pkl

The model will be saved to models/conformer/best_model.pt
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from .model import SpellConformer
from .dataset import SpellDataset


def train(
    data_path: str,
    save_dir: str = 'models/conformer',
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    conv_kernel_size: int = 31,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    num_epochs: int = 100,
    device: str = None,
):
    """
    Train the SpellConformer model.

    Args:
        data_path: Path to the audio pickle file
        save_dir: Directory to save model checkpoints
        d_model: Model dimension
        num_layers: Number of Conformer blocks
        num_heads: Number of attention heads
        conv_kernel_size: Convolution kernel size
        batch_size: Training batch size
        learning_rate: Learning rate
        num_epochs: Number of training epochs
        device: Device to train on (auto-detected if None)
    """
    # Auto-detect device
    if device is None:
        if torch.cuda.is_available():
            device = 'cuda'
        elif torch.backends.mps.is_available():
            device = 'mps'
        else:
            device = 'cpu'

    print(f"Training on {device}")
    print(f"Loading data from {data_path}")

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'best_model.pt')

    # Load data
    dataset = SpellDataset(data_path)

    # Train/val split (80/20)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Set to 0 for compatibility
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        num_workers=0,
    )

    # Create model
    model = SpellConformer(
        num_classes=dataset.num_classes,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        conv_kernel_size=conv_kernel_size,
    ).to(device)

    # Print parameter count
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
    )

    # Training loop
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # ==================== Train ====================
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for audio, labels in train_loader:
            audio, labels = audio.to(device), labels.to(device)

            optimizer.zero_grad()
            logits = model(audio)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total

        # ==================== Validate ====================
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for audio, labels in val_loader:
                audio, labels = audio.to(device), labels.to(device)
                logits = model(audio)
                loss = criterion(logits, labels)

                val_loss += loss.item()
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += labels.size(0)

        val_loss /= len(val_loader)
        val_acc = val_correct / val_total

        # ==================== Log ====================
        print(
            f"Epoch {epoch+1:3d}/{num_epochs}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.2%}, "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.2%}"
        )

        # ==================== Save best model ====================
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'label_encoder': dataset.label_encoder,
                'config': {
                    'd_model': d_model,
                    'num_layers': num_layers,
                    'num_heads': num_heads,
                    'conv_kernel_size': conv_kernel_size,
                    'num_classes': dataset.num_classes,
                },
            }, save_path)
            print(f"  -> Saved new best model (val_acc={val_acc:.2%})")

    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.2%}")
    print(f"Model saved to: {save_path}")


def main():
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m conformer.train <data_path>")
        print("Example: python -m conformer.train data/alex_spells_combined_audio.pkl")
        sys.exit(1)

    train(sys.argv[1])


if __name__ == '__main__':
    main()
