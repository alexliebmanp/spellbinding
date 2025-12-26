"""
Part 6c: Training Script

Usage:
    # Train on SpeechCommands (digits)
    python -m models.conformer.train

    # Or with uv
    uv run python -m models.conformer.train

    # With custom settings
    uv run python -m models.conformer.train --epochs 50 --batch-size 32 --lr 1e-4
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional
import time

# Support both direct execution and module import
try:
    from .model import SpellConformer
    from .dataset import SpeechCommandsDataset, DIGIT_CLASSES
except ImportError:
    from model import SpellConformer
    from dataset import SpeechCommandsDataset, DIGIT_CLASSES


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> float:
    """
    Train for one epoch.

    Returns:
        Average loss for the epoch
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (audio, labels) in enumerate(loader):
        audio, labels = audio.to(device), labels.to(device)

        # TODO: Implement training step
        #
        # 1. Zero gradients
        #    optimizer.zero_grad()
        #
        # 2. Forward pass
        #    logits = model(audio)
        #
        # 3. Compute loss
        #    loss = criterion(logits, labels)
        #
        # 4. Backward pass
        #    loss.backward()
        #
        # 5. Optimizer step
        #    optimizer.step()
        #
        # 6. Track metrics
        #    total_loss += loss.item()
        #    predicted = logits.argmax(dim=1)
        #    correct += (predicted == labels).sum().item()
        #    total += labels.size(0)
        #
        # 7. Optional: Print progress
        #    if batch_idx % 50 == 0:
        #        print(f"  Batch {batch_idx}/{len(loader)}, Loss: {loss.item():.4f}")

        pass  # Replace with your implementation

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate model on a dataset.

    Returns:
        (average_loss, accuracy)
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for audio, labels in loader:
        audio, labels = audio.to(device), labels.to(device)

        # TODO: Implement evaluation
        #
        # logits = model(audio)
        # loss = criterion(logits, labels)
        #
        # total_loss += loss.item()
        # predicted = logits.argmax(dim=1)
        # correct += (predicted == labels).sum().item()
        # total += labels.size(0)

        pass  # Replace with your implementation

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    return avg_loss, accuracy


def train(
    data_dir: str = "./data",
    save_dir: str = "./checkpoints",
    # Model hyperparameters
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    # Training hyperparameters
    batch_size: int = 32,
    num_epochs: int = 50,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    # Audio settings
    target_length: int = 16000,  # 1 second
    # Hardware
    device: Optional[str] = None,
    num_workers: int = 4,
):
    """
    Main training function.
    """
    # Auto-detect device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    device = torch.device(device)
    print(f"Using device: {device}")

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    # TODO: Set up training
    #
    # 1. Create datasets
    #    train_dataset = SpeechCommandsDataset(
    #        root=data_dir,
    #        subset="training",
    #        classes=DIGIT_CLASSES,
    #        target_length=target_length,
    #    )
    #    val_dataset = SpeechCommandsDataset(
    #        root=data_dir,
    #        subset="validation",
    #        classes=DIGIT_CLASSES,
    #        target_length=target_length,
    #    )
    #
    # 2. Create dataloaders
    #    train_loader = DataLoader(
    #        train_dataset,
    #        batch_size=batch_size,
    #        shuffle=True,
    #        num_workers=num_workers,
    #        pin_memory=True,
    #    )
    #    val_loader = DataLoader(
    #        val_dataset,
    #        batch_size=batch_size,
    #        shuffle=False,
    #        num_workers=num_workers,
    #        pin_memory=True,
    #    )
    #
    # 3. Create model
    #    model = SpellConformer(
    #        num_classes=train_dataset.num_classes,
    #        d_model=d_model,
    #        num_layers=num_layers,
    #        num_heads=num_heads,
    #    ).to(device)
    #
    # 4. Loss and optimizer
    #    criterion = nn.CrossEntropyLoss()
    #    optimizer = torch.optim.AdamW(
    #        model.parameters(),
    #        lr=learning_rate,
    #        weight_decay=weight_decay,
    #    )
    #
    # 5. Optional: Learning rate scheduler
    #    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    #        optimizer, T_max=num_epochs
    #    )
    #
    # 6. Training loop
    #    best_val_acc = 0.0
    #
    #    for epoch in range(num_epochs):
    #        start_time = time.time()
    #
    #        # Train
    #        train_loss = train_one_epoch(
    #            model, train_loader, criterion, optimizer, device, epoch
    #        )
    #
    #        # Evaluate
    #        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    #
    #        # Step scheduler
    #        scheduler.step()
    #
    #        # Log
    #        elapsed = time.time() - start_time
    #        print(f"Epoch {epoch+1}/{num_epochs} ({elapsed:.1f}s)")
    #        print(f"  Train Loss: {train_loss:.4f}")
    #        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}")
    #
    #        # Save best model
    #        if val_acc > best_val_acc:
    #            best_val_acc = val_acc
    #            torch.save({
    #                "epoch": epoch,
    #                "model_state_dict": model.state_dict(),
    #                "optimizer_state_dict": optimizer.state_dict(),
    #                "val_acc": val_acc,
    #                "config": {
    #                    "d_model": d_model,
    #                    "num_layers": num_layers,
    #                    "num_heads": num_heads,
    #                    "num_classes": train_dataset.num_classes,
    #                }
    #            }, os.path.join(save_dir, "best_model.pt"))
    #            print(f"  ✓ Saved new best model (acc={val_acc:.2%})")
    #
    # 7. Final summary
    #    print(f"\nTraining complete!")
    #    print(f"Best validation accuracy: {best_val_acc:.2%}")

    pass  # Replace with your implementation


def main():
    parser = argparse.ArgumentParser(description="Train SpellConformer on SpeechCommands")

    # Data
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--save-dir", type=str, default="./checkpoints", help="Checkpoint directory")

    # Model
    parser.add_argument("--d-model", type=int, default=256, help="Model dimension")
    parser.add_argument("--num-layers", type=int, default=4, help="Number of Conformer blocks")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of attention heads")

    # Training
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")

    # Hardware
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/mps/cpu)")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")

    args = parser.parse_args()

    train(
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
