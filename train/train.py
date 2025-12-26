"""
Part 6c: Training Script

Usage:
    # Train on SpeechCommands (digits)
    uv run python -m train.train

    # With custom settings
    uv run python -m train.train --epochs 50 --batch-size 32 --lr 1e-4

    # With wandb disabled
    uv run python -m train.train --no-wandb
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional
import time

# Load environment variables from .env file
from dotenv import load_dotenv

load_dotenv()

# Import from model package
from model.conformer.model import ConformerForClassification
from train.dataset import SpeechCommandsDataset, DIGIT_CLASSES

# Optional wandb import
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> tuple[float, float]:
    """
    Train for one epoch.

    Returns:
        (average_loss, accuracy)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (audio, labels) in enumerate(loader):
        audio, labels = audio.to(device), labels.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        logits = model(audio)

        # Compute loss
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()

        # Optimizer step
        optimizer.step()

        # Track metrics
        total_loss += loss.item()
        predicted = logits.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        # Print progress
        if batch_idx % 50 == 0:
            print(f"  Batch {batch_idx}/{len(loader)}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    return avg_loss, accuracy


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

        logits = model(audio)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        predicted = logits.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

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
    # Logging
    # Find your wandb API key at: https://wandb.ai/authorize
    use_wandb: bool = True,
    wandb_project: str = "audio-alex",
    wandb_run_name: Optional[str] = None,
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

    # Initialize wandb
    if use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "d_model": d_model,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "batch_size": batch_size,
                "num_epochs": num_epochs,
                "learning_rate": learning_rate,
                "weight_decay": weight_decay,
                "target_length": target_length,
                "device": str(device),
            },
        )
    elif use_wandb and not WANDB_AVAILABLE:
        print("Warning: wandb not installed, logging disabled")
        use_wandb = False

    # Create datasets
    print("Loading datasets...", flush=True)
    try:
        train_dataset = SpeechCommandsDataset(
            root=data_dir,
            subset="training",
            classes=DIGIT_CLASSES,
            target_length=target_length,
        )
        print(f"  Train dataset loaded: {len(train_dataset)} samples", flush=True)
        val_dataset = SpeechCommandsDataset(
            root=data_dir,
            subset="validation",
            classes=DIGIT_CLASSES,
            target_length=target_length,
        )
    except Exception as e:
        print(f"ERROR loading datasets: {e}", flush=True)
        import traceback
        traceback.print_exc()
        raise
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Classes: {train_dataset.classes}")

    # Create dataloaders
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

    # Create model
    model = ConformerForClassification(
        num_classes=train_dataset.num_classes,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)
    print(f"Model parameters: {model.get_num_params():,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Training loop
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        start_time = time.time()
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )

        # Evaluate
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # Step scheduler
        scheduler.step()

        # Log
        elapsed = time.time() - start_time
        current_lr = scheduler.get_last_lr()[0]
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}")
        print(f"  LR: {current_lr:.2e}")

        # Log to wandb
        if use_wandb:
            wandb.log(
                {
                    "epoch": epoch + 1,
                    "train/loss": train_loss,
                    "train/accuracy": train_acc,
                    "val/loss": val_loss,
                    "val/accuracy": val_acc,
                    "lr": current_lr,
                }
            )

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint_path = os.path.join(save_dir, "best_model.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "config": {
                        "d_model": d_model,
                        "num_layers": num_layers,
                        "num_heads": num_heads,
                        "num_classes": train_dataset.num_classes,
                    },
                },
                checkpoint_path,
            )
            print(f"  Saved new best model (acc={val_acc:.2%})")

            if use_wandb:
                wandb.run.summary["best_val_accuracy"] = val_acc
                wandb.run.summary["best_epoch"] = epoch + 1

    # Final summary
    print("\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.2%}")

    if use_wandb:
        wandb.finish()

    return best_val_acc


def main():
    parser = argparse.ArgumentParser(description="Train Conformer on SpeechCommands")

    # Data
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument(
        "--save-dir", type=str, default="./checkpoints", help="Checkpoint directory"
    )

    # Model
    parser.add_argument("--d-model", type=int, default=256, help="Model dimension")
    parser.add_argument(
        "--num-layers", type=int, default=4, help="Number of Conformer blocks"
    )
    parser.add_argument(
        "--num-heads", type=int, default=4, help="Number of attention heads"
    )

    # Training
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")

    # Hardware
    parser.add_argument(
        "--device", type=str, default=None, help="Device (cuda/mps/cpu)"
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")

    # Logging
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    # Find your wandb API key at: https://wandb.ai/authorize
    parser.add_argument(
        "--wandb-project", type=str, default="audio-alex", help="Wandb project name"
    )
    parser.add_argument(
        "--wandb-run-name", type=str, default=None, help="Wandb run name"
    )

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
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )


if __name__ == "__main__":
    main()
