"""
Part 6c: Training Script

Usage:
    # Train on SpeechCommands
    uv run python -m train.train

    # With custom settings
    uv run python -m train.train --epochs 50 --batch-size 32 --lr 1e-4

    # With bf16 and torch.compile for faster training
    uv run python -m train.train --dtype bf16 --compile

    # With wandb disabled
    uv run python -m train.train --no-wandb
"""

import os
import argparse
import signal
import sys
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
from train.dataset import SpeechCommandsDataset, ALL_COMMANDS

# Optional wandb import
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def handle_signal(signum, frame):
    """Handle SIGTERM/SIGINT gracefully to ensure wandb finishes."""
    print(f"\nReceived signal {signum}, shutting down...")
    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.finish(exit_code=1)
    sys.exit(1)


signal.signal(signal.SIGTERM, handle_signal)
signal.signal(signal.SIGINT, handle_signal)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    epoch: int,
    use_wandb: bool = False,
    log_interval: int = 25,
    max_grad_norm: float = 1.0,
    autocast_dtype: Optional[torch.dtype] = None,
) -> tuple[float, float, float, float, int]:
    """
    Train for one epoch.

    Returns:
        (average_loss, accuracy, avg_grad_norm, avg_batch_time, global_step)
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    total_grad_norm = 0.0
    total_batch_time = 0.0

    use_amp = autocast_dtype is not None

    for batch_idx, (audio, labels) in enumerate(loader):
        batch_start = time.time()
        audio, labels = (
            audio.to(device, non_blocking=True),
            labels.to(device, non_blocking=True),
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=device.type, dtype=autocast_dtype, enabled=use_amp
        ):
            logits = model(audio)
            loss = criterion(logits, labels)

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        total_grad_norm += grad_norm.item()

        batch_time = time.time() - batch_start
        total_batch_time += batch_time
        total_loss += loss.item()
        predicted = logits.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        if batch_idx % log_interval == 0:
            print(f"  Batch {batch_idx}/{len(loader)}, Loss: {loss.item():.4f}")
            global_step = epoch * len(loader) + batch_idx
            if use_wandb:
                wandb.log(
                    {"train/loss": loss.item(), "train/grad_norm": grad_norm.item()},
                    step=global_step,
                )

    global_step = epoch * len(loader) + len(loader) - 1
    avg_loss = total_loss / len(loader)
    accuracy = correct / total
    avg_grad_norm = total_grad_norm / len(loader)
    avg_batch_time = total_batch_time / len(loader)
    return avg_loss, accuracy, avg_grad_norm, avg_batch_time, global_step


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    autocast_dtype: Optional[torch.dtype] = None,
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
    use_amp = autocast_dtype is not None

    for audio, labels in loader:
        audio, labels = (
            audio.to(device, non_blocking=True),
            labels.to(device, non_blocking=True),
        )

        with torch.amp.autocast(
            device_type=device.type, dtype=autocast_dtype, enabled=use_amp
        ):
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
    max_grad_norm: float = 1.0,
    # Audio settings
    target_length: int = 16000,  # 1 second
    # Hardware
    device: Optional[str] = None,
    num_workers: int = 4,
    dtype: str = "fp32",  # fp32, fp16, bf16
    compile: bool = False,  # Use torch.compile
    # Model variant
    causal: bool = False,  # Use causal attention for streaming
    download: bool = False,  # Download dataset if needed
    # Logging
    log_interval: int = 25,
    # Find your wandb API key at: https://wandb.ai/authorize
    use_wandb: bool = True,
    wandb_project: str = "spellbinding",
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

    # Parse dtype for autocast
    dtype_map = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
    autocast_dtype = dtype_map.get(dtype)
    if dtype != "fp32":
        print(f"Using mixed precision: {dtype}")

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    # Initialize wandb
    if use_wandb and WANDB_AVAILABLE:
        os.environ["WANDB_HEARTBEAT_SECONDS"] = "60"
        wandb.init(
            entity="spellbinding",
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
                "max_grad_norm": max_grad_norm,
                "target_length": target_length,
                "device": str(device),
                "dtype": dtype,
                "compile": compile,
                "causal": causal,
                "num_classes": len(ALL_COMMANDS),
            },
        )
    elif use_wandb and not WANDB_AVAILABLE:
        print("Warning: wandb not installed, logging disabled")
        use_wandb = False

    # Create datasets
    print(f"Loading datasets ({len(ALL_COMMANDS)} classes)...", flush=True)
    try:
        train_dataset = SpeechCommandsDataset(
            root=data_dir,
            subset="training",
            target_length=target_length,
            download=download,
        )
        print(f"  Train dataset loaded: {len(train_dataset)} samples", flush=True)
        val_dataset = SpeechCommandsDataset(
            root=data_dir,
            subset="validation",
            target_length=target_length,
            download=download,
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
        causal=causal,
    ).to(device)
    print(f"Model parameters: {model.get_num_params():,}")

    # Optionally compile the model
    if compile:
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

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

    try:
        for epoch in range(num_epochs):
            start_time = time.time()
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_loss, train_acc, avg_grad_norm, avg_batch_time, global_step = (
                train_one_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    scheduler,
                    device,
                    epoch,
                    use_wandb,
                    log_interval,
                    max_grad_norm,
                    autocast_dtype=autocast_dtype,
                )
            )

            # Evaluate
            val_loss, val_acc = evaluate(
                model, val_loader, criterion, device, autocast_dtype=autocast_dtype
            )

            # Step scheduler
            scheduler.step()

            # Log
            elapsed = time.time() - start_time
            current_lr = scheduler.get_last_lr()[0]
            print(f"  Time: {elapsed:.1f}s, Batch: {avg_batch_time * 1000:.1f}ms")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2%}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}")
            print(f"  LR: {current_lr:.2e}, Grad Norm: {avg_grad_norm:.4f}")

            # Log to wandb (epoch metrics at current global_step)
            if use_wandb:
                wandb.log(
                    {
                        "train/epoch_loss": train_loss,
                        "train/epoch_acc": train_acc,
                        "train/lr": current_lr,
                        "train/batch_time_ms": avg_batch_time * 1000,
                        "val/loss": val_loss,
                        "val/accuracy": val_acc,
                    },
                    step=global_step,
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
    finally:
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
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Max gradient norm for clipping",
    )

    # Hardware
    parser.add_argument(
        "--device", type=str, default=None, help="Device (cuda/mps/cpu)"
    )
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument(
        "--dtype",
        type=str,
        default="fp32",
        choices=["fp32", "fp16", "bf16"],
        help="Training dtype (fp32, fp16, bf16)",
    )
    parser.add_argument(
        "--compile", action="store_true", help="Use torch.compile for faster training"
    )
    parser.add_argument(
        "--causal", action="store_true", help="Use causal attention for streaming"
    )
    parser.add_argument(
        "--download", action="store_true", help="Download dataset if needed"
    )

    # Logging
    parser.add_argument(
        "--log-interval", type=int, default=25, help="Batch logging interval"
    )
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
        max_grad_norm=args.max_grad_norm,
        device=args.device,
        num_workers=args.num_workers,
        dtype=args.dtype,
        compile=args.compile,
        causal=args.causal,
        download=args.download,
        log_interval=args.log_interval,
        use_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
    )


if __name__ == "__main__":
    main()
