# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Spellbinding is a streaming voice recognition system for spell casting (voice-actuated key bindings). The project trains a Conformer-based neural network to recognize spoken commands and trigger keyboard actions.

## Common Commands

```bash
# Install dependencies (uses uv for package management)
uv sync

# Train Conformer model on SpeechCommands dataset (digits)
uv run python -m train.train

# Training with custom settings
uv run python -m train.train --epochs 50 --batch-size 32 --lr 1e-4 --no-wandb

# Run training on Vast.ai GPU cloud via SkyPilot
source .env  # loads WANDB_API_KEY
sky launch scripts/train-conformer.yaml --env-file .env

# Test individual components
uv run python model/conformer/frontend.py      # Test audio frontend
uv run python model/conformer/model.py         # Test full model
uv run python train/dataset.py                 # Test dataset loading
```

## Architecture

### Model (`model/conformer/`)
The Conformer architecture processes raw audio through these stages:

```
Raw Audio (batch, samples)
    ↓ AudioFrontend (frontend.py)
    MelSpectrogram → Log → Conv2D×2 (4x downsample) → Linear
    ↓
Features (batch, ~100, d_model)
    ↓ N × ConformerBlock (layers/)
    FeedForward → MultiHeadSelfAttention → ConvolutionModule → FeedForward
    ↓
Encoded (batch, ~100, d_model)
    ↓ Mean pooling + Classifier (model.py)
Logits (batch, num_classes)
```

- `frontend.py`: Converts raw 16kHz audio to subsampled feature vectors
- `model.py`: `ConformerEncoder` (base) and `ConformerForClassification` (with classifier head)
- `layers/`: Individual Conformer components (attention, convolution, feedforward, block)

### Training (`train/`)
- `dataset.py`: Wrapper around torchaudio's SPEECHCOMMANDS dataset, currently configured for digit recognition (0-9)
- `train.py`: Training loop with wandb logging, gradient clipping, cosine LR schedule

### Legacy Prototype (`alex/`)
The `alex/` folder contains an earlier sklearn-based prototype:
- Uses RandomForest instead of neural networks
- Has real-time spell casting with sounddevice and pyautogui
- Not actively used but shows intended end-user flow

## Environment Setup

Required environment variables in `.env`:
- `WANDB_API_KEY`: For training metrics logging (get from https://wandb.ai/authorize)
- `VAST_API_KEY`: For GPU cloud provisioning via scripts/vast.py

## Cloud Training

The project uses SkyPilot with Vast.ai for GPU training:
- `scripts/train-conformer.yaml`: SkyPilot task definition
- `scripts/vast.py`: Interactive CLI for renting/managing Vast.ai instances
- `.skyignore`: Excludes .venv, .git, alex/, scripts/ from cloud sync

## Key Dependencies

- PyTorch + torchaudio (model and audio processing)
- wandb (experiment tracking)
- skypilot[vast] (cloud training orchestration)
