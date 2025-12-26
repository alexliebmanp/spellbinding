"""
Conformer: Convolution-augmented Transformer for Audio Classification

A from-scratch implementation for learning purposes.

Usage:
    from models.conformer import SpellConformer

    model = SpellConformer(num_classes=10)
    audio = torch.randn(1, 64000)  # 4 seconds at 16kHz
    logits = model(audio)
"""

from .model import SpellConformer
from .frontend import AudioFrontend
from .dataset import SpeechCommandsDataset, DIGIT_CLASSES
from .layers import (
    FeedForwardModule,
    ConvolutionModule,
    MultiHeadSelfAttention,
    ConformerBlock,
)

__all__ = [
    "SpellConformer",
    "AudioFrontend",
    "SpeechCommandsDataset",
    "DIGIT_CLASSES",
    "FeedForwardModule",
    "ConvolutionModule",
    "MultiHeadSelfAttention",
    "ConformerBlock",
]
