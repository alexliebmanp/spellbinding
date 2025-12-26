"""
Conformer: Convolution-augmented Transformer for Audio

A from-scratch implementation for learning purposes.

Usage:
    from model.conformer import ConformerEncoder, ConformerForClassification

    model = ConformerForClassification(num_classes=10)
    audio = torch.randn(1, 64000)  # 4 seconds at 16kHz
    logits = model(audio)
"""

from .model import ConformerEncoder, ConformerForClassification
from .frontend import AudioFrontend
from .layers import (
    FeedForwardModule,
    ConvolutionModule,
    MultiHeadSelfAttention,
    ConformerBlock,
)

__all__ = [
    "ConformerEncoder",
    "ConformerForClassification",
    "AudioFrontend",
    "FeedForwardModule",
    "ConvolutionModule",
    "MultiHeadSelfAttention",
    "ConformerBlock",
]
