"""
Conformer layer modules.

Each module is a building block of the Conformer architecture:
- FeedForwardModule: Expansion/compression with Swish activation
- ConvolutionModule: Depthwise separable convolution with GLU gating
- MultiHeadSelfAttention: Attention with relative positional encoding
- ConformerBlock: Combines all modules in "Macaron" sandwich pattern
"""

from .feedforward import FeedForwardModule
from .convolution import ConvolutionModule
from .attention import MultiHeadSelfAttention, RelativePositionalEncoding
from .conformer_block import ConformerBlock

__all__ = [
    'FeedForwardModule',
    'ConvolutionModule',
    'MultiHeadSelfAttention',
    'RelativePositionalEncoding',
    'ConformerBlock',
]
