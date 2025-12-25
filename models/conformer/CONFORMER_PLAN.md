# Assignment: Building a Conformer from Scratch

## Overview

In this assignment, you will implement a **Conformer** (Convolution-augmented Transformer) for audio classification. The Conformer architecture, introduced by Google in 2020, achieves state-of-the-art results on speech recognition by combining the strengths of two powerful ideas:

1. **Transformers** - excellent at capturing global, long-range dependencies ("the word at the end of this sentence relates to the word at the beginning")
2. **Convolutional Neural Networks** - excellent at capturing local patterns efficiently ("this specific sequence of sounds is a 'sh' phoneme")

By the end of this assignment, you will have built a working speech classifier that can recognize 16 different spell names from audio.

---

## Table of Contents

1. [Getting Started](#getting-started)
2. [Background: Why Conformer?](#part-0-background)
3. [Part 1: Feed-Forward Module](#part-1-feed-forward-module)
4. [Part 2: Convolution Module](#part-2-convolution-module)
5. [Part 3: Multi-Head Self-Attention](#part-3-multi-head-self-attention)
6. [Part 4: Conformer Block](#part-4-conformer-block)
7. [Part 5: Audio Frontend](#part-5-audio-frontend)
8. [Part 6: Full Model & Training](#part-6-full-model-and-training)
9. [Part 7: Distributed Training (FSDP/DDP)](#part-7-distributed-training-fsdpddp)
10. [Appendix: PyTorch Concepts Reference](#appendix-pytorch-concepts)

---

## Getting Started

### Step-by-Step Implementation Order

Build the Conformer **bottom-up**, testing each piece before moving on:

```
Step 1: FeedForwardModule     ← START HERE (simplest)
   ↓
Step 2: ConvolutionModule     ← Learn Conv1d, GLU, depthwise conv
   ↓
Step 3: MultiHeadAttention    ← The hardest part - take your time
   ↓
Step 4: ConformerBlock        ← Just wiring modules together
   ↓
Step 5: AudioFrontend         ← Spectrograms and subsampling
   ↓
Step 6: Full Model + Training ← Put it all together
```

### What You'll Learn at Each Step

| Step | Module | Key Concepts You'll Learn |
|------|--------|---------------------------|
| **1** | FeedForwardModule | `nn.Linear`, `nn.LayerNorm`, residual connections, why we expand then compress |
| **2** | ConvolutionModule | `nn.Conv1d`, tensor shape manipulation (transpose), depthwise separable convolution, GLU gating |
| **3** | MultiHeadAttention | Matrix multiplication for attention, Q/K/V projections, multi-head reshape/split, positional encoding |
| **4** | ConformerBlock | Module composition, the "Macaron" architecture pattern |
| **5** | AudioFrontend | Mel spectrograms, log compression, strided convolution for downsampling |
| **6** | Full Model | End-to-end training, DataLoader, loss functions, optimization |

### How to Work Through Each Part

For **each module**, follow this pattern:

```
1. READ the conceptual explanation first
   └── Understand WHAT the module does and WHY

2. SKETCH the architecture on paper
   └── Draw the data flow: input shape → each layer → output shape

3. IMPLEMENT the __init__ method
   └── Create all the nn.Module layers you need

4. IMPLEMENT the forward method
   └── Wire the layers together, watch your tensor shapes!

5. TEST with the provided test function
   └── Verify shapes match and gradients flow

6. DEBUG if needed
   └── Print shapes at each step: print(f"After X: {x.shape}")
```

### Your First File

Create `conformer/layers/feedforward.py` and start with this skeleton:

```python
"""
Part 1: Feed-Forward Module

Key concepts to learn:
- nn.LayerNorm: normalizes features to stabilize training
- nn.Linear: the basic building block (matrix multiply + bias)
- nn.SiLU (Swish): smooth activation function
- nn.Dropout: regularization to prevent overfitting
- Residual connections: help gradients flow in deep networks
"""

import torch
import torch.nn as nn


class FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, expansion_factor: int = 4, dropout: float = 0.1):
        super().__init__()
        # TODO: Your implementation here
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Your implementation here
        pass


# Quick test - run this file directly to test
if __name__ == "__main__":
    # Test shapes
    batch, time, d_model = 2, 100, 256
    ffn = FeedForwardModule(d_model)
    x = torch.randn(batch, time, d_model)
    out = ffn(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {out.shape}")
    assert out.shape == x.shape, "Shape mismatch!"
    print("✓ FeedForwardModule works!")
```

Run your test:
```bash
python conformer/layers/feedforward.py
```

### Debugging Tips

**Shape errors are the #1 problem.** Always know:
- What shape goes IN to each layer
- What shape comes OUT of each layer

```python
# Add these prints liberally while debugging:
print(f"After layer_norm: {x.shape}")
print(f"After linear1: {x.shape}")
# etc.
```

**Common shape issues:**
- `Conv1d` expects `(batch, channels, time)` but you have `(batch, time, channels)` → use `.transpose(1, 2)`
- `view()` fails → add `.contiguous()` first
- Dimension mismatch → check your `d_model`, `d_ff`, `num_heads` math

---

## Part 0: Background

### 0.1 The Problem with Pure Transformers for Audio

Transformers revolutionized NLP with their self-attention mechanism. However, when applied to audio:

- **Computational cost**: Self-attention is O(n²) where n is sequence length. Audio sequences are LONG (4 seconds at 16kHz = 64,000 samples).
- **Local patterns matter**: Speech has strong local structure (phonemes, syllables). Pure attention treats all positions equally, missing this inductive bias.

### 0.2 The Problem with Pure CNNs for Audio

CNNs are great at local patterns, but:

- **Limited receptive field**: Even deep CNNs struggle to capture dependencies across an entire utterance.
- **No explicit global reasoning**: The model can't easily learn "this ending sound should match the beginning."

### 0.3 The Conformer Solution

The Conformer interleaves attention and convolution in each block:

```
┌─────────────────────────────────────┐
│         Conformer Block             │
├─────────────────────────────────────┤
│  Feed-Forward (half-step)           │  ← Process features
│  ↓                                  │
│  Multi-Head Self-Attention          │  ← Global context
│  ↓                                  │
│  Convolution Module                 │  ← Local patterns
│  ↓                                  │
│  Feed-Forward (half-step)           │  ← Process features
│  ↓                                  │
│  Layer Normalization                │  ← Stabilize
└─────────────────────────────────────┘
```

This design lets the model:
1. First gather global context (attention)
2. Then refine with local patterns (convolution)
3. With feed-forward processing before and after

---

## Part 1: Feed-Forward Module

**File to create**: `conformer/layers/feedforward.py`

### Key Concepts You'll Learn

| Concept | What It Is | Why It Matters |
|---------|------------|----------------|
| `nn.LayerNorm` | Normalizes each sample's features to mean=0, std=1 | Stabilizes training, prevents exploding/vanishing activations |
| `nn.Linear` | Matrix multiplication: `y = xW + b` | The fundamental learnable transformation |
| `nn.SiLU` (Swish) | Smooth activation: `x * sigmoid(x)` | Better gradient flow than ReLU |
| `nn.Dropout` | Randomly zeros values during training | Prevents overfitting |
| Residual connection | `output = input + f(input)` | Lets gradients flow directly through deep networks |
| Expand-compress pattern | Go wide (256→1024) then narrow (1024→256) | More capacity in hidden layer, forces useful representations |

### 1.1 Conceptual Overview

The Feed-Forward Module is the simplest component. Its job is to process each position's features independently through a small neural network. Think of it as giving each time step its own "thinking" capacity.

**Architecture**:
```
Input (batch, time, d_model)
    ↓
LayerNorm
    ↓
Linear: d_model → 4*d_model  (expand)
    ↓
Swish activation
    ↓
Dropout
    ↓
Linear: 4*d_model → d_model  (compress back)
    ↓
Dropout
    ↓
Output (batch, time, d_model)
```

### 1.2 Understanding Each Component

#### LayerNorm: What and Why?

**What it does**: Normalizes features across the feature dimension (not batch dimension).

```python
# For input of shape (batch, time, features):
mean = x.mean(dim=-1, keepdim=True)      # Mean across features
std = x.std(dim=-1, keepdim=True)        # Std across features
x_normalized = (x - mean) / (std + eps)  # Normalize
output = gamma * x_normalized + beta      # Learnable scale and shift
```

**Why we use it**:
- Stabilizes training by keeping activations in a reasonable range
- Each position is normalized independently (good for variable-length sequences)
- "Pre-norm" (before the main computation) works better than "post-norm" for deep networks

**PyTorch**: `nn.LayerNorm(d_model)`

#### Linear Layers: The Expand-Compress Pattern

**What it does**: First linear layer expands dimensions 4x, second compresses back.

```python
# Expansion: d_model=256 → 1024
expanded = self.linear1(x)  # More dimensions = more expressivity

# Compression: 1024 → 256
compressed = self.linear2(activated)  # Back to original size
```

**Why 4x expansion?**
- More parameters in the "hidden" layer lets the network learn complex transformations
- The 4x factor is empirically found to work well (from original Transformer paper)
- Compression forces the network to learn a useful representation

**PyTorch**: `nn.Linear(d_model, 4 * d_model)` and `nn.Linear(4 * d_model, d_model)`

#### Swish Activation: Why Not ReLU?

**What it does**: `swish(x) = x * sigmoid(x)`

```python
# ReLU: Hard cutoff at 0
relu = max(0, x)

# Swish: Smooth, allows small negative values
swish = x * torch.sigmoid(x)
```

**Visual intuition**:
```
        ReLU                    Swish
    ▲                       ▲
    │    /                  │      ╱
    │   /                   │    ╱
────┼──/────►           ────┼─╱──────►
    │                       │╲
    │                       │  (small dip below 0)
```

**Why Swish over ReLU?**
- Swish is smooth (better gradients)
- The small negative region helps with gradient flow
- Empirically performs ~0.2% better on speech tasks

**PyTorch**: `nn.SiLU()` (SiLU = Sigmoid Linear Unit = Swish)

#### Dropout: Preventing Overfitting

**What it does**: Randomly zeros out features during training.

```python
# During training: randomly zero out 10% of values, scale others up
# During inference: do nothing (just pass through)
```

**Why we use it**:
- Prevents the network from relying too heavily on specific features
- Acts as regularization (prevents overfitting)
- 0.1 (10%) is standard for Transformers

**PyTorch**: `nn.Dropout(0.1)`

### 1.3 The Half-Step Residual Connection

The Conformer uses a special "half-step" residual:

```python
# Standard residual (Transformer):
output = x + FFN(x)

# Half-step residual (Conformer):
output = x + 0.5 * FFN(x)
```

**Why half-step?**
- The Conformer has TWO feed-forward modules per block (before and after attention/conv)
- Using 0.5 weight means: `x + 0.5*FFN1(x) + 0.5*FFN2(x) ≈ x + FFN(x)`
- This "Macaron-net" structure empirically outperforms a single FFN

### 1.4 Implementation Template

```python
"""
conformer/layers/feedforward.py

Feed-Forward Module for Conformer.
"""

import torch
import torch.nn as nn


class FeedForwardModule(nn.Module):
    """
    Feed-Forward module with expansion, Swish activation, and compression.

    Uses pre-layer normalization and half-step residual connection.

    Args:
        d_model: Model dimension (input and output size)
        expansion_factor: How much to expand in hidden layer (default: 4)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        d_model: int,
        expansion_factor: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        d_ff = d_model * expansion_factor  # Hidden dimension

        # TODO: Initialize the layers
        # 1. Layer normalization
        # 2. First linear layer (expand: d_model -> d_ff)
        # 3. Swish activation (hint: nn.SiLU)
        # 4. First dropout
        # 5. Second linear layer (compress: d_ff -> d_model)
        # 6. Second dropout

        self.layer_norm = ...
        self.linear1 = ...
        self.activation = ...
        self.dropout1 = ...
        self.linear2 = ...
        self.dropout2 = ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with half-step residual.

        Args:
            x: Input tensor of shape (batch, time, d_model)

        Returns:
            Output tensor of shape (batch, time, d_model)
            Note: Caller should apply half-step residual: x + 0.5 * FFN(x)
        """
        # TODO: Implement forward pass
        # The module should return JUST the processed output (without residual)
        # The residual connection with 0.5 scaling is applied by the caller

        # Step 1: Layer normalization
        # Step 2: First linear (expand)
        # Step 3: Activation
        # Step 4: Dropout
        # Step 5: Second linear (compress)
        # Step 6: Dropout

        return output
```

### 1.5 Testing Your Implementation

```python
def test_feedforward():
    """Test FeedForwardModule shapes and residual."""
    batch_size, seq_len, d_model = 2, 100, 256

    ffn = FeedForwardModule(d_model=d_model)
    x = torch.randn(batch_size, seq_len, d_model)

    # Test forward pass
    output = ffn(x)
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"

    # Test with half-step residual (as used in Conformer)
    residual_output = x + 0.5 * output
    assert residual_output.shape == x.shape

    print("✓ FeedForwardModule test passed!")

# Run: test_feedforward()
```

---

## Part 2: Convolution Module

**File to create**: `conformer/layers/convolution.py`

### Key Concepts You'll Learn

| Concept | What It Is | Why It Matters |
|---------|------------|----------------|
| `nn.Conv1d` | Slides a kernel across the time dimension | Captures local patterns (phonemes, syllables) |
| Tensor transpose | `.transpose(1, 2)` swaps dimensions | Conv1d needs `(batch, channels, time)` but we have `(batch, time, channels)` |
| Pointwise conv | Conv with kernel_size=1 | Mixes channels without looking at neighbors (like Linear) |
| Depthwise conv | `groups=d_model` means each channel processed separately | Parameter efficient: O(d×k) vs O(d²×k) |
| GLU (Gated Linear Unit) | `a * sigmoid(b)` where input is split into a,b | Learned gating: network decides what to pass through |
| `nn.BatchNorm1d` | Normalizes across batch dimension | Standard after convolution, slight regularization |

### 2.1 Conceptual Overview

The Convolution Module captures local patterns in the audio. While attention looks at the entire sequence, convolution focuses on nearby time steps—perfect for phonemes, syllables, and other local acoustic patterns.

**Architecture**:
```
Input (batch, time, d_model)
    ↓
LayerNorm
    ↓
Pointwise Conv: d_model → 2*d_model
    ↓
GLU (Gated Linear Unit): 2*d_model → d_model
    ↓
Depthwise Conv: d_model → d_model (kernel=31)
    ↓
BatchNorm
    ↓
Swish
    ↓
Pointwise Conv: d_model → d_model
    ↓
Dropout
    ↓
Output (batch, time, d_model)
```

### 2.2 Understanding Each Component

#### Pointwise Convolution (1x1 Conv)

**What it does**: Mixes information across channels (features) at each position.

```python
# Pointwise conv = Conv1d with kernel_size=1
# Equivalent to a Linear layer applied at each time step
pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
```

**Why we use it**:
- Efficiently changes the number of channels
- Mixes feature information without looking at neighboring time steps
- Used for expansion (d → 2d) and projection (d → d)

**PyTorch note**: Conv1d expects shape `(batch, channels, time)`, but our data is `(batch, time, channels)`. You'll need to transpose:
```python
x = x.transpose(1, 2)  # (batch, time, channels) → (batch, channels, time)
x = self.pointwise_conv(x)
x = x.transpose(1, 2)  # Back to (batch, time, channels)
```

#### GLU (Gated Linear Unit)

**What it does**: Splits channels in half, uses one half to "gate" (control) the other.

```python
# Input has 2*d_model channels
a, b = x.chunk(2, dim=-1)  # Split into two halves, each with d_model channels
output = a * torch.sigmoid(b)  # Element-wise gating
```

**Visual intuition**:
```
Input (2*d_model channels)
    ↓
┌───────┬───────┐
│   a   │   b   │  Split in half
└───┬───┴───┬───┘
    │       │
    │   sigmoid(b)  →  gate values (0 to 1)
    │       │
    └───×───┘  Element-wise multiply
        ↓
Output (d_model channels)
```

**Why GLU over just Swish?**
- The network learns WHICH features to pass through
- More expressive than fixed activation functions
- Empirically helps with gradient flow in deep networks

**PyTorch**: `nn.GLU(dim=-1)` (splits and gates along last dimension)

#### Depthwise Convolution

**What it does**: Applies a separate 1D convolution to EACH channel independently.

```python
# Regular conv: mixes all input channels for each output channel
# Depthwise conv: each channel is convolved separately (no mixing)

depthwise = nn.Conv1d(
    in_channels=d_model,
    out_channels=d_model,
    kernel_size=31,
    padding=15,         # Same padding: output length = input length
    groups=d_model,     # THIS makes it depthwise (one group per channel)
)
```

**Why depthwise?**
- Much more parameter-efficient: O(d × k) instead of O(d² × k)
- Captures temporal patterns within each feature channel
- The surrounding pointwise convs handle cross-channel mixing

**Kernel size = 31: Why?**
- At 10ms per frame (after spectrogram), kernel=31 covers ~300ms
- This is enough to capture syllable-level patterns
- Empirically optimal in the Conformer paper

#### BatchNorm vs LayerNorm

**What it does**: Normalizes across the BATCH dimension (different from LayerNorm).

```python
# LayerNorm: normalize across features for each position
# BatchNorm: normalize across batch for each feature/channel

batch_norm = nn.BatchNorm1d(d_model)
```

**Why BatchNorm here (but LayerNorm elsewhere)?**
- After convolution, BatchNorm is conventional and works well
- Provides slight regularization effect
- The Conformer paper found this combination worked best

**PyTorch note**: BatchNorm1d expects `(batch, channels, time)`, so transpose is needed.

### 2.3 Padding for Same Output Length

When using convolution, you need "same" padding to keep the output length equal to input:

```python
# For kernel_size=31:
# padding = (kernel_size - 1) // 2 = 15
# This ensures: output_length = input_length

conv = nn.Conv1d(..., kernel_size=31, padding=15)
```

### 2.4 Implementation Template

```python
"""
conformer/layers/convolution.py

Convolution Module for Conformer with depthwise separable convolution.
"""

import torch
import torch.nn as nn


class ConvolutionModule(nn.Module):
    """
    Convolution module using depthwise separable convolution with GLU gating.

    The architecture is:
        LayerNorm → Pointwise Conv (expand) → GLU → Depthwise Conv →
        BatchNorm → Swish → Pointwise Conv (project) → Dropout

    Args:
        d_model: Model dimension
        kernel_size: Kernel size for depthwise conv (default: 31)
        dropout: Dropout probability (default: 0.1)
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()

        # Padding for "same" output length
        padding = (kernel_size - 1) // 2

        # TODO: Initialize layers
        # 1. LayerNorm (applied in channel-last format)
        # 2. Pointwise conv: d_model → 2*d_model (for GLU)
        # 3. GLU activation (reduces 2*d_model → d_model)
        # 4. Depthwise conv: kernel_size with same padding, groups=d_model
        # 5. BatchNorm1d
        # 6. Swish activation
        # 7. Pointwise conv: d_model → d_model
        # 8. Dropout

        self.layer_norm = ...
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)  # dim=1 because we'll be in (batch, channels, time) format
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size,
            padding=padding,
            groups=d_model,  # This makes it depthwise
        )
        self.batch_norm = ...
        self.activation = ...
        self.pointwise_conv2 = ...
        self.dropout = ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input of shape (batch, time, d_model)

        Returns:
            Output of shape (batch, time, d_model)
        """
        # TODO: Implement forward pass
        # Remember: Conv1d expects (batch, channels, time)
        # Our input is (batch, time, channels)

        # Step 1: Layer norm (in original format)
        # Step 2: Transpose for conv: (batch, time, d) → (batch, d, time)
        # Step 3: Pointwise conv (expand)
        # Step 4: GLU
        # Step 5: Depthwise conv
        # Step 6: BatchNorm
        # Step 7: Swish
        # Step 8: Pointwise conv (project)
        # Step 9: Transpose back: (batch, d, time) → (batch, time, d)
        # Step 10: Dropout

        return output
```

### 2.5 Testing Your Implementation

```python
def test_convolution():
    """Test ConvolutionModule shapes."""
    batch_size, seq_len, d_model = 2, 100, 256

    conv = ConvolutionModule(d_model=d_model, kernel_size=31)
    x = torch.randn(batch_size, seq_len, d_model)

    output = conv(x)
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"

    # Test that depthwise conv has correct number of groups
    assert conv.depthwise_conv.groups == d_model

    print("✓ ConvolutionModule test passed!")

# Run: test_convolution()
```

---

## Part 3: Multi-Head Self-Attention

**File to create**: `conformer/layers/attention.py`

### Key Concepts You'll Learn

| Concept | What It Is | Why It Matters |
|---------|------------|----------------|
| Q, K, V (Query, Key, Value) | Three projections of input | Q asks "what am I looking for?", K says "what do I have?", V says "what to return" |
| Scaled dot-product attention | `softmax(QK^T / sqrt(d_k)) @ V` | Core mechanism: compute relevance scores, then weighted sum |
| Multi-head | Split into H heads, each with d_model/H dims | Different heads learn different relationships |
| Tensor reshaping | `view()` and `transpose()` to split/merge heads | Essential skill for implementing attention |
| Relative positional encoding | Encode distance (j-i) not absolute position | Audio is translation-invariant: "sh" sounds same anywhere |
| Attention masking | Set scores to -inf before softmax | Prevents attending to padding or future tokens |

**This is the hardest part.** Take your time. The reshape operations for multi-head attention are tricky.

### 3.1 Conceptual Overview

Self-attention allows each position to "look at" and gather information from ALL other positions. Multi-head attention does this multiple times in parallel with different learned projections.

**Key insight**: While convolution captures local patterns, attention captures global relationships like "the ending 'mus' in 'expelliarmus' should relate to the beginning 'expelli'".

### 3.2 Self-Attention: The Core Idea

**Intuition**: For each position, compute a weighted average of all positions, where weights are based on relevance.

```python
# For each position i, attention asks:
# "How relevant is position j to understanding position i?"

# The answer is computed using Query (Q), Key (K), Value (V):
# - Query: "What am I looking for?"
# - Key: "What do I contain?"
# - Value: "What information should I pass on?"

attention_weights = softmax(Q @ K.T / sqrt(d_k))  # How much to attend
output = attention_weights @ V  # Weighted combination
```

**Visual intuition** (for sequence "hello"):
```
Query from 'o'      Keys from all positions
      ↓                    ↓
   [q_o]    ·    [k_h, k_e, k_l, k_l, k_o]  =  attention scores
                           ↓
                  [0.1, 0.1, 0.2, 0.3, 0.3]  (after softmax)
                           ↓
    output_o = 0.1*v_h + 0.1*v_e + 0.2*v_l + 0.3*v_l + 0.3*v_o
```

### 3.3 Multi-Head: Why Multiple Heads?

**Problem**: A single attention head can only capture one type of relationship.

**Solution**: Run attention multiple times with different projections, then combine.

```python
# Instead of d_model dimensional attention:
# Use num_heads heads, each with d_model/num_heads dimensions

# Example with d_model=256, num_heads=4:
# - 4 heads, each with 64 dimensions
# - Each head learns different relationships
# - Concatenate outputs → project back to 256
```

**What different heads might learn**:
- Head 1: "syllable relationships"
- Head 2: "vowel patterns"
- Head 3: "stress patterns"
- Head 4: "phoneme transitions"

### 3.4 Relative Positional Encoding

**Problem**: Standard attention has no notion of position. "Hello" and "olleH" look identical.

**Solution 1 - Absolute positional encoding** (original Transformer):
```python
# Add fixed position vectors to input
x = x + positional_embedding[position]
```

**Solution 2 - Relative positional encoding** (Conformer uses this):
```python
# Add position BIAS to attention scores based on relative distance
# Position j is 3 steps after position i → add bias[3] to attention score
attention_scores = Q @ K.T + relative_position_bias
```

**Why relative is better for audio**:
- Audio patterns are translation-invariant ("sh" sounds the same whether at start or end)
- Generalizes better to different sequence lengths
- Empirically improves performance by ~1.3% on speech tasks

### 3.5 The Scaled Dot-Product

**Why divide by sqrt(d_k)?**

```python
# Without scaling:
scores = Q @ K.T  # Values can be very large if d_k is large

# With scaling:
scores = Q @ K.T / sqrt(d_k)  # Keeps values in reasonable range
```

**Intuition**: Q and K are d_k dimensional vectors. Their dot product is a sum of d_k terms. To keep the variance stable, we divide by sqrt(d_k).

### 3.6 Implementation Template

```python
"""
conformer/layers/attention.py

Multi-Head Self-Attention with Relative Positional Encoding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RelativePositionalEncoding(nn.Module):
    """
    Learnable relative positional encoding.

    Instead of absolute positions, we encode the DISTANCE between positions.
    Position i attending to position j uses bias based on (j - i).

    Args:
        d_model: Model dimension
        max_len: Maximum sequence length to support
    """

    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()

        # We need embeddings for relative positions from -(max_len-1) to +(max_len-1)
        # Total: 2*max_len - 1 possible relative positions
        self.max_len = max_len

        # TODO: Create learnable embedding table
        # Shape: (2 * max_len - 1, d_model)
        self.pe = nn.Embedding(2 * max_len - 1, d_model)

    def forward(self, length: int) -> torch.Tensor:
        """
        Generate relative position embeddings for a given sequence length.

        Args:
            length: Sequence length

        Returns:
            Relative position embeddings of shape (length, length, d_model)
        """
        # TODO: Implement relative position computation
        # For each pair (i, j), we want embedding for relative position (j - i)

        # Create position indices
        positions = torch.arange(length, device=self.pe.weight.device)

        # Compute relative positions: (length, length) matrix where [i,j] = j - i
        relative_positions = positions.unsqueeze(0) - positions.unsqueeze(1)

        # Shift to positive indices: j - i + (max_len - 1)
        # This maps range [-(max_len-1), max_len-1] to [0, 2*max_len-2]
        relative_positions = relative_positions + self.max_len - 1

        # Clamp to valid range (in case length > max_len)
        relative_positions = relative_positions.clamp(0, 2 * self.max_len - 2)

        # Look up embeddings
        return self.pe(relative_positions)


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention with relative positional encoding.

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        dropout: Dropout probability
        max_len: Maximum sequence length for positional encoding
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        max_len: int = 1000,
    ):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head
        self.scale = math.sqrt(self.d_k)

        # TODO: Initialize layers
        # 1. Layer normalization
        # 2. Q, K, V projection layers (each: d_model → d_model)
        # 3. Output projection (d_model → d_model)
        # 4. Relative positional encoding
        # 5. Dropout

        self.layer_norm = ...
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = ...
        self.v_proj = ...
        self.out_proj = ...
        self.pos_encoding = RelativePositionalEncoding(d_model // num_heads, max_len)
        self.dropout = ...

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input of shape (batch, time, d_model)
            mask: Optional attention mask (batch, time) where True = masked

        Returns:
            Output of shape (batch, time, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # TODO: Implement multi-head self-attention

        # Step 1: Layer normalization
        x_norm = self.layer_norm(x)

        # Step 2: Project to Q, K, V
        # Shape: (batch, time, d_model)
        Q = self.q_proj(x_norm)
        K = self.k_proj(x_norm)
        V = self.v_proj(x_norm)

        # Step 3: Reshape for multi-head: (batch, time, d_model) → (batch, heads, time, d_k)
        # Hint: Use view and transpose
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = ...
        V = ...

        # Step 4: Compute attention scores
        # scores = Q @ K^T / sqrt(d_k)
        # Shape: (batch, heads, time, time)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        # Step 5: Add relative positional bias
        # Get position encodings: (time, time, d_k)
        pos_bias = self.pos_encoding(seq_len)
        # Reshape Q for position-aware attention: (batch, heads, time, d_k)
        # Compute position bias contribution and add to scores
        # This is a simplified version - full implementation would use pos_bias more carefully

        # Step 6: Apply mask if provided
        if mask is not None:
            # mask shape: (batch, time) → (batch, 1, 1, time)
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask, float('-inf'))

        # Step 7: Softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Step 8: Apply attention to values
        # (batch, heads, time, time) @ (batch, heads, time, d_k) → (batch, heads, time, d_k)
        attn_output = torch.matmul(attn_weights, V)

        # Step 9: Reshape back: (batch, heads, time, d_k) → (batch, time, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Step 10: Output projection + dropout
        output = self.dropout(self.out_proj(attn_output))

        return output
```

### 3.7 Testing Your Implementation

```python
def test_attention():
    """Test MultiHeadSelfAttention."""
    batch_size, seq_len, d_model = 2, 100, 256
    num_heads = 4

    attn = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    output = attn(x)
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"

    # Test with mask
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    mask[:, 50:] = True  # Mask second half
    output_masked = attn(x, mask=mask)
    assert output_masked.shape == x.shape

    print("✓ MultiHeadSelfAttention test passed!")

# Run: test_attention()
```

---

## Part 4: Conformer Block

**File to create**: `conformer/layers/conformer_block.py`

### Key Concepts You'll Learn

| Concept | What It Is | Why It Matters |
|---------|------------|----------------|
| Module composition | Combining smaller modules into larger ones | How complex architectures are built |
| Macaron structure | FFN → Attention → Conv → FFN (half-step) | Empirically better than standard Transformer order |
| Half-step residual | `x + 0.5 * FFN(x)` | Two half-steps = one full step, better gradient flow |
| Processing order | Attention THEN Convolution | Global context first, then local refinement |

**This part is easy!** You're just wiring together the modules you already built.

### 4.1 Conceptual Overview

The Conformer Block combines all the modules you've built into a single unit. The key innovation is the "Macaron" structure: two half-step feed-forward modules sandwiching attention and convolution.

### 4.2 The Macaron Structure

```python
# Standard Transformer block:
x = x + Attention(x)
x = x + FFN(x)

# Conformer block (Macaron structure):
x = x + 0.5 * FFN(x)      # First half-step
x = x + Attention(x)       # Global context
x = x + Conv(x)            # Local patterns
x = x + 0.5 * FFN(x)       # Second half-step
x = LayerNorm(x)           # Final normalization
```

**Why this order?**
1. **FFN first**: Pre-process features before attention
2. **Attention before Conv**: First gather global context, then refine locally
3. **FFN last**: Post-process the combined representation
4. **Half-step FFNs**: Equivalent contribution to a single full FFN

**Why attention before convolution?**
- Attention provides global context
- Convolution then refines with local patterns informed by that global context
- The paper tested both orders; attention-first won

### 4.3 Implementation Template

```python
"""
conformer/layers/conformer_block.py

Conformer Block combining FFN, Attention, and Convolution.
"""

import torch
import torch.nn as nn

from .feedforward import FeedForwardModule
from .attention import MultiHeadSelfAttention
from .convolution import ConvolutionModule


class ConformerBlock(nn.Module):
    """
    Single Conformer block with Macaron structure.

    Architecture:
        x = x + 0.5 * FFN(x)
        x = x + MHSA(x)
        x = x + Conv(x)
        x = x + 0.5 * FFN(x)
        x = LayerNorm(x)

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        conv_kernel_size: Kernel size for convolution module
        ffn_expansion_factor: Expansion factor for feed-forward
        dropout: Dropout probability
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 4,
        conv_kernel_size: int = 31,
        ffn_expansion_factor: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        # TODO: Initialize all four modules
        # Two FFN modules (they can share architecture but have separate weights)
        self.ffn1 = FeedForwardModule(d_model, ffn_expansion_factor, dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_expansion_factor, dropout)

        # Attention module
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)

        # Convolution module
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)

        # Final layer norm
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass with Macaron structure.

        Args:
            x: Input of shape (batch, time, d_model)
            mask: Optional attention mask

        Returns:
            Output of shape (batch, time, d_model)
        """
        # TODO: Implement the Macaron structure

        # Step 1: First FFN with HALF residual
        x = x + 0.5 * self.ffn1(x)

        # Step 2: Multi-head self-attention with FULL residual
        x = x + self.attention(x, mask)

        # Step 3: Convolution with FULL residual
        x = x + self.conv(x)

        # Step 4: Second FFN with HALF residual
        x = x + 0.5 * self.ffn2(x)

        # Step 5: Final layer normalization
        x = self.layer_norm(x)

        return x
```

### 4.4 Testing Your Implementation

```python
def test_conformer_block():
    """Test ConformerBlock."""
    batch_size, seq_len, d_model = 2, 100, 256

    block = ConformerBlock(d_model=d_model, num_heads=4)
    x = torch.randn(batch_size, seq_len, d_model)

    output = block(x)
    assert output.shape == x.shape, f"Expected {x.shape}, got {output.shape}"

    # Test gradient flow
    loss = output.sum()
    loss.backward()

    # Check all parameters have gradients
    for name, param in block.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"

    print("✓ ConformerBlock test passed!")

# Run: test_conformer_block()
```

---

## Part 5: Audio Frontend

**File to create**: `conformer/frontend.py`

### Key Concepts You'll Learn

| Concept | What It Is | Why It Matters |
|---------|------------|----------------|
| Mel spectrogram | Time-frequency representation with perceptual scaling | Standard input for speech models, matches human hearing |
| Log compression | `log(x + epsilon)` | Compresses huge dynamic range of audio power |
| `nn.Conv2d` with stride | Convolution that skips positions | Reduces sequence length efficiently (400 → 100 frames) |
| `torchaudio` transforms | Library for audio processing | Handles FFT, mel filterbanks for you |
| Feature projection | Linear layer to match model dimension | Bridge between audio features and Conformer |

### 5.1 Conceptual Overview

The Audio Frontend converts raw audio waveforms into a sequence of feature vectors suitable for the Conformer. This involves:

1. **Mel Spectrogram**: Convert waveform to time-frequency representation
2. **Log compression**: Apply log to compress dynamic range
3. **Subsampling**: Reduce sequence length for efficiency

### 5.2 Mel Spectrogram: What and Why?

**What it does**: Converts audio waveform to a 2D representation showing frequency content over time.

```
Raw audio: [0.1, -0.2, 0.15, ...]  (64000 samples for 4 seconds)
                    ↓
Mel spectrogram: (80 mel bins, ~400 time frames)
                    ↓
Each column shows frequency content at that moment
```

**Why "Mel" scale?**
- Human hearing is logarithmic: we perceive equal ratios as equal differences
- Mel scale mimics this: more resolution at low frequencies where we hear better
- 80 mel bins is standard for speech

**PyTorch/torchaudio**:
```python
import torchaudio.transforms as T

mel_transform = T.MelSpectrogram(
    sample_rate=16000,
    n_fft=400,           # Window size (~25ms)
    hop_length=160,      # Step size (~10ms)
    n_mels=80,           # Number of mel bins
)
```

### 5.3 Log Compression

**Why log?**
- Audio power varies over many orders of magnitude
- Log compresses this range, making patterns more visible to the network
- Standard practice in all speech systems

```python
log_mel = torch.log(mel_spectrogram + 1e-9)  # Add small epsilon to avoid log(0)
```

### 5.4 Subsampling: Reducing Sequence Length

**Problem**: 4 seconds of audio at 10ms frame rate = 400 frames. That's a lot for attention (O(n²)).

**Solution**: Use strided convolutions to reduce length by 4x.

```python
# Two conv layers with stride=2 each → total 4x reduction
# 400 frames → 100 frames

class ConvSubsampling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # Conv2D because mel spectrogram is 2D (freq × time)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1)
        # After 2 stride-2 convs: freq and time both reduced by 4x
        # Output: (batch, 32, freq/4, time/4)
```

### 5.5 Implementation Template

```python
"""
conformer/frontend.py

Audio Frontend: converts raw waveform to Conformer-ready features.
"""

import torch
import torch.nn as nn

# You can use torchaudio or implement with torch
try:
    import torchaudio.transforms as T
    HAS_TORCHAUDIO = True
except ImportError:
    HAS_TORCHAUDIO = False


class AudioFrontend(nn.Module):
    """
    Audio frontend that converts waveform to subsampled features.

    Pipeline:
        Waveform → Mel Spectrogram → Log → Conv Subsampling → Linear Projection

    Args:
        d_model: Output dimension
        sample_rate: Audio sample rate (default: 16000)
        n_mels: Number of mel bins (default: 80)
        n_fft: FFT window size (default: 400, ~25ms at 16kHz)
        hop_length: FFT hop size (default: 160, ~10ms at 16kHz)
    """

    def __init__(
        self,
        d_model: int,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_mels = n_mels

        # TODO: Initialize mel spectrogram transform
        if HAS_TORCHAUDIO:
            self.mel_transform = T.MelSpectrogram(
                sample_rate=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
            )
        else:
            # Fallback: you'd need to implement manually or use librosa
            raise ImportError("torchaudio required for MelSpectrogram")

        # TODO: Conv subsampling (2 layers, each with stride 2)
        # Input: (batch, 1, n_mels, time)
        # After conv1: (batch, 32, n_mels/2, time/2)
        # After conv2: (batch, 32, n_mels/4, time/4)
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1)
        self.activation = nn.ReLU()

        # TODO: Linear projection to d_model
        # After subsampling, we have 32 * (n_mels // 4) features per time step
        # Need to project to d_model
        subsampled_freq = n_mels // 4
        self.linear = nn.Linear(32 * subsampled_freq, d_model)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Convert waveform to Conformer features.

        Args:
            waveform: Raw audio of shape (batch, samples)

        Returns:
            Features of shape (batch, time // 4, d_model)
        """
        # TODO: Implement the frontend pipeline

        # Step 1: Compute mel spectrogram
        # Shape: (batch, n_mels, time)
        mel = self.mel_transform(waveform)

        # Step 2: Log compression
        log_mel = torch.log(mel + 1e-9)

        # Step 3: Add channel dimension for Conv2d
        # Shape: (batch, 1, n_mels, time)
        x = log_mel.unsqueeze(1)

        # Step 4: Conv subsampling
        x = self.activation(self.conv1(x))  # (batch, 32, n_mels/2, time/2)
        x = self.activation(self.conv2(x))  # (batch, 32, n_mels/4, time/4)

        # Step 5: Reshape for linear projection
        batch, channels, freq, time = x.shape
        # (batch, 32, freq, time) → (batch, time, 32 * freq)
        x = x.permute(0, 3, 1, 2).contiguous()  # (batch, time, 32, freq)
        x = x.view(batch, time, channels * freq)  # (batch, time, 32 * freq)

        # Step 6: Linear projection to d_model
        x = self.linear(x)  # (batch, time, d_model)

        return x
```

### 5.6 Testing Your Implementation

```python
def test_frontend():
    """Test AudioFrontend."""
    batch_size = 2
    num_samples = 64000  # 4 seconds at 16kHz
    d_model = 256

    frontend = AudioFrontend(d_model=d_model)
    waveform = torch.randn(batch_size, num_samples)

    features = frontend(waveform)

    # Check output shape
    # Original: 64000 samples → ~400 frames at 10ms → ~100 after 4x subsampling
    expected_time = num_samples // 160 // 4  # ~100
    print(f"Output shape: {features.shape}")
    assert features.shape[0] == batch_size
    assert features.shape[2] == d_model
    assert features.shape[1] > 50  # Should have reasonable number of frames

    print("✓ AudioFrontend test passed!")

# Run: test_frontend()
```

---

## Part 6: Full Model and Training

**Files to create**: `conformer/encoder.py`, `conformer/model.py`, `conformer/dataset.py`, `conformer/train.py`

### 6.1 Conformer Encoder

Stack multiple Conformer blocks:

```python
"""
conformer/encoder.py
"""

import torch
import torch.nn as nn
from .layers import ConformerBlock


class ConformerEncoder(nn.Module):
    """
    Stack of Conformer blocks.

    Args:
        d_model: Model dimension
        num_layers: Number of Conformer blocks
        num_heads: Attention heads per block
        conv_kernel_size: Convolution kernel size
        ffn_expansion_factor: FFN expansion factor
        dropout: Dropout probability
    """

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        conv_kernel_size: int = 31,
        ffn_expansion_factor: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            ConformerBlock(
                d_model=d_model,
                num_heads=num_heads,
                conv_kernel_size=conv_kernel_size,
                ffn_expansion_factor=ffn_expansion_factor,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass through all Conformer blocks.

        Args:
            x: Input of shape (batch, time, d_model)
            mask: Optional attention mask

        Returns:
            Output of shape (batch, time, d_model)
        """
        for layer in self.layers:
            x = layer(x, mask)
        return x
```

### 6.2 Full Model for Classification

```python
"""
conformer/model.py
"""

import torch
import torch.nn as nn
from .frontend import AudioFrontend
from .encoder import ConformerEncoder


class SpellConformer(nn.Module):
    """
    Complete Conformer model for spell classification.

    Pipeline:
        Waveform → Frontend → Encoder → Mean Pooling → Classifier

    Args:
        num_classes: Number of spell classes (default: 16)
        d_model: Model dimension (default: 256)
        num_layers: Number of Conformer blocks (default: 4)
        num_heads: Attention heads (default: 4)
        sample_rate: Audio sample rate (default: 16000)
    """

    def __init__(
        self,
        num_classes: int = 16,
        d_model: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        sample_rate: int = 16000,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.frontend = AudioFrontend(d_model=d_model, sample_rate=sample_rate)

        self.encoder = ConformerEncoder(
            d_model=d_model,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Classify audio waveform.

        Args:
            waveform: Raw audio of shape (batch, samples)

        Returns:
            Logits of shape (batch, num_classes)
        """
        # Frontend: waveform → features
        x = self.frontend(waveform)  # (batch, time, d_model)

        # Encoder: process features
        x = self.encoder(x)  # (batch, time, d_model)

        # Mean pooling over time
        x = x.mean(dim=1)  # (batch, d_model)

        # Classify
        logits = self.classifier(x)  # (batch, num_classes)

        return logits
```

### 6.3 Dataset

```python
"""
conformer/dataset.py
"""

import torch
from torch.utils.data import Dataset
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder


class SpellDataset(Dataset):
    """
    PyTorch Dataset for spell audio classification.

    Loads from pickle files created by the existing data collection pipeline.
    """

    def __init__(self, audio_pkl_path: str, max_length: int = 64000):
        """
        Args:
            audio_pkl_path: Path to *_audio.pkl file
            max_length: Maximum audio length in samples (default: 64000 = 4 seconds)
        """
        with open(audio_pkl_path, 'rb') as f:
            audio_list, labels = pickle.load(f)

        self.audio = audio_list
        self.max_length = max_length

        # Encode labels
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(labels)
        self.num_classes = len(self.label_encoder.classes_)

        print(f"Loaded {len(self.audio)} samples, {self.num_classes} classes")
        print(f"Classes: {list(self.label_encoder.classes_)}")

    def __len__(self):
        return len(self.audio)

    def __getitem__(self, idx):
        audio = self.audio[idx]
        label = self.labels[idx]

        # Normalize audio
        audio = audio / (np.abs(audio).max() + 1e-9)

        # Pad or trim to max_length
        if len(audio) < self.max_length:
            audio = np.pad(audio, (0, self.max_length - len(audio)))
        else:
            audio = audio[:self.max_length]

        return torch.FloatTensor(audio), torch.LongTensor([label]).squeeze()
```

### 6.4 Training Loop

```python
"""
conformer/train.py
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from .model import SpellConformer
from .dataset import SpellDataset


def train(
    data_path: str,
    save_path: str = 'models/conformer/best_model.pt',
    d_model: int = 256,
    num_layers: int = 4,
    num_heads: int = 4,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    num_epochs: int = 100,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
):
    """
    Train the SpellConformer model.
    """
    print(f"Training on {device}")

    # Load data
    dataset = SpellDataset(data_path)

    # Train/val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    # Model
    model = SpellConformer(
        num_classes=dataset.num_classes,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
    ).to(device)

    # Print parameter count
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    # Learning rate scheduler with warmup
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=num_epochs,
        steps_per_epoch=len(train_loader),
    )

    # Training loop
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        # Train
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

        # Validate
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

        # Log
        print(f"Epoch {epoch+1}/{num_epochs}: "
              f"train_loss={train_loss:.4f}, train_acc={train_acc:.2%}, "
              f"val_loss={val_loss:.4f}, val_acc={val_acc:.2%}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'label_encoder': dataset.label_encoder,
            }, save_path)
            print(f"  Saved new best model (val_acc={val_acc:.2%})")

    print(f"\nTraining complete. Best val_acc: {best_val_acc:.2%}")


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m conformer.train <data_path>")
        print("Example: python -m conformer.train data/alex_spells_combined_audio.pkl")
        sys.exit(1)

    train(sys.argv[1])
```

---

## Appendix: PyTorch Concepts Reference

### A.0 PyTorch Fundamentals

Before diving into implementation, it's important to understand two foundational concepts: **tensor shape conventions** and **why we inherit from `nn.Module`**.

#### Why Input Shape is (batch, time, d_model)

Throughout this project, you'll see tensors with shape `(batch, time, d_model)`. Let's break down each dimension:

```python
x = torch.randn(batch, time, d_model)
#                 │      │      │
#                 │      │      └── d_model: feature/embedding dimension (e.g., 256)
#                 │      └── time: sequence length (e.g., 100 frames)
#                 └── batch: number of samples processed together (e.g., 16)
```

**Why this specific order?**

1. **Batch dimension first**: Always the first dimension by PyTorch convention. Enables efficient parallelization across samples.

2. **Feature dimension last**: This is the key design choice. Both `nn.Linear` and `nn.LayerNorm` operate on the **last dimension** by default:

```python
import torch
import torch.nn as nn

# Shape: (batch=2, time=100, d_model=256)
x = torch.randn(2, 100, 256)

# Linear operates on the LAST dimension
linear = nn.Linear(256, 512)  # 256 -> 512
out = linear(x)
print(out.shape)  # (2, 100, 512) - time dimension unchanged!

# LayerNorm normalizes across the LAST dimension
layer_norm = nn.LayerNorm(256)
out = layer_norm(x)
print(out.shape)  # (2, 100, 256) - normalizes each 256-dim vector independently
```

**Why is this convenient?**

```python
# Each time step's 256-dim vector is processed independently
# This means we can process variable-length sequences easily:

x_short = torch.randn(2, 50, 256)   # 50 time steps
x_long = torch.randn(2, 200, 256)   # 200 time steps

# Same layers work on both - they only care about the last dim!
out_short = linear(x_short)   # (2, 50, 512)
out_long = linear(x_long)     # (2, 200, 512)
```

**Contrast with Conv1d (which needs a transpose):**

```python
# Conv1d expects (batch, channels, length) - channels in the MIDDLE
conv = nn.Conv1d(256, 512, kernel_size=3, padding=1)

x = torch.randn(2, 100, 256)  # (batch, time, channels)

# WRONG - will fail or give wrong results:
# out = conv(x)

# CORRECT - transpose first:
x_transposed = x.transpose(1, 2)  # (batch, channels, time) = (2, 256, 100)
out = conv(x_transposed)          # (2, 512, 100)
out = out.transpose(1, 2)         # Back to (2, 100, 512)
```

**Summary of the convention:**
```
┌─────────────────────────────────────────────────────────────────┐
│  (batch, time, d_model) - "Batch-Time-Feature" format           │
│                                                                 │
│  • Linear, LayerNorm, Dropout, Embedding all work naturally    │
│  • Conv1d requires transpose to (batch, d_model, time)          │
│  • Attention QKV projections work on last dim                  │
└─────────────────────────────────────────────────────────────────┘
```

#### Why We Inherit from nn.Module

Every neural network component in PyTorch inherits from `nn.Module`. This isn't just boilerplate - it provides critical functionality:

```python
import torch
import torch.nn as nn

class MyLayer(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()  # MUST call this!
        self.linear = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.linear(x))
```

**What `nn.Module` gives you:**

**1. Automatic Parameter Tracking**
```python
layer = MyLayer(256)

# Module automatically finds ALL parameters in the tree
for name, param in layer.named_parameters():
    print(f"{name}: {param.shape}")
# Output:
# linear.weight: torch.Size([256, 256])
# linear.bias: torch.Size([256])
# norm.weight: torch.Size([256])
# norm.bias: torch.Size([256])

# This is what optimizers use:
optimizer = torch.optim.Adam(layer.parameters(), lr=1e-4)
```

**2. Device Movement (.cuda(), .to())**
```python
layer = MyLayer(256)

# Move EVERYTHING to GPU with one call
layer = layer.cuda()
# or
layer = layer.to('cuda')
# or for Apple Silicon:
layer = layer.to('mps')

# All sub-modules and parameters are moved automatically!
# Without nn.Module, you'd have to track and move each tensor manually.
```

**3. Train/Eval Modes**
```python
layer = MyLayer(256)

# Training mode: Dropout is active, BatchNorm uses batch statistics
layer.train()

# Eval mode: Dropout disabled, BatchNorm uses running statistics
layer.eval()

# This propagates to ALL sub-modules automatically
# Critical for correct inference behavior!
```

**4. Save/Load (State Dict)**
```python
# Save model
torch.save(layer.state_dict(), 'model.pt')

# Load model
layer = MyLayer(256)
layer.load_state_dict(torch.load('model.pt'))

# state_dict() returns ALL parameters as a dictionary
# Handles nested modules, buffer registration, etc.
```

**5. Callable Syntax via forward()**
```python
layer = MyLayer(256)
x = torch.randn(2, 100, 256)

# These are equivalent:
out = layer.forward(x)  # Direct call
out = layer(x)          # Preferred - calls __call__ which calls forward

# Why use layer(x) instead of layer.forward(x)?
# __call__ also handles:
# - Registered hooks (for debugging/visualization)
# - Proper gradient handling
# - Module-level bookkeeping
```

**Complete example showing all features:**
```python
class FeedForward(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.SiLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)  # Only active in train mode!
        x = self.linear2(x)
        return x

# Usage demonstrating nn.Module features:
ffn = FeedForward(256)

# 1. Check parameters
print(f"Total params: {sum(p.numel() for p in ffn.parameters())}")

# 2. Move to GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ffn = ffn.to(device)

# 3. Training
ffn.train()
x = torch.randn(2, 100, 256, device=device)
out = ffn(x)  # Dropout is active

# 4. Evaluation
ffn.eval()
with torch.no_grad():
    out = ffn(x)  # Dropout is disabled

# 5. Save and load
torch.save(ffn.state_dict(), 'ffn.pt')
```

**Common mistakes to avoid:**
```python
class BadModule(nn.Module):
    def __init__(self):
        # MISTAKE 1: Forgetting super().__init__()
        # super().__init__()  # ALWAYS call this!

        # MISTAKE 2: Using a plain Python list for layers
        self.layers = [nn.Linear(256, 256) for _ in range(4)]
        # These won't be tracked! Use nn.ModuleList instead:
        self.layers = nn.ModuleList([nn.Linear(256, 256) for _ in range(4)])

        # MISTAKE 3: Using a plain dict for layers
        self.layers = {'a': nn.Linear(256, 256)}
        # These won't be tracked! Use nn.ModuleDict instead:
        self.layers = nn.ModuleDict({'a': nn.Linear(256, 256)})
```

### A.1 Common Layer Dimensions

| Layer | Input Shape | Output Shape | Notes |
|-------|-------------|--------------|-------|
| `nn.Linear(in, out)` | `(..., in)` | `(..., out)` | Works on last dim |
| `nn.Conv1d(in, out, k)` | `(batch, in, length)` | `(batch, out, length')` | Needs transpose |
| `nn.LayerNorm(d)` | `(..., d)` | `(..., d)` | Normalizes last dim |
| `nn.BatchNorm1d(d)` | `(batch, d, length)` | `(batch, d, length)` | Normalizes batch |

### A.2 Tensor Reshaping Operations

```python
# Transpose dimensions
x.transpose(1, 2)  # Swap dims 1 and 2

# View: reshape (must be contiguous)
x.view(batch, -1, d_model)  # -1 infers size

# Contiguous: make memory layout contiguous
x = x.contiguous()

# Permute: reorder multiple dimensions
x.permute(0, 2, 1)  # (batch, a, b) → (batch, b, a)
```

### A.3 Debugging Tips

```python
# Print shapes at each step
print(f"After layer X: {x.shape}")

# Check for NaN/Inf
assert not torch.isnan(x).any(), "NaN detected!"
assert not torch.isinf(x).any(), "Inf detected!"

# Check gradients exist
loss.backward()
for name, param in model.named_parameters():
    if param.grad is None:
        print(f"No gradient for {name}")
```

---

---

## Part 7: Distributed Training (FSDP/DDP)

When you need to train on multiple GPUs, PyTorch provides two main strategies: **Distributed Data Parallel (DDP)** and **Fully Sharded Data Parallel (FSDP)**. Understanding when to use each is crucial for efficient training.

### Key Concepts You'll Learn

| Concept | What It Is | Why It Matters |
|---------|------------|----------------|
| `world_size` | Total number of processes (usually = number of GPUs) | Determines how data and gradients are distributed |
| `rank` | Unique ID for each process (0 to world_size-1) | Each process needs to know its identity |
| `local_rank` | GPU index on the current machine (0 to num_gpus_per_node-1) | Used to assign each process to a specific GPU |
| Process Group | Communication group for collective operations | How processes coordinate gradient sync |
| DDP | Replicates model on each GPU, syncs gradients | Simple, efficient for models that fit on one GPU |
| FSDP | Shards model parameters across GPUs | For large models that don't fit on a single GPU |

### 7.1 When to Use DDP vs FSDP

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Decision Tree: DDP vs FSDP                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  Does your model fit on a single GPU with batch size > 1?                   │
│                          │                                                  │
│                    ┌─────┴─────┐                                            │
│                    │           │                                            │
│                   YES          NO                                           │
│                    │           │                                            │
│                    ▼           ▼                                            │
│              ┌─────────┐  ┌─────────┐                                       │
│              │   DDP   │  │  FSDP   │                                       │
│              └─────────┘  └─────────┘                                       │
│                                                                             │
│  DDP: Simpler, less overhead, use this first!                              │
│  FSDP: More complex, but enables training massive models                    │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

**For this Conformer project**: The model is small (~2-5M parameters depending on config), so **DDP is the right choice** if you scale to multiple GPUs. FSDP would add unnecessary complexity without memory benefits.

### 7.2 Distributed Data Parallel (DDP)

**What it does**: Replicates your entire model on each GPU. Each GPU processes a different batch, then gradients are synchronized (averaged) across all GPUs before the optimizer step.

**How it works**:
```
┌──────────────────────────────────────────────────────────────────┐
│                         DDP Training                              │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  GPU 0                    GPU 1                    GPU 2         │
│  ┌─────────────┐         ┌─────────────┐         ┌─────────────┐│
│  │ Full Model  │         │ Full Model  │         │ Full Model  ││
│  │   Copy      │         │   Copy      │         │   Copy      ││
│  └──────┬──────┘         └──────┬──────┘         └──────┬──────┘│
│         │                       │                       │        │
│         ▼                       ▼                       ▼        │
│    Batch 0                 Batch 1                 Batch 2       │
│         │                       │                       │        │
│         ▼                       ▼                       ▼        │
│    Gradients              Gradients               Gradients      │
│         │                       │                       │        │
│         └───────────────────────┼───────────────────────┘        │
│                                 │                                │
│                                 ▼                                │
│                    ┌─────────────────────┐                       │
│                    │   AllReduce: Average │                       │
│                    │      Gradients       │                       │
│                    └──────────┬──────────┘                       │
│                               │                                  │
│                               ▼                                  │
│         ┌─────────────────────┼─────────────────────┐            │
│         │                     │                     │            │
│         ▼                     ▼                     ▼            │
│    Optimizer             Optimizer             Optimizer         │
│      Step                  Step                  Step            │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

**Effective batch size**: If each GPU processes batch_size=16 and you have 4 GPUs, your effective batch size is 16 * 4 = 64.

### 7.3 DDP Code Example

```python
"""
conformer/train_ddp.py

Distributed Data Parallel training for SpellConformer.

Run with:
    # Single node, 2 GPUs
    torchrun --nproc_per_node=2 -m conformer.train_ddp data/audio.pkl

    # Multi-node (2 nodes, 4 GPUs each)
    # On node 0:
    torchrun --nproc_per_node=4 --nnodes=2 --node_rank=0 \
             --master_addr=<master_ip> --master_port=29500 \
             -m conformer.train_ddp data/audio.pkl
    # On node 1:
    torchrun --nproc_per_node=4 --nnodes=2 --node_rank=1 \
             --master_addr=<master_ip> --master_port=29500 \
             -m conformer.train_ddp data/audio.pkl
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .model import SpellConformer
from .dataset import SpellDataset


def setup_distributed():
    """Initialize the distributed environment."""
    # torchrun sets these environment variables automatically
    dist.init_process_group(backend="nccl")  # "nccl" for GPU, "gloo" for CPU

    # Get distributed info
    rank = dist.get_rank()           # Global rank (0 to world_size-1)
    world_size = dist.get_world_size()  # Total number of processes
    local_rank = int(os.environ["LOCAL_RANK"])  # GPU index on this machine

    # Set the device for this process
    torch.cuda.set_device(local_rank)

    return rank, world_size, local_rank


def cleanup_distributed():
    """Clean up distributed environment."""
    dist.destroy_process_group()


def train_ddp(data_path: str, num_epochs: int = 100):
    """
    Train with Distributed Data Parallel.
    """
    # Setup distributed
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    # Only print from rank 0
    is_main = rank == 0
    if is_main:
        print(f"Training with {world_size} GPUs")

    # Create dataset and distributed sampler
    dataset = SpellDataset(data_path)

    # DistributedSampler ensures each GPU gets different data
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,  # Total number of processes
        rank=rank,                 # This process's rank
        shuffle=True,
    )

    # DataLoader with the distributed sampler
    # NOTE: shuffle=False because sampler handles shuffling
    dataloader = DataLoader(
        dataset,
        batch_size=16,  # Per-GPU batch size
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )

    # Create model and wrap with DDP
    model = SpellConformer(num_classes=dataset.num_classes).to(device)
    model = DDP(model, device_ids=[local_rank])

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Training loop
    for epoch in range(num_epochs):
        # IMPORTANT: Set epoch for proper shuffling across epochs
        sampler.set_epoch(epoch)

        model.train()
        total_loss = 0.0

        for audio, labels in dataloader:
            audio = audio.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(audio)
            loss = criterion(logits, labels)
            loss.backward()  # Gradients are automatically synchronized by DDP
            optimizer.step()

            total_loss += loss.item()

        # Only log from main process
        if is_main:
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

            # Save checkpoint (only from rank 0)
            if (epoch + 1) % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.module.state_dict(),  # .module to unwrap DDP
                    'optimizer_state_dict': optimizer.state_dict(),
                }, f'checkpoint_epoch_{epoch+1}.pt')

    cleanup_distributed()


if __name__ == "__main__":
    import sys
    train_ddp(sys.argv[1])
```

### 7.4 Key DDP Concepts Explained

#### world_size and rank

```python
# world_size = total number of processes (usually = total GPUs)
# rank = unique identifier for each process (0 to world_size-1)

# Example: 2 nodes, each with 4 GPUs
# world_size = 8
# ranks: 0, 1, 2, 3 (node 0), 4, 5, 6, 7 (node 1)
# local_ranks: 0, 1, 2, 3 (on each node)

world_size = dist.get_world_size()  # 8
rank = dist.get_rank()              # 0-7
local_rank = int(os.environ["LOCAL_RANK"])  # 0-3 on each node
```

#### DistributedSampler

```python
# Without DistributedSampler: all GPUs process the same data (wasted work!)
# With DistributedSampler: each GPU gets a unique subset

# Dataset has 1000 samples, 4 GPUs:
# GPU 0: samples 0, 4, 8, 12, ...    (250 samples)
# GPU 1: samples 1, 5, 9, 13, ...    (250 samples)
# GPU 2: samples 2, 6, 10, 14, ...   (250 samples)
# GPU 3: samples 3, 7, 11, 15, ...   (250 samples)

sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)

# IMPORTANT: Must call set_epoch() each epoch for proper shuffling
for epoch in range(num_epochs):
    sampler.set_epoch(epoch)  # This changes the shuffle order
    for batch in dataloader:
        ...
```

#### Gradient Synchronization

```python
# DDP automatically synchronizes gradients during backward()
loss.backward()  # AllReduce happens here - gradients averaged across GPUs

# All GPUs now have the same averaged gradients
optimizer.step()  # All GPUs make the same update
```

### 7.5 Fully Sharded Data Parallel (FSDP)

**What it does**: Instead of replicating the full model on each GPU, FSDP *shards* (splits) the model parameters across GPUs. Each GPU only holds a fraction of the model.

**How it works**:
```
┌──────────────────────────────────────────────────────────────────┐
│                         FSDP Training                             │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  GPU 0                    GPU 1                    GPU 2         │
│  ┌─────────────┐         ┌─────────────┐         ┌─────────────┐│
│  │ Params 0-33%│         │Params 34-66%│         │Params 67-100││
│  │   (shard)   │         │   (shard)   │         │   (shard)   ││
│  └──────┬──────┘         └──────┬──────┘         └──────┬──────┘│
│         │                       │                       │        │
│         └───────────────────────┼───────────────────────┘        │
│                                 │                                │
│                                 ▼                                │
│                    ┌─────────────────────┐                       │
│                    │  AllGather: Collect  │                       │
│                    │   Full Parameters    │  ← Before forward    │
│                    └──────────┬──────────┘                       │
│                               │                                  │
│                               ▼                                  │
│                        Forward Pass                              │
│                               │                                  │
│                               ▼                                  │
│                    ┌─────────────────────┐                       │
│                    │  Discard non-owned   │  ← After forward     │
│                    │     parameters       │    (save memory!)    │
│                    └──────────┬──────────┘                       │
│                               │                                  │
│                               ▼                                  │
│                        Backward Pass                             │
│                        (similar gather/discard)                  │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

**Memory savings**: For a model with 10B parameters:
- DDP: Each GPU needs ~40GB (full model in fp32)
- FSDP with 8 GPUs: Each GPU needs ~5GB for parameters (40GB / 8)

### 7.6 FSDP Code Example

```python
"""
conformer/train_fsdp.py

Fully Sharded Data Parallel training.
Only use this if your model is too large to fit on a single GPU!

Run with:
    torchrun --nproc_per_node=2 -m conformer.train_fsdp data/audio.pkl
"""

import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import functools

from .model import SpellConformer
from .layers import ConformerBlock
from .dataset import SpellDataset


def setup_distributed():
    """Initialize the distributed environment."""
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return rank, world_size, local_rank


def train_fsdp(data_path: str, num_epochs: int = 100):
    """
    Train with Fully Sharded Data Parallel.
    """
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    is_main = rank == 0

    if is_main:
        print(f"Training with FSDP on {world_size} GPUs")

    # Dataset and sampler (same as DDP)
    dataset = SpellDataset(data_path)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(
        dataset, batch_size=16, sampler=sampler, num_workers=4, pin_memory=True
    )

    # Create model on CPU first, then wrap with FSDP
    # FSDP will handle moving to GPU and sharding
    model = SpellConformer(num_classes=dataset.num_classes)

    # Auto-wrap policy: tells FSDP which submodules to wrap
    # Wrap each ConformerBlock separately for better memory efficiency
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={ConformerBlock},  # Wrap each block
    )

    # Wrap model with FSDP
    model = FSDP(
        model,
        # Sharding strategy options:
        # - FULL_SHARD: Shard everything (most memory efficient)
        # - SHARD_GRAD_OP: Only shard gradients and optimizer states
        # - NO_SHARD: Like DDP (no sharding)
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=auto_wrap_policy,
        device_id=local_rank,
        # Use mixed precision for extra memory savings
        # mixed_precision=MixedPrecision(param_dtype=torch.float16),
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    for epoch in range(num_epochs):
        sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0

        for audio, labels in dataloader:
            audio = audio.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(audio)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if is_main:
            print(f"Epoch {epoch+1}, Loss: {total_loss / len(dataloader):.4f}")

    dist.destroy_process_group()


if __name__ == "__main__":
    import sys
    train_fsdp(sys.argv[1])
```

### 7.7 FSDP Sharding Strategies

```python
from torch.distributed.fsdp import ShardingStrategy

# FULL_SHARD: Maximum memory savings
# - Shards parameters, gradients, and optimizer states
# - Most communication overhead
# - Use for very large models
FSDP(model, sharding_strategy=ShardingStrategy.FULL_SHARD)

# SHARD_GRAD_OP: Medium memory savings
# - Only shards gradients and optimizer states
# - Parameters are replicated (like DDP)
# - Less communication than FULL_SHARD
FSDP(model, sharding_strategy=ShardingStrategy.SHARD_GRAD_OP)

# NO_SHARD: No memory savings
# - Equivalent to DDP
# - Useful for debugging FSDP code
FSDP(model, sharding_strategy=ShardingStrategy.NO_SHARD)
```

### 7.8 Recommendation for This Project

For the SpellConformer model in this project:

```
┌─────────────────────────────────────────────────────────────────┐
│                    RECOMMENDATION: Use DDP                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  Model size: ~2-5M parameters (depending on config)             │
│  Memory per GPU: ~50-100MB for model                           │
│  Typical GPU memory: 8-24GB                                     │
│                                                                 │
│  ✓ Model easily fits on a single GPU                           │
│  ✓ DDP is simpler to implement and debug                       │
│  ✓ DDP has less communication overhead                         │
│  ✗ FSDP adds complexity without memory benefit                  │
│                                                                 │
│  When to consider FSDP:                                         │
│  - Model > 1B parameters                                        │
│  - Model doesn't fit on a single GPU                           │
│  - You need to train with very large batch sizes                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 7.9 Quick Reference: DDP Setup Checklist

```python
# 1. Initialize process group
dist.init_process_group(backend="nccl")

# 2. Get rank info
rank = dist.get_rank()
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)

# 3. Create DistributedSampler
sampler = DistributedSampler(dataset)
dataloader = DataLoader(dataset, sampler=sampler, shuffle=False)

# 4. Wrap model with DDP
model = model.to(device)
model = DDP(model, device_ids=[local_rank])

# 5. Training loop
for epoch in range(num_epochs):
    sampler.set_epoch(epoch)  # Important for shuffling!
    for batch in dataloader:
        # Training code (gradients auto-synced in backward())
        ...

# 6. Save model (rank 0 only)
if rank == 0:
    torch.save(model.module.state_dict(), 'model.pt')  # .module unwraps DDP

# 7. Cleanup
dist.destroy_process_group()
```

### 7.10 Testing Your Distributed Setup

```python
def test_ddp_setup():
    """
    Test that distributed training is set up correctly.

    Run with: torchrun --nproc_per_node=2 test_ddp.py
    """
    import torch.distributed as dist

    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])

    print(f"Process {rank}/{world_size} on GPU {local_rank}")

    # Test AllReduce
    tensor = torch.tensor([rank], device=f"cuda:{local_rank}", dtype=torch.float32)
    dist.all_reduce(tensor)  # Sum across all processes
    expected_sum = sum(range(world_size))

    assert tensor.item() == expected_sum, f"AllReduce failed: got {tensor.item()}"
    print(f"Rank {rank}: AllReduce test passed!")

    dist.destroy_process_group()


if __name__ == "__main__":
    test_ddp_setup()
```

---

## Project Structure Summary

```
conformer/
├── __init__.py
├── layers/
│   ├── __init__.py
│   ├── feedforward.py      # Part 1
│   ├── convolution.py      # Part 2
│   ├── attention.py        # Part 3
│   └── conformer_block.py  # Part 4
├── frontend.py             # Part 5
├── encoder.py              # Part 6
├── model.py                # Part 6
├── dataset.py              # Part 6
├── train.py                # Part 6
├── train_ddp.py            # Part 7 (optional)
└── train_fsdp.py           # Part 7 (optional, for large models)
```

## Running the Project

```bash
# After implementing all parts:

# Train
python -m conformer.train data/alex_spells_combined_audio.pkl

# The model will be saved to models/conformer/best_model.pt
```

Good luck! Start with Part 1 (FeedForwardModule) and build up from there.
