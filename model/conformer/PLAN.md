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
   - [2.6 Causal Convolution (for Streaming)](#26-causal-convolution-for-streaming)
5. [Part 3: Multi-Head Self-Attention](#part-3-multi-head-self-attention)
   - [3.9 KV Caching (for Efficient Inference)](#39-kv-caching-for-efficient-inference)
6. [Part 4: Conformer Block](#part-4-conformer-block)
7. [Part 5: Audio Frontend](#part-5-audio-frontend)
8. [Part 6: Full Model & Training](#part-6-full-model-and-training)
9. [Part 7: Distributed Training (FSDP/DDP)](#part-7-distributed-training-fsdpddp)
10. [Part 8: FP8 Training with Blockwise Scaling](#part-8-fp8-training-with-blockwise-scaling)
11. [Did You Know? Why Deep Networks Work](#did-you-know-why-deep-networks-work)
12. [Appendix: PyTorch Concepts Reference](#appendix-pytorch-concepts)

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

### 2.6 Causal Convolution (for Streaming)

For real-time/streaming inference, you need **causal convolution** — the model can only see past and present frames, not future frames.

#### The Problem with Symmetric Padding

Standard "same" padding is symmetric:
```python
padding = (kernel_size - 1) // 2  # e.g., 15 for kernel_size=31

# Input: [a, b, c, d, e]
# Padded: [0...15 zeros, a, b, c, d, e, 0...15 zeros]
#
# When computing output at position 'c':
# The kernel sees: [..., a, b, c, d, e, ...]
#                              ↑
#                      'c' sees future frames 'd' and 'e'!
```

This is fine for offline processing but breaks real-time inference.

#### The Solution: Left-Only Padding

```python
# Causal: pad only on the left
causal_padding = kernel_size - 1  # e.g., 30 for kernel_size=31

# Input: [a, b, c, d, e]
# Padded: [0...30 zeros, a, b, c, d, e]  (no right padding)
#
# When computing output at position 'c':
# The kernel sees: [...zeros..., a, b, c]
#                                      ↑
#                      'c' only sees past/present ✓
```

#### Implementation

`nn.Conv1d` only accepts integer padding (symmetric), so use manual padding:

```python
import torch.nn.functional as F

class ConvolutionModule(nn.Module):
    def __init__(self, d_model, kernel_size=31, dropout=0.1, causal=False):
        super().__init__()
        self.causal = causal

        if causal:
            # Causal: pad left only, no padding in conv
            self.causal_padding = kernel_size - 1
            conv_padding = 0
        else:
            # Non-causal: symmetric padding
            self.causal_padding = 0
            conv_padding = (kernel_size - 1) // 2

        self.depthwise_conv = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size,
            padding=conv_padding,
            groups=d_model,
        )

    def forward(self, x):
        # ... earlier layers ...

        x = x.transpose(1, 2)  # [B, T, C] → [B, C, T]

        if self.causal:
            # Pad left only: F.pad takes (left, right) for last dim
            x = F.pad(x, (self.causal_padding, 0))

        x = self.depthwise_conv(x)
        x = x.transpose(1, 2)  # [B, C, T] → [B, T, C]

        # ... rest of layers ...
```

#### Visual Comparison

```
kernel_size=3, input=[a, b, c, d, e]

Non-causal (symmetric padding):
  Padded: [0, a, b, c, d, e, 0]
  output[2] (position c) sees: [b, c, d]  ← sees future 'd'!

Causal (left-only padding):
  Padded: [0, 0, a, b, c, d, e]
  output[2] (position c) sees: [a, b, c]  ← only past/present ✓
```

#### When to Use Causal Convolution

| Use Case | Causal? |
|----------|---------|
| Offline transcription | No — seeing future is fine |
| Real-time voice assistant | Yes — can't wait for future audio |
| Training | Usually no — faster convergence |
| Streaming inference | Yes — required |

**Note**: Many systems train non-causally (faster, better accuracy) but use a causal variant for inference. You may need to retrain or fine-tune when switching.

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

### 3.8 Extra Credit: Rotary Position Embeddings (RoPE)

The Conformer paper uses **learnable relative positional encoding**, but modern LLMs (LLaMA, GPT-NeoX, Mistral) use a more elegant approach: **Rotary Position Embeddings (RoPE)**.

#### Why RoPE?

| Approach | Pros | Cons |
|----------|------|------|
| **Absolute positional** | Simple | Fixed sequence length, doesn't generalize |
| **Relative (learnable)** | Flexible length | Extra parameters, complex indexing |
| **RoPE** | No extra params, infinite extrapolation | Slightly more complex math |

RoPE encodes position by **rotating** the query and key vectors. The angle of rotation depends on position.

#### The Core Idea

Instead of adding position information, RoPE **rotates** each pair of dimensions:

```
Position 0:  [x0, x1] stays at angle 0
Position 1:  [x0, x1] rotated by θ
Position 2:  [x0, x1] rotated by 2θ
...

When Q at position m attends to K at position n:
The rotation difference (m-n)θ naturally encodes relative position!
```

```
        y
        ↑
        │    • position 2 (rotated 2θ)
        │   ╱
        │  • position 1 (rotated θ)
        │ ╱
        •──────────→ x
    position 0
```

#### Mathematical Intuition

For a 2D vector, rotation by angle θ:
```
[cos(θ)  -sin(θ)] [x]   [x·cos(θ) - y·sin(θ)]
[sin(θ)   cos(θ)] [y] = [x·sin(θ) + y·cos(θ)]
```

RoPE applies this to pairs of dimensions in Q and K:
```python
# For dimension pair (i, i+1) at position m:
θ_i = 10000^(-2i/d_model)  # Frequency for this dimension pair
angle = m * θ_i

q_rotated[i]   = q[i] * cos(angle) - q[i+1] * sin(angle)
q_rotated[i+1] = q[i] * sin(angle) + q[i+1] * cos(angle)
```

**Why this works for relative position:**
```
Q_m · K_n = (Q rotated by mθ) · (K rotated by nθ)
          = Q · K · rotation_by((m-n)θ)
          ↑ content     ↑ relative position!
```

The dot product naturally decomposes into content similarity plus relative position encoding!

#### RoPE Implementation

```python
"""
conformer/layers/rope.py

Rotary Position Embeddings (RoPE) - used by LLaMA, Mistral, etc.
"""

import torch
import torch.nn as nn
import math


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embeddings (RoPE).

    Instead of adding position info, rotates Q and K vectors.
    The rotation angle depends on position, encoding relative position
    through the dot product.

    Args:
        d_model: Model dimension (must be divisible by num_heads)
        num_heads: Number of attention heads
        max_len: Maximum sequence length (for precomputing sin/cos)
        base: Base for the frequency computation (default: 10000)
    """

    def __init__(self, d_model: int, num_heads: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Compute rotation frequencies for each dimension pair
        # θ_i = base^(-2i/head_dim) for i = 0, 1, ..., head_dim/2 - 1
        inv_freq = 1.0 / (base ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        self.register_buffer("inv_freq", inv_freq)

        # Precompute sin and cos for all positions up to max_len
        self._precompute_sin_cos(max_len)

    def _precompute_sin_cos(self, max_len: int):
        """Precompute sin and cos tables for efficiency."""
        positions = torch.arange(max_len).float()

        # Outer product: positions × frequencies
        # Shape: (max_len, head_dim/2)
        angles = torch.outer(positions, self.inv_freq)

        # Duplicate for pairs: (max_len, head_dim)
        angles = torch.cat([angles, angles], dim=-1)

        # Register as buffers (will move to GPU with model)
        self.register_buffer("cos_cached", angles.cos())
        self.register_buffer("sin_cached", angles.sin())

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0):
        """
        Apply rotary embeddings to query and key.

        Args:
            q: Query tensor of shape (batch, num_heads, seq_len, head_dim)
            k: Key tensor of shape (batch, num_heads, seq_len, head_dim)
            offset: Position offset (for KV caching during inference)

        Returns:
            Rotated (q, k) tensors with same shapes
        """
        seq_len = q.shape[2]

        # Get sin/cos for this sequence length
        cos = self.cos_cached[offset:offset + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[offset:offset + seq_len].unsqueeze(0).unsqueeze(0)

        # Apply rotation
        q_rotated = self._apply_rotation(q, cos, sin)
        k_rotated = self._apply_rotation(k, cos, sin)

        return q_rotated, k_rotated

    def _apply_rotation(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """
        Apply rotation to tensor x.

        For each pair of dimensions (x_i, x_{i+1}):
        x_i'     = x_i * cos - x_{i+1} * sin
        x_{i+1}' = x_i * sin + x_{i+1} * cos
        """
        # Split into first half and second half of dimensions
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]

        # Rotate (note: this is a simplified version)
        # Full rotation interleaves dimensions, this groups them
        cos = cos[..., :x1.shape[-1]]
        sin = sin[..., :x1.shape[-1]]

        rotated = torch.cat([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], dim=-1)

        return rotated


class MultiHeadSelfAttentionWithRoPE(nn.Module):
    """
    Multi-Head Self-Attention using RoPE instead of learned positional encoding.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1, max_len: int = 2048):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.layer_norm = nn.LayerNorm(d_model)

        # Q, K, V projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # RoPE - no learnable position parameters!
        self.rope = RotaryPositionalEmbedding(d_model, num_heads, max_len)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        Args:
            x: Input of shape (batch, seq_len, d_model)
            mask: Optional mask of shape (batch, seq_len)

        Returns:
            Output of shape (batch, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # Pre-norm
        x = self.layer_norm(x)

        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape to (batch, num_heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to Q and K (not V!)
        q, k = self.rope(q, k)

        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
            attn_scores = attn_scores.masked_fill(mask, float('-inf'))

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)

        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # Output projection
        output = self.out_proj(attn_output)
        output = self.dropout(output)

        return output


# Test RoPE
if __name__ == "__main__":
    batch_size, seq_len, d_model, num_heads = 2, 100, 256, 4

    attn = MultiHeadSelfAttentionWithRoPE(d_model, num_heads)
    x = torch.randn(batch_size, seq_len, d_model)

    output = attn(x)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {output.shape}")

    # Check that different positions get different rotations
    rope = RotaryPositionalEmbedding(d_model, num_heads)
    q = torch.randn(1, num_heads, 10, d_model // num_heads)
    k = q.clone()

    q_rot, k_rot = rope(q, k)

    # Position 0 and position 5 should have different rotations
    print(f"Q[0] vs Q_rotated[0] diff: {(q[0,:,0,:] - q_rot[0,:,0,:]).abs().mean():.4f}")
    print(f"Rotation changes with position: ✓" if (q_rot[0,:,0,:] != q_rot[0,:,5,:]).any() else "✗")

    print("\n✅ RoPE test passed!")
```

#### RoPE vs Learnable Relative Position

| Feature | Learnable Relative | RoPE |
|---------|-------------------|------|
| Extra parameters | O(max_len × d_model) | Zero |
| Length generalization | Limited | Excellent (theoretically infinite) |
| Computation | Index + add | Sin/cos rotation |
| Popularity | Older models | LLaMA, Mistral, GPT-NeoX |

**For the Conformer**: The original paper uses learnable relative position, but you could swap in RoPE as an experiment. For audio (fixed ~4 second clips), the difference may be minimal, but RoPE is worth learning for modern architectures.

#### Key Insights

1. **RoPE encodes position through rotation**, not addition
2. **Relative position emerges naturally** from the dot product of rotated vectors
3. **No learned parameters** for position - the rotation is deterministic
4. **Better extrapolation** to longer sequences than learned positions
5. **Only applied to Q and K**, not V (values don't need position info)

### 3.9 KV Caching (for Efficient Inference)

During autoregressive generation (or streaming inference), you process tokens one at a time. Without caching, you'd recompute attention over the entire sequence for each new token — O(n²) per step, O(n³) total.

**KV caching** stores the Key and Value projections from previous steps, so you only compute Q, K, V for the new token.

#### The Problem: Redundant Computation

```
Step 1: Process token [A]
  Q₁, K₁, V₁ = project([A])
  Attention: Q₁ attends to K₁, V₁

Step 2: Process tokens [A, B]
  Q₂, K₂, V₂ = project([A, B])     ← Recomputing A!
  Attention: Q₂ attends to K₂, V₂

Step 3: Process tokens [A, B, C]
  Q₃, K₃, V₃ = project([A, B, C])  ← Recomputing A and B!
  Attention: Q₃ attends to K₃, V₃
```

#### The Solution: Cache K and V

```
Step 1: Process token [A]
  Q₁, K₁, V₁ = project([A])
  cache_k = [K₁], cache_v = [V₁]
  Attention: Q₁ attends to cache_k, cache_v

Step 2: Process only new token [B]
  Q₂, K₂, V₂ = project([B])        ← Only compute for B!
  cache_k = [K₁, K₂], cache_v = [V₁, V₂]
  Attention: Q₂ attends to cache_k, cache_v

Step 3: Process only new token [C]
  Q₃, K₃, V₃ = project([C])        ← Only compute for C!
  cache_k = [K₁, K₂, K₃], cache_v = [V₁, V₂, V₃]
  Attention: Q₃ attends to cache_k, cache_v
```

#### Implementation

```python
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, kv_cache=None, use_cache=False):
        """
        Args:
            x: Input tensor [B, T, D] (full sequence) or [B, 1, D] (single token)
            kv_cache: Tuple of (cached_k, cached_v) or None
            use_cache: Whether to return updated cache

        Returns:
            output: Attention output [B, T, D]
            new_cache: Updated (k, v) cache if use_cache=True, else None
        """
        B, T, D = x.shape

        # Project Q, K, V for current input
        q = self.q_proj(x)  # [B, T, D]
        k = self.k_proj(x)  # [B, T, D]
        v = self.v_proj(x)  # [B, T, D]

        # Reshape to [B, num_heads, T, head_dim]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Concatenate with cache if provided
        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            k = torch.cat([cached_k, k], dim=2)  # [B, H, T_cached + T, head_dim]
            v = torch.cat([cached_v, v], dim=2)

        # Prepare new cache
        new_cache = (k, v) if use_cache else None

        # Standard attention
        # Q: [B, H, T_new, head_dim]
        # K: [B, H, T_total, head_dim]
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, T_new, T_total]
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # V: [B, H, T_total, head_dim]
        attn_output = torch.matmul(attn_weights, v)  # [B, H, T_new, head_dim]

        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)
        output = self.out_proj(attn_output)

        return output, new_cache
```

#### Usage Pattern

```python
# First pass: process prompt
output, kv_cache = attn(prompt, kv_cache=None, use_cache=True)

# Subsequent passes: process one token at a time
for _ in range(max_new_tokens):
    output, kv_cache = attn(new_token, kv_cache=kv_cache, use_cache=True)
    new_token = sample_next_token(output)
```

#### Memory vs Speed Tradeoff

| | Without Cache | With Cache |
|--|--------------|------------|
| Computation per step | O(n²) | O(n) |
| Total computation | O(n³) | O(n²) |
| Memory | O(1) | O(n) per layer |

For a model with L layers and sequence length n:
- **Memory cost**: L × n × d_model × 2 (for K and V)
- **Speedup**: ~n× faster for generation

#### For Conformer/Audio

KV caching is less common for audio models doing classification (process whole clip at once), but essential for:
- **Streaming ASR**: Process audio chunks incrementally
- **Real-time transcription**: Can't wait for full utterance
- **Audio generation**: Predict next audio frame autoregressively

#### Key Points

1. **Only cache K and V** — Q is always computed fresh (it's for the current token)
2. **Cache grows with sequence** — Memory increases linearly
3. **Must handle positional encoding** — RoPE works naturally; absolute positions need offset tracking
4. **Causal attention required** — Caching assumes you're only attending to past tokens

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

## Part 8: FP8 Training with Blockwise Scaling

**FP8 (8-bit floating point)** training is a cutting-edge technique that can speed up training by 2x while using half the memory, with minimal accuracy loss. This is especially useful on NVIDIA H100 GPUs which have dedicated FP8 tensor cores.

### 8.1 Why FP8?

```
Precision Comparison:
┌────────────┬─────────┬───────────────┬─────────────────┐
│ Format     │ Bits    │ Range         │ Use Case        │
├────────────┼─────────┼───────────────┼─────────────────┤
│ FP32       │ 32      │ ±3.4×10³⁸     │ Master weights  │
│ FP16/BF16  │ 16      │ ±65504/±3×10³⁸│ Mixed precision │
│ FP8 (E4M3) │ 8       │ ±448          │ Forward pass    │
│ FP8 (E5M2) │ 8       │ ±57344        │ Gradients       │
└────────────┴─────────┴───────────────┴─────────────────┘

E4M3 = 4 exponent bits, 3 mantissa bits (more precision, less range)
E5M2 = 5 exponent bits, 2 mantissa bits (more range, less precision)
```

**The problem with FP8**: The dynamic range is tiny! Values outside the range clip to zero or infinity.

**The solution**: **Blockwise scaling** - scale different parts of the tensor separately.

### 8.2 Blockwise Scaling Explained

Instead of one scale for the whole tensor, divide it into blocks and scale each block:

```
Without blockwise scaling:
    Tensor: [0.001, 0.002, 100, 200]
    Single scale = 200/448 ≈ 0.446
    Scaled: [0.002, 0.004, 224, 448]
    Problem: Small values become ~0 after quantization!

With blockwise scaling (block_size=2):
    Block 1: [0.001, 0.002]  scale1 = 0.002/448 ≈ 0.0000045
    Block 2: [100, 200]      scale2 = 200/448 ≈ 0.446
    Each block uses its own scale → preserves precision everywhere!
```

### 8.3 Implementation with PyTorch + TransformerEngine

NVIDIA's **TransformerEngine** library provides optimized FP8 layers:

```python
"""
conformer/train_fp8.py

FP8 training with blockwise scaling using TransformerEngine.

Requirements:
    pip install transformer-engine[pytorch]

Only works on:
    - NVIDIA H100 (Hopper architecture)
    - NVIDIA Ada Lovelace (RTX 40xx series, limited support)
"""

import torch
import torch.nn as nn

# TransformerEngine provides FP8-optimized layers
try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format, DelayedScaling
    FP8_AVAILABLE = True
except ImportError:
    FP8_AVAILABLE = False
    print("TransformerEngine not available. Install with: pip install transformer-engine[pytorch]")


class FP8FeedForwardModule(nn.Module):
    """
    FeedForward module using FP8 Linear layers.

    TransformerEngine's Linear automatically handles:
    - FP8 quantization with per-tensor or blockwise scaling
    - Scale factor computation and history
    - Gradient scaling for backward pass
    """

    def __init__(self, d_model: int, expansion_factor: int = 4, dropout: float = 0.1):
        super().__init__()
        d_ff = d_model * expansion_factor

        if FP8_AVAILABLE:
            # TransformerEngine's LayerNormLinear fuses LayerNorm + Linear
            # and automatically handles FP8 scaling
            self.linear1 = te.Linear(d_model, d_ff, bias=True)
            self.linear2 = te.Linear(d_ff, d_model, bias=True)
        else:
            # Fallback to standard PyTorch
            self.linear1 = nn.Linear(d_model, d_ff)
            self.linear2 = nn.Linear(d_ff, d_model)

        self.layer_norm = nn.LayerNorm(d_model)
        self.activation = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


def get_fp8_recipe(block_scaling: bool = True):
    """
    Create an FP8 recipe with optional blockwise scaling.

    Args:
        block_scaling: If True, use blockwise scaling for better precision
                      If False, use per-tensor scaling (faster but less precise)
    """
    if not FP8_AVAILABLE:
        return None

    return DelayedScaling(
        fp8_format=Format.HYBRID,  # E4M3 for forward, E5M2 for backward
        amax_history_len=1024,     # How many steps to track for scale computation
        amax_compute_algo="max",   # Use max of recent values for scaling
        # Blockwise scaling is controlled by the layer itself in TransformerEngine
    )


def train_with_fp8(model, train_loader, optimizer, criterion, device, num_epochs=100):
    """
    Training loop with FP8.

    The key is wrapping the forward pass in te.fp8_autocast() context.
    """
    if not FP8_AVAILABLE:
        print("FP8 not available, falling back to standard training")
        # Fall back to standard training
        return train_standard(model, train_loader, optimizer, criterion, device, num_epochs)

    fp8_recipe = get_fp8_recipe(block_scaling=True)

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0

        for audio, labels in train_loader:
            audio, labels = audio.to(device), labels.to(device)

            optimizer.zero_grad()

            # FP8 autocast context - this is where the magic happens
            # All supported operations inside this context use FP8
            with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
                logits = model(audio)
                loss = criterion(logits, labels)

            # Backward pass (gradients computed in FP8 E5M2)
            loss.backward()

            # Optimizer step (weights updated in FP32)
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}: loss = {total_loss / len(train_loader):.4f}")


# =============================================================================
# Manual FP8 Implementation (Educational - shows what TransformerEngine does)
# =============================================================================

def quantize_to_fp8_blockwise(tensor: torch.Tensor, block_size: int = 128):
    """
    Quantize a tensor to FP8 with blockwise scaling.

    This is a simplified educational implementation.
    TransformerEngine does this more efficiently in CUDA kernels.

    Args:
        tensor: Input tensor to quantize
        block_size: Number of elements per scaling block

    Returns:
        quantized: FP8 quantized values (stored as int8)
        scales: Per-block scale factors
        block_shape: Shape information for dequantization
    """
    original_shape = tensor.shape

    # Flatten and pad to multiple of block_size
    flat = tensor.flatten()
    padded_len = ((len(flat) + block_size - 1) // block_size) * block_size
    padded = torch.zeros(padded_len, dtype=tensor.dtype, device=tensor.device)
    padded[:len(flat)] = flat

    # Reshape into blocks
    blocks = padded.view(-1, block_size)  # (num_blocks, block_size)

    # Compute per-block scales
    # FP8 E4M3 max value is 448
    FP8_MAX = 448.0
    amax = blocks.abs().max(dim=1, keepdim=True).values.clamp(min=1e-12)
    scales = amax / FP8_MAX

    # Scale and quantize
    scaled = blocks / scales
    quantized = scaled.round().clamp(-FP8_MAX, FP8_MAX).to(torch.int8)

    return quantized, scales, original_shape


def dequantize_from_fp8_blockwise(quantized, scales, original_shape, block_size=128):
    """
    Dequantize FP8 values back to float.
    """
    # Dequantize blocks
    dequantized = quantized.float() * scales

    # Flatten and trim to original size
    flat = dequantized.flatten()[:original_shape.numel()]

    return flat.view(original_shape)


# Example usage
if __name__ == "__main__":
    # Test blockwise quantization
    x = torch.randn(256, 256) * 100  # Large values
    x[0, 0] = 0.001  # Mix in small values

    quantized, scales, shape = quantize_to_fp8_blockwise(x, block_size=128)
    reconstructed = dequantize_from_fp8_blockwise(quantized, scales, shape)

    error = (x - reconstructed).abs().mean()
    print(f"Mean absolute error: {error:.6f}")
    print(f"Relative error: {error / x.abs().mean():.4%}")
```

### 8.4 When to Use FP8

| Scenario | Recommendation |
|----------|----------------|
| H100 GPU, large batch sizes | ✅ Use FP8 - significant speedup |
| Training very deep models | ✅ Use FP8 - memory savings allow larger batches |
| Fine-tuning, small datasets | ⚠️ Maybe - speedup might not offset setup complexity |
| RTX 40xx consumer GPU | ⚠️ Limited support, test carefully |
| Older GPUs (A100, V100) | ❌ No FP8 support, use BF16/FP16 instead |
| Our small Conformer | ⚠️ Probably overkill, but good for learning |

### 8.5 Key Takeaways

1. **FP8 = 2x speed, 0.5x memory** (on supported hardware)
2. **Blockwise scaling** prevents small values from being crushed to zero
3. **Use TransformerEngine** for production - it handles the complexity
4. **Master weights stay in FP32** - only compute is in FP8
5. **E4M3 for forward, E5M2 for backward** - different precision needs

---

## Did You Know? Why Deep Networks Work

A linear transformation (like Conv1d or Linear) could theoretically scramble your data into unrecognizable noise. So why do deep networks preserve structure and learn meaningful representations?

### The Secret: Residual Connections

Every module in the Conformer adds its output to the input:

```python
# This is the key pattern:
x = x + module(x)
    │       │
    │       └── "What to change" (can be zero!)
    │
    └── "Keep the original"
```

**This single design choice enables:**

1. **Identity shortcut**: If the module outputs zeros, input passes through unchanged
2. **Gradient highway**: Gradients flow directly through the addition (no vanishing!)
3. **Incremental learning**: Each layer learns *refinements*, not full reconstructions
4. **Depth without degradation**: 100+ layers work because each layer only tweaks

### Other Inductive Biases That Preserve Structure

| Mechanism | What It Does |
|-----------|--------------|
| **Residual connections** | Module learns delta, not full reconstruction |
| **Small initialization** | Weights start near zero → near-identity transform |
| **Depthwise conv** | Channels processed separately (no cross-channel scramble) |
| **LayerNorm** | Keeps activations in a consistent range |
| **Weight decay** | Penalizes large weights that could distort wildly |
| **Dropout** | Forces redundant representations (robust to scrambling) |

### Historical Note

Before ResNet (2015), training networks deeper than ~20 layers was nearly impossible - they would either fail to learn or perform worse than shallower networks. The skip connection changed everything:

```
Pre-ResNet:   input → [layer] → [layer] → ... → output
              (gradients vanish, deep = worse)

ResNet:       input ────────────────────────────────┐
                ↓                                   │
              [layer] → [layer] → ... ──────────────┼──→ output
                                                    │
              (gradients flow through skip, deep = better)
```

This is why you see `x = x + ...` everywhere in modern architectures. It's not just a trick - it's fundamental to why deep learning works at all.

---

## Dataset Roadmap

Progress from simple to complex datasets:

| Stage | Dataset | Task | Size | Why |
|-------|---------|------|------|-----|
| 1 | SpeechCommands | Classification (10-35 classes) | ~2GB | Quick iteration, torchaudio built-in |
| 2 | Spell Dataset | Classification (16 classes) | ~100MB | Your actual goal |
| 3 | LibriSpeech | ASR (transcription) | 100-960 hrs | What Conformer paper used |

### Downloading for SkyPilot / Cloud Training

```bash
# SpeechCommands - download locally, sync to bucket
python -c "import torchaudio; torchaudio.datasets.SPEECHCOMMANDS('./data', download=True)"
aws s3 sync ./data s3://your-bucket/datasets/

# In sky.yaml:
file_mounts:
  /data: s3://your-bucket/datasets/
```

Data is stored as `.wav` files in class folders (not parquet).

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
├── train_fsdp.py           # Part 7 (optional, for large models)
└── train_fp8.py            # Part 8 (optional, H100 only)
```

## Running the Project

```bash
# After implementing all parts:

# Train
python -m conformer.train data/alex_spells_combined_audio.pkl

# The model will be saved to models/conformer/best_model.pt
```

Good luck! Start with Part 1 (FeedForwardModule) and build up from there.
