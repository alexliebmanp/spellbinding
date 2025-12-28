"""
Part 3: Multi-Head Self-Attention

Key concepts to learn:
- Q, K, V projections: Three linear transformations of the input
- Scaled dot-product attention: softmax(QK^T / sqrt(d_k)) * V
- Multi-head: Split into multiple heads, attend separately, concatenate
- Causal masking: Prevent attending to future positions (for streaming)
- Positional encoding: How the model knows token order (RoPE or relative)
- KV caching: Store K, V from previous tokens for efficient generation
- FlashAttention: Memory-efficient attention via F.scaled_dot_product_attention

FlashAttention Note:
    PyTorch 2.0+ provides F.scaled_dot_product_attention() which automatically
    uses FlashAttention or Memory-Efficient Attention when available on GPU.

    Manual implementation (steps 4-8) is useful for learning, but in production
    you'd typically use the fused kernel for 2-4x speedup and O(N) memory.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


# =============================================================================
# Part 3b: Positional Encoding
#
# HISTORICAL NOTE:
#   The original Conformer paper (2020) used learned Relative Positional Encoding
#   from Transformer-XL, which adds a bias to attention scores.
#
#   We implement RoPE (Rotary Position Embedding) instead because:
#   1. Simpler - no learned parameters, just rotation
#   2. Elegant - relative position falls out of the math naturally
#   3. Modern - used by LLaMA, Mistral, GPT-NeoX, and most 2023+ models
#   4. Extensible - easy to add YaRN for longer context if needed
#
#   Both encode RELATIVE position (not absolute), which is what matters.
# =============================================================================


class RotaryPositionalEncoding(nn.Module):
    """
    Rotary Position Embedding (RoPE) - the modern standard for position encoding.

    WHAT IT DOES:
        Rotates Q and K vectors by position-dependent angles before attention.
        The dot product of rotated vectors naturally encodes relative position.

    WHY IT WORKS:
        If you rotate Q by angle θ_i and K by angle θ_j, their dot product
        depends on (θ_i - θ_j) = relative position. It's just rotation math!

        Think of it like clock hands:
        - Position 0: Q points at 12 o'clock
        - Position 1: Q points at 1 o'clock
        - The angle BETWEEN two positions is their relative distance

    HOW TO USE:
        In attention, BEFORE computing scores:
            q, k = self.rope(q, k)  # Apply rotation
            scores = q @ k.transpose(-2, -1) * scale

    Args:
        head_dim: Dimension of each attention head (d_model // num_heads)
        max_len: Maximum sequence length to precompute (default: 1000)
        base: Base for frequency computation (default: 10000)
               Higher = slower rotation = longer-range patterns

    References:
        - RoFormer paper: https://arxiv.org/abs/2104.09864
        - LLaMA: uses RoPE as its only position encoding
    """

    def __init__(self, head_dim: int, max_len: int = 1000, base: float = 10000.0):
        super().__init__()

        self.head_dim = head_dim
        self.max_len = max_len
        self.base = base

        # TODO: Implement RoPE initialization
        #
        # STEP 1: Compute inverse frequencies
        #
        #   Each pair of dimensions rotates at a different speed.
        #   Low dimensions = fast rotation (local patterns)
        #   High dimensions = slow rotation (global patterns)
        #
        #   Formula: inv_freq[i] = 1 / (base^(2i/head_dim))
        #
        #   inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        #   self.register_buffer("inv_freq", inv_freq)
        #
        #   register_buffer: saves tensor with model but doesn't train it
        #
        # STEP 2: Precompute sin/cos for all positions (optional but faster)
        #
        #   positions = torch.arange(max_len).float()
        #   # Outer product: (max_len,) × (head_dim/2,) → (max_len, head_dim/2)
        #   angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
        #
        #   # Cache sin and cos
        #   self.register_buffer("cos_cached", angles.cos())  # (max_len, head_dim/2)
        #   self.register_buffer("sin_cached", angles.sin())  # (max_len, head_dim/2)

        pass  # Replace with your implementation

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, positions: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply rotary embeddings to query and key tensors.

        Args:
            q: Query tensor of shape (batch, num_heads, seq_len, head_dim)
            k: Key tensor of shape (batch, num_heads, seq_len, head_dim)
            positions: Optional position indices of shape (seq_len,)
                       If None, uses [0, 1, 2, ..., seq_len-1]

        Returns:
            q_rotated: Rotated queries, same shape as q
            k_rotated: Rotated keys, same shape as k
        """
        # TODO: Implement RoPE forward pass
        #
        # STEP 1: Get sequence length and positions
        #
        #   seq_len = q.shape[2]
        #   if positions is None:
        #       positions = torch.arange(seq_len, device=q.device)
        #
        # STEP 2: Get sin/cos for these positions
        #
        #   cos = self.cos_cached[positions]  # (seq_len, head_dim/2)
        #   sin = self.sin_cached[positions]  # (seq_len, head_dim/2)
        #
        #   # Reshape for broadcasting: (1, 1, seq_len, head_dim/2)
        #   cos = cos.unsqueeze(0).unsqueeze(0)
        #   sin = sin.unsqueeze(0).unsqueeze(0)
        #
        # STEP 3: Apply rotation
        #
        #   The rotation formula for 2D:
        #       x' = x * cos(θ) - y * sin(θ)
        #       y' = x * sin(θ) + y * cos(θ)
        #
        #   We apply this to pairs of dimensions:
        #
        #   def rotate(x, cos, sin):
        #       # Split into even/odd dimensions (pairs to rotate)
        #       x1 = x[..., 0::2]  # dims 0, 2, 4, ... (the "x" of each pair)
        #       x2 = x[..., 1::2]  # dims 1, 3, 5, ... (the "y" of each pair)
        #
        #       # Apply 2D rotation to each pair
        #       rotated_x1 = x1 * cos - x2 * sin
        #       rotated_x2 = x1 * sin + x2 * cos
        #
        #       # Interleave back together
        #       # Method: stack and reshape
        #       rotated = torch.stack([rotated_x1, rotated_x2], dim=-1)
        #       return rotated.flatten(-2)  # Merge last two dims
        #
        #   q_rotated = rotate(q, cos, sin)
        #   k_rotated = rotate(k, cos, sin)
        #
        # STEP 4: Return rotated tensors
        #
        #   return q_rotated, k_rotated

        pass  # Replace with your implementation


class RelativePositionalEncoding(nn.Module):
    """
    Relative Positional Encoding (historical - used in original Conformer).

    NOTE: We use RoPE instead (see above). This is here for reference only.

    The original Conformer paper used this approach from Transformer-XL:
    - Learn an embedding for each relative distance
    - Add as bias to attention scores: scores = QK^T + bias[relative_pos]

    This works but has drawbacks:
    - Learned parameters for positions (more params, may overfit)
    - Harder to extend to longer sequences
    - More complex integration with attention

    References:
        - Conformer paper: https://arxiv.org/abs/2005.08100
        - Transformer-XL: https://arxiv.org/abs/1901.02860
    """

    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        # Not implemented - use RoPE instead
        raise NotImplementedError(
            "Use RotaryPositionalEncoding instead. "
            "This is here for historical reference only."
        )


# =============================================================================
# Main Attention Module
# =============================================================================


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention with optional causal masking and KV caching.

    Architecture:
        Input → Q, K, V projections → Split heads → Scaled dot-product attention
        → Concatenate heads → Output projection → Dropout

    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        dropout: Dropout probability (default: 0.1)
        causal: Whether to use causal masking (default: False)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.1,
        causal: bool = False,
        use_flash_attention: bool = True,  # Use F.scaled_dot_product_attention (FlashAttention2)
    ):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = (
            d_model // num_heads
        )  # This is so that heads doesn't affect parameter count
        self.causal = causal
        self.use_flash_attention = use_flash_attention

        # Scaling factor for dot-product attention
        self.scale = self.head_dim**-0.5  # 1 / sqrt(d_k)

        # TODO: Initialize layers
        #
        # HINTS:
        # 1. Q, K, V projections: three nn.Linear(d_model, d_model)
        #    Or one combined: nn.Linear(d_model, 3 * d_model)
        #
        # 2. Output projection: nn.Linear(d_model, d_model)
        #
        # 3. Dropout for attention weights

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout  # Store dropout probability for flash attention

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, time, d_model)
            mask: Optional attention mask (batch, time) or (batch, time, time)
                  True values are masked (not attended to)
            kv_cache: Optional tuple of (cached_k, cached_v) for incremental decoding
            use_cache: Whether to return updated KV cache

        Returns:
            output: Attention output of shape (batch, time, d_model)
            new_cache: Updated (k, v) cache if use_cache=True, else None
        """

        # Steps:
        # 1. Project x to Q, K, V
        # 2. Reshape to multi-head: [B, T, D] → [B, H, T, head_dim]
        #    HINT: view() then transpose()
        # 3. (Optional) Handle KV cache - concatenate cached K,V with new
        # 4. Compute scores: (Q @ K^T) * scale
        # 5. Apply causal mask if self.causal (mask future positions with -inf)
        # 6. Apply padding mask if provided
        # 7. Softmax + dropout
        # 8. Attend: scores @ V
        # 9. Reshape back: [B, H, T, head_dim] → [B, T, D]
        #    HINT: transpose() then contiguous().view()
        # 10. Output projection
        #
        # BONUS: F.scaled_dot_product_attention does steps 4-8 with FlashAttention

        B, T, D = x.shape

        # Mask shape is [B, T]

        q = self.q_proj(x)  # B, T, D
        k = self.k_proj(x)  # B, T, D

        # I think you can leave V in the original embedding subspace
        # Simplifying LLM architectures: https://arxiv.org/pdf/2311.01906
        # https://www.youtube.com/watch?v=tIvKXrEDMhk&t=359s
        # https://github.com/rasbt/LLMs-from-scratch/discussions/454
        # >> You raise a good question, and I think it is mostly for historical reasons. W_v is not strictly necessary. You might like the Simplifying Transformer Blocks paper (https://arxiv.org/abs/2311.01906) where they demonstrate that you can train a model without the W_v. (It's in the reference of one of the later chapters).
        # But it ends up just being easy and good to project it!
        v = self.v_proj(x)  # B, T, D

        # Expand into multiple heads
        q = q.view(B, T, self.num_heads, self.head_dim)  # B, T, num_heads, head_D
        k = k.view(B, T, self.num_heads, self.head_dim)  # B, T, num_heads, head_D
        v = v.view(B, T, self.num_heads, self.head_dim)  # B, T, num_heads, head_D

        # Transpose to (B, num_heads, T, head_D) for attention
        q = q.transpose(1, 2)  # B, num_heads, T, head_D
        k = k.transpose(1, 2)  # B, num_heads, T, head_D
        v = v.transpose(1, 2)  # B, num_heads, T, head_D

        if self.use_flash_attention:
            # F.scaled_dot_product_attention uses FlashAttention2 when available
            # It handles scaling, masking, softmax, and dropout internally
            attn_mask = None
            if mask is not None:
                # Convert padding mask [B, T] -> [B, 1, 1, T] for broadcasting
                # SDPA expects False = attend, True = mask (same as our convention)
                attn_mask = mask.unsqueeze(1).unsqueeze(2)

            dropout_p = self.dropout_p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=self.causal,
                scale=self.scale,
            )  # (B, num_heads, T, head_dim)
        else:
            # Use permute since 1 transpose is not enough for k
            k_t = k.permute(0, 1, 3, 2)  # B, num_heads, head_D, T

            # This will create a Seq x Seq matrix for every head
            #   A @ B

            #   A shape: [..., M, K]
            #   B shape: [..., K, N]
            #   Result:  [..., M, N]

            # scores[b, h, i, j] = "how much does position i attend to position j"

            #   - First T (rows): query positions — "who is asking"
            #   - Second T (columns): key positions — "who is being attended to"

            #   Visually for one head:

            #                 keys (j)
            #              0    1    2    3
            #           ┌────────────────────
            #        0  │ 0.1  0.3  0.4  0.2   ← query 0 attends to all keys
            #   q    1  │ 0.2  0.5  0.2  0.1   ← query 1 attends to all keys
            #   u    2  │ 0.1  0.1  0.7  0.1   ← query 2 attends to all keys
            #   e    3  │ 0.3  0.2  0.2  0.3   ← query 3 attends to all keys
            #   r
            #   (i)
            scores = q @ k_t  # B, num_heads, T_query, T_key

            # Need to rescale since dot product is not unit vector
            # If Q and K have random values with mean 0 and variance 1, then Q @ K^T produces values with variance ≈ head_dim (because you're summing head_dim random products).
            # This sets variance back to 1
            scores *= self.scale

            if self.causal:
                # Use the input tensor's device
                causal_mask = self._create_causal_mask(T, x.device)
                # masked_fill_ is in place (as indicated by the second underscore)
                # fill in everything that is False with -inf
                scores.masked_fill_(causal_mask, float("-inf"))

            # mask.__bool__ is ambiguous if there is more than 1 element
            if mask is not None:
                # unsqueeze - adds a dimension of size 1
                #   x.unsqueeze(0)   # [1, 2, 3]  - added at position 0
                #   x.unsqueeze(1)   # [2, 1, 3]  - added at position 1
                #   x.unsqueeze(-1)  # [2, 3, 1]  - added at the end

                # squeeze - removes dimensions of size 1
                #   y = torch.randn(1, 3, 1)  # [1, 3, 1]
                #   y.squeeze()      # [3]       - removes all size-1 dims
                #   y.squeeze(0)     # [3, 1]    - removes only dim 0

                # Since `mask` is [B, T], we need to make it [B, 1, 1, T]
                mask = mask.unsqueeze(1).unsqueeze(2)
                scores.masked_fill_(mask, float("-inf"))

            attn = F.softmax(scores, dim=-1)  # Softmax should be over key value

            attn = self.dropout(attn)

            out = attn @ v  # (B, num_heads, T, head_dim)

        # Need to reshape to go back to (B, T, num_heads * head_dim)
        # while preserving contiguous memory for view
        out = out.transpose(1, 2).contiguous()  # (B, T, num_heads, head_dim)
        out = out.view(B, T, self.d_model)

        # Consolidate all the heads
        out = self.out_proj(out)

        new_cache = None
        return out, new_cache

    def _create_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create causal (lower triangular) attention mask.

        Args:
            seq_len: Sequence length
            device: Device to create mask on

        Returns:
            mask: Boolean mask of shape (seq_len, seq_len)
                  True values will be masked (set to -inf before softmax)
        """
        # TODO: Create lower triangular mask
        #
        # Return True for positions that should be MASKED (future positions)
        # HINT: torch.triu(..., diagonal=1) gives upper triangle
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device), diagonal=1
        ).bool()


if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    time_steps = 100
    d_model = 256
    num_heads = 4

    print("Testing MultiHeadSelfAttention...")

    # Test 1: Basic forward pass (non-causal)
    print("\n1. Testing non-causal attention...")
    attn = MultiHeadSelfAttention(d_model=d_model, num_heads=num_heads, causal=False)
    x = torch.randn(batch_size, time_steps, d_model)
    output, _ = attn(x)
    assert output.shape == x.shape, f"Shape mismatch: {output.shape} vs {x.shape}"
    print(f"   Input:  {x.shape}")
    print(f"   Output: {output.shape}")
    print("   ✓ Non-causal attention works")

    # Test 2: Causal attention
    print("\n2. Testing causal attention...")
    attn_causal = MultiHeadSelfAttention(
        d_model=d_model, num_heads=num_heads, causal=True
    )
    output_causal, _ = attn_causal(x)
    assert output_causal.shape == x.shape
    print("   ✓ Causal attention works")

    # Test 3: With padding mask
    print("\n3. Testing with padding mask...")
    mask = torch.zeros(batch_size, time_steps, dtype=torch.bool)
    mask[:, 50:] = True  # Mask second half
    output_masked, _ = attn(x, mask=mask)
    assert output_masked.shape == x.shape
    print("   ✓ Masked attention works")

    # Test 4: KV caching
    print("\n4. Testing KV caching...")
    # First pass: full sequence
    output1, cache = attn(x[:, :50], use_cache=True)  # First 50 tokens

    # Second pass: incremental with cache
    output2, cache = attn(x[:, 50:51], kv_cache=cache, use_cache=True)  # Next token
    assert output2.shape == (batch_size, 1, d_model)
    print("   ✓ KV caching works")

    # Test 5: Gradients flow
    print("\n5. Testing gradients...")
    loss = output.sum()
    loss.backward()
    print("   ✓ Backward pass works")

    # Test 6: Check head dimension
    assert attn.head_dim == d_model // num_heads
    print(f"   ✓ Head dimension: {attn.head_dim}")

    # Test 7: Parameter count
    num_params = sum(p.numel() for p in attn.parameters())
    print(f"   ✓ Total parameters: {num_params:,}")

    print("\n✅ All tests passed!")
