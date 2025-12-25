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
    ):
        super().__init__()

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = (
            d_model // num_heads
        )  # This is so that heads doesn't affect parameter count
        self.causal = causal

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
        self.out_proj = ...
        self.dropout = nn.Dropout(0.1)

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
        B, T, D = x.shape

        # TODO: Implement forward pass
        #
        # ==================== Step 1: Project to Q, K, V ====================
        #   q = self.q_proj(x)  # [B, T, D]
        #   k = self.k_proj(x)  # [B, T, D]
        #   v = self.v_proj(x)  # [B, T, D]
        #
        # ==================== Step 2: Reshape to multi-head format ====================
        #   [B, T, D] → [B, T, num_heads, head_dim] → [B, num_heads, T, head_dim]
        #   Use: q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        #   Same for k and v
        #
        # ==================== Step 3: Handle KV cache (optional) ====================
        #   KV caching is used for efficient autoregressive generation.
        #   Instead of recomputing K, V for all previous tokens, we cache them.
        #
        #   if kv_cache is not None:
        #       cached_k, cached_v = kv_cache
        #       # Concatenate cached with new: [B, H, T_cached, D] + [B, H, T_new, D]
        #       k = torch.cat([cached_k, k], dim=2)  # dim=2 is sequence dimension
        #       v = torch.cat([cached_v, v], dim=2)
        #
        #   # Prepare cache for return (if use_cache=True)
        #   new_cache = (k, v) if use_cache else None
        #
        #   Note: After concatenation:
        #   - q has shape [B, H, T_new, head_dim]   (only new queries)
        #   - k has shape [B, H, T_total, head_dim] (all keys including cached)
        #   - v has shape [B, H, T_total, head_dim] (all values including cached)
        #
        # ==================== Step 4: Compute attention scores ====================
        #   scores = (q @ k.transpose(-2, -1)) * self.scale  # [B, H, T_new, T_total]
        #
        # ==================== Step 5: Apply causal mask (if self.causal) ====================
        #   Causal mask prevents attending to future positions.
        #
        #   if self.causal:
        #       # Create mask where True = masked (can't attend)
        #       # For KV cache: need to handle offset (new queries attend to all past keys)
        #       causal_mask = self._create_causal_mask(T_total, device=x.device)
        #       # If using KV cache, only need last T_new rows of the mask
        #       if kv_cache is not None:
        #           causal_mask = causal_mask[-T:, :]  # [T_new, T_total]
        #       scores = scores.masked_fill(causal_mask, float('-inf'))
        #
        # ==================== Step 6: Apply optional padding mask ====================
        #   if mask is not None:
        #       # Expand mask to [B, 1, 1, T] for broadcasting
        #       mask = mask.unsqueeze(1).unsqueeze(2)
        #       scores = scores.masked_fill(mask, float('-inf'))
        #
        # ==================== Step 7: Softmax and dropout ====================
        #   attn_weights = F.softmax(scores, dim=-1)
        #   attn_weights = self.dropout(attn_weights)
        #
        # ==================== Step 8: Apply attention to values ====================
        #   attn_output = attn_weights @ v  # [B, H, T_new, head_dim]
        #
        # ==================== Step 9: Reshape back ====================
        #   [B, H, T, head_dim] → [B, T, H, head_dim] → [B, T, D]
        #   attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)
        #
        # ==================== Step 10: Output projection ====================
        #   output = self.out_proj(attn_output)
        #
        # ==================== BONUS: FlashAttention ====================
        #   PyTorch 2.0+ has F.scaled_dot_product_attention which uses FlashAttention
        #   when available. It's much faster and memory efficient for long sequences.
        #
        #   # Instead of steps 4-8, you can use:
        #   attn_output = F.scaled_dot_product_attention(
        #       q, k, v,
        #       attn_mask=mask,           # Optional padding mask
        #       dropout_p=self.dropout.p if self.training else 0.0,
        #       is_causal=self.causal,    # Handles causal masking internally
        #   )
        #
        #   Benefits of FlashAttention:
        #   - O(N) memory instead of O(N²) for attention matrix
        #   - Fused CUDA kernels = faster
        #   - Automatic causal masking optimization
        #
        #   Caveat: Can't inspect attention weights (they're never materialized)

        pass  # Replace with your implementation

        # Return output and optionally the cache
        new_cache = None  # Set to (k, v) if use_cache=True
        return output, new_cache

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
        # HINT: We want a mask where True = "don't attend" (future positions)
        #
        #   torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        #
        #   For seq_len=4, this gives:
        #        0  1  2  3   (key positions)
        #   0 [  0  1  1  1 ]  ← query 0 can only see key 0
        #   1 [  0  0  1  1 ]  ← query 1 can see keys 0, 1
        #   2 [  0  0  0  1 ]  ← query 2 can see keys 0, 1, 2
        #   3 [  0  0  0  0 ]  ← query 3 can see all keys
        #   (query positions)
        #
        #   1 = masked (can't attend), 0 = can attend
        #
        # Then convert to bool: .bool()
        #
        # For KV caching with offset:
        #   If you have cached 50 tokens and processing 1 new token,
        #   you need a mask of shape [1, 51] where the new query can
        #   attend to all 51 keys (50 cached + 1 new).
        #
        #   In this case, create full [51, 51] mask and take last row:
        #   mask = self._create_causal_mask(51, device)[-1:, :]  # [1, 51]
        #
        pass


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
