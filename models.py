"""
MLX implementation of 4 transformer variants from:
"Is Random Attention Sufficient for Sequence Modeling?" (arXiv:2506.01115)

Variants:
1. Standard Transformer (Llama-style, everything trainable)
2. Frozen-QK: W_Q, W_K frozen at init
3. Frozen-MLP: MLP weights frozen at init
4. MixiT: Attention replaced by random static mixing matrix
"""

import math
import mlx.core as mx
import mlx.nn as nn
from typing import Optional


def rms_norm(x, weight, eps=1e-6):
    """RMS normalization."""
    return mx.fast.rms_norm(x, weight, eps)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        return rms_norm(x, self.weight, self.eps)


def precompute_rotary_frequencies(dim, max_seq_len):
    """Precompute rotary position embeddings."""
    freqs = 1.0 / (10000.0 ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim))
    t = mx.arange(max_seq_len, dtype=mx.float32)
    freqs = mx.outer(t, freqs)
    return mx.stack([mx.cos(freqs), mx.sin(freqs)], axis=-1)


def apply_rotary_embedding(x, freqs):
    """Apply rotary embeddings to queries/keys."""
    # x: [batch, n_heads, seq_len, head_dim]
    # freqs: [seq_len, head_dim//2, 2]
    n_heads = x.shape[1]
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    
    # Reshape x into pairs
    x_reshaped = x.reshape(*x.shape[:-1], head_dim // 2, 2)
    
    # Extract freqs for this sequence length
    cos = freqs[:seq_len, :, 0]  # [seq_len, head_dim//2]
    sin = freqs[:seq_len, :, 1]
    
    # Broadcast
    cos = cos[None, None, :, :, None]  # [1, 1, seq_len, head_dim//2, 1]
    sin = sin[None, None, :, :, None]
    
    # Apply rotation
    x_rotated = mx.concatenate([
        x_reshaped[..., 0:1] * cos - x_reshaped[..., 1:2] * sin,
        x_reshaped[..., 0:1] * sin + x_reshaped[..., 1:2] * cos,
    ], axis=-1)
    
    return x_rotated.reshape(*x.shape)


def create_causal_mask(seq_len):
    """Create causal attention mask. Upper triangle = -inf, lower+diag = 0."""
    # Build mask using broadcast comparison
    rows = mx.arange(seq_len)[:, None]  # [S, 1]
    cols = mx.arange(seq_len)[None, :]  # [1, S]
    # True for positions where row >= col (lower tri + diagonal)
    mask_bool = rows >= cols
    mask = mx.where(mask_bool, 0.0, -float("inf"))
    return mask


class GatedMLP(nn.Module):
    """Gated MLP with SiLU activation (SwiGLU)."""
    
    def __init__(self, hidden_dim, intermediate_dim):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        
    def __call__(self, x):
        gate = nn.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class StandardAttention(nn.Module):
    """Standard multi-head causal self-attention with RoPE."""
    
    def __init__(self, hidden_dim, n_heads, head_dim, max_seq_len, trainable_qk=True):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.hidden_dim = hidden_dim
        self.trainable_qk = trainable_qk
        
        self.q_proj = nn.Linear(hidden_dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, n_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_dim, bias=False)
        
        # RoPE
        self._freqs = precompute_rotary_frequencies(head_dim, max_seq_len)
        
    def __call__(self, x, mask=None):
        B, S, D = x.shape
        
        q = self.q_proj(x).reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        # Apply RoPE
        q = apply_rotary_embedding(q, self._freqs)
        k = apply_rotary_embedding(k, self._freqs)
        
        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (q * scale) @ k.transpose(0, 1, 3, 2)  # [B, H, S, S]
        
        if mask is not None:
            scores = scores + mask[None, None, :S, :S]
        
        attn = mx.softmax(scores, axis=-1)
        
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, S, -1)
        out = self.o_proj(out)
        return out
    
    def get_trainable_params(self):
        """Return the set of parameter names that should be trained."""
        all_params = set(self.parameters().keys())
        if not self.trainable_qk:
            frozen = {'q_proj', 'k_proj'}
            return {k: v for k, v in self.parameters().items() 
                    if not any(f in k for f in frozen)}
        return dict(self.parameters())


class MixiTAttention(nn.Module):
    """
    MixiT attention: replace attention with a fixed random mixing matrix.
    
    Attn(h_ℓ) = W^v_ℓ · h_ℓ · (I + W^M_ℓ - W̄^M_ℓ)
    
    where W^M_ℓ,ij ~ N(0, 1/√(nm)) and W^v_ℓ,ij ~ N(0, 1/n)
    """
    
    def __init__(self, hidden_dim, n_heads, head_dim, max_seq_len):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        
        # Value projection (trainable)
        self.v_proj = nn.Linear(hidden_dim, n_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, hidden_dim, bias=False)
        
        # Random mixing matrices (frozen, per head)
        # Paper eq 2.3: Attn(h_ℓ) = W^v_ℓ · h_ℓ · (I + W^M_ℓ - W̄^M_ℓ)
        # where W^M_ℓ,ij ~ N(0, 1/√(nm)) — variance = 1/√(nm), std = 1/(nm)^(1/4)
        # W^v_ℓ,ij ~ N(0, 1/n) — variance = 1/n
        wm_scale = 1.0 / math.sqrt(hidden_dim * max_seq_len) ** 0.5
        
        # Per-head mixing matrices: [n_heads, max_seq_len, max_seq_len]
        key = mx.random.key(42)
        wm = mx.random.normal((n_heads, max_seq_len, max_seq_len), key=key) * wm_scale
        
        # Row-wise mean for centering
        wm_mean = wm.mean(axis=-1, keepdims=True)  # [n_heads, max_seq_len, 1]
        
        # Mixing matrix: I + W^M - mean(W^M)
        # Identity per head
        identity = mx.eye(max_seq_len)[None, :, :]  # [1, max_seq_len, max_seq_len]
        self._mixing = identity + wm - wm_mean  # [n_heads, max_seq_len, max_seq_len]
        self._mixing = mx.stop_gradient(self._mixing)  # frozen
        
    def __call__(self, x, mask=None):
        B, S, D = x.shape
        
        # Value projection: [B, S, n_heads * head_dim]
        v = self.v_proj(x)
        v = v.reshape(B, S, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)  # [B, H, S, hd]
        
        # Apply mixing matrix: v · (I + W^M - mean(W^M))
        # mixing: [H, max_seq_len, max_seq_len] -> [H, S, S]
        mixing = self._mixing[:, :S, :S]  # [n_heads, S, S]
        
        # v: [B, H, S, hd], mixing: [H, S, S]
        # out = mixing @ v  ->  [B, H, S, hd]
        out = mixing[None, :, :S, :S] @ v
        
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        out = self.o_proj(out)
        return out
    
    def get_trainable_params(self):
        return dict(self.parameters())


class TransformerBlock(nn.Module):
    """Single transformer block with pre-norm."""
    
    def __init__(self, hidden_dim, n_heads, head_dim, intermediate_dim, max_seq_len,
                 variant='standard', layer_idx=0):
        super().__init__()
        self.variant = variant
        
        # Attention layer
        if variant == 'mixit':
            self.attention = MixiTAttention(hidden_dim, n_heads, head_dim, max_seq_len)
        else:
            trainable_qk = (variant != 'frozen_qk')
            self.attention = StandardAttention(
                hidden_dim, n_heads, head_dim, max_seq_len,
                trainable_qk=trainable_qk
            )
        
        self.attn_norm = RMSNorm(hidden_dim)
        
        # MLP
        if variant == 'frozen_mlp':
            # Frozen MLP - store but don't train
            mlp = GatedMLP(hidden_dim, intermediate_dim)
            # Freeze by marking as no_grad
            for p_name, p in mlp.parameters().items():
                # In MLX, we handle freezing via optimizer parameter groups
                pass
            self.mlp = mlp
        else:
            self.mlp = GatedMLP(hidden_dim, intermediate_dim)
        
        self.mlp_norm = RMSNorm(hidden_dim)
        
    def __call__(self, x, mask=None):
        # Pre-norm attention with residual
        residual = x
        x = self.attn_norm(x)
        x = self.attention(x, mask)
        x = residual + x
        
        # Pre-norm MLP with residual
        residual = x
        x = self.mlp_norm(x)
        x = self.mlp(x)
        x = residual + x
        
        return x


class TransformerModel(nn.Module):
    """
    Decoder-only transformer with configurable frozen components.
    
    Variants:
    - 'standard': Everything trainable
    - 'frozen_qk': W_Q, W_K frozen, rest trainable
    - 'frozen_mlp': MLP weights frozen, attention trainable
    - 'mixit': Attention replaced by random static mixing, MLP trainable
    """
    
    def __init__(self, vocab_size=256, hidden_dim=256, n_layers=6, n_heads=4,
                 head_dim=64, max_seq_len=128, variant='standard'):
        super().__init__()
        self.variant = variant
        self.hidden_dim = hidden_dim
        self.max_seq_len = max_seq_len
        
        intermediate_dim = hidden_dim * 4
        
        # Embedding (trainable in all variants)
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        
        # Transformer blocks
        self.layers = [
            TransformerBlock(
                hidden_dim, n_heads, head_dim, intermediate_dim,
                max_seq_len, variant=variant, layer_idx=i
            )
            for i in range(n_layers)
        ]
        
        # Final norm and output
        self.norm = RMSNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size, bias=False)
        
        # Tie embedding weights
        self.output.weight = self.embed.weight
        
        # Causal mask
        self._causal_mask = create_causal_mask(max_seq_len)
        
    def __call__(self, tokens):
        """Forward pass. tokens: [B, S]"""
        B, S = tokens.shape
        
        h = self.embed(tokens)
        
        mask = self._causal_mask[:S, :S]
        
        for layer in self.layers:
            h = layer(h, mask)
        
        h = self.norm(h)
        logits = self.output(h)
        return logits
    
    def get_trainable_params(self):
        """Get a flat dict of trainable parameters for this variant."""
        all_params = self._flatten_params(self.parameters())
        
        if self.variant == 'standard':
            return all_params
        
        if self.variant == 'frozen_qk':
            # Freeze q_proj and k_proj weight in all attention layers
            return {k: v for k, v in all_params.items()
                    if not ('attention.q_proj' in k or 'attention.k_proj' in k)}
        
        if self.variant == 'frozen_mlp':
            # Freeze all MLP weights (gate_proj, up_proj, down_proj)
            return {k: v for k, v in all_params.items()
                    if not ('mlp.gate_proj' in k or 'mlp.up_proj' in k or 'mlp.down_proj' in k)}
        
        if self.variant == 'mixit':
            # All params trainable; mixing matrix is detached from graph
            return all_params
        
        return all_params
    
    def _flatten_params(self, d, prefix=''):
        """Flatten nested parameter dict/list into flat dict."""
        flat = {}
        if isinstance(d, list):
            for i, item in enumerate(d):
                flat.update(self._flatten_params(item, f'{prefix}{i}.'))
        elif isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, (dict, list)):
                    flat.update(self._flatten_params(v, f'{prefix}{k}.'))
                elif isinstance(v, mx.array):
                    flat[f'{prefix}{k}'] = v
                elif hasattr(v, 'size'):
                    flat[f'{prefix}{k}'] = v
        return flat
    
    def count_params(self):
        """Count parameters."""
        all_params = self._flatten_params(self.parameters())
        total = sum(v.size for v in all_params.values())
        
        trainable = self._flatten_params(self.get_trainable_params())
        trainable_count = sum(v.size for v in trainable.values())
        
        return total, trainable_count


def create_model(variant, vocab_size=256, hidden_dim=256, n_layers=6, 
                 n_heads=4, head_dim=64, max_seq_len=128):
    """Create a transformer model with the given variant."""
    return TransformerModel(
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=head_dim,
        max_seq_len=max_seq_len,
        variant=variant
    )
