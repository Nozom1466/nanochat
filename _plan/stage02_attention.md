# Stage 2 — Attention Module (CausalSelfAttention + RoPE)

> Files: `nanochat/gpt.py`
> Key classes/functions: `CausalSelfAttention`, `apply_rotary_emb`, `GPT._precompute_rotary_embeddings`
> Prerequisites: Stage 1 (GPT overall architecture)
> Background: Multi-Head Attention, complex rotations, Flash Attention concepts

---

## Concepts

nanochat's attention module differs from standard MHA in the following key ways:
- **Group-Query Attention (GQA)**: query head count `n_head` can exceed k/v head count `n_kv_head`; multiple query heads share the same K/V group
- **Rotary Position Embedding (RoPE)**: instead of learnable positional encoding, applies rotational transforms on Q/K, encoding positions as rotation angles of vector pairs
- **QK Norm**: RMSNorm applied to Q/K after RoPE, stabilizing attention scores
- **Value Embedding (ResFormer)**: in alternating layers, token value embeddings are mixed into V via an input-dependent gate
- **QKV layout `(B, T, H, D)`**: native FA3 layout, no transpose needed
- **Flash Attention delegation**: instead of hand-written softmax/mask, calls `flash_attn.flash_attn_func` (training) or `flash_attn.flash_attn_with_kvcache` (inference)
- **Sliding Window**: window_size is a `(left, right)` tuple, provided by `_compute_window_sizes` from Stage 1

---

## Functions to Implement

### 1. `apply_rotary_emb(x, cos, sin)`

**Description**: Apply Rotary Position Embedding to a multi-head attention tensor.

**You need to implement**:
- Input `x` has shape `(B, T, H, D)`
- Split the last dimension in half: `x1, x2 = x[..., :d], x[..., d:]` (d = D//2)
- Rotate: `y1 = x1 * cos + x2 * sin`, `y2 = x1 * (-sin) + x2 * cos`
- Concatenate back to `(B, T, H, D)`

**Skeleton**:
```python
def apply_rotary_emb(x, cos, sin):
    """
    Rotary Position Embedding: pairwise rotation on the last dimension of a (B, T, H, D) tensor.

    Algorithm:
    1. Split D in half: x1 = x[..., :D//2], x2 = x[..., D//2:]
    2. Apply 2D rotation matrix:
       y1 = x1 * cos + x2 * sin
       y2 = x1 * (-sin) + x2 * cos
    3. cat([y1, y2], dim=-1)

    cos, sin have shape (1, T, 1, D//2), broadcasting across batch and head dims.

    See reference implementation: apply_rotary_emb
    """
    # TODO: your implementation (4-5 lines)
    pass
```

---

### 2. `GPT._precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None)`

**Description**: Precompute cos and sin lookup tables for RoPE.

**You need to implement**:
- Compute inverse frequencies: `inv_freq = 1 / (base ^ (channel_range / head_dim))`, where `channel_range = [0, 2, 4, ..., head_dim-2]`
- Compute frequency matrix: `freqs = outer(t, inv_freq)`, t = `[0, 1, ..., seq_len-1]`
- Take cos and sin, convert to bfloat16
- Add batch and head dimensions: `(1, seq_len, 1, head_dim//2)`

**Skeleton**:
```python
def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
    """
    Precompute Rotary Embedding cos/sin lookup tables.

    Steps:
    1. channel_range = [0, 2, 4, ..., head_dim-2]  (float32)
    2. inv_freq = 1.0 / (base ** (channel_range / head_dim))
    3. t = [0, 1, 2, ..., seq_len-1]  (float32)
    4. freqs = outer(t, inv_freq)  → (seq_len, head_dim//2)
    5. cos, sin = freqs.cos(), freqs.sin() → convert to bfloat16
    6. Expand dims: (1, seq_len, 1, head_dim//2) for broadcasting

    Returns (cos, sin) tuple

    See reference implementation: GPT._precompute_rotary_embeddings
    """
    # TODO: your implementation
    pass
```

---

### 3. `CausalSelfAttention.__init__(self, config, layer_idx)`

**Description**: Initialize the attention module's linear layers and VE gate.

**You need to implement**:
- Three separate QKV linear layers (not a single fused Linear):
  - `c_q`: `(n_embd → n_head * head_dim)`
  - `c_k`: `(n_embd → n_kv_head * head_dim)`
  - `c_v`: `(n_embd → n_kv_head * head_dim)`
- Output projection: `c_proj`: `(n_embd → n_embd)`
- Optional VE gate: if `has_ve(layer_idx, n_layer)` is True, create `nn.Linear(ve_gate_channels, n_kv_head, bias=False)`
- All Linear layers use `bias=False`

**Skeleton**:
```python
def __init__(self, config, layer_idx):
    """
    Initialize causal self-attention module.

    Components to create:
    - self.c_q: Linear(n_embd, n_head * head_dim, bias=False)     # query projection
    - self.c_k: Linear(n_embd, n_kv_head * head_dim, bias=False)  # key projection
    - self.c_v: Linear(n_embd, n_kv_head * head_dim, bias=False)  # value projection
    - self.c_proj: Linear(n_embd, n_embd, bias=False)              # output projection
    - self.ve_gate: Linear(32, n_kv_head, bias=False) or None (depends on has_ve)

    head_dim = n_embd // n_head
    Required assertions: n_embd % n_head == 0, n_kv_head <= n_head, n_head % n_kv_head == 0

    See reference implementation: CausalSelfAttention.__init__
    """
    # TODO: your implementation
    pass
```

---

### 4. `CausalSelfAttention.forward(self, x, ve, cos_sin, window_size, kv_cache)`

**Description**: Complete Attention forward pass.

**You need to implement**:
1. QKV projections + reshape to `(B, T, H, D)` layout
2. Value Embedding injection: `gate = 2 * sigmoid(ve_gate(x[..., :32]))`, `v = v + gate.unsqueeze(-1) * ve`
3. Apply RoPE to Q, K: `apply_rotary_emb(q, cos, sin)`
4. QK Norm: `q, k = norm(q), norm(k)`
5. Flash Attention branch:
   - Training (`kv_cache is None`): `flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)`
   - Inference: `flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=..., causal=True, window_size=window_size)`
   - During inference, only `advance(T)` at the last layer
6. Reshape back to `(B, T, C)` → `c_proj`

**Skeleton**:
```python
def forward(self, x, ve, cos_sin, window_size, kv_cache):
    """
    Causal self-attention forward pass.

    Flow:
    1. QKV projection: q = c_q(x).view(B,T,n_head,D), k = c_k(x).view(B,T,n_kv_head,D), v likewise
    2. Value Embedding (if ve is not None):
       ve = ve.view(B,T,n_kv_head,D)
       gate = 2 * sigmoid(ve_gate(x[..., :32]))  # (B,T,n_kv_head), range (0,2)
       v = v + gate.unsqueeze(-1) * ve
    3. RoPE: q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
    4. QK Norm: q, k = norm(q), norm(k)
    5. Flash Attention:
       - Training: y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
       - Inference: y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
              If last layer: kv_cache.advance(T)
    6. y = c_proj(y.view(B, T, -1))

    See reference implementation: CausalSelfAttention.forward
    """
    # TODO: your implementation
    pass
```

---

## Unit Tests

```python
# tests/test_stage02.py
import torch
from nanochat.gpt import apply_rotary_emb, CausalSelfAttention, GPT, GPTConfig, norm

def test_apply_rotary_emb_shape():
    """Test RoPE output shape is correct"""
    B, T, H, D = 2, 8, 4, 16
    x = torch.randn(B, T, H, D)
    cos = torch.randn(1, T, 1, D // 2)
    sin = torch.randn(1, T, 1, D // 2)
    y = apply_rotary_emb(x, cos, sin)
    assert y.shape == (B, T, H, D)

def test_apply_rotary_emb_is_rotation():
    """RoPE should preserve vector norm"""
    B, T, H, D = 1, 1, 1, 8
    x = torch.randn(B, T, H, D)
    theta = 0.5
    cos_val = torch.full((1, 1, 1, D // 2), torch.tensor(theta).cos())
    sin_val = torch.full((1, 1, 1, D // 2), torch.tensor(theta).sin())
    y = apply_rotary_emb(x, cos_val, sin_val)
    # Rotation preserves L2 norm (norm of each pair is preserved)
    x_pairs = x.view(B, T, H, D // 2, 2)
    y_pairs = y.view(B, T, H, D // 2, 2)
    x_norms = x_pairs.norm(dim=-1)
    y_norms = y_pairs.norm(dim=-1)
    assert torch.allclose(x_norms, y_norms, atol=1e-5)

def test_apply_rotary_emb_zero_angle():
    """With zero angle, RoPE should be identity"""
    B, T, H, D = 2, 4, 2, 8
    x = torch.randn(B, T, H, D)
    cos = torch.ones(1, T, 1, D // 2)
    sin = torch.zeros(1, T, 1, D // 2)
    y = apply_rotary_emb(x, cos, sin)
    assert torch.allclose(y, x, atol=1e-6)

def test_precompute_rotary_embeddings():
    """Test rotary embeddings precomputation shape and dtype"""
    config = GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    head_dim = 64 // 4  # 16
    cos, sin = model._precompute_rotary_embeddings(128, head_dim)
    assert cos.shape == (1, 128, 1, head_dim // 2)  # (1, seq_len, 1, D//2)
    assert sin.shape == (1, 128, 1, head_dim // 2)
    assert cos.dtype == torch.bfloat16
    assert sin.dtype == torch.bfloat16

def test_causal_self_attention_init():
    """Test CSA initialization: separate QKV projections, correct dims"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=2, vocab_size=256)
    attn = CausalSelfAttention(config, layer_idx=0)
    head_dim = 64 // 4  # 16
    assert attn.c_q.weight.shape == (4 * head_dim, 64)   # (n_head * D, n_embd)
    assert attn.c_k.weight.shape == (2 * head_dim, 64)   # (n_kv_head * D, n_embd)
    assert attn.c_v.weight.shape == (2 * head_dim, 64)
    assert attn.c_proj.weight.shape == (64, 64)           # (n_embd, n_embd)

def test_causal_self_attention_gqa():
    """Test attention module in GQA mode (n_kv_head < n_head)"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=8, n_kv_head=2, vocab_size=256, sequence_len=16)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 256, (1, 8))
    logits = model(idx)
    assert logits.shape == (1, 8, 256)  # output shape unchanged even in GQA mode

def test_ve_gate_mechanism():
    """Test VE gate presence/absence"""
    from nanochat.gpt import has_ve
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256)
    for i in range(4):
        attn = CausalSelfAttention(config, layer_idx=i)
        if has_ve(i, 4):
            assert attn.ve_gate is not None
            assert attn.ve_gate.weight.shape == (4, 32)  # (n_kv_head, ve_gate_channels)
        else:
            assert attn.ve_gate is None

def test_qk_norm_applied():
    """Test QK Norm preserves shape but changes values"""
    x = torch.randn(2, 8, 4, 16)
    normed = norm(x)
    assert normed.shape == x.shape
    # After RMSNorm, RMS of each vector should be close to 1
    rms = normed.float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)

def test_attention_output_shape():
    """Test full attention module output shape"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    # Directly call first block's attention
    x = torch.randn(2, 8, 64)
    head_dim = 16
    cos, sin = model._precompute_rotary_embeddings(8, head_dim)
    ve = None  # layer without VE
    out = model.transformer.h[0].attn(x, ve, (cos, sin), (-1, 0), None)
    assert out.shape == (2, 8, 64)
```
