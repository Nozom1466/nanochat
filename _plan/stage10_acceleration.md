# Stage 10 — Acceleration: FP8 Training + Flash Attention + torch.compile

> Files: `nanochat/fp8.py`, `nanochat/flash_attention.py`
> Key classes/functions: `_to_fp8`, `_to_col_major`, `_Float8Matmul`, `Float8Linear`, `convert_to_float8_training`, `_sdpa_attention`, `flash_attn_func`, `flash_attn_with_kvcache`
> Prerequisites: Stage 1 (GPT model), Stage 2 (Attention)
> Background: FP8 data types, cuBLAS, torch.autograd.Function, Flash Attention

---

## Concepts

### FP8 Training

Three GEMMs in a standard Linear layer:
```
forward:      output      = input      @ weight.T
backward:     grad_input  = grad_output @ weight
              grad_weight = grad_output.T @ input
```

FP8 wraps each GEMM:
1. **Compute scale** = `FP8_MAX / max(|tensor|)` — tensorwise dynamic scaling
2. **Quantize**: `clamp(tensor * scale, -FP8_MAX, FP8_MAX).to(fp8)`
3. **Matmul**: `torch._scaled_mm` (cuBLAS FP8 kernel, ~2x faster than bf16)
4. **Dequantize**: handled internally by `_scaled_mm` via `inv_scale`

**Two FP8 formats**:
- `float8_e4m3fn`: 4-bit exp, 3-bit mantissa, range [-448, 448] — used for input/weight (higher precision)
- `float8_e5m2`: 5-bit exp, 2-bit mantissa, range [-57344, 57344] — used for gradients (wider range)

**`_scaled_mm` layout requirements**:
- First argument (A): row-major (contiguous)
- Second argument (B): column-major (`x.t().contiguous().t()`)
- `weight.t()` is naturally column-major (no copy needed)

**vs torchao (2000 lines)**:
- torchao uses tensor subclass + `__torch_dispatch__` to intercept all aten ops
- nanochat uses a single `autograd.Function` + `@allow_in_graph` (~150 lines)
- Same cuBLAS kernel, difference is only in graph granularity seen by the compiler

### Flash Attention

Unified interface: FA3 (Hopper sm90) with automatic fallback to SDPA (other GPUs + CPU):
- `flash_attn_func(q, k, v, causal, window_size)` — for training
- `flash_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, ...)` — for inference (in-place cache update)

**SDPA fallback sliding window**:
- Full context + same length: `is_causal=True`
- Single-token generation: manually crop K/V to [Tk-(window+1), Tk)
- Chunk inference: explicitly build bool mask (`col_idx <= row_idx` & `(row_idx - col_idx) <= window`)

### torch.compile

- `model = torch.compile(model, dynamic=False)` — static shape compilation
- `@torch._dynamo.allow_in_graph` — FP8 matmul is opaque to dynamo
- Dynamic shapes disabled because `(B, T)` is fixed during training

---

## Functions to Implement

### 1. `_to_fp8(x, fp8_dtype)`

**Description**: Tensorwise dynamic quantization → FP8.

**You need to implement**:
- `amax = x.float().abs().max()`
- `scale = fp8_max / amax.double().clamp(min=EPS)` — use float64 for compile/eager consistency
- `x_fp8 = (x.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)`
- `inv_scale = scale.reciprocal()` — `_scaled_mm` needs inverse scale

**Skeleton**:
```python
@torch.no_grad()
def _to_fp8(x, fp8_dtype):
    """
    Tensorwise dynamic FP8 quantization.

    1. fp8_max = torch.finfo(fp8_dtype).max
    2. amax = x.float().abs().max()
    3. scale = fp8_max / amax.double().clamp(min=EPS)  (float64!)
    4. scale = scale.float()
    5. x_fp8 = (x.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    6. inv_scale = scale.reciprocal()

    Returns (x_fp8, inv_scale)

    Why float64? — Ensures numerical consistency between torch.compile and eager mode

    See reference implementation: _to_fp8
    """
    # TODO: your implementation
    pass
```

---

### 2. `_to_col_major(x)`

**Description**: Convert a 2D tensor to column-major layout.

**You need to implement**:
- `x.t().contiguous().t()` — transpose → copy → transpose back
- Result shape is unchanged, but strides become `(1, M)` instead of `(N, 1)`

**Skeleton**:
```python
def _to_col_major(x):
    """
    2D tensor → column-major layout.

    return x.t().contiguous().t()

    Effect: shape [M, N] → strides (1, M) instead of (N, 1)
    torch._scaled_mm requires the second argument to be column-major

    See reference implementation: _to_col_major
    """
    # TODO: your implementation
    pass
```

---

### 3. `_Float8Matmul.forward(ctx, input_2d, weight)`

**Description**: FP8 forward GEMM: `output = input @ weight.T`

**You need to implement**:
- `_to_fp8(input_2d, e4m3fn)` + `_to_fp8(weight, e4m3fn)`
- `ctx.save_for_backward(...)` — save fp8 tensors + inv_scales
- `torch._scaled_mm(input_fp8, weight_fp8.t(), scale_a=..., scale_b=..., out_dtype=..., use_fast_accum=True)`
- `weight.t()` is naturally column-major, no need for `_to_col_major`

**Skeleton**:
```python
@staticmethod
def forward(ctx, input_2d, weight):
    """
    FP8 forward: output = input @ weight.T

    1. input_fp8, input_inv = _to_fp8(input_2d, e4m3fn)
    2. weight_fp8, weight_inv = _to_fp8(weight, e4m3fn)
    3. ctx.save_for_backward(input_fp8, input_inv, weight_fp8, weight_inv)
    4. output = torch._scaled_mm(input_fp8, weight_fp8.t(),
                                  scale_a=input_inv, scale_b=weight_inv,
                                  out_dtype=input_2d.dtype, use_fast_accum=True)
    Note:
    - weight_fp8.t() is naturally column-major (no _to_col_major needed)
    - use_fast_accum=True: use fast accumulation for forward pass

    See reference implementation: _Float8Matmul.forward
    """
    # TODO: your implementation
    pass
```

---

### 4. `_Float8Matmul.backward(ctx, grad_output)`

**Description**: FP8 backward — two GEMMs.

**You need to implement**:

**GEMM 1: `grad_input = grad_output @ weight`**
- `go_fp8 = _to_fp8(grad_output, e5m2)` — gradients use e5m2 (wider range)
- `w_col = _to_col_major(w_fp8)` — weight is not column-major, needs conversion
- `torch._scaled_mm(go_fp8, w_col, ..., use_fast_accum=False)`

**GEMM 2: `grad_weight = grad_output.T @ input`**
- `go_T = go_fp8.t().contiguous()` — convert to row-major
- `in_col = _to_col_major(in_fp8)` — input to column-major
- `torch._scaled_mm(go_T, in_col, ..., use_fast_accum=False)`

**Skeleton**:
```python
@staticmethod
def backward(ctx, grad_output):
    """
    FP8 backward: two GEMMs

    GEMM 1: grad_input = grad_output @ weight
        go_fp8, go_inv = _to_fp8(grad_output, e5m2)  # gradients use e5m2
        w_col = _to_col_major(w_fp8)  # weight → column-major
        grad_input = _scaled_mm(go_fp8, w_col, ...)

    GEMM 2: grad_weight = grad_output.T @ input
        go_T = go_fp8.t().contiguous()  # → row-major [N, B]
        in_col = _to_col_major(in_fp8)  # → column-major [B, K]
        grad_weight = _scaled_mm(go_T, in_col, ...)

    Note:
    - Backward uses use_fast_accum=False (more precise)
    - e5m2 for gradients (wider range), e4m3 for weights/inputs (higher precision)

    See reference implementation: _Float8Matmul.backward
    """
    # TODO: your implementation
    pass
```

---

### 5. `Float8Linear.forward(self, input)`

**Description**: FP8 version of `nn.Linear.forward`.

**You need to implement**:
- Handle autocast: `input.to(torch.get_autocast_gpu_dtype())`
- Flatten batch dims: `input.reshape(-1, in_features)`
- `_Float8Matmul.apply(input_2d, self.weight)`
- Unflatten: `output.reshape(*orig_shape[:-1], out_features)`
- Add bias

**Skeleton**:
```python
def forward(self, input):
    """
    FP8 Linear forward.

    1. Handle autocast: if torch.is_autocast_enabled(): input = input.to(...)
    2. Flatten: input_2d = input.reshape(-1, in_features)
    3. output = _Float8Matmul.apply(input_2d, self.weight)
    4. Unflatten: output.reshape(*orig_shape[:-1], out_features)
    5. Add bias (if any)

    See reference implementation: Float8Linear.forward
    """
    # TODO: your implementation
    pass
```

---

### 6. `convert_to_float8_training(module, *, config=None, module_filter_fn=None)`

**Description**: Traverse module tree, replace `nn.Linear` with `Float8Linear`.

**You need to implement**:
- Post-order traversal (children before parents)
- For each `nn.Linear` (and not already `Float8Linear`), check `module_filter_fn`
- `setattr(mod, name, Float8Linear.from_float(child))`
- `Float8Linear.from_float` uses meta device to avoid extra allocation

**Skeleton**:
```python
def convert_to_float8_training(module, *, config=None, module_filter_fn=None):
    """
    Recursively replace nn.Linear → Float8Linear.

    Post-order traversal (children before parents):
    def _convert(mod, prefix=""):
        for name, child in mod.named_children():
            fqn = f"{prefix}.{name}" if prefix else name
            _convert(child, fqn)
            if isinstance(child, nn.Linear) and not isinstance(child, Float8Linear):
                if filter is None or filter(child, fqn):
                    setattr(mod, name, Float8Linear.from_float(child))

    Float8Linear.from_float: creates shell on meta device → shares weight/bias

    Common filter: skip layers where dim is not divisible by 16 (H100 FP8 hardware requirement)

    See reference implementation: convert_to_float8_training
    """
    # TODO: your implementation
    pass
```

---

### 7. `_sdpa_attention(q, k, v, window_size, enable_gqa)`

**Description**: SDPA fallback with sliding window attention support.

**You need to implement**:
- **Full context, same length**: `is_causal=True` (fast path)
- **Single token (Tq=1)**:
  - With window → crop K/V: `start = max(0, Tk - (window+1))`
  - Without window → `is_causal=False`
- **Chunk (Tq≠Tk or has window)**:
  - Build explicit bool mask: `col_idx <= row_idx` (causal) + `(row_idx - col_idx) <= window`

**Skeleton**:
```python
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support.
    q, k, v: (B, H, T, D) format.

    Three cases:
    1. Full context (window < 0 and Tq == Tk):
       return sdpa(q, k, v, is_causal=True)

    2. Single token (Tq == 1):
       If has window: k = k[:, :, max(0, Tk-(window+1)):, :]
       return sdpa(q, k, v, is_causal=False)

    3. Chunk (Tq != Tk or has window):
       Build explicit mask:
       row_idx = (Tk - Tq) + arange(Tq)  # align to cache positions
       col_idx = arange(Tk)
       mask = col_idx <= row_idx  # causal
       mask &= (row_idx - col_idx) <= window  # sliding window
       return sdpa(q, k, v, attn_mask=mask)

    See reference implementation: _sdpa_attention
    """
    # TODO: your implementation
    pass
```

---

### 8. `flash_attn_func(q, k, v, causal=False, window_size=(-1, -1))`

**Description**: Unified FA interface for training.

**You need to implement**:
- If FA3 available: directly call `_fa3.flash_attn_func`
- Otherwise: transpose `(B,T,H,D)` → `(B,H,T,D)` → `_sdpa_attention` → transpose back

**Skeleton**:
```python
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    Unified Flash Attention interface (training, no KV cache).

    Input: (B, T, H, D) — FA3 layout
    If FA3 available: call directly
    Otherwise: transpose(1,2) → SDPA → transpose(1,2)

    See reference implementation: flash_attn_func
    """
    # TODO: your implementation
    pass
```

---

### 9. `flash_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, ...)`

**Description**: Unified FA interface for inference with in-place KV cache update.

**You need to implement**:
- If FA3 available: directly call (FA3 updates cache in-place)
- Otherwise SDPA fallback:
  1. `k_cache[:, pos:pos+T_new] = k` — insert new K/V in-place
  2. `k_full = k_cache[:, :end_pos]` — get full cache
  3. transpose → `_sdpa_attention` → transpose back

**Skeleton**:
```python
def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, ...):
    """
    Unified FA interface (inference, with KV cache).

    FA3: call directly (in-place cache update)
    SDPA fallback:
    1. pos = cache_seqlens[0].item()
    2. k_cache[:, pos:pos+T_new] = k  # in-place update
    3. v_cache[:, pos:pos+T_new] = v
    4. k_full = k_cache[:, :pos+T_new]
    5. transpose → _sdpa_attention → transpose back

    See reference implementation: flash_attn_with_kvcache
    """
    # TODO: your implementation
    pass
```

---

## Unit Tests

```python
# tests/test_stage10.py
import torch
import torch.nn as nn
import math

# --- FP8 quantization tests ---

def test_to_fp8_basic():
    """FP8 quantization should preserve direction and approximate values"""
    from nanochat.fp8 import _to_fp8
    x = torch.tensor([1.0, -2.0, 3.0, -4.0])
    fp8, inv_scale = _to_fp8(x, torch.float8_e4m3fn)
    # Recover: fp8.float() * inv_scale ≈ x
    recovered = fp8.float() * inv_scale
    assert torch.allclose(x, recovered, atol=0.5)

def test_to_fp8_scale_computation():
    """Scale should map max(|x|) to fp8_max"""
    from nanochat.fp8 import _to_fp8, EPS
    x = torch.tensor([0.0, 5.0, -5.0])
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    expected_scale = fp8_max / 5.0
    _, inv_scale = _to_fp8(x, torch.float8_e4m3fn)
    actual_scale = 1.0 / inv_scale.item()
    assert abs(actual_scale - expected_scale) < 1e-3

def test_to_fp8_zeros():
    """All-zero tensor should not cause division by zero"""
    from nanochat.fp8 import _to_fp8
    x = torch.zeros(5)
    fp8, inv_scale = _to_fp8(x, torch.float8_e4m3fn)
    assert not torch.isnan(inv_scale)
    assert not torch.isinf(inv_scale)

def test_to_col_major():
    """Column-major strides should be (1, M)"""
    from nanochat.fp8 import _to_col_major
    x = torch.randn(3, 4)  # shape [3, 4], strides (4, 1)
    x_col = _to_col_major(x)
    assert x_col.shape == (3, 4)
    assert x_col.stride() == (1, 3)
    assert torch.allclose(x, x_col)

def test_to_fp8_dtype():
    """Output dtype should match the specified FP8 type"""
    from nanochat.fp8 import _to_fp8
    x = torch.randn(10)
    fp8_e4, _ = _to_fp8(x, torch.float8_e4m3fn)
    fp8_e5, _ = _to_fp8(x, torch.float8_e5m2)
    assert fp8_e4.dtype == torch.float8_e4m3fn
    assert fp8_e5.dtype == torch.float8_e5m2

# --- Float8Linear tests ---

def test_float8linear_from_float():
    """Float8Linear.from_float should share weight"""
    from nanochat.fp8 import Float8Linear
    linear = nn.Linear(16, 32, bias=True)
    fp8_linear = Float8Linear.from_float(linear)
    assert fp8_linear.weight is linear.weight
    assert fp8_linear.bias is linear.bias

def test_convert_to_float8():
    """convert_to_float8_training should replace all Linear layers"""
    from nanochat.fp8 import convert_to_float8_training, Float8Linear
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
    )
    convert_to_float8_training(model)
    assert isinstance(model[0], Float8Linear)
    assert isinstance(model[2], Float8Linear)
    assert isinstance(model[1], nn.ReLU)  # unchanged

def test_convert_to_float8_filter():
    """filter_fn can skip specific layers"""
    from nanochat.fp8 import convert_to_float8_training, Float8Linear
    model = nn.Sequential(
        nn.Linear(16, 32),  # divisible by 16
        nn.Linear(32, 17),  # 17 not divisible by 16
    )
    convert_to_float8_training(
        model,
        module_filter_fn=lambda m, fqn: m.out_features % 16 == 0
    )
    assert isinstance(model[0], Float8Linear)  # replaced
    assert not isinstance(model[1], Float8Linear)  # skipped

# --- SDPA attention tests ---

def test_sdpa_causal():
    """Causal SDPA: future positions should not affect result"""
    B, H, T, D = 1, 1, 4, 8
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    # Full causal
    from nanochat.flash_attention import _sdpa_attention
    y = _sdpa_attention(q, k, v, window_size=(-1, -1), enable_gqa=False)
    assert y.shape == (B, H, T, D)

def test_sdpa_single_token():
    """Single-token generation (Tq=1)"""
    B, H, Tk, D = 1, 2, 10, 8
    q = torch.randn(B, H, 1, D)  # Tq=1
    k = torch.randn(B, H, Tk, D)
    v = torch.randn(B, H, Tk, D)
    from nanochat.flash_attention import _sdpa_attention
    y = _sdpa_attention(q, k, v, window_size=(-1, -1), enable_gqa=False)
    assert y.shape == (B, H, 1, D)

def test_sdpa_sliding_window():
    """Sliding window should limit attention range"""
    B, H, T, D = 1, 1, 8, 4
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    from nanochat.flash_attention import _sdpa_attention
    # window=2: each position only attends to 2 preceding tokens
    y = _sdpa_attention(q, k, v, window_size=(2, -1), enable_gqa=False)
    assert y.shape == (B, H, T, D)

def test_flash_attn_func_shape():
    """flash_attn_func should preserve (B, T, H, D) shape"""
    from nanochat.flash_attention import flash_attn_func
    B, T, H, D = 1, 8, 2, 16
    q = torch.randn(B, T, H, D)
    k = torch.randn(B, T, H, D)
    v = torch.randn(B, T, H, D)
    y = flash_attn_func(q, k, v, causal=True)
    assert y.shape == (B, T, H, D)

def test_flash_attn_with_kvcache():
    """KV cache inference: cache should be updated in-place"""
    from nanochat.flash_attention import flash_attn_with_kvcache
    B, T_max, H, D = 1, 16, 2, 8
    k_cache = torch.zeros(B, T_max, H, D)
    v_cache = torch.zeros(B, T_max, H, D)
    cache_seqlens = torch.zeros(B, dtype=torch.int32)

    # Step 1: insert 3 tokens
    q = torch.randn(B, 3, H * 2, D)  # GQA: 4 query heads, 2 kv heads
    k = torch.randn(B, 3, H, D)
    v = torch.randn(B, 3, H, D)
    y = flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v,
                                 cache_seqlens=cache_seqlens, causal=True)
    assert y.shape == (B, 3, H * 2, D)
    # Cache should be updated
    assert (k_cache[:, :3] != 0).any()
```
