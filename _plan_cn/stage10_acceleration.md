# Stage 10 — 加速：FP8 训练 + Flash Attention + torch.compile

> 文件：`nanochat/fp8.py`, `nanochat/flash_attention.py`
> 关注类/函数：`_to_fp8`, `_to_col_major`, `_Float8Matmul`, `Float8Linear`, `convert_to_float8_training`, `_sdpa_attention`, `flash_attn_func`, `flash_attn_with_kvcache`
> 前置：Stage 1（GPT 模型）, Stage 2（Attention）
> 前置知识：FP8 数据类型, cuBLAS, torch.autograd.Function, Flash Attention

---

## 概念说明

### FP8 训练

标准 Linear 的三个 GEMM:
```
forward:      output      = input      @ weight.T
backward:     grad_input  = grad_output @ weight
              grad_weight = grad_output.T @ input
```

FP8 包裹每个 GEMM:
1. **Compute scale** = `FP8_MAX / max(|tensor|)` — tensorwise dynamic scaling
2. **Quantize**: `clamp(tensor * scale, -FP8_MAX, FP8_MAX).to(fp8)`
3. **Matmul**: `torch._scaled_mm` (cuBLAS FP8 kernel, ~2x faster than bf16)
4. **Dequantize**: `_scaled_mm` 内部通过 `inv_scale` 自动完成

**两种 FP8 格式**：
- `float8_e4m3fn`: 4-bit exp, 3-bit mantissa, range [-448, 448] — 用于 input/weight（精度高）
- `float8_e5m2`: 5-bit exp, 2-bit mantissa, range [-57344, 57344] — 用于 gradient（范围大）

**`_scaled_mm` 布局要求**：
- 第一个参数 (A): row-major (contiguous)
- 第二个参数 (B): column-major (`x.t().contiguous().t()`)
- `weight.t()` 天然是 column-major（无需拷贝）

**vs torchao (2000行)**：
- torchao 用 tensor subclass + `__torch_dispatch__` 拦截所有 aten op
- nanochat 用单个 `autograd.Function` + `@allow_in_graph`（~150 行）
- 相同的 cuBLAS kernel，区别只在编译器看到的图粒度

### Flash Attention

统一接口：FA3（Hopper sm90）自动降级到 SDPA（其他 GPU + CPU）：
- `flash_attn_func(q, k, v, causal, window_size)` — 训练用
- `flash_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, ...)` — 推理用（原地更新 cache）

**SDPA fallback 的滑动窗口**：
- 全上下文 + 同长: `is_causal=True`
- 单 token 生成: 手动裁剪 K/V 到 [Tk-(window+1), Tk)
- chunk 推理: 显式构建 bool mask（`col_idx <= row_idx` & `(row_idx - col_idx) <= window`）

### torch.compile

- `model = torch.compile(model, dynamic=False)` — 静态形状编译
- `@torch._dynamo.allow_in_graph` — FP8 matmul 对 dynamo 不透明
- disable 动态形状因为训练中 `(B, T)` 固定

---

## 挖空函数清单

### 1. `_to_fp8(x, fp8_dtype)`

**功能描述**：Tensorwise dynamic quantization → FP8。

**你需要完成**：
- `amax = x.float().abs().max()`
- `scale = fp8_max / amax.double().clamp(min=EPS)` — 用 float64 保证 compile/eager 一致
- `x_fp8 = (x.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)`
- `inv_scale = scale.reciprocal()` — `_scaled_mm` 需要逆 scale

**挖空注释**：
```python
@torch.no_grad()
def _to_fp8(x, fp8_dtype):
    """
    Tensorwise dynamic FP8 quantization。

    1. fp8_max = torch.finfo(fp8_dtype).max
    2. amax = x.float().abs().max()
    3. scale = fp8_max / amax.double().clamp(min=EPS)  (float64!)
    4. scale = scale.float()
    5. x_fp8 = (x.float() * scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    6. inv_scale = scale.reciprocal()

    返回 (x_fp8, inv_scale)

    为什么用 float64? — 保证 torch.compile 和 eager mode 数值一致

    参考 reference 实现中的 _to_fp8
    """
    # TODO: 你的实现
    pass
```

---

### 2. `_to_col_major(x)`

**功能描述**：将 2D tensor 转为 column-major 布局。

**你需要完成**：
- `x.t().contiguous().t()` — transpose→copy→transpose back
- 结果形状不变，但 strides 变为 `(1, M)` 而非 `(N, 1)`

**挖空注释**：
```python
def _to_col_major(x):
    """
    2D tensor → column-major 布局。

    return x.t().contiguous().t()

    效果: shape [M, N] → strides (1, M) 而非 (N, 1)
    torch._scaled_mm 要求第二个参数是 column-major

    参考 reference 实现中的 _to_col_major
    """
    # TODO: 你的实现
    pass
```

---

### 3. `_Float8Matmul.forward(ctx, input_2d, weight)`

**功能描述**：FP8 前向 GEMM：`output = input @ weight.T`

**你需要完成**：
- `_to_fp8(input_2d, e4m3fn)` + `_to_fp8(weight, e4m3fn)`
- `ctx.save_for_backward(...)` — 保存 fp8 tensors + inv_scales
- `torch._scaled_mm(input_fp8, weight_fp8.t(), scale_a=..., scale_b=..., out_dtype=..., use_fast_accum=True)`
- `weight.t()` 天然 column-major，无需 `_to_col_major`

**挖空注释**：
```python
@staticmethod
def forward(ctx, input_2d, weight):
    """
    FP8 前向: output = input @ weight.T

    1. input_fp8, input_inv = _to_fp8(input_2d, e4m3fn)
    2. weight_fp8, weight_inv = _to_fp8(weight, e4m3fn)
    3. ctx.save_for_backward(input_fp8, input_inv, weight_fp8, weight_inv)
    4. output = torch._scaled_mm(input_fp8, weight_fp8.t(),
                                  scale_a=input_inv, scale_b=weight_inv,
                                  out_dtype=input_2d.dtype, use_fast_accum=True)
    注意:
    - weight_fp8.t() 天然 column-major（无需 _to_col_major）
    - use_fast_accum=True: 前向用快速累加

    参考 reference 实现中的 _Float8Matmul.forward
    """
    # TODO: 你的实现
    pass
```

---

### 4. `_Float8Matmul.backward(ctx, grad_output)`

**功能描述**：FP8 反向 — 两个 GEMM。

**你需要完成**：

**GEMM 1: `grad_input = grad_output @ weight`**
- `go_fp8 = _to_fp8(grad_output, e5m2)` — gradient 用 e5m2（宽范围）
- `w_col = _to_col_major(w_fp8)` — weight 不是 column-major，需要转换
- `torch._scaled_mm(go_fp8, w_col, ..., use_fast_accum=False)`

**GEMM 2: `grad_weight = grad_output.T @ input`**
- `go_T = go_fp8.t().contiguous()` — 转为 row-major
- `in_col = _to_col_major(in_fp8)` — input 转为 column-major
- `torch._scaled_mm(go_T, in_col, ..., use_fast_accum=False)`

**挖空注释**：
```python
@staticmethod
def backward(ctx, grad_output):
    """
    FP8 反向: 两个 GEMM

    GEMM 1: grad_input = grad_output @ weight
        go_fp8, go_inv = _to_fp8(grad_output, e5m2)  # gradient 用 e5m2
        w_col = _to_col_major(w_fp8)  # weight → column-major
        grad_input = _scaled_mm(go_fp8, w_col, ...)

    GEMM 2: grad_weight = grad_output.T @ input
        go_T = go_fp8.t().contiguous()  # → row-major [N, B]
        in_col = _to_col_major(in_fp8)  # → column-major [B, K]
        grad_weight = _scaled_mm(go_T, in_col, ...)

    注意:
    - 反向用 use_fast_accum=False（更精确）
    - e5m2 用于 gradient（范围大），e4m3 用于 weight/input（精度高）

    参考 reference 实现中的 _Float8Matmul.backward
    """
    # TODO: 你的实现
    pass
```

---

### 5. `Float8Linear.forward(self, input)`

**功能描述**：FP8 版 `nn.Linear.forward`。

**你需要完成**：
- 处理 autocast: `input.to(torch.get_autocast_gpu_dtype())`
- flatten batch dims: `input.reshape(-1, in_features)`
- `_Float8Matmul.apply(input_2d, self.weight)`
- unflatten: `output.reshape(*orig_shape[:-1], out_features)`
- 加 bias

**挖空注释**：
```python
def forward(self, input):
    """
    FP8 Linear forward。

    1. 处理 autocast: if torch.is_autocast_enabled(): input = input.to(...)
    2. flatten: input_2d = input.reshape(-1, in_features)
    3. output = _Float8Matmul.apply(input_2d, self.weight)
    4. unflatten: output.reshape(*orig_shape[:-1], out_features)
    5. 加 bias (if any)

    参考 reference 实现中的 Float8Linear.forward
    """
    # TODO: 你的实现
    pass
```

---

### 6. `convert_to_float8_training(module, *, config=None, module_filter_fn=None)`

**功能描述**：遍历 module tree，将 `nn.Linear` 替换为 `Float8Linear`。

**你需要完成**：
- 后序遍历（children before parents）
- 对每个 `nn.Linear`（且非 `Float8Linear`），检查 `module_filter_fn`
- `setattr(mod, name, Float8Linear.from_float(child))`
- `Float8Linear.from_float` 使用 meta device 避免多余分配

**挖空注释**：
```python
def convert_to_float8_training(module, *, config=None, module_filter_fn=None):
    """
    递归替换 nn.Linear → Float8Linear。

    后序遍历（子模块先于父模块）:
    def _convert(mod, prefix=""):
        for name, child in mod.named_children():
            fqn = f"{prefix}.{name}" if prefix else name
            _convert(child, fqn)
            if isinstance(child, nn.Linear) and not isinstance(child, Float8Linear):
                if filter is None or filter(child, fqn):
                    setattr(mod, name, Float8Linear.from_float(child))

    Float8Linear.from_float: 在 meta device 上创建壳 → 共享 weight/bias

    常见 filter: 跳过 dim 不能被 16 整除的层（H100 FP8 硬件要求）

    参考 reference 实现中的 convert_to_float8_training
    """
    # TODO: 你的实现
    pass
```

---

### 7. `_sdpa_attention(q, k, v, window_size, enable_gqa)`

**功能描述**：SDPA fallback，支持滑动窗口注意力。

**你需要完成**：
- **全 context, 同长**: `is_causal=True`（快速路径）
- **单 token (Tq=1)**:
  - 有 window → 裁剪 K/V: `start = max(0, Tk - (window+1))`
  - 无 window → `is_causal=False`
- **chunk (Tq≠Tk 或有 window)**:
  - 构建显式 bool mask: `col_idx <= row_idx`（causal）+ `(row_idx - col_idx) <= window`

**挖空注释**：
```python
def _sdpa_attention(q, k, v, window_size, enable_gqa):
    """
    SDPA attention with sliding window support。
    q, k, v: (B, H, T, D) 格式。

    三种情况:
    1. 全 context (window < 0 且 Tq == Tk):
       return sdpa(q, k, v, is_causal=True)

    2. 单 token (Tq == 1):
       如果有 window: k = k[:, :, max(0, Tk-(window+1)):, :]
       return sdpa(q, k, v, is_causal=False)

    3. chunk (Tq != Tk 或有 window):
       构建显式 mask:
       row_idx = (Tk - Tq) + arange(Tq)  # 对齐到 cache 位置
       col_idx = arange(Tk)
       mask = col_idx <= row_idx  # causal
       mask &= (row_idx - col_idx) <= window  # sliding window
       return sdpa(q, k, v, attn_mask=mask)

    参考 reference 实现中的 _sdpa_attention
    """
    # TODO: 你的实现
    pass
```

---

### 8. `flash_attn_func(q, k, v, causal=False, window_size=(-1, -1))`

**功能描述**：训练用统一 FA 接口。

**你需要完成**：
- 如果有 FA3: 直接调用 `_fa3.flash_attn_func`
- 否则: transpose `(B,T,H,D)` → `(B,H,T,D)` → `_sdpa_attention` → transpose back

**挖空注释**：
```python
def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """
    统一 Flash Attention 接口（训练用，无 KV cache）。

    输入: (B, T, H, D) — FA3 布局
    如果 FA3 可用: 直接调用
    否则: transpose(1,2) → SDPA → transpose(1,2)

    参考 reference 实现中的 flash_attn_func
    """
    # TODO: 你的实现
    pass
```

---

### 9. `flash_attn_with_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, ...)`

**功能描述**：推理用统一 FA 接口，带 KV cache 原地更新。

**你需要完成**：
- 如果有 FA3: 直接调用（FA3 原地更新 cache）
- 否则 SDPA fallback:
  1. `k_cache[:, pos:pos+T_new] = k` — 原地插入新 K/V
  2. `k_full = k_cache[:, :end_pos]` — 取完整 cache
  3. transpose → `_sdpa_attention` → transpose back

**挖空注释**：
```python
def flash_attn_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, ...):
    """
    统一 FA 接口（推理用，带 KV cache）。

    FA3: 直接调用（原地更新 cache）
    SDPA fallback:
    1. pos = cache_seqlens[0].item()
    2. k_cache[:, pos:pos+T_new] = k  # 原地更新
    3. v_cache[:, pos:pos+T_new] = v
    4. k_full = k_cache[:, :pos+T_new]
    5. transpose → _sdpa_attention → transpose back

    参考 reference 实现中的 flash_attn_with_kvcache
    """
    # TODO: 你的实现
    pass
```

---

## 单元测试

```python
# tests/test_stage10.py
import torch
import torch.nn as nn
import math

# --- FP8 quantization tests ---

def test_to_fp8_basic():
    """FP8 量化应该保持方向和近似值"""
    from nanochat.fp8 import _to_fp8
    x = torch.tensor([1.0, -2.0, 3.0, -4.0])
    fp8, inv_scale = _to_fp8(x, torch.float8_e4m3fn)
    # 还原: fp8.float() * inv_scale ≈ x
    recovered = fp8.float() * inv_scale
    assert torch.allclose(x, recovered, atol=0.5)

def test_to_fp8_scale_computation():
    """scale 应该把 max(|x|) 映射到 fp8_max"""
    from nanochat.fp8 import _to_fp8, EPS
    x = torch.tensor([0.0, 5.0, -5.0])
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    expected_scale = fp8_max / 5.0
    _, inv_scale = _to_fp8(x, torch.float8_e4m3fn)
    actual_scale = 1.0 / inv_scale.item()
    assert abs(actual_scale - expected_scale) < 1e-3

def test_to_fp8_zeros():
    """全零张量不应导致除零"""
    from nanochat.fp8 import _to_fp8
    x = torch.zeros(5)
    fp8, inv_scale = _to_fp8(x, torch.float8_e4m3fn)
    assert not torch.isnan(inv_scale)
    assert not torch.isinf(inv_scale)

def test_to_col_major():
    """column-major 的 strides 应该是 (1, M)"""
    from nanochat.fp8 import _to_col_major
    x = torch.randn(3, 4)  # shape [3, 4], strides (4, 1)
    x_col = _to_col_major(x)
    assert x_col.shape == (3, 4)
    assert x_col.stride() == (1, 3)
    assert torch.allclose(x, x_col)

def test_to_fp8_dtype():
    """输出 dtype 应该是指定的 FP8 类型"""
    from nanochat.fp8 import _to_fp8
    x = torch.randn(10)
    fp8_e4, _ = _to_fp8(x, torch.float8_e4m3fn)
    fp8_e5, _ = _to_fp8(x, torch.float8_e5m2)
    assert fp8_e4.dtype == torch.float8_e4m3fn
    assert fp8_e5.dtype == torch.float8_e5m2

# --- Float8Linear tests ---

def test_float8linear_from_float():
    """Float8Linear.from_float 应该共享 weight"""
    from nanochat.fp8 import Float8Linear
    linear = nn.Linear(16, 32, bias=True)
    fp8_linear = Float8Linear.from_float(linear)
    assert fp8_linear.weight is linear.weight
    assert fp8_linear.bias is linear.bias

def test_convert_to_float8():
    """convert_to_float8_training 应该替换所有 Linear"""
    from nanochat.fp8 import convert_to_float8_training, Float8Linear
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
    )
    convert_to_float8_training(model)
    assert isinstance(model[0], Float8Linear)
    assert isinstance(model[2], Float8Linear)
    assert isinstance(model[1], nn.ReLU)  # 不变

def test_convert_to_float8_filter():
    """filter_fn 可以跳过特定层"""
    from nanochat.fp8 import convert_to_float8_training, Float8Linear
    model = nn.Sequential(
        nn.Linear(16, 32),  # 可整除 16
        nn.Linear(32, 17),  # 17 不能被 16 整除
    )
    convert_to_float8_training(
        model,
        module_filter_fn=lambda m, fqn: m.out_features % 16 == 0
    )
    assert isinstance(model[0], Float8Linear)  # 替换了
    assert not isinstance(model[1], Float8Linear)  # 跳过了

# --- SDPA attention tests ---

def test_sdpa_causal():
    """causal SDPA: 未来位置不应该影响结果"""
    B, H, T, D = 1, 1, 4, 8
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    # 全 causal
    from nanochat.flash_attention import _sdpa_attention
    y = _sdpa_attention(q, k, v, window_size=(-1, -1), enable_gqa=False)
    assert y.shape == (B, H, T, D)

def test_sdpa_single_token():
    """单 token 生成（Tq=1）"""
    B, H, Tk, D = 1, 2, 10, 8
    q = torch.randn(B, H, 1, D)  # Tq=1
    k = torch.randn(B, H, Tk, D)
    v = torch.randn(B, H, Tk, D)
    from nanochat.flash_attention import _sdpa_attention
    y = _sdpa_attention(q, k, v, window_size=(-1, -1), enable_gqa=False)
    assert y.shape == (B, H, 1, D)

def test_sdpa_sliding_window():
    """滑动窗口应该限制注意力范围"""
    B, H, T, D = 1, 1, 8, 4
    q = torch.randn(B, H, T, D)
    k = torch.randn(B, H, T, D)
    v = torch.randn(B, H, T, D)
    from nanochat.flash_attention import _sdpa_attention
    # window=2: 每个位置只看前 2 个 token
    y = _sdpa_attention(q, k, v, window_size=(2, -1), enable_gqa=False)
    assert y.shape == (B, H, T, D)

def test_flash_attn_func_shape():
    """flash_attn_func 应该保持 (B, T, H, D) 形状"""
    from nanochat.flash_attention import flash_attn_func
    B, T, H, D = 1, 8, 2, 16
    q = torch.randn(B, T, H, D)
    k = torch.randn(B, T, H, D)
    v = torch.randn(B, T, H, D)
    y = flash_attn_func(q, k, v, causal=True)
    assert y.shape == (B, T, H, D)

def test_flash_attn_with_kvcache():
    """KV cache 推理: 缓存应该被原地更新"""
    from nanochat.flash_attention import flash_attn_with_kvcache
    B, T_max, H, D = 1, 16, 2, 8
    k_cache = torch.zeros(B, T_max, H, D)
    v_cache = torch.zeros(B, T_max, H, D)
    cache_seqlens = torch.zeros(B, dtype=torch.int32)

    # 第一步: 插入 3 个 token
    q = torch.randn(B, 3, H * 2, D)  # GQA: 4 query heads, 2 kv heads
    k = torch.randn(B, 3, H, D)
    v = torch.randn(B, 3, H, D)
    y = flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v,
                                 cache_seqlens=cache_seqlens, causal=True)
    assert y.shape == (B, 3, H * 2, D)
    # cache 应该被更新
    assert (k_cache[:, :3] != 0).any()
```
