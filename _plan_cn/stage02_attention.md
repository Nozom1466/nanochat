# Stage 2 — Attention 模块（CausalSelfAttention + RoPE）

> 文件：`nanochat/gpt.py`
> 关注类/函数：`CausalSelfAttention`, `apply_rotary_emb`, `GPT._precompute_rotary_embeddings`
> 前置：Stage 1（GPT 整体架构）
> 前置知识：Multi-Head Attention, 复数旋转, Flash Attention 概念

---

## 概念说明

nanochat 的注意力模块与标准 MHA 有以下关键差异：
- **Group-Query Attention (GQA)**：query 头数 `n_head` 可以大于 k/v 头数 `n_kv_head`，多个 query 头共享同一组 K/V
- **Rotary Position Embedding (RoPE)**：不用可学习位置编码，在 Q/K 上施加旋转变换，将位置编码为向量对的旋转角度
- **QK Norm**：RoPE 之后对 Q/K 分别做 RMSNorm，稳定 attention score
- **Value Embedding (ResFormer)**：交替层中，将 token 的 value embedding 通过 input-dependent gate 混入 V
- **QKV 布局 `(B, T, H, D)`**：FA3 的原生布局，无需 transpose
- **Flash Attention 委托**：不手写 softmax/mask，调用 `flash_attn.flash_attn_func`（训练）或 `flash_attn.flash_attn_with_kvcache`（推理）
- **Sliding Window**：window_size 是 `(left, right)` 元组，由 Stage 1 中的 `_compute_window_sizes` 提供

---

## 挖空函数清单

### 1. `apply_rotary_emb(x, cos, sin)`

**功能描述**：对多头注意力张量施加 Rotary Position Embedding。

**你需要完成**：
- 输入 `x` 形状 `(B, T, H, D)`
- 将最后一维切成两半 `x1, x2 = x[..., :d], x[..., d:]`（d = D//2）
- 旋转：`y1 = x1 * cos + x2 * sin`, `y2 = x1 * (-sin) + x2 * cos`
- 拼接回 `(B, T, H, D)`

**挖空注释**：
```python
def apply_rotary_emb(x, cos, sin):
    """
    Rotary Position Embedding: 对 (B, T, H, D) 张量的最后一个维度做成对旋转。

    算法：
    1. 将 D 维切成两半: x1 = x[..., :D//2], x2 = x[..., D//2:]
    2. 应用 2D 旋转矩阵:
       y1 = x1 * cos + x2 * sin
       y2 = x1 * (-sin) + x2 * cos
    3. cat([y1, y2], dim=-1)

    cos, sin 形状为 (1, T, 1, D//2)，会自动广播到 batch 和 head 维度。

    参考 reference 实现中的 apply_rotary_emb
    """
    # TODO: 你的实现（4-5 行）
    pass
```

---

### 2. `GPT._precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None)`

**功能描述**：预计算 RoPE 所需的 cos 和 sin 表。

**你需要完成**：
- 计算逆频率：`inv_freq = 1 / (base ^ (channel_range / head_dim))`，其中 `channel_range = [0, 2, 4, ..., head_dim-2]`
- 计算频率矩阵：`freqs = outer(t, inv_freq)`，t = `[0, 1, ..., seq_len-1]`
- 取 cos 和 sin，转为 bfloat16
- 增加 batch 和 head 维度：`(1, seq_len, 1, head_dim//2)`

**挖空注释**：
```python
def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
    """
    预计算 Rotary Embeddings 的 cos/sin 查找表。

    步骤：
    1. channel_range = [0, 2, 4, ..., head_dim-2]  (float32)
    2. inv_freq = 1.0 / (base ** (channel_range / head_dim))
    3. t = [0, 1, 2, ..., seq_len-1]  (float32)
    4. freqs = outer(t, inv_freq)  → (seq_len, head_dim//2)
    5. cos, sin = freqs.cos(), freqs.sin() → 转 bfloat16
    6. 扩展维度: (1, seq_len, 1, head_dim//2) 用于广播

    返回 (cos, sin) tuple

    参考 reference 实现中的 GPT._precompute_rotary_embeddings
    """
    # TODO: 你的实现
    pass
```

---

### 3. `CausalSelfAttention.__init__(self, config, layer_idx)`

**功能描述**：初始化注意力模块的线性层和 VE gate。

**你需要完成**：
- 三个独立的 QKV 线性层（不是 fused 的单个大 Linear）：
  - `c_q`: `(n_embd → n_head * head_dim)`
  - `c_k`: `(n_embd → n_kv_head * head_dim)`
  - `c_v`: `(n_embd → n_kv_head * head_dim)`
- 输出投影：`c_proj`: `(n_embd → n_embd)`
- 可选的 VE gate：如果 `has_ve(layer_idx, n_layer)` 为 True，创建 `nn.Linear(ve_gate_channels, n_kv_head, bias=False)`
- 所有 Linear 都 `bias=False`

**挖空注释**：
```python
def __init__(self, config, layer_idx):
    """
    初始化因果自注意力模块。

    需要创建：
    - self.c_q: Linear(n_embd, n_head * head_dim, bias=False)     # query 投影
    - self.c_k: Linear(n_embd, n_kv_head * head_dim, bias=False)  # key 投影
    - self.c_v: Linear(n_embd, n_kv_head * head_dim, bias=False)  # value 投影
    - self.c_proj: Linear(n_embd, n_embd, bias=False)              # 输出投影
    - self.ve_gate: Linear(32, n_kv_head, bias=False) 或 None（取决于 has_ve）

    head_dim = n_embd // n_head
    需要 assert: n_embd % n_head == 0, n_kv_head <= n_head, n_head % n_kv_head == 0

    参考 reference 实现中的 CausalSelfAttention.__init__
    """
    # TODO: 你的实现
    pass
```

---

### 4. `CausalSelfAttention.forward(self, x, ve, cos_sin, window_size, kv_cache)`

**功能描述**：完整的 Attention 前向传播。

**你需要完成**：
1. QKV 投影 + reshape 到 `(B, T, H, D)` 布局
2. Value Embedding 注入：`gate = 2 * sigmoid(ve_gate(x[..., :32]))`，`v = v + gate.unsqueeze(-1) * ve`
3. 对 Q, K 施加 RoPE：`apply_rotary_emb(q, cos, sin)`
4. QK Norm：`q, k = norm(q), norm(k)`
5. Flash Attention 分支：
   - 训练（`kv_cache is None`）：`flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)`
   - 推理：`flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, cache_seqlens=..., causal=True, window_size=window_size)`
   - 推理时只在最后一层 `advance(T)`
6. reshape 回 `(B, T, C)` → `c_proj`

**挖空注释**：
```python
def forward(self, x, ve, cos_sin, window_size, kv_cache):
    """
    因果自注意力前向传播。

    流程：
    1. QKV 投影: q = c_q(x).view(B,T,n_head,D), k = c_k(x).view(B,T,n_kv_head,D), v同理
    2. Value Embedding (如果 ve 不为 None):
       ve = ve.view(B,T,n_kv_head,D)
       gate = 2 * sigmoid(ve_gate(x[..., :32]))  # (B,T,n_kv_head), 范围 (0,2)
       v = v + gate.unsqueeze(-1) * ve
    3. RoPE: q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
    4. QK Norm: q, k = norm(q), norm(k)
    5. Flash Attention:
       - 训练: y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
       - 推理: y = flash_attn.flash_attn_with_kvcache(q, k_cache, v_cache, k=k, v=v, ...)
              如果是最后一层: kv_cache.advance(T)
    6. y = c_proj(y.view(B, T, -1))

    参考 reference 实现中的 CausalSelfAttention.forward
    """
    # TODO: 你的实现
    pass
```

---

## 单元测试

```python
# tests/test_stage02.py
import torch
from nanochat.gpt import apply_rotary_emb, CausalSelfAttention, GPT, GPTConfig, norm

def test_apply_rotary_emb_shape():
    """测试 RoPE 输出形状正确"""
    B, T, H, D = 2, 8, 4, 16
    x = torch.randn(B, T, H, D)
    cos = torch.randn(1, T, 1, D // 2)
    sin = torch.randn(1, T, 1, D // 2)
    y = apply_rotary_emb(x, cos, sin)
    assert y.shape == (B, T, H, D)

def test_apply_rotary_emb_is_rotation():
    """RoPE 应该保持向量的模不变"""
    B, T, H, D = 1, 1, 1, 8
    x = torch.randn(B, T, H, D)
    theta = 0.5
    cos_val = torch.full((1, 1, 1, D // 2), torch.tensor(theta).cos())
    sin_val = torch.full((1, 1, 1, D // 2), torch.tensor(theta).sin())
    y = apply_rotary_emb(x, cos_val, sin_val)
    # 旋转保持 L2 范数（每对维度的模不变）
    x_pairs = x.view(B, T, H, D // 2, 2)
    y_pairs = y.view(B, T, H, D // 2, 2)
    x_norms = x_pairs.norm(dim=-1)
    y_norms = y_pairs.norm(dim=-1)
    assert torch.allclose(x_norms, y_norms, atol=1e-5)

def test_apply_rotary_emb_zero_angle():
    """角度为零时，RoPE 应该是恒等变换"""
    B, T, H, D = 2, 4, 2, 8
    x = torch.randn(B, T, H, D)
    cos = torch.ones(1, T, 1, D // 2)
    sin = torch.zeros(1, T, 1, D // 2)
    y = apply_rotary_emb(x, cos, sin)
    assert torch.allclose(y, x, atol=1e-6)

def test_precompute_rotary_embeddings():
    """测试 rotary embeddings 预计算的形状和 dtype"""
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
    """测试 CSA 的初始化：QKV 分离投影，维度正确"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=2, vocab_size=256)
    attn = CausalSelfAttention(config, layer_idx=0)
    head_dim = 64 // 4  # 16
    assert attn.c_q.weight.shape == (4 * head_dim, 64)   # (n_head * D, n_embd)
    assert attn.c_k.weight.shape == (2 * head_dim, 64)   # (n_kv_head * D, n_embd)
    assert attn.c_v.weight.shape == (2 * head_dim, 64)
    assert attn.c_proj.weight.shape == (64, 64)           # (n_embd, n_embd)

def test_causal_self_attention_gqa():
    """测试 GQA 模式下的注意力模块（n_kv_head < n_head）"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=8, n_kv_head=2, vocab_size=256, sequence_len=16)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 256, (1, 8))
    logits = model(idx)
    assert logits.shape == (1, 8, 256)  # 即使 GQA 模式，输出形状不变

def test_ve_gate_mechanism():
    """测试 VE gate 的存在与否"""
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
    """测试 QK Norm 不改变形状，但改变值"""
    x = torch.randn(2, 8, 4, 16)
    normed = norm(x)
    assert normed.shape == x.shape
    # RMSNorm 后每个向量的 RMS 应该接近 1
    rms = normed.float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)

def test_attention_output_shape():
    """测试完整注意力模块的输出形状"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    # 直接调用第一个 block 的 attention
    x = torch.randn(2, 8, 64)
    head_dim = 16
    cos, sin = model._precompute_rotary_embeddings(8, head_dim)
    ve = None  # 不用 VE 的层
    out = model.transformer.h[0].attn(x, ve, (cos, sin), (-1, 0), None)
    assert out.shape == (2, 8, 64)
```
