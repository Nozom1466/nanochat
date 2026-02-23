# Stage 7 — 推理引擎（KV Cache + 生成 + Tool Use）

> 文件：`nanochat/engine.py`
> 关注类/函数：`KVCache`, `sample_next_token`, `RowState`, `Engine`, `use_calculator`
> 前置：Stage 1-2（GPT 模型 + Attention）
> 前置知识：Autoregressive decoding, KV Cache, Top-k sampling

---

## 概念说明

nanochat 有两套生成接口：
1. **简单版** `GPT.generate`（gpt.py）：无 KV cache，每步重算完整序列（Stage 1 已覆盖）
2. **高效版** `Engine.generate`（engine.py）：完整 KV cache + Tool Use 状态机

**KVCache**：
- 预分配 `(n_layers, B, T, n_kv_head, head_dim)` 的 K/V 缓存
- FA3 API 要求 `(B, T, H, D)` 布局和 int32 的 `cache_seqlens`
- 推理时 `flash_attn_with_kvcache` 原地更新 cache，只在最后一层 `advance(T)`

**Engine.generate 三阶段**：
1. **Prefill**：batch=1 一次性处理完整 prompt
2. **Clone**：将 KV cache 复制到 `num_samples` 个样本
3. **Decode**：逐 token 生成，每步 sample → tool use → yield

**Tool Use 状态机**：
- `<|python_start|>` → 开始收集表达式
- `<|python_end|>` → eval 表达式，结果通过 forced tokens 注入
- `<|output_start|> result <|output_end|>` 被强制注入，不参与模型采样

---

## 挖空函数清单

### 1. `KVCache.__init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype)`

**功能描述**：预分配 KV cache 张量。

**你需要完成**：
- `k_cache`, `v_cache`: `zeros(num_layers, batch_size, seq_len, num_heads, head_dim)`
- `cache_seqlens`: `zeros(batch_size, dtype=int32)` — FA3 需要 int32

**挖空注释**：
```python
def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
    """
    预分配 KV cache:
    - k_cache, v_cache: (n_layers, B, T, H, D), zeros
    - cache_seqlens: (B,), int32, zeros — 跟踪每个 batch 元素的当前位置

    布局要求来自 FA3 API: (B, T, H, D) 而非 (B, H, T, D)

    参考 reference 实现中的 KVCache.__init__
    """
    # TODO: 你的实现
    pass
```

---

### 2. `KVCache.prefill(self, other)`

**功能描述**：从另一个 KV cache 复制数据（batch=1 prefill 后克隆到多个样本）。

**你需要完成**：
- 断言当前 cache 为空（`get_pos() == 0`）
- 复制 other cache 中已填充的部分到 self
- 更新 `cache_seqlens`

**挖空注释**：
```python
def prefill(self, other):
    """
    从 other cache 复制到 self（用于 batch=1 prefill → 多样本 decode）。

    assert self.get_pos() == 0
    other_pos = other.get_pos()
    self.k_cache[:, :, :other_pos] = other.k_cache[:, :, :other_pos]
    self.v_cache[:, :, :other_pos] = other.v_cache[:, :, :other_pos]
    self.cache_seqlens.fill_(other_pos)

    参考 reference 实现中的 KVCache.prefill
    """
    # TODO: 你的实现
    pass
```

---

### 3. `sample_next_token(logits, rng, temperature=1.0, top_k=None)`

**功能描述**：从 logits 中采样下一个 token。

**你需要完成**：
- temperature=0: `argmax` 贪心解码
- top_k: 只保留 top_k 个 logit，其余设为 -inf → softmax → multinomial
- temperature 缩放: `logits / temperature`

**挖空注释**：
```python
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """
    从 (B, vocab_size) logits 采样，返回 (B, 1)。

    - temperature=0: argmax (贪心)
    - top_k > 0: 保留 top_k logits，其余 -inf
    - temperature > 0: logits / temp → softmax → multinomial

    参考 reference 实现中的 sample_next_token
    """
    # TODO: 你的实现
    pass
```

---

### 4. `Engine.generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42)`

**功能描述**：高效生成：prefill → clone KV → decode loop with tool use。

**你需要完成**：

**Phase 1 — Prefill**：
- 创建 batch=1 的 KV cache
- `model.forward(ids, kv_cache=kv_cache_prefill)` → 获取初始 logits

**Phase 2 — Clone**：
- 创建 batch=num_samples 的 decode KV cache
- `kv_cache_decode.prefill(kv_cache_prefill)`

**Phase 3 — Decode loop**：
```
while not done:
    next_ids = sample_next_token(logits, ...)
    for each row:
        如果有 forced_tokens: 用 forced token 替代 sampled
        更新 state:
            - 遇到 assistant_end 或 bos → 标记完成
            - 遇到 python_start → 开始收集表达式
            - 遇到 python_end → eval 表达式 → 注入 forced tokens
            - 其他 → 收集表达式 token
    yield (token_column, token_masks)
    logits = model.forward(ids, kv_cache=kv_cache_decode)
```

**挖空注释**：
```python
def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42):
    """
    三阶段生成:

    Phase 1 - Prefill: batch=1 处理完整 prompt
        kv_prefill = KVCache(batch_size=1, seq_len=len(tokens), ...)
        logits = model.forward(token_ids, kv_cache=kv_prefill)

    Phase 2 - Clone: 复制 KV cache 到 num_samples 个样本
        kv_decode = KVCache(batch_size=num_samples, seq_len=..., ...)
        kv_decode.prefill(kv_prefill)

    Phase 3 - Decode loop: 逐 token 生成
        每步:
        1. sample_next_token(logits, ...)
        2. 对每行检查 forced_tokens 队列
        3. 处理 tool use 状态机 (python_start/end → calculator)
        4. yield (token_column, token_masks)  # masks: 0=forced, 1=sampled
        5. model.forward(next_ids, kv_cache=kv_decode)

    Tool Use 状态机:
    - python_start → in_python_block = True, 开始收集 tokens
    - python_end → eval(expr) → forced_tokens.extend([output_start, result, output_end])
    - assistant_end / bos → completed = True

    参考 reference 实现中的 Engine.generate
    """
    # TODO: 你的实现
    pass
```

---

### 5. `use_calculator(expr)`

**功能描述**：安全地 eval 数学表达式或 `.count()` 字符串操作。

**你需要完成**：
- 移除逗号（数字中的千位分隔符）
- 纯数学表达式：`all(c in "0123456789*+-/.() " for c in expr)`，禁止 `**`
- 字符串操作：只允许 `.count()`，禁止危险 pattern（`__`, `import`, `exec` 等）
- 超时保护（3 秒）

**挖空注释**：
```python
def use_calculator(expr):
    """
    安全 eval Python 表达式。

    支持:
    - 纯数学: "2 + 3 * 4", "(100 - 20) / 5"（禁止 **）
    - 字符串 .count(): "'strawberry'.count('r')"

    安全措施:
    - 移除逗号 (千位分隔符)
    - 白名单字符检查
    - 禁止危险 pattern: __, import, exec, eval, open, ...
    - eval_with_timeout 3 秒超时

    参考 reference 实现中的 use_calculator
    """
    # TODO: 你的实现
    pass
```

---

### 6. `Engine.generate_batch(self, tokens, num_samples=1, **kwargs)`

**功能描述**：非流式批量生成，返回完整 token 序列。

**你需要完成**：
- 调用 `self.generate()`
- 收集所有 token，排除终止 token（assistant_end, bos）
- 返回 `(results: list[list[int]], masks: list[list[int]])`

**挖空注释**：
```python
def generate_batch(self, tokens, num_samples=1, **kwargs):
    """
    非流式批量生成。

    调用 self.generate() 迭代收集所有 token。
    终止 token (assistant_end, bos) 不包含在结果中。
    返回 (results, masks):
    - results: num_samples 个 token 序列
    - masks: 对应的 mask (0=forced, 1=sampled)

    参考 reference 实现中的 Engine.generate_batch
    """
    # TODO: 你的实现
    pass
```

---

## 单元测试

```python
# tests/test_stage07.py
import torch
from nanochat.engine import KVCache, sample_next_token, use_calculator

def test_kv_cache_init():
    """测试 KV cache 初始化"""
    kv = KVCache(batch_size=2, num_heads=4, seq_len=32, head_dim=16, num_layers=3, device="cpu", dtype=torch.float32)
    assert kv.k_cache.shape == (3, 2, 32, 4, 16)
    assert kv.v_cache.shape == (3, 2, 32, 4, 16)
    assert kv.cache_seqlens.shape == (2,)
    assert kv.cache_seqlens.dtype == torch.int32

def test_kv_cache_advance():
    """测试 cache 位置推进"""
    kv = KVCache(batch_size=1, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    assert kv.get_pos() == 0
    kv.advance(5)
    assert kv.get_pos() == 5
    kv.advance(3)
    assert kv.get_pos() == 8

def test_kv_cache_reset():
    """测试 cache 重置"""
    kv = KVCache(batch_size=1, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    kv.advance(10)
    kv.reset()
    assert kv.get_pos() == 0

def test_kv_cache_prefill():
    """测试 prefill 从一个 cache 复制到另一个"""
    kv1 = KVCache(batch_size=1, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    kv1.k_cache[:, :, :3] = 1.0  # 模拟 3 个位置被填充
    kv1.advance(3)
    kv2 = KVCache(batch_size=4, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    kv2.prefill(kv1)
    assert kv2.get_pos() == 3
    assert (kv2.k_cache[:, :, :3] == 1.0).all()

def test_kv_cache_get_layer():
    """测试获取特定层的 cache"""
    kv = KVCache(batch_size=2, num_heads=4, seq_len=32, head_dim=16, num_layers=3, device="cpu", dtype=torch.float32)
    k, v = kv.get_layer_cache(1)
    assert k.shape == (2, 32, 4, 16)
    assert v.shape == (2, 32, 4, 16)

def test_sample_next_token_greedy():
    """temperature=0 时应该用 argmax"""
    logits = torch.tensor([[0.1, 0.9, 0.3]])  # (1, 3)
    rng = torch.Generator()
    token = sample_next_token(logits, rng, temperature=0.0)
    assert token.item() == 1  # argmax

def test_sample_next_token_topk():
    """top_k 采样应该只从 top k 中选"""
    logits = torch.tensor([[1.0, 2.0, 3.0, 0.5, 0.1]])  # (1, 5)
    rng = torch.Generator()
    rng.manual_seed(42)
    # top_k=2 应该只从 index 1, 2 中选 (值 2.0, 3.0)
    results = set()
    for _ in range(100):
        token = sample_next_token(logits, rng, temperature=1.0, top_k=2)
        results.add(token.item())
    assert results.issubset({1, 2})

def test_sample_next_token_shape():
    """测试 batch 采样的输出形状"""
    logits = torch.randn(4, 100)  # (B=4, vocab=100)
    rng = torch.Generator()
    rng.manual_seed(0)
    tokens = sample_next_token(logits, rng, temperature=1.0)
    assert tokens.shape == (4, 1)

def test_use_calculator_math():
    """测试数学表达式"""
    assert use_calculator("2 + 3") == 5
    assert use_calculator("10 * 5") == 50
    assert use_calculator("100 / 4") == 25.0
    assert use_calculator("(3 + 4) * 2") == 14

def test_use_calculator_count():
    """测试 .count() 字符串方法"""
    assert use_calculator("'strawberry'.count('r')") == 3
    assert use_calculator("'hello'.count('l')") == 2

def test_use_calculator_safety():
    """测试安全限制"""
    assert use_calculator("2 ** 10") is None  # 禁止 **
    assert use_calculator("__import__('os')") is None  # 禁止危险操作
    assert use_calculator("open('file')") is None

def test_use_calculator_commas():
    """测试移除千位分隔符"""
    assert use_calculator("1,000 + 2,000") == 3000
```
