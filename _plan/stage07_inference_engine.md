# Stage 7 — Inference Engine (KV Cache + Generation + Tool Use)

> Files: `nanochat/engine.py`
> Key classes/functions: `KVCache`, `sample_next_token`, `RowState`, `Engine`, `use_calculator`
> Prerequisites: Stage 1-2 (GPT model + Attention)
> Background: Autoregressive decoding, KV Cache, Top-k sampling

---

## Concepts

nanochat has two generation interfaces:
1. **Simple version** `GPT.generate` (gpt.py): no KV cache, recomputes the full sequence at each step (covered in Stage 1)
2. **Efficient version** `Engine.generate` (engine.py): full KV cache + Tool Use state machine

**KVCache**:
- Pre-allocates `(n_layers, B, T, n_kv_head, head_dim)` K/V buffers
- FA3 API requires `(B, T, H, D)` layout and int32 `cache_seqlens`
- During inference, `flash_attn_with_kvcache` updates cache in-place, only `advance(T)` at the last layer

**Engine.generate three phases**:
1. **Prefill**: batch=1, process the full prompt in one pass
2. **Clone**: copy the KV cache to `num_samples` samples
3. **Decode**: generate token-by-token, each step: sample → tool use → yield

**Tool Use state machine**:
- `<|python_start|>` → start collecting expression
- `<|python_end|>` → eval expression, inject result via forced tokens
- `<|output_start|> result <|output_end|>` are force-injected, not model-sampled

---

## Functions to Implement

### 1. `KVCache.__init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype)`

**Description**: Pre-allocate KV cache tensors.

**You need to implement**:
- `k_cache`, `v_cache`: `zeros(num_layers, batch_size, seq_len, num_heads, head_dim)`
- `cache_seqlens`: `zeros(batch_size, dtype=int32)` — FA3 requires int32

**Skeleton**:
```python
def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
    """
    Pre-allocate KV cache:
    - k_cache, v_cache: (n_layers, B, T, H, D), zeros
    - cache_seqlens: (B,), int32, zeros — tracks current position per batch element

    Layout requirement from FA3 API: (B, T, H, D) not (B, H, T, D)

    See reference implementation: KVCache.__init__
    """
    # TODO: your implementation
    pass
```

---

### 2. `KVCache.prefill(self, other)`

**Description**: Copy data from another KV cache (clone from batch=1 prefill to multiple samples).

**You need to implement**:
- Assert current cache is empty (`get_pos() == 0`)
- Copy the filled portion from other cache to self
- Update `cache_seqlens`

**Skeleton**:
```python
def prefill(self, other):
    """
    Copy from other cache to self (for batch=1 prefill → multi-sample decode).

    assert self.get_pos() == 0
    other_pos = other.get_pos()
    self.k_cache[:, :, :other_pos] = other.k_cache[:, :, :other_pos]
    self.v_cache[:, :, :other_pos] = other.v_cache[:, :, :other_pos]
    self.cache_seqlens.fill_(other_pos)

    See reference implementation: KVCache.prefill
    """
    # TODO: your implementation
    pass
```

---

### 3. `sample_next_token(logits, rng, temperature=1.0, top_k=None)`

**Description**: Sample the next token from logits.

**You need to implement**:
- temperature=0: `argmax` greedy decoding
- top_k: keep only top_k logits, set rest to -inf → softmax → multinomial
- temperature scaling: `logits / temperature`

**Skeleton**:
```python
@torch.inference_mode()
def sample_next_token(logits, rng, temperature=1.0, top_k=None):
    """
    Sample from (B, vocab_size) logits, return (B, 1).

    - temperature=0: argmax (greedy)
    - top_k > 0: keep top_k logits, rest set to -inf
    - temperature > 0: logits / temp → softmax → multinomial

    See reference implementation: sample_next_token
    """
    # TODO: your implementation
    pass
```

---

### 4. `Engine.generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42)`

**Description**: Efficient generation: prefill → clone KV → decode loop with tool use.

**You need to implement**:

**Phase 1 — Prefill**:
- Create batch=1 KV cache
- `model.forward(ids, kv_cache=kv_cache_prefill)` → get initial logits

**Phase 2 — Clone**:
- Create batch=num_samples decode KV cache
- `kv_cache_decode.prefill(kv_cache_prefill)`

**Phase 3 — Decode loop**:
```
while not done:
    next_ids = sample_next_token(logits, ...)
    for each row:
        if forced_tokens available: use forced token instead of sampled
        update state:
            - hit assistant_end or bos → mark completed
            - hit python_start → start collecting expression
            - hit python_end → eval expression → inject forced tokens
            - otherwise → collect expression tokens
    yield (token_column, token_masks)
    logits = model.forward(ids, kv_cache=kv_cache_decode)
```

**Skeleton**:
```python
def generate(self, tokens, num_samples=1, max_tokens=None, temperature=1.0, top_k=None, seed=42):
    """
    Three-phase generation:

    Phase 1 - Prefill: batch=1, process full prompt
        kv_prefill = KVCache(batch_size=1, seq_len=len(tokens), ...)
        logits = model.forward(token_ids, kv_cache=kv_prefill)

    Phase 2 - Clone: copy KV cache to num_samples samples
        kv_decode = KVCache(batch_size=num_samples, seq_len=..., ...)
        kv_decode.prefill(kv_prefill)

    Phase 3 - Decode loop: token-by-token generation
        Each step:
        1. sample_next_token(logits, ...)
        2. For each row, check forced_tokens queue
        3. Handle tool use state machine (python_start/end → calculator)
        4. yield (token_column, token_masks)  # masks: 0=forced, 1=sampled
        5. model.forward(next_ids, kv_cache=kv_decode)

    Tool Use state machine:
    - python_start → in_python_block = True, start collecting tokens
    - python_end → eval(expr) → forced_tokens.extend([output_start, result, output_end])
    - assistant_end / bos → completed = True

    See reference implementation: Engine.generate
    """
    # TODO: your implementation
    pass
```

---

### 5. `use_calculator(expr)`

**Description**: Safely eval math expressions or `.count()` string operations.

**You need to implement**:
- Remove commas (thousand separators in numbers)
- Pure math: `all(c in "0123456789*+-/.() " for c in expr)`, forbid `**`
- String operations: only allow `.count()`, forbid dangerous patterns (`__`, `import`, `exec`, etc.)
- Timeout protection (3 seconds)

**Skeleton**:
```python
def use_calculator(expr):
    """
    Safely eval Python expressions.

    Supports:
    - Pure math: "2 + 3 * 4", "(100 - 20) / 5" (** forbidden)
    - String .count(): "'strawberry'.count('r')"

    Safety measures:
    - Remove commas (thousand separators)
    - Whitelist character check
    - Forbid dangerous patterns: __, import, exec, eval, open, ...
    - eval_with_timeout 3-second timeout

    See reference implementation: use_calculator
    """
    # TODO: your implementation
    pass
```

---

### 6. `Engine.generate_batch(self, tokens, num_samples=1, **kwargs)`

**Description**: Non-streaming batch generation, returns complete token sequences.

**You need to implement**:
- Call `self.generate()`
- Collect all tokens, exclude termination tokens (assistant_end, bos)
- Return `(results: list[list[int]], masks: list[list[int]])`

**Skeleton**:
```python
def generate_batch(self, tokens, num_samples=1, **kwargs):
    """
    Non-streaming batch generation.

    Calls self.generate() and iteratively collects all tokens.
    Termination tokens (assistant_end, bos) are excluded from results.
    Returns (results, masks):
    - results: num_samples token sequences
    - masks: corresponding masks (0=forced, 1=sampled)

    See reference implementation: Engine.generate_batch
    """
    # TODO: your implementation
    pass
```

---

## Unit Tests

```python
# tests/test_stage07.py
import torch
from nanochat.engine import KVCache, sample_next_token, use_calculator

def test_kv_cache_init():
    """Test KV cache initialization"""
    kv = KVCache(batch_size=2, num_heads=4, seq_len=32, head_dim=16, num_layers=3, device="cpu", dtype=torch.float32)
    assert kv.k_cache.shape == (3, 2, 32, 4, 16)
    assert kv.v_cache.shape == (3, 2, 32, 4, 16)
    assert kv.cache_seqlens.shape == (2,)
    assert kv.cache_seqlens.dtype == torch.int32

def test_kv_cache_advance():
    """Test cache position advancement"""
    kv = KVCache(batch_size=1, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    assert kv.get_pos() == 0
    kv.advance(5)
    assert kv.get_pos() == 5
    kv.advance(3)
    assert kv.get_pos() == 8

def test_kv_cache_reset():
    """Test cache reset"""
    kv = KVCache(batch_size=1, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    kv.advance(10)
    kv.reset()
    assert kv.get_pos() == 0

def test_kv_cache_prefill():
    """Test prefill copies from one cache to another"""
    kv1 = KVCache(batch_size=1, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    kv1.k_cache[:, :, :3] = 1.0  # simulate 3 positions filled
    kv1.advance(3)
    kv2 = KVCache(batch_size=4, num_heads=2, seq_len=16, head_dim=8, num_layers=2, device="cpu", dtype=torch.float32)
    kv2.prefill(kv1)
    assert kv2.get_pos() == 3
    assert (kv2.k_cache[:, :, :3] == 1.0).all()

def test_kv_cache_get_layer():
    """Test getting cache for a specific layer"""
    kv = KVCache(batch_size=2, num_heads=4, seq_len=32, head_dim=16, num_layers=3, device="cpu", dtype=torch.float32)
    k, v = kv.get_layer_cache(1)
    assert k.shape == (2, 32, 4, 16)
    assert v.shape == (2, 32, 4, 16)

def test_sample_next_token_greedy():
    """temperature=0 should use argmax"""
    logits = torch.tensor([[0.1, 0.9, 0.3]])  # (1, 3)
    rng = torch.Generator()
    token = sample_next_token(logits, rng, temperature=0.0)
    assert token.item() == 1  # argmax

def test_sample_next_token_topk():
    """top_k sampling should only select from top k"""
    logits = torch.tensor([[1.0, 2.0, 3.0, 0.5, 0.1]])  # (1, 5)
    rng = torch.Generator()
    rng.manual_seed(42)
    # top_k=2 should only select from index 1, 2 (values 2.0, 3.0)
    results = set()
    for _ in range(100):
        token = sample_next_token(logits, rng, temperature=1.0, top_k=2)
        results.add(token.item())
    assert results.issubset({1, 2})

def test_sample_next_token_shape():
    """Test batch sampling output shape"""
    logits = torch.randn(4, 100)  # (B=4, vocab=100)
    rng = torch.Generator()
    rng.manual_seed(0)
    tokens = sample_next_token(logits, rng, temperature=1.0)
    assert tokens.shape == (4, 1)

def test_use_calculator_math():
    """Test math expressions"""
    assert use_calculator("2 + 3") == 5
    assert use_calculator("10 * 5") == 50
    assert use_calculator("100 / 4") == 25.0
    assert use_calculator("(3 + 4) * 2") == 14

def test_use_calculator_count():
    """Test .count() string method"""
    assert use_calculator("'strawberry'.count('r')") == 3
    assert use_calculator("'hello'.count('l')") == 2

def test_use_calculator_safety():
    """Test safety restrictions"""
    assert use_calculator("2 ** 10") is None  # ** forbidden
    assert use_calculator("__import__('os')") is None  # dangerous operation forbidden
    assert use_calculator("open('file')") is None

def test_use_calculator_commas():
    """Test removal of thousand separators"""
    assert use_calculator("1,000 + 2,000") == 3000
```
