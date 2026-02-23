# Stage 1 — GPT Model Architecture & Forward Pass

> Files: `nanochat/gpt.py`
> Key classes: `GPTConfig`, `Block`, `GPT`
> Prerequisites: Transformer basics, residual connections, Language Modeling

---

## Concepts

nanochat's GPT differs significantly from classic GPT-2, adopting all standard modern LLM design choices:
- **No learnable positional encoding** — relies on RoPE (implemented in Stage 2)
- **RMSNorm (no learnable parameters)** replaces LayerNorm, Pre-Norm structure
- **Untied embedding**: input embedding `wte` and output head `lm_head` use independent weight matrices
- **Per-layer learnable scalars**: `resid_lambdas` (residual scaling) and `x0_lambdas` (skip connection to initial embedding)
- **Value Embedding (ResFormer)**: alternating layers inject additional value embeddings
- **Logit Soft Capping**: `softcap * tanh(logits / softcap)` constrains outputs to a bounded range
- **Meta device initialization**: `__init__` only defines shapes, `init_weights()` performs the actual initialization

---

## Functions to Implement

### 1. `GPT.__init__(self, config, pad_vocab_size_to=64)`

**Description**: Build the GPT model skeleton on meta device. Note that on meta device there is only shape/dtype, no actual data.

**You need to implement**:
- Round up `vocab_size` to the nearest multiple of `pad_vocab_size_to` (tensor core efficiency optimization)
- Build `self.transformer` ModuleDict containing:
  - `wte`: `nn.Embedding(padded_vocab_size, n_embd)` — token embedding
  - `h`: `nn.ModuleList([Block(...) for ...])` — n_layer Transformer Blocks
- Build `self.lm_head`: `nn.Linear(n_embd, padded_vocab_size, bias=False)` — output head (untied from wte)
- Create per-layer learnable scalars: `self.resid_lambdas` (nn.Parameter, shape=[n_layer]) and `self.x0_lambdas`
- Create value embeddings: `self.value_embeds` ModuleDict, only for layers where `has_ve(i, n_layer)` returns True, each is `nn.Embedding(padded_vocab_size, kv_dim)`
- Precompute rotary embeddings and register via `register_buffer` (persistent=False, not saved to checkpoint)

**Skeleton**:
```python
def __init__(self, config, pad_vocab_size_to=64):
    """
    Runs inside a meta device context! Only shapes and dtypes, no actual data.
    Real parameter initialization happens in init_weights().

    Components to build:
    - self.transformer: ModuleDict with 'wte' (Embedding) and 'h' (ModuleList of Blocks)
    - self.lm_head: Linear (padded_vocab_size, untied from wte)
    - self.resid_lambdas, self.x0_lambdas: per-layer learnable scalars (nn.Parameter)
    - self.value_embeds: ModuleDict of Embeddings for alternating layers
    - self.cos, self.sin: rotary embedding buffers (register_buffer, persistent=False)

    Vocab padding: padded = ceil(vocab_size / pad_vocab_size_to) * pad_vocab_size_to
    Value embed layers: only where has_ve(layer_idx, n_layer) returns True
    kv_dim = n_kv_head * head_dim, where head_dim = n_embd // n_head

    See reference implementation: GPT.__init__
    """
    # TODO: your implementation
    pass
```

---

### 2. `GPT.init_weights(self)`

**Description**: Initialize all model parameters on the actual device. This pairs with the meta device `__init__`.

**You need to implement**:
- `wte` embedding: `Normal(0, 1.0)`
- `lm_head`: `Normal(0, 0.001)` (very small init so initial logits are near-uniform)
- For each Block:
  - `c_q, c_k, c_v, c_fc`: `Uniform(-s, s)` where `s = sqrt(3) * n_embd^{-0.5}`
  - `c_proj (attn), c_proj (mlp)`: **all zeros** (Block contributes nothing early in training for smooth startup)
- `resid_lambdas` filled with 1.0, `x0_lambdas` filled with 0.1
- Value embeddings: `Uniform(-s, s)` (same as c_v)
- VE gate weights: all zeros (so sigmoid(0)=0.5, ×2=1.0, identity at init)
- Recompute rotary embeddings (this time on the real device)
- Convert embeddings to bfloat16 (if on CUDA)

**Skeleton**:
```python
@torch.no_grad()
def init_weights(self):
    """
    Initialization strategy (paired with meta device __init__):
    - wte: Normal(0, 1.0)
    - lm_head: Normal(0, 0.001)
    - attention/mlp input layers (c_q, c_k, c_v, c_fc): Uniform(-s, s), s = sqrt(3) / sqrt(n_embd)
    - attention/mlp output layers (c_proj): all zeros
    - resid_lambdas: 1.0, x0_lambdas: 0.1
    - value_embeds: Uniform(-s, s), ve_gate: all zeros
    - rotary embeddings: recomputed on real device
    - Convert embeddings to bfloat16 on CUDA

    See reference implementation: GPT.init_weights
    """
    # TODO: your implementation
    pass
```

---

### 3. `GPT.forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean')`

**Description**: End-to-end forward pass from token ids to logits/loss.

**You need to implement**:
1. Slice rotary buffer to current sequence length `(cos, sin)`, adding KV cache position offset during inference
2. `wte(idx)` → `norm(x)` → save `x0`
3. For each layer `i`:
   - `x = resid_lambdas[i] * x + x0_lambdas[i] * x0` (per-layer residual mixing)
   - Look up whether this layer has a value embedding → pass to Block
   - `x = block(x, ve, cos_sin, window_sizes[i], kv_cache)`
4. Final `norm(x)` → `lm_head(x)` → trim to `vocab_size` (remove padding) → cast to float32 → logit soft capping
5. If targets provided: `cross_entropy(logits, targets)`; otherwise return logits

**Skeleton**:
```python
def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
    """
    End-to-end forward pass: token ids → logits/loss

    Flow:
    1. Slice rotary embeddings (account for kv_cache position offset)
    2. x = norm(wte(idx)), save x0
    3. For each layer i: x = resid_lambdas[i]*x + x0_lambdas[i]*x0, then pass through Block
    4. norm(x) → lm_head → trim padding → float32 → softcap*tanh(logits/softcap)
    5. Compute cross_entropy loss if targets provided, otherwise return logits

    softcap = 15 (constrains logits to [-15, 15])
    Logit trimming: logits[..., :config.vocab_size] (remove vocab padding)

    See reference implementation: GPT.forward
    """
    # TODO: your implementation
    pass
```

---

### 4. `has_ve(layer_idx, n_layer)`

**Description**: Determine whether a given layer should have a Value Embedding. Rule: alternating layers have VE, and the last layer is always included.

**Skeleton**:
```python
def has_ve(layer_idx, n_layer):
    """
    Returns True if this layer should have a Value Embedding.
    Rule: alternating layers, last layer always included.
    Hint: compare layer_idx % 2 with (n_layer - 1) % 2.

    See reference implementation: has_ve
    """
    # TODO: your implementation (one line)
    pass
```

---

### 5. `GPT._compute_window_sizes(self, config)`

**Description**: Compute per-layer sliding window sizes based on the `window_pattern` string.

**You need to implement**:
- Tile the pattern string (e.g. "SSSL") across all layers
- L → `(sequence_len, 0)` (full context), S → `(sequence_len // 2, 0)` (half context)
- Force the last layer to L

**Skeleton**:
```python
def _compute_window_sizes(self, config):
    """
    Compute per-layer sliding window sizes. Returns list of (left, right) tuples.
    - L: full context (sequence_len, 0)
    - S: half context (sequence_len // 2, 0)
    - Pattern string is tiled across layers, last layer forced to L

    See reference implementation: GPT._compute_window_sizes
    """
    # TODO: your implementation
    pass
```

---

### 6. `GPT.estimate_flops(self)`

**Description**: Estimate per-token FLOPs (forward + backward) for the model.

**You need to implement**:
- Each matmul parameter contributes 6 FLOPs/token (2 forward + 4 backward)
- Exclude non-matmul parameters (embeddings, value_embeds, scalars)
- Add attention-internal Q@K matmul: per layer `12 * n_head * head_dim * effective_seq_len`
- Sliding window layers have effective_seq_len capped by window_size

**Skeleton**:
```python
def estimate_flops(self):
    """
    Estimate per-token FLOPs (fwd+bwd).
    - matmul params: 6 * (total_params - non_matmul_params)
    - attention: sum over layers of 12 * n_head * head_dim * min(window, seq_len)

    See reference implementation: GPT.estimate_flops
    """
    # TODO: your implementation
    pass
```

---

### 7. `GPT.setup_optimizer(self, ...)`

**Description**: Partition model parameters into 6 groups and configure the hybrid MuonAdamW optimizer.

**You need to implement**:
- Separate parameters: `matrix_params` (all params in transformer.h), `embedding_params` (wte), `lm_head_params`, `value_embeds_params`, `resid_params`, `x0_params`
- Scale AdamW learning rates by `(model_dim / 768)^{-0.5}`
- Group Muon parameters by shape (stack same-shape params together)
- Choose `MuonAdamW` or `DistMuonAdamW` based on DDP status

**Skeleton**:
```python
def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                    weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
    """
    Build hybrid optimizer with 6 parameter groups:
    1. lm_head → AdamW (unembedding_lr * scale)
    2. wte → AdamW (embedding_lr * scale)
    3. value_embeds → AdamW (embedding_lr * scale)
    4. resid_lambdas → AdamW (scalar_lr * 0.01)
    5. x0_lambdas → AdamW (scalar_lr, beta1=0.96)
    6. transformer matrices → Muon (grouped by shape, matrix_lr)

    lr scale = (model_dim / 768) ^ -0.5
    Use DistMuonAdamW for DDP, otherwise MuonAdamW

    See reference implementation: GPT.setup_optimizer
    """
    # TODO: your implementation
    pass
```

---

## Unit Tests

```python
# tests/test_stage01.py
import torch
from nanochat.gpt import GPT, GPTConfig, has_ve

def test_has_ve():
    """Test value embedding layer selection logic"""
    # 12-layer model: last layer (11) always has VE
    assert has_ve(11, 12) == True
    # Alternating rule
    for i in range(12):
        expected = (i % 2 == 11 % 2)
        assert has_ve(i, 12) == expected, f"layer {i} failed"
    # Odd number of layers
    assert has_ve(4, 5) == True  # last layer

def test_gpt_config_defaults():
    """Test GPTConfig default values"""
    config = GPTConfig()
    assert config.n_layer == 12
    assert config.n_embd == 768
    assert config.vocab_size == 32768
    assert config.window_pattern == "SSSL"

def test_gpt_init_meta_device():
    """Test meta device init: shapes only, no data"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256)
    with torch.device("meta"):
        model = GPT(config)
    # Verify modules exist
    assert hasattr(model.transformer, 'wte')
    assert hasattr(model.transformer, 'h')
    assert len(model.transformer.h) == 4
    assert hasattr(model, 'lm_head')
    assert model.resid_lambdas.shape == (4,)
    assert model.x0_lambdas.shape == (4,)

def test_gpt_init_weights_and_forward():
    """Test full initialization and forward pass"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    # Verify initialization values
    assert model.resid_lambdas.data.allclose(torch.ones(4))
    assert model.x0_lambdas.data.allclose(torch.full((4,), 0.1))
    # Verify c_proj zero init
    for block in model.transformer.h:
        assert block.attn.c_proj.weight.abs().max() == 0.0
        assert block.mlp.c_proj.weight.abs().max() == 0.0
    # Forward pass
    idx = torch.randint(0, 256, (2, 16))
    logits = model(idx)
    assert logits.shape == (2, 16, 256)  # trimmed to vocab_size, not padded
    assert logits.dtype == torch.float32  # logits are in float32

def test_gpt_forward_with_loss():
    """Test forward pass with targets returns loss"""
    config = GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 256, (2, 16))
    targets = torch.randint(0, 256, (2, 16))
    loss = model(idx, targets)
    assert loss.shape == ()  # scalar loss
    assert loss.item() > 0  # positive loss

def test_softcap_clamps_logits():
    """Test logit soft capping constrains logits to [-15, 15]"""
    config = GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 256, (1, 8))
    logits = model(idx)
    assert logits.max().item() <= 15.0
    assert logits.min().item() >= -15.0

def test_window_sizes():
    """Test sliding window size computation"""
    config = GPTConfig(n_layer=8, sequence_len=2048, window_pattern="SSSL")
    with torch.device("meta"):
        model = GPT(config)
    ws = model.window_sizes
    assert len(ws) == 8
    # Pattern SSSL tiles as: S,S,S,L, S,S,S,L -> but last layer forced to L
    assert ws[0] == (1024, 0)  # S
    assert ws[1] == (1024, 0)  # S
    assert ws[2] == (1024, 0)  # S
    assert ws[3] == (2048, 0)  # L
    assert ws[7] == (2048, 0)  # last layer forced L

def test_estimate_flops():
    """Test FLOPs estimation returns a positive number"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    flops = model.estimate_flops()
    assert flops > 0
    assert isinstance(flops, (int, float))

def test_vocab_padding():
    """Test vocab padding rounds up"""
    config = GPTConfig(vocab_size=100, n_layer=2, n_embd=64, n_head=4, n_kv_head=4)
    with torch.device("meta"):
        model = GPT(config)
    # wte and lm_head dimensions should be padded
    padded = 128  # ceil(100 / 64) * 64 = 128
    assert model.transformer.wte.num_embeddings == padded
    assert model.lm_head.out_features == padded
    # But forward output is trimmed to original vocab_size
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 100, (1, 4))
    logits = model(idx)
    assert logits.shape[-1] == 100  # trimmed to vocab_size

def test_value_embeds_alternating():
    """Test value embeddings exist only on alternating layers"""
    config = GPTConfig(n_layer=6, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256)
    with torch.device("meta"):
        model = GPT(config)
    for i in range(6):
        if has_ve(i, 6):
            assert str(i) in model.value_embeds
        else:
            assert str(i) not in model.value_embeds
```
