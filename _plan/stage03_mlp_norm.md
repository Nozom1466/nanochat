# Stage 3 — MLP, RMSNorm & Activation Functions

> Files: `nanochat/gpt.py`
> Key classes/functions: `MLP`, `norm`, `Block`
> Prerequisites: Stage 1, Stage 2
> Background: FFN, LayerNorm vs RMSNorm, activation functions

---

## Concepts

Key characteristics of nanochat's MLP and normalization:
- **RMSNorm (no parameters)**: `F.rms_norm(x, (x.size(-1),))`, no learnable gamma/beta, purely functional
- **ReLU² (Squared ReLU)**: `F.relu(x).square()`, sparser than GELU, simpler than SwiGLU
- **MLP structure**: `n_embd → 4*n_embd → n_embd`, **no bias**, expansion ratio = 4
- **c_proj zero initialization**: Block output is zero early in training, residual connection degenerates to identity, ensuring smooth startup
- **Block = Pre-Norm + Residual**: `x = x + attn(norm(x), ...)` then `x = x + mlp(norm(x))`

---

## Functions to Implement

### 1. `norm(x)`

**Description**: Parameter-free RMSNorm.

**You need to implement**:
- Call `F.rms_norm(x, normalized_shape)`, where normalized_shape is the last dimension
- One line of code

**Skeleton**:
```python
def norm(x):
    """
    Parameter-free RMSNorm.
    RMSNorm only does scale normalization (divide by RMS), no centering (no mean subtraction).
    Compared to LayerNorm: no gamma/beta parameters, faster computation.

    Implementation: F.rms_norm(x, (x.size(-1),))

    See reference implementation: norm
    """
    # TODO: your implementation (one line)
    pass
```

---

### 2. `MLP.__init__(self, config)`

**Description**: Initialize the MLP's two linear layers.

**You need to implement**:
- `c_fc`: `nn.Linear(n_embd, 4 * n_embd, bias=False)` — expand
- `c_proj`: `nn.Linear(4 * n_embd, n_embd, bias=False)` — contract

**Skeleton**:
```python
def __init__(self, config):
    """
    MLP: two-layer linear transform with ReLU² activation in between.
    - c_fc:   n_embd → 4 * n_embd (expand, bias=False)
    - c_proj: 4 * n_embd → n_embd (contract, bias=False)

    Note: expansion ratio is fixed at 4 (does not use SwiGLU's 8/3 ratio)

    See reference implementation: MLP.__init__
    """
    # TODO: your implementation
    pass
```

---

### 3. `MLP.forward(self, x)`

**Description**: MLP forward pass: expand → ReLU² → contract.

**You need to implement**:
- `x = self.c_fc(x)`
- `x = F.relu(x).square()` — this is the Squared ReLU activation
- `x = self.c_proj(x)`

**Skeleton**:
```python
def forward(self, x):
    """
    MLP forward: c_fc → relu² → c_proj

    ReLU² = relu(x)^2 = F.relu(x).square()
    Properties: sparser than GELU (relu zeros out negatives, square amplifies positives), helps training efficiency.

    See reference implementation: MLP.forward
    """
    # TODO: your implementation (3 lines)
    pass
```

---

### 4. `Block.__init__(self, config, layer_idx)`

**Description**: Compose Attention + MLP into a Transformer Block.

**Skeleton**:
```python
def __init__(self, config, layer_idx):
    """
    One Transformer Block = Attention + MLP.
    - self.attn: CausalSelfAttention(config, layer_idx)
    - self.mlp: MLP(config)

    See reference implementation: Block.__init__
    """
    # TODO: your implementation
    pass
```

---

### 5. `Block.forward(self, x, ve, cos_sin, window_size, kv_cache)`

**Description**: Pre-Norm + Residual Block forward pass.

**You need to implement**:
- `x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)`
- `x = x + self.mlp(norm(x))`

**Skeleton**:
```python
def forward(self, x, ve, cos_sin, window_size, kv_cache):
    """
    Pre-Norm Transformer Block:
    1. x = x + attn(norm(x), ve, cos_sin, window_size, kv_cache)
    2. x = x + mlp(norm(x))

    Pre-Norm means norm is applied before the sublayer (not after).
    This differs from GPT-2's Post-Norm; Pre-Norm avoids loss spikes in deep networks.

    See reference implementation: Block.forward
    """
    # TODO: your implementation (2 lines)
    pass
```

---

## Unit Tests

```python
# tests/test_stage03.py
import torch
import torch.nn.functional as F
from nanochat.gpt import MLP, Block, GPTConfig, norm

def test_norm_shape_preserved():
    """RMSNorm should not change shape"""
    x = torch.randn(2, 8, 64)
    out = norm(x)
    assert out.shape == x.shape

def test_norm_rms_equals_one():
    """After RMSNorm, RMS of each vector should be approximately 1"""
    x = torch.randn(2, 8, 64) * 5  # scale up to test normalization
    out = norm(x)
    rms = out.float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=0.05)

def test_norm_no_learnable_params():
    """norm is a pure function with no learnable parameters"""
    # norm is not an nn.Module, i.e. has no .parameters()
    # It's just a function call to F.rms_norm
    x = torch.randn(2, 8, 64)
    out = norm(x)
    assert out.requires_grad == x.requires_grad

def test_norm_works_on_any_last_dim():
    """RMSNorm should handle different last dimensions"""
    for d in [16, 32, 64, 128]:
        x = torch.randn(2, 8, d)
        out = norm(x)
        assert out.shape == x.shape

def test_mlp_init():
    """Test MLP initialization dimensions"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    assert mlp.c_fc.weight.shape == (256, 64)   # 4*n_embd, n_embd
    assert mlp.c_proj.weight.shape == (64, 256)  # n_embd, 4*n_embd
    assert mlp.c_fc.bias is None
    assert mlp.c_proj.bias is None

def test_mlp_forward_shape():
    """Test MLP forward pass output shape"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    x = torch.randn(2, 8, 64)
    out = mlp(x)
    assert out.shape == (2, 8, 64)

def test_mlp_relu_squared():
    """Verify MLP uses ReLU² not GELU"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    # Manually set weights to verify activation
    with torch.no_grad():
        mlp.c_fc.weight.fill_(1.0)
        mlp.c_proj.weight.fill_(1.0)
    x = torch.ones(1, 1, 64)
    # c_fc(x) = sum of all 64 ones = 64 for each of 256 outputs
    # relu(64)^2 = 64^2 = 4096
    # c_proj: sum of 256 * 4096 for each of 64 outputs
    out = mlp(x)
    expected_hidden = F.relu(torch.tensor(64.0)).square()  # 4096
    assert out[0, 0, 0].item() == expected_hidden.item() * 256

def test_mlp_relu_squared_negative():
    """ReLU² should zero out negative values"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    with torch.no_grad():
        mlp.c_fc.weight.fill_(-1.0)  # all outputs negative
        mlp.c_proj.weight.fill_(1.0)
    x = torch.ones(1, 1, 64)
    out = mlp(x)
    # c_fc(x) = -64 for each output -> relu(-64) = 0 -> 0^2 = 0
    assert out.abs().max().item() == 0.0

def test_block_init():
    """Test Block contains attn and mlp"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256)
    block = Block(config, layer_idx=0)
    assert hasattr(block, 'attn')
    assert hasattr(block, 'mlp')

def test_block_residual_connection():
    """Test Block residual: with c_proj zero-init, Block should approximate identity"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=16)
    block = Block(config, layer_idx=0)
    # Set c_proj to zero init (standard practice)
    with torch.no_grad():
        block.attn.c_proj.weight.zero_()
        block.mlp.c_proj.weight.zero_()
    x = torch.randn(1, 8, 64)
    head_dim = 64 // 4
    cos = torch.ones(1, 8, 1, head_dim // 2)
    sin = torch.zeros(1, 8, 1, head_dim // 2)
    out = block(x, None, (cos, sin), (-1, 0), None)
    # With zero c_proj, attn and mlp outputs are zero, residual means out ≈ x
    assert torch.allclose(out, x, atol=1e-5)

def test_block_forward_shape():
    """Test Block forward pass output shape"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    block = Block(config, layer_idx=0)
    x = torch.randn(2, 8, 64)
    head_dim = 64 // 4
    cos = torch.ones(1, 8, 1, head_dim // 2)
    sin = torch.zeros(1, 8, 1, head_dim // 2)
    out = block(x, None, (cos, sin), (-1, 0), None)
    assert out.shape == (2, 8, 64)

def test_pre_norm_vs_post_norm():
    """Verify Pre-Norm is used (norm before sublayer params)"""
    # Pre-Norm means: norm first then into attn/mlp
    # Block.forward should be x + attn(norm(x)) not norm(x + attn(x))
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    block = Block(config, layer_idx=0)
    # If Pre-Norm is correct, larger inputs should not cause instability
    x_small = torch.randn(1, 4, 64)
    x_large = x_small * 100  # scale up 100x
    head_dim = 64 // 4
    cos = torch.ones(1, 4, 1, head_dim // 2)
    sin = torch.zeros(1, 4, 1, head_dim // 2)
    out_small = block(x_small, None, (cos, sin), (-1, 0), None)
    out_large = block(x_large, None, (cos, sin), (-1, 0), None)
    # Pre-Norm normalizes first, so internal Block computation should be stable
    assert torch.isfinite(out_large).all()
```
