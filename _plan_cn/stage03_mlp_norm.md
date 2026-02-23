# Stage 3 — MLP、RMSNorm 与激活函数

> 文件：`nanochat/gpt.py`
> 关注类/函数：`MLP`, `norm`, `Block`
> 前置：Stage 1, Stage 2
> 前置知识：FFN, LayerNorm vs RMSNorm, 激活函数

---

## 概念说明

nanochat 的 MLP 和归一化的特点：
- **RMSNorm（无参数）**：`F.rms_norm(x, (x.size(-1),))`，没有可学习的 gamma/beta，纯函数式
- **ReLU² (Squared ReLU)**：`F.relu(x).square()`，比 GELU 更稀疏，比 SwiGLU 更简单
- **MLP 结构**：`n_embd → 4*n_embd → n_embd`，**无 bias**，expansion ratio = 4
- **c_proj 零初始化**：训练初期 Block 输出为零，残差连接退化为恒等变换，保证平滑启动
- **Block = Pre-Norm + Residual**：`x = x + attn(norm(x), ...)` 然后 `x = x + mlp(norm(x))`

---

## 挖空函数清单

### 1. `norm(x)`

**功能描述**：无参数的 RMSNorm。

**你需要完成**：
- 调用 `F.rms_norm(x, normalized_shape)`，normalized_shape 是最后一个维度
- 一行代码

**挖空注释**：
```python
def norm(x):
    """
    无参数 RMSNorm。
    RMSNorm 只做尺度归一化（除以 RMS），不做中心化（不减均值）。
    相比 LayerNorm：没有 gamma/beta 参数，计算更快。

    实现：F.rms_norm(x, (x.size(-1),))

    参考 reference 实现中的 norm 函数
    """
    # TODO: 你的实现（一行）
    pass
```

---

### 2. `MLP.__init__(self, config)`

**功能描述**：初始化 MLP 的两个线性层。

**你需要完成**：
- `c_fc`: `nn.Linear(n_embd, 4 * n_embd, bias=False)` — 升维
- `c_proj`: `nn.Linear(4 * n_embd, n_embd, bias=False)` — 降维

**挖空注释**：
```python
def __init__(self, config):
    """
    MLP: 两层线性变换，中间用 ReLU² 激活。
    - c_fc:   n_embd → 4 * n_embd (升维, bias=False)
    - c_proj: 4 * n_embd → n_embd (降维, bias=False)

    注意：expansion ratio 固定为 4（不使用 SwiGLU 的 8/3 比例）

    参考 reference 实现中的 MLP.__init__
    """
    # TODO: 你的实现
    pass
```

---

### 3. `MLP.forward(self, x)`

**功能描述**：MLP 前向传播：升维 → ReLU² → 降维。

**你需要完成**：
- `x = self.c_fc(x)`
- `x = F.relu(x).square()` — 这是 Squared ReLU 激活函数
- `x = self.c_proj(x)`

**挖空注释**：
```python
def forward(self, x):
    """
    MLP 前向: c_fc → relu² → c_proj

    ReLU² = relu(x)^2 = F.relu(x).square()
    特点：比 GELU 更稀疏（relu 把负值清零，square 放大正值），有助于训练效率。

    参考 reference 实现中的 MLP.forward
    """
    # TODO: 你的实现（3 行）
    pass
```

---

### 4. `Block.__init__(self, config, layer_idx)`

**功能描述**：组合 Attention + MLP 为一个 Transformer Block。

**挖空注释**：
```python
def __init__(self, config, layer_idx):
    """
    一个 Transformer Block = Attention + MLP。
    - self.attn: CausalSelfAttention(config, layer_idx)
    - self.mlp: MLP(config)

    参考 reference 实现中的 Block.__init__
    """
    # TODO: 你的实现
    pass
```

---

### 5. `Block.forward(self, x, ve, cos_sin, window_size, kv_cache)`

**功能描述**：Pre-Norm + Residual 的 Block 前向传播。

**你需要完成**：
- `x = x + self.attn(norm(x), ve, cos_sin, window_size, kv_cache)`
- `x = x + self.mlp(norm(x))`

**挖空注释**：
```python
def forward(self, x, ve, cos_sin, window_size, kv_cache):
    """
    Pre-Norm Transformer Block:
    1. x = x + attn(norm(x), ve, cos_sin, window_size, kv_cache)
    2. x = x + mlp(norm(x))

    Pre-Norm 意味着 norm 在子层之前（而非之后）。
    这与 GPT-2 的 Post-Norm 不同，Pre-Norm 可以避免深层网络的 loss spike。

    参考 reference 实现中的 Block.forward
    """
    # TODO: 你的实现（2 行）
    pass
```

---

## 单元测试

```python
# tests/test_stage03.py
import torch
import torch.nn.functional as F
from nanochat.gpt import MLP, Block, GPTConfig, norm

def test_norm_shape_preserved():
    """RMSNorm 不改变形状"""
    x = torch.randn(2, 8, 64)
    out = norm(x)
    assert out.shape == x.shape

def test_norm_rms_equals_one():
    """RMSNorm 后每个向量的 RMS 应约等于 1"""
    x = torch.randn(2, 8, 64) * 5  # 放大以测试归一化
    out = norm(x)
    rms = out.float().pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=0.05)

def test_norm_no_learnable_params():
    """norm 是纯函数，没有可学习参数"""
    # norm 不是 nn.Module, 即没有 .parameters()
    # 它只是一个函数调用 F.rms_norm
    x = torch.randn(2, 8, 64)
    out = norm(x)
    assert out.requires_grad == x.requires_grad

def test_norm_works_on_any_last_dim():
    """RMSNorm 应该能处理不同最后维度"""
    for d in [16, 32, 64, 128]:
        x = torch.randn(2, 8, d)
        out = norm(x)
        assert out.shape == x.shape

def test_mlp_init():
    """测试 MLP 初始化的维度"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    assert mlp.c_fc.weight.shape == (256, 64)   # 4*n_embd, n_embd
    assert mlp.c_proj.weight.shape == (64, 256)  # n_embd, 4*n_embd
    assert mlp.c_fc.bias is None
    assert mlp.c_proj.bias is None

def test_mlp_forward_shape():
    """测试 MLP 前向传播的输出形状"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    x = torch.randn(2, 8, 64)
    out = mlp(x)
    assert out.shape == (2, 8, 64)

def test_mlp_relu_squared():
    """验证 MLP 使用的是 ReLU² 而非 GELU"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    # 手动设置权重来验证激活函数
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
    """ReLU² 应该将负值变为零"""
    config = GPTConfig(n_embd=64)
    mlp = MLP(config)
    with torch.no_grad():
        mlp.c_fc.weight.fill_(-1.0)  # 所有输出为负
        mlp.c_proj.weight.fill_(1.0)
    x = torch.ones(1, 1, 64)
    out = mlp(x)
    # c_fc(x) = -64 for each output -> relu(-64) = 0 -> 0^2 = 0
    assert out.abs().max().item() == 0.0

def test_block_init():
    """测试 Block 包含 attn 和 mlp"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256)
    block = Block(config, layer_idx=0)
    assert hasattr(block, 'attn')
    assert hasattr(block, 'mlp')

def test_block_residual_connection():
    """测试 Block 的残差连接：c_proj 零初始化时，Block 应近似恒等"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=16)
    block = Block(config, layer_idx=0)
    # 将 c_proj 设为零初始化（标准做法）
    with torch.no_grad():
        block.attn.c_proj.weight.zero_()
        block.mlp.c_proj.weight.zero_()
    x = torch.randn(1, 8, 64)
    head_dim = 64 // 4
    cos = torch.ones(1, 8, 1, head_dim // 2)
    sin = torch.zeros(1, 8, 1, head_dim // 2)
    out = block(x, None, (cos, sin), (-1, 0), None)
    # c_proj 为零时，attn 和 mlp 的输出为零，残差连接意味着 out ≈ x
    assert torch.allclose(out, x, atol=1e-5)

def test_block_forward_shape():
    """测试 Block 前向传播的输出形状"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    block = Block(config, layer_idx=0)
    x = torch.randn(2, 8, 64)
    head_dim = 64 // 4
    cos = torch.ones(1, 8, 1, head_dim // 2)
    sin = torch.zeros(1, 8, 1, head_dim // 2)
    out = block(x, None, (cos, sin), (-1, 0), None)
    assert out.shape == (2, 8, 64)

def test_pre_norm_vs_post_norm():
    """验证使用的是 Pre-Norm（norm 在子层参数之前）"""
    # Pre-Norm 意味着先 norm 再进入 attn/mlp
    # 观察 Block.forward 代码，应该是 x + attn(norm(x)) 而非 norm(x + attn(x))
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    block = Block(config, layer_idx=0)
    # 如果 Pre-Norm 实现正确，更大的输入不应导致不稳定
    x_small = torch.randn(1, 4, 64)
    x_large = x_small * 100  # 放大 100 倍
    head_dim = 64 // 4
    cos = torch.ones(1, 4, 1, head_dim // 2)
    sin = torch.zeros(1, 4, 1, head_dim // 2)
    out_small = block(x_small, None, (cos, sin), (-1, 0), None)
    out_large = block(x_large, None, (cos, sin), (-1, 0), None)
    # Pre-Norm 会先归一化，所以 Block 内部的计算应该是稳定的
    assert torch.isfinite(out_large).all()
```
