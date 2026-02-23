# Stage 1 — GPT 模型整体架构与前向传播

> 文件：`nanochat/gpt.py`
> 关注类：`GPTConfig`, `Block`, `GPT`
> 前置知识：Transformer 基础、残差连接、Language Modeling

---

## 概念说明

nanochat 的 GPT 与经典 GPT-2 有显著差异，它采用了现代 LLM 的所有标准设计：
- **没有可学习的位置编码**，依赖 RoPE（Stage 2 实现）
- **RMSNorm（无可学习参数）** 代替 LayerNorm，Pre-Norm 结构
- **Untied embedding**：输入嵌入 `wte` 和输出头 `lm_head` 使用独立的权重矩阵
- **Per-layer 可学习标量**：`resid_lambdas`（残差缩放）和 `x0_lambdas`（跳连到初始 embedding）
- **Value Embedding (ResFormer)**：交替层级注入额外的 value embedding
- **Logit Soft Capping**：`softcap * tanh(logits / softcap)` 将输出约束在有限范围
- **Meta device 初始化**：`__init__` 只定义形状，`init_weights()` 做真正初始化

---

## 挖空函数清单

### 1. `GPT.__init__(self, config, pad_vocab_size_to=64)`

**功能描述**：在 meta device 上构建 GPT 模型骨架。注意 meta device 上只有形状/dtype，无实际数据。

**你需要完成**：
- 将 `vocab_size` 向上对齐到 `pad_vocab_size_to` 的倍数（tensor core 效率优化）
- 构建 `self.transformer` ModuleDict，包含：
  - `wte`: `nn.Embedding(padded_vocab_size, n_embd)` — 词嵌入
  - `h`: `nn.ModuleList([Block(...) for ...])` — n_layer 个 Transformer Block
- 构建 `self.lm_head`: `nn.Linear(n_embd, padded_vocab_size, bias=False)` — 输出头（与 wte 不共享）
- 创建 per-layer 可学习标量：`self.resid_lambdas` (nn.Parameter, shape=[n_layer]) 和 `self.x0_lambdas`
- 创建 value embedding：`self.value_embeds` ModuleDict，只在 `has_ve(i, n_layer)` 为 True 的层创建 `nn.Embedding(padded_vocab_size, kv_dim)`
- 预计算 rotary embeddings 并用 `register_buffer` 注册（persistent=False，不保存到 checkpoint）

**挖空注释**：
```python
def __init__(self, config, pad_vocab_size_to=64):
    """
    在 meta device context 中运行！只有形状和 dtype，没有实际数据。
    真正的参数初始化在 init_weights() 中完成。

    需要构建：
    - self.transformer: ModuleDict with 'wte' (Embedding) and 'h' (ModuleList of Blocks)
    - self.lm_head: Linear (padded_vocab_size, untied from wte)
    - self.resid_lambdas, self.x0_lambdas: per-layer learnable scalars (nn.Parameter)
    - self.value_embeds: ModuleDict of Embeddings for alternating layers
    - self.cos, self.sin: rotary embedding buffers (register_buffer, persistent=False)

    Vocab padding: padded = ceil(vocab_size / pad_vocab_size_to) * pad_vocab_size_to
    Value embed layers: only where has_ve(layer_idx, n_layer) returns True
    kv_dim = n_kv_head * head_dim, where head_dim = n_embd // n_head

    参考 reference 实现中的 GPT.__init__
    """
    # TODO: 你的实现
    pass
```

---

### 2. `GPT.init_weights(self)`

**功能描述**：在实际 device 上初始化所有模型参数。这是与 meta device `__init__` 配对的方法。

**你需要完成**：
- `wte` embedding: `Normal(0, 1.0)`
- `lm_head`: `Normal(0, 0.001)`（很小的初始化，让初始 logits 接近均匀）
- 每个 Block 中：
  - `c_q, c_k, c_v, c_fc`: `Uniform(-s, s)`，其中 `s = sqrt(3) * n_embd^{-0.5}`
  - `c_proj (attn), c_proj (mlp)`: **全零**（训练初期 Block 贡献为零，平滑启动）
- `resid_lambdas` 填充 1.0，`x0_lambdas` 填充 0.1
- Value embeddings: `Uniform(-s, s)`（同 c_v）
- VE gate weights: 全零（让 sigmoid(0)=0.5, ×2=1.0，初始为恒等）
- 重新计算 rotary embeddings（这次在真实 device 上）
- 将 embeddings 转为 bfloat16（如果在 CUDA 上）

**挖空注释**：
```python
@torch.no_grad()
def init_weights(self):
    """
    初始化策略（与 meta device __init__ 配对）：
    - wte: Normal(0, 1.0)
    - lm_head: Normal(0, 0.001)
    - attention/mlp 输入层 (c_q, c_k, c_v, c_fc): Uniform(-s, s), s = sqrt(3) / sqrt(n_embd)
    - attention/mlp 输出层 (c_proj): 全零
    - resid_lambdas: 1.0, x0_lambdas: 0.1
    - value_embeds: Uniform(-s, s), ve_gate: 全零
    - rotary embeddings: 在真实 device 上重新计算
    - CUDA 上将 embeddings 转 bfloat16

    参考 reference 实现中的 GPT.init_weights
    """
    # TODO: 你的实现
    pass
```

---

### 3. `GPT.forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean')`

**功能描述**：从 token ids 到 logits/loss 的端到端前向传播。

**你需要完成**：
1. 从 rotary buffer 中截取当前序列长度的 `(cos, sin)`，推理时需要加上 KV cache 的位置偏移
2. `wte(idx)` → `norm(x)` → 保存 `x0`
3. 对每一层 `i`：
   - `x = resid_lambdas[i] * x + x0_lambdas[i] * x0`（per-layer residual mixing）
   - 查找该层是否有 value embedding → 传入 Block
   - `x = block(x, ve, cos_sin, window_sizes[i], kv_cache)`
4. 最终 `norm(x)` → `lm_head(x)` → 裁剪到 `vocab_size`（去掉 padding 部分）→ 转 float32 → logit soft capping
5. 若有 targets: `cross_entropy(logits, targets)`；否则返回 logits

**挖空注释**：
```python
def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
    """
    端到端前向传播：token ids → logits/loss

    流程：
    1. 截取 rotary embeddings (考虑 kv_cache 位置偏移)
    2. x = norm(wte(idx)), 保存 x0
    3. 对每层 i: x = resid_lambdas[i]*x + x0_lambdas[i]*x0, 然后过 Block
    4. norm(x) → lm_head → 裁剪 padding → float32 → softcap*tanh(logits/softcap)
    5. 有 targets 时计算 cross_entropy loss，否则返回 logits

    softcap = 15（将 logits 范围限制在 [-15, 15]）
    logits 裁剪：logits[..., :config.vocab_size]（去掉 vocab padding）

    参考 reference 实现中的 GPT.forward
    """
    # TODO: 你的实现
    pass
```

---

### 4. `has_ve(layer_idx, n_layer)`

**功能描述**：判断某一层是否应该有 Value Embedding。规则是交替层有 VE，最后一层总是包含。

**挖空注释**：
```python
def has_ve(layer_idx, n_layer):
    """
    返回 True 当该层应有 Value Embedding。
    规则：交替层，且最后一层总是包含。
    提示：用 layer_idx % 2 与 (n_layer - 1) % 2 比较。

    参考 reference 实现中的 has_ve 函数
    """
    # TODO: 你的实现（一行）
    pass
```

---

### 5. `GPT._compute_window_sizes(self, config)`

**功能描述**：根据 `window_pattern` 字符串计算每层的 sliding window 大小。

**你需要完成**：
- 将 pattern 字符串（如 "SSSL"）tile 到每一层
- L → `(sequence_len, 0)`（全上下文），S → `(sequence_len // 2, 0)`（半上下文）
- 最后一层强制为 L

**挖空注释**：
```python
def _compute_window_sizes(self, config):
    """
    计算每层的 sliding window 大小。返回 list of (left, right) tuples。
    - L: full context (sequence_len, 0)
    - S: half context (sequence_len // 2, 0)
    - pattern 字符串按层 tile，最后一层强制 L

    参考 reference 实现中的 GPT._compute_window_sizes
    """
    # TODO: 你的实现
    pass
```

---

### 6. `GPT.estimate_flops(self)`

**功能描述**：估算模型每 token 的 FLOPs（前向 + 后向）。

**你需要完成**：
- 每个 matmul 参数贡献 6 FLOPs/token（2 forward + 4 backward）
- 排除非 matmul 参数（embeddings, value_embeds, scalars）
- 加上 attention 内部的 Q@K matmul：每层 `12 * n_head * head_dim * effective_seq_len`
- Sliding window 层的 effective_seq_len 被 window_size 截断

**挖空注释**：
```python
def estimate_flops(self):
    """
    估算每 token FLOPs (fwd+bwd)。
    - matmul params: 6 * (total_params - non_matmul_params)
    - attention: sum over layers of 12 * n_head * head_dim * min(window, seq_len)

    参考 reference 实现中的 GPT.estimate_flops
    """
    # TODO: 你的实现
    pass
```

---

### 7. `GPT.setup_optimizer(self, ...)`

**功能描述**：将模型参数分为 6 组，配置混合 MuonAdamW 优化器。

**你需要完成**：
- 分离参数：`matrix_params`（transformer.h 的所有参数）、`embedding_params`（wte）、`lm_head_params`、`value_embeds_params`、`resid_params`、`x0_params`
- AdamW 参数的 lr 做 `(model_dim / 768)^{-0.5}` 缩放
- Muon 参数按形状分组（相同形状的参数 stack 到一起）
- 根据 DDP 状态选择 `MuonAdamW` 或 `DistMuonAdamW`

**挖空注释**：
```python
def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                    weight_decay=0.0, adam_betas=(0.8, 0.95), scalar_lr=0.5):
    """
    构建混合优化器，6 个参数组：
    1. lm_head → AdamW (unembedding_lr * scale)
    2. wte → AdamW (embedding_lr * scale)
    3. value_embeds → AdamW (embedding_lr * scale)
    4. resid_lambdas → AdamW (scalar_lr * 0.01)
    5. x0_lambdas → AdamW (scalar_lr, beta1=0.96)
    6. transformer matrices → Muon (按形状分组, matrix_lr)

    lr scale = (model_dim / 768) ^ -0.5
    DDP 时用 DistMuonAdamW，否则 MuonAdamW

    参考 reference 实现中的 GPT.setup_optimizer
    """
    # TODO: 你的实现
    pass
```

---

## 单元测试

```python
# tests/test_stage01.py
import torch
from nanochat.gpt import GPT, GPTConfig, has_ve

def test_has_ve():
    """测试 value embedding 的层选择逻辑"""
    # 12 层模型：最后一层 (11) 总是有 VE
    assert has_ve(11, 12) == True
    # 交替规则
    for i in range(12):
        expected = (i % 2 == 11 % 2)
        assert has_ve(i, 12) == expected, f"layer {i} failed"
    # 奇数层数
    assert has_ve(4, 5) == True  # 最后一层

def test_gpt_config_defaults():
    """测试 GPTConfig 默认值"""
    config = GPTConfig()
    assert config.n_layer == 12
    assert config.n_embd == 768
    assert config.vocab_size == 32768
    assert config.window_pattern == "SSSL"

def test_gpt_init_meta_device():
    """测试 meta device 初始化：只有形状，无数据"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256)
    with torch.device("meta"):
        model = GPT(config)
    # 验证模块存在
    assert hasattr(model.transformer, 'wte')
    assert hasattr(model.transformer, 'h')
    assert len(model.transformer.h) == 4
    assert hasattr(model, 'lm_head')
    assert model.resid_lambdas.shape == (4,)
    assert model.x0_lambdas.shape == (4,)

def test_gpt_init_weights_and_forward():
    """测试完整的初始化和前向传播"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    # 验证初始化值
    assert model.resid_lambdas.data.allclose(torch.ones(4))
    assert model.x0_lambdas.data.allclose(torch.full((4,), 0.1))
    # 验证 c_proj 零初始化
    for block in model.transformer.h:
        assert block.attn.c_proj.weight.abs().max() == 0.0
        assert block.mlp.c_proj.weight.abs().max() == 0.0
    # 前向传播
    idx = torch.randint(0, 256, (2, 16))
    logits = model(idx)
    assert logits.shape == (2, 16, 256)  # 裁剪到 vocab_size，不是 padded
    assert logits.dtype == torch.float32  # logits 在 float32 中

def test_gpt_forward_with_loss():
    """测试带 targets 的前向传播返回 loss"""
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
    """测试 logit soft capping 将 logits 约束在 [-15, 15] 内"""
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
    """测试 sliding window size 计算"""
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
    """测试 FLOPs 估算返回正数"""
    config = GPTConfig(n_layer=4, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=32)
    with torch.device("meta"):
        model = GPT(config)
    flops = model.estimate_flops()
    assert flops > 0
    assert isinstance(flops, (int, float))

def test_vocab_padding():
    """测试 vocab padding 向上对齐"""
    config = GPTConfig(vocab_size=100, n_layer=2, n_embd=64, n_head=4, n_kv_head=4)
    with torch.device("meta"):
        model = GPT(config)
    # wte 和 lm_head 的维度应该是 padded 后的
    padded = 128  # ceil(100 / 64) * 64 = 128
    assert model.transformer.wte.num_embeddings == padded
    assert model.lm_head.out_features == padded
    # 但 forward 输出裁剪到原始 vocab_size
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 100, (1, 4))
    logits = model(idx)
    assert logits.shape[-1] == 100  # 裁剪到 vocab_size

def test_value_embeds_alternating():
    """测试 value embeddings 只在交替层上存在"""
    config = GPTConfig(n_layer=6, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256)
    with torch.device("meta"):
        model = GPT(config)
    for i in range(6):
        if has_ve(i, 6):
            assert str(i) in model.value_embeds
        else:
            assert str(i) not in model.value_embeds
```
