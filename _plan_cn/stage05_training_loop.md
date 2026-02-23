# Stage 5 — 训练循环与 Scaling Laws

> 文件：`scripts/base_train.py`
> 前置：Stage 1-4（模型、优化器）
> 前置知识：Gradient Accumulation, LR Schedule, Chinchilla Scaling Laws

---

## 概念说明

nanochat 的训练循环不仅是标准的 forward-backward-update，还包含一套 **Scaling Laws 自动推导**系统：

**一个旋钮控制一切**（`--depth`）：
1. `depth` → 参数量（`model_dim = depth * aspect_ratio`）
2. 参数量 → 最优 token 数（`target_tokens = target_param_data_ratio * scaling_params`）
3. Token 数 → 最优 batch size（Power Lines: `B_opt ∝ D^0.383`）
4. Batch size → LR 缩放（`η ∝ √(B/B_ref)`）
5. 上述所有 → weight decay 缩放（保持 `T_epoch = B/(η·λ·D)` 不变）

**训练循环关键组件**：
- Gradient accumulation（达到 total_batch_size）
- LR schedule: linear warmup → constant → linear warmdown
- Muon momentum warmup: 85% → 95% 前 300 步
- Weight decay: 线性衰减到零
- 评估和 checkpoint 穿插

---

## 挖空函数清单

### 1. `build_model_meta(depth)` （局部函数）

**功能描述**：在 meta device 上构建指定 depth 的模型。

**你需要完成**：
- `base_dim = depth * aspect_ratio`
- `model_dim` 向上对齐到 `head_dim` 的倍数
- `num_heads = model_dim // head_dim`
- 创建 `GPTConfig`，在 meta device 上构建 `GPT(config)`

**挖空注释**：
```python
def build_model_meta(depth):
    """
    在 meta device 上构建模型（只有形状/dtype）。

    model_dim = ceil(depth * aspect_ratio / head_dim) * head_dim
    num_heads = model_dim // head_dim

    config = GPTConfig(sequence_len, vocab_size, depth, num_heads, num_heads, model_dim, window_pattern)
    with torch.device("meta"): model = GPT(config)

    参考 reference 实现中 base_train.py 的 build_model_meta
    """
    # TODO: 你的实现
    pass
```

---

### 2. Scaling Laws 自动计算（代码段）

**功能描述**：从 depth → token budget → batch size → lr scale → wd scale 的全链推导。

**你需要完成**：

**步骤 a** — 最优 token 数：
```python
# scaling_params = transformer_matrices + lm_head（不含 embedding）
# target_tokens = target_param_data_ratio * scaling_params
```

**步骤 b** — 最优 batch size（Power Lines 公式）：
```python
# batch_size_ratio = target_tokens / D_REF
# predicted_batch_size = B_REF * batch_size_ratio ** 0.383
# total_batch_size = 2 ** round(log2(predicted))  # clamp 到最近 2 的幂
```

**步骤 c** — LR 缩放：
```python
# batch_lr_scale = (total_batch_size / B_REF) ** 0.5   # η ∝ √(B/B_ref)
```

**步骤 d** — Weight decay 缩放（T_epoch 不变）：
```python
# weight_decay_scaled = wd_base * sqrt(B/B_ref) * (D_ref/D)
```

**挖空注释**：
```python
"""
Scaling Laws 自动计算:

1. target_tokens = target_param_data_ratio * (transformer_matrices + lm_head)
   - 用哪些参数来算 scaling: transformer_matrices + lm_head 给出最干净的 scaling laws

2. total_batch_size (Power Lines): B_opt = B_REF * (target_tokens / D_REF) ^ 0.383
   - 参考 https://arxiv.org/abs/2505.13738
   - clamp 到最近的 2 的幂

3. batch_lr_scale = sqrt(total_batch_size / B_REF)
   - AdamW 标准做法: η ∝ √B

4. weight_decay_scaled = wd * sqrt(B/B_ref) * (D_ref/D)
   - 保持 T_epoch = B/(η·λ·D) 常数
   - 参考 https://arxiv.org/abs/2405.13698

参考 reference 实现中 base_train.py 的 scaling laws 段落
"""
```

---

### 3. `get_lr_multiplier(it)` （局部函数）

**功能描述**：计算当前步的 LR 乘数（warmup → constant → warmdown）。

**你需要完成**：
- warmup 阶段（`it < warmup_iters`）：线性从 0 到 1
- constant 阶段：返回 1.0
- warmdown 阶段（最后 `warmdown_ratio` 比例的步数）：线性从 1.0 到 `final_lr_frac`

**挖空注释**：
```python
def get_lr_multiplier(it):
    """
    三段式 LR schedule:
    - warmup: linear 0 → 1，前 warmup_ratio * num_iterations 步
    - constant: 返回 1.0
    - warmdown: linear 1.0 → final_lr_frac，最后 warmdown_ratio * num_iterations 步

    参考 reference 实现中的 get_lr_multiplier
    """
    # TODO: 你的实现
    pass
```

---

### 4. `get_muon_momentum(it)` （局部函数）

**功能描述**：Muon 动量预热。

**你需要完成**：
- 前 300 步从 0.85 线性插值到 0.95
- 之后恒定 0.95

**挖空注释**：
```python
def get_muon_momentum(it):
    """
    Muon 动量预热: 0.85 → 0.95，在前 300 步内线性。
    frac = min(it / 300, 1)
    momentum = (1 - frac) * 0.85 + frac * 0.95

    参考 reference 实现中的 get_muon_momentum
    """
    # TODO: 你的实现（2-3 行）
    pass
```

---

### 5. `get_weight_decay(it)` （局部函数）

**功能描述**：Weight decay 线性衰减到零。

**挖空注释**：
```python
def get_weight_decay(it):
    """
    Weight decay 线性衰减: wd * (1 - it / num_iterations)
    训练结束时 wd = 0。

    参考 reference 实现中的 get_weight_decay
    """
    # TODO: 你的实现（一行）
    pass
```

---

### 6. 训练循环主体（代码段）

**功能描述**：单步训练的核心代码。

**你需要完成**：
```python
# 1. Gradient Accumulation 循环
for micro_step in range(grad_accum_steps):
    with autocast_ctx:
        loss = model(x, y)
    train_loss = loss.detach()
    loss = loss / grad_accum_steps  # 归一化
    loss.backward()
    x, y, state = next(train_loader)  # prefetch

# 2. 更新 scheduler
lrm = get_lr_multiplier(step)
for group in optimizer.param_groups:
    group["lr"] = group["initial_lr"] * lrm
    if group['kind'] == 'muon':
        group["momentum"] = get_muon_momentum(step)
        group["weight_decay"] = get_weight_decay(step)

# 3. 优化器步进
optimizer.step()
model.zero_grad(set_to_none=True)
```

**挖空注释**：
```python
"""
训练循环主体 (每步):

1. Gradient Accumulation:
   for micro_step in range(grad_accum_steps):
       loss = model(x, y) / grad_accum_steps
       loss.backward()
       prefetch next batch

2. Scheduler 更新:
   lrm = get_lr_multiplier(step)
   对每个 param_group: lr = initial_lr * lrm
   Muon groups 额外更新 momentum 和 weight_decay

3. optimizer.step() + model.zero_grad(set_to_none=True)

注意: loss / grad_accum_steps 是因为 .backward() 默认做梯度累加（sum），
      需要手动除以步数来得到平均梯度。

参考 reference 实现中 base_train.py 的 training step 段落
"""
```

---

## 单元测试

```python
# tests/test_stage05.py
import math

def test_lr_schedule_warmup():
    """测试 warmup 阶段 LR 从 0 线性增长到 1"""
    num_iterations = 1000
    warmup_ratio = 0.1
    warmdown_ratio = 0.5
    final_lr_frac = 0.0

    def get_lr_multiplier(it):
        warmup_iters = round(warmup_ratio * num_iterations)
        warmdown_iters = round(warmdown_ratio * num_iterations)
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        elif it <= num_iterations - warmdown_iters:
            return 1.0
        else:
            progress = (num_iterations - it) / warmdown_iters
            return progress * 1.0 + (1 - progress) * final_lr_frac
        return 1.0

    # warmup: 前 100 步
    assert get_lr_multiplier(0) < 0.02  # 接近 0
    assert abs(get_lr_multiplier(49) - 0.5) < 0.02  # 约 50%
    assert abs(get_lr_multiplier(99) - 1.0) < 0.02  # 约 100%

def test_lr_schedule_constant():
    """测试 constant 阶段 LR = 1.0"""
    num_iterations = 1000
    warmup_ratio = 0.1
    warmdown_ratio = 0.5
    final_lr_frac = 0.0
    def get_lr_multiplier(it):
        warmup_iters = round(warmup_ratio * num_iterations)
        warmdown_iters = round(warmdown_ratio * num_iterations)
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        elif it <= num_iterations - warmdown_iters:
            return 1.0
        else:
            progress = (num_iterations - it) / warmdown_iters
            return progress * 1.0 + (1 - progress) * final_lr_frac
        return 1.0
    # constant 阶段: 100 到 500
    for it in [200, 300, 400, 499]:
        assert get_lr_multiplier(it) == 1.0

def test_lr_schedule_warmdown():
    """测试 warmdown 阶段 LR 从 1.0 线性降到 0"""
    num_iterations = 1000
    warmup_ratio = 0.0
    warmdown_ratio = 0.5
    final_lr_frac = 0.0
    def get_lr_multiplier(it):
        warmup_iters = round(warmup_ratio * num_iterations)
        warmdown_iters = round(warmdown_ratio * num_iterations)
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        elif it <= num_iterations - warmdown_iters:
            return 1.0
        else:
            progress = (num_iterations - it) / warmdown_iters
            return progress * 1.0 + (1 - progress) * final_lr_frac
        return 1.0
    assert get_lr_multiplier(499) == 1.0   # just before warmdown
    assert get_lr_multiplier(999) < 0.01   # end of warmdown

def test_muon_momentum_warmup():
    """测试 Muon momentum 预热"""
    def get_muon_momentum(it):
        frac = min(it / 300, 1)
        return (1 - frac) * 0.85 + frac * 0.95

    assert get_muon_momentum(0) == 0.85
    assert abs(get_muon_momentum(150) - 0.90) < 0.01
    assert get_muon_momentum(300) == 0.95
    assert get_muon_momentum(1000) == 0.95

def test_weight_decay_schedule():
    """测试 weight decay 线性衰减"""
    num_iterations = 1000
    wd_base = 0.2
    def get_weight_decay(it):
        return wd_base * (1 - it / num_iterations)

    assert get_weight_decay(0) == 0.2
    assert abs(get_weight_decay(500) - 0.1) < 1e-6
    assert abs(get_weight_decay(1000)) < 1e-6

def test_scaling_laws_batch_size():
    """测试 batch size 计算公式"""
    B_REF = 2**19  # 524288
    D_REF = 1000000  # 假设值
    target_tokens = 2000000  # 2x D_REF
    batch_size_ratio = target_tokens / D_REF
    predicted = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted))
    # B_opt 应该比 B_REF 大（因为 token 更多）
    assert total_batch_size >= B_REF

def test_scaling_laws_lr_scale():
    """测试 LR 缩放公式"""
    B_REF = 2**19
    # batch size == B_REF 时，scale = 1.0
    assert abs((B_REF / B_REF) ** 0.5 - 1.0) < 1e-6
    # batch size 4x 时，scale = 2.0
    assert abs((4 * B_REF / B_REF) ** 0.5 - 2.0) < 1e-6

def test_grad_accum_normalization():
    """测试 gradient accumulation 的 loss 归一化"""
    import torch
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=16)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 256, (2, 8))
    targets = torch.randint(0, 256, (2, 8))
    # 单步 full batch
    loss_full = model(idx, targets)
    # 两步 grad accum (手动模拟)
    loss1 = model(idx[:1], targets[:1])
    loss2 = model(idx[1:], targets[1:])
    loss_accum = (loss1 + loss2) / 2
    # 两者应该接近（不完全相同因为 mean vs 分片 mean）
    assert abs(loss_full.item() - loss_accum.item()) < 0.5
```
