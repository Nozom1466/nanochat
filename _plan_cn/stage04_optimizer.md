# Stage 4 — 优化器（Muon + AdamW）

> 文件：`nanochat/optim.py`
> 关注类/函数：`adamw_step_fused`, `muon_step_fused`, `MuonAdamW`
> 前置：Stage 1-3（需要理解模型参数结构）
> 前置知识：AdamW, SGD with Momentum, SVD/极分解

---

## 概念说明

nanochat 使用混合优化器 **MuonAdamW**：
- **Embedding 参数**（wte, value_embeds, lm_head, 标量）→ fused **AdamW**
- **Transformer 矩阵参数**（attention/MLP 权重）→ **Muon**

两个 fused kernel 的核心思想：

**AdamW**（经典自适应学习率）：
1. Weight decay（decoupled，先乘衰减系数）
2. 更新一阶矩 `exp_avg` 和二阶矩 `exp_avg_sq`（使用 `lerp_`）
3. Bias correction
4. 参数更新：`p -= lr * exp_avg / (sqrt(exp_avg_sq) + eps)`

**Muon**（MomentUm + Orthogonalization）：
1. Nesterov 动量：`g = lerp(momentum_buffer, grad, 1 - momentum)`
2. **Polar Express** 正交化：5 次迭代将梯度矩阵映射到接近正交矩阵
3. **NorMuon 方差归约**：per-neuron/column 自适应学习率归一化
4. **Cautious 更新**：只在梯度和参数同向时做 weight decay + 参数更新

关键工程细节：
- 两个函数都用 `@torch.compile(dynamic=False, fullgraph=True)` 编译
- 超参数用 **0-D CPU tensor** 传递，避免值变化引起 recompilation
- Muon 的同形状参数 **stack** 到一起做批量更新

---

## 挖空函数清单

### 1. `adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)`

**功能描述**：单步 AdamW 更新的 fused kernel。所有超参数通过 0-D CPU tensor 传入。

**你需要完成**：
1. Decoupled weight decay: `p *= (1 - lr * wd)`
2. 更新一阶矩: `exp_avg.lerp_(grad, 1 - beta1)`
3. 更新二阶矩: `exp_avg_sq.lerp_(grad.square(), 1 - beta2)`
4. Bias correction: `bias1 = 1 - beta1^step`, `bias2 = 1 - beta2^step`
5. 参数更新: `p -= (lr / bias1) * exp_avg / (sqrt(exp_avg_sq / bias2) + eps)`

**挖空注释**：
```python
@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    """
    Fused AdamW step: weight_decay → momentum_update → bias_correction → param_update

    所有超参数是 0-D CPU tensor（避免 torch.compile recompilation）。
    使用 lerp_ 代替 mul_+add_ 组合（更简洁，fuses 更好）。

    步骤：
    1. p *= (1 - lr * wd)                                    # decoupled weight decay
    2. exp_avg.lerp_(grad, 1 - beta1)                        # 一阶矩更新
    3. exp_avg_sq.lerp_(grad.square(), 1 - beta2)            # 二阶矩更新
    4. bias1 = 1 - beta1^step, bias2 = 1 - beta2^step       # bias correction
    5. denom = sqrt(exp_avg_sq / bias2) + eps
    6. p -= (lr / bias1) * exp_avg / denom                   # 参数更新

    参考 reference 实现中的 adamw_step_fused
    """
    # TODO: 你的实现
    pass
```

---

### 2. `muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer, momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim)`

**功能描述**：单步 Muon 更新的 fused kernel。对 stacked 的梯度/参数做批量操作。

**你需要完成**：
1. **Nesterov 动量**：`momentum_buffer.lerp_(grads, 1-momentum)`; `g = grads.lerp_(buffer, momentum)`
2. **Polar Express** 正交化（5 次迭代）：
   - 归一化: `X = g.bfloat16() / (X.norm(dim=(-2,-1), keepdim=True) * 1.02 + 1e-6)`
   - 对每次迭代 `(a, b, c)`：根据矩阵是高还是宽选择不同路径
   - 高矩阵: `A = X.mT @ X`, `B = b*A + c*(A@A)`, `X = a*X + X@B`
   - 宽矩阵: `A = X @ X.mT`, `B = b*A + c*(A@A)`, `X = a*X + B@X`
3. **NorMuon 方差归约**：
   - 计算 per-neuron 方差 → 自适应缩放 → 保持总方差不变
4. **Cautious 更新**：
   - `mask = (g * params) >= 0`
   - `params -= lr * g + lr * wd * params * mask`

**挖空注释**：
```python
@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer,
                    second_momentum_buffer, momentum_t, lr_t, wd_t, beta2_t,
                    ns_steps, red_dim):
    """
    Fused Muon step: momentum → polar_express → variance_reduction → cautious_update

    输入 shape: (num_params, rows, cols) — 同形状参数 stacked 在一起

    阶段 1 - Nesterov 动量:
        momentum_buffer.lerp_(grads, 1 - momentum)
        g = grads.lerp_(momentum_buffer, momentum)

    阶段 2 - Polar Express 正交化 (类似 Newton-Schulz):
        X = g.bf16 / (norm * 1.02 + eps)
        for a, b, c in polar_express_coeffs[:ns_steps]:
            if tall: A = X^T X, B = bA + cA², X = aX + XB
            if wide: A = XX^T, B = bA + cA², X = aX + BX

    阶段 3 - NorMuon 方差归约:
        per-neuron 自适应缩放，保持总 update 方差稳定

    阶段 4 - Cautious weight decay + update:
        mask = (g * params) >= 0
        params -= lr * g + lr * wd * params * mask

    参考 reference 实现中的 muon_step_fused
    """
    # TODO: 你的实现
    pass
```

---

### 3. `MuonAdamW.__init__(self, param_groups)`

**功能描述**：初始化混合优化器，创建 0-D CPU tensor 用于传递超参数。

**你需要完成**：
- 调用 `super().__init__(param_groups, defaults={})`
- 创建 AdamW 的 6 个 0-D CPU tensor: `_adamw_step_t, _adamw_lr_t, _adamw_beta1_t, _adamw_beta2_t, _adamw_eps_t, _adamw_wd_t`
- 创建 Muon 的 4 个 0-D CPU tensor: `_muon_momentum_t, _muon_lr_t, _muon_wd_t, _muon_beta2_t`

**挖空注释**：
```python
def __init__(self, param_groups):
    """
    创建 0-D CPU tensor (torch.tensor(0.0, dtype=float32, device='cpu'))
    避免超参数值变化时触发 torch.compile recompilation。

    需要创建 10 个 0-D tensor:
    AdamW: step, lr, beta1, beta2, eps, wd
    Muon:  momentum, lr, wd, beta2

    参考 reference 实现中的 MuonAdamW.__init__
    """
    # TODO: 你的实现
    pass
```

---

### 4. `MuonAdamW._step_adamw(self, group)`

**功能描述**：对 AdamW 参数组中的每个参数执行更新。

**你需要完成**：
- 遍历 group['params']，跳过 grad 为 None 的
- Lazy 初始化 state: step=0, exp_avg=zeros_like(p), exp_avg_sq=zeros_like(p)
- 递增 step，填充所有 0-D tensor，调用 `adamw_step_fused`

**挖空注释**：
```python
def _step_adamw(self, group):
    """
    AdamW 更新：逐参数执行。

    对 group['params'] 中每个参数:
    1. 跳过 grad is None
    2. Lazy init state: step=0, exp_avg=zeros_like(p), exp_avg_sq=zeros_like(p)
    3. state['step'] += 1
    4. 用 group 的超参数填充 0-D tensor
    5. 调用 adamw_step_fused(p, grad, exp_avg, exp_avg_sq, ...)

    参考 reference 实现中的 MuonAdamW._step_adamw
    """
    # TODO: 你的实现
    pass
```

---

### 5. `MuonAdamW._step_muon(self, group)`

**功能描述**：对 Muon 参数组中的所有参数执行批量更新。

**你需要完成**：
- 获取/创建 group 级别的 momentum_buffer 和 second_momentum_buffer（存在第一个参数的 state 中）
- second_momentum_buffer 是 factored 的：高矩阵用 `(N, rows, 1)`，宽矩阵用 `(N, 1, cols)`
- Stack 所有 grads 和 params
- 计算 lr 缩放：`lr * max(1, rows/cols)^0.5`
- 调用 `muon_step_fused`
- 用 `torch._foreach_copy_` 拷回原始参数

**挖空注释**：
```python
def _step_muon(self, group):
    """
    Muon 批量更新：同形状参数 stack 后一起处理。

    1. 获取/创建 state:
       - momentum_buffer: (num_params, *shape)
       - second_momentum_buffer: factored, (num_params, rows, 1) 或 (num_params, 1, cols)
       （rows >= cols 时 reduce 最后一维，否则 reduce 倒数第二维）
    2. stacked_grads = torch.stack([p.grad for p in params])
    3. stacked_params = torch.stack(params)
    4. lr 缩放: lr * max(1, shape[-2] / shape[-1])^0.5
    5. 调用 muon_step_fused(...)
    6. torch._foreach_copy_(params, stacked_params.unbind(0))

    参考 reference 实现中的 MuonAdamW._step_muon
    """
    # TODO: 你的实现
    pass
```

---

### 6. `MuonAdamW.step(self)`

**功能描述**：遍历所有参数组，根据 kind 分发到 `_step_adamw` 或 `_step_muon`。

**挖空注释**：
```python
@torch.no_grad()
def step(self):
    """
    遍历 param_groups，根据 group['kind'] 分发：
    - 'adamw' → self._step_adamw(group)
    - 'muon'  → self._step_muon(group)

    参考 reference 实现中的 MuonAdamW.step
    """
    # TODO: 你的实现（for 循环 + if/elif）
    pass
```

---

## 单元测试

```python
# tests/test_stage04.py
import torch
from nanochat.optim import adamw_step_fused, MuonAdamW

def test_adamw_step_fused_basic():
    """测试 adamw_step_fused 执行一步更新"""
    p = torch.randn(4, 4, requires_grad=False)
    grad = torch.randn_like(p)
    exp_avg = torch.zeros_like(p)
    exp_avg_sq = torch.zeros_like(p)
    step_t = torch.tensor(1.0)
    lr_t = torch.tensor(0.001)
    beta1_t = torch.tensor(0.9)
    beta2_t = torch.tensor(0.999)
    eps_t = torch.tensor(1e-8)
    wd_t = torch.tensor(0.01)
    p_before = p.clone()
    adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)
    # 参数应该发生了变化
    assert not torch.allclose(p, p_before)
    # 矩应该被更新
    assert not torch.allclose(exp_avg, torch.zeros_like(exp_avg))
    assert not torch.allclose(exp_avg_sq, torch.zeros_like(exp_avg_sq))

def test_adamw_weight_decay():
    """测试 AdamW 的 decoupled weight decay"""
    p = torch.ones(4, 4)
    grad = torch.zeros_like(p)  # 零梯度，只测试 weight decay
    exp_avg = torch.zeros_like(p)
    exp_avg_sq = torch.zeros_like(p)
    lr_t = torch.tensor(0.1)
    wd_t = torch.tensor(0.1)
    step_t = torch.tensor(1.0)
    beta1_t = torch.tensor(0.9)
    beta2_t = torch.tensor(0.999)
    eps_t = torch.tensor(1e-8)
    adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)
    # p *= (1 - lr * wd) = (1 - 0.01) = 0.99
    expected = 0.99
    assert torch.allclose(p, torch.full_like(p, expected), atol=1e-5)

def test_adamw_bias_correction():
    """多步后 bias correction 应该逐渐减小"""
    p = torch.randn(4, 4)
    grad = torch.randn_like(p)
    exp_avg = torch.zeros_like(p)
    exp_avg_sq = torch.zeros_like(p)
    lr_t = torch.tensor(0.001)
    beta1_t = torch.tensor(0.9)
    beta2_t = torch.tensor(0.999)
    eps_t = torch.tensor(1e-8)
    wd_t = torch.tensor(0.0)
    # 多跑几步
    for s in range(1, 10):
        step_t = torch.tensor(float(s))
        adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)
    assert torch.isfinite(p).all()

def test_muon_adamw_init():
    """测试 MuonAdamW 初始化"""
    param_groups = [
        dict(kind='adamw', params=[torch.randn(4)], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        dict(kind='muon', params=[torch.randn(4, 8), torch.randn(4, 8)], lr=0.02,
             momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=0.1),
    ]
    optimizer = MuonAdamW(param_groups)
    assert hasattr(optimizer, '_adamw_step_t')
    assert hasattr(optimizer, '_muon_momentum_t')
    assert optimizer._adamw_step_t.shape == ()  # 0-D tensor

def test_muon_adamw_step():
    """测试 MuonAdamW 执行一步更新"""
    adamw_param = torch.randn(16, requires_grad=True)
    muon_param1 = torch.randn(4, 8, requires_grad=True)
    muon_param2 = torch.randn(4, 8, requires_grad=True)
    param_groups = [
        dict(kind='adamw', params=[adamw_param], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        dict(kind='muon', params=[muon_param1, muon_param2], lr=0.02,
             momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    # 模拟一步梯度
    adamw_param.grad = torch.randn_like(adamw_param)
    muon_param1.grad = torch.randn_like(muon_param1)
    muon_param2.grad = torch.randn_like(muon_param2)
    before_adamw = adamw_param.clone()
    before_muon1 = muon_param1.clone()
    optimizer.step()
    assert not torch.allclose(adamw_param, before_adamw)
    assert not torch.allclose(muon_param1, before_muon1)

def test_muon_adamw_kind_dispatch():
    """测试 kind='adamw' 和 kind='muon' 正确分发"""
    adamw_param = torch.randn(8, requires_grad=True)
    muon_param = torch.randn(4, 8, requires_grad=True)
    param_groups = [
        dict(kind='adamw', params=[adamw_param], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        dict(kind='muon', params=[muon_param], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    adamw_param.grad = torch.randn_like(adamw_param)
    muon_param.grad = torch.randn_like(muon_param)
    # 应该不报错
    optimizer.step()

def test_muon_lr_scaling():
    """测试 Muon 对高矩阵的 lr 缩放"""
    # 当 rows > cols 时，lr 应乘以 sqrt(rows/cols)
    # 这在 _step_muon 中实现
    tall_param = torch.randn(16, 4, requires_grad=True)  # rows=16, cols=4
    param_groups = [
        dict(kind='muon', params=[tall_param], lr=0.02, momentum=0.95,
             ns_steps=5, beta2=0.95, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    tall_param.grad = torch.randn_like(tall_param)
    # 应该不报错
    optimizer.step()

def test_muon_second_momentum_shape():
    """测试 Muon 的 factored second momentum buffer 形状"""
    # 高矩阵 (rows >= cols): second_momentum shape = (N, rows, 1)
    tall_param = torch.randn(8, 4, requires_grad=True)
    param_groups = [
        dict(kind='muon', params=[tall_param], lr=0.02, momentum=0.95,
             ns_steps=5, beta2=0.95, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    tall_param.grad = torch.randn_like(tall_param)
    optimizer.step()
    state = optimizer.state[tall_param]
    assert state["second_momentum_buffer"].shape == (1, 8, 1)

def test_zero_d_tensors_no_recompile():
    """验证 0-D tensor 的 dtype 和 device"""
    param_groups = [
        dict(kind='adamw', params=[torch.randn(4)], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    assert optimizer._adamw_step_t.dtype == torch.float32
    assert optimizer._adamw_step_t.device == torch.device("cpu")
    assert optimizer._adamw_step_t.dim() == 0  # 0-D
```
