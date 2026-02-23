# Stage 4 — Optimizer (Muon + AdamW)

> Files: `nanochat/optim.py`
> Key classes/functions: `adamw_step_fused`, `muon_step_fused`, `MuonAdamW`
> Prerequisites: Stage 1-3 (understanding model parameter structure)
> Background: AdamW, SGD with Momentum, SVD/polar decomposition

---

## Concepts

nanochat uses a hybrid optimizer **MuonAdamW**:
- **Embedding parameters** (wte, value_embeds, lm_head, scalars) → fused **AdamW**
- **Transformer matrix parameters** (attention/MLP weights) → **Muon**

Core ideas behind the two fused kernels:

**AdamW** (classic adaptive learning rate):
1. Weight decay (decoupled — multiply by decay factor first)
2. Update first moment `exp_avg` and second moment `exp_avg_sq` (using `lerp_`)
3. Bias correction
4. Parameter update: `p -= lr * exp_avg / (sqrt(exp_avg_sq) + eps)`

**Muon** (MomentUm + Orthogonalization):
1. Nesterov momentum: `g = lerp(momentum_buffer, grad, 1 - momentum)`
2. **Polar Express** orthogonalization: 5 iterations mapping the gradient matrix toward an orthogonal matrix
3. **NorMuon variance reduction**: per-neuron/column adaptive learning rate normalization
4. **Cautious update**: weight decay + parameter update only where gradient and parameter are aligned

Key engineering details:
- Both functions use `@torch.compile(dynamic=False, fullgraph=True)`
- Hyperparameters passed via **0-D CPU tensors** to avoid recompilation on value changes
- Muon stacks same-shape parameters together for batched updates

---

## Functions to Implement

### 1. `adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)`

**Description**: Single-step AdamW update as a fused kernel. All hyperparameters are passed as 0-D CPU tensors.

**You need to implement**:
1. Decoupled weight decay: `p *= (1 - lr * wd)`
2. Update first moment: `exp_avg.lerp_(grad, 1 - beta1)`
3. Update second moment: `exp_avg_sq.lerp_(grad.square(), 1 - beta2)`
4. Bias correction: `bias1 = 1 - beta1^step`, `bias2 = 1 - beta2^step`
5. Parameter update: `p -= (lr / bias1) * exp_avg / (sqrt(exp_avg_sq / bias2) + eps)`

**Skeleton**:
```python
@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    """
    Fused AdamW step: weight_decay → momentum_update → bias_correction → param_update

    All hyperparams are 0-D CPU tensors (to avoid torch.compile recompilation).
    Uses lerp_ instead of mul_+add_ combo (cleaner, fuses better).

    Steps:
    1. p *= (1 - lr * wd)                                    # decoupled weight decay
    2. exp_avg.lerp_(grad, 1 - beta1)                        # first moment update
    3. exp_avg_sq.lerp_(grad.square(), 1 - beta2)            # second moment update
    4. bias1 = 1 - beta1^step, bias2 = 1 - beta2^step       # bias correction
    5. denom = sqrt(exp_avg_sq / bias2) + eps
    6. p -= (lr / bias1) * exp_avg / denom                   # parameter update

    See reference implementation: adamw_step_fused
    """
    # TODO: your implementation
    pass
```

---

### 2. `muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer, momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim)`

**Description**: Single-step Muon update as a fused kernel. Operates in batch on stacked gradients/parameters.

**You need to implement**:
1. **Nesterov momentum**: `momentum_buffer.lerp_(grads, 1-momentum)`; `g = grads.lerp_(buffer, momentum)`
2. **Polar Express** orthogonalization (5 iterations):
   - Normalize: `X = g.bfloat16() / (X.norm(dim=(-2,-1), keepdim=True) * 1.02 + 1e-6)`
   - For each iteration `(a, b, c)`: choose tall vs wide path
   - Tall matrix: `A = X.mT @ X`, `B = b*A + c*(A@A)`, `X = a*X + X@B`
   - Wide matrix: `A = X @ X.mT`, `B = b*A + c*(A@A)`, `X = a*X + B@X`
3. **NorMuon variance reduction**:
   - Compute per-neuron variance → adaptive scaling → preserve total variance
4. **Cautious update**:
   - `mask = (g * params) >= 0`
   - `params -= lr * g + lr * wd * params * mask`

**Skeleton**:
```python
@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer,
                    second_momentum_buffer, momentum_t, lr_t, wd_t, beta2_t,
                    ns_steps, red_dim):
    """
    Fused Muon step: momentum → polar_express → variance_reduction → cautious_update

    Input shape: (num_params, rows, cols) — same-shape params stacked together

    Phase 1 - Nesterov momentum:
        momentum_buffer.lerp_(grads, 1 - momentum)
        g = grads.lerp_(momentum_buffer, momentum)

    Phase 2 - Polar Express orthogonalization (similar to Newton-Schulz):
        X = g.bf16 / (norm * 1.02 + eps)
        for a, b, c in polar_express_coeffs[:ns_steps]:
            if tall: A = X^T X, B = bA + cA², X = aX + XB
            if wide: A = XX^T, B = bA + cA², X = aX + BX

    Phase 3 - NorMuon variance reduction:
        per-neuron adaptive scaling, preserving total update variance

    Phase 4 - Cautious weight decay + update:
        mask = (g * params) >= 0
        params -= lr * g + lr * wd * params * mask

    See reference implementation: muon_step_fused
    """
    # TODO: your implementation
    pass
```

---

### 3. `MuonAdamW.__init__(self, param_groups)`

**Description**: Initialize the hybrid optimizer, creating 0-D CPU tensors for passing hyperparameters.

**You need to implement**:
- Call `super().__init__(param_groups, defaults={})`
- Create 6 AdamW 0-D CPU tensors: `_adamw_step_t, _adamw_lr_t, _adamw_beta1_t, _adamw_beta2_t, _adamw_eps_t, _adamw_wd_t`
- Create 4 Muon 0-D CPU tensors: `_muon_momentum_t, _muon_lr_t, _muon_wd_t, _muon_beta2_t`

**Skeleton**:
```python
def __init__(self, param_groups):
    """
    Create 0-D CPU tensors (torch.tensor(0.0, dtype=float32, device='cpu'))
    to avoid triggering torch.compile recompilation when hyperparameter values change.

    Create 10 0-D tensors:
    AdamW: step, lr, beta1, beta2, eps, wd
    Muon:  momentum, lr, wd, beta2

    See reference implementation: MuonAdamW.__init__
    """
    # TODO: your implementation
    pass
```

---

### 4. `MuonAdamW._step_adamw(self, group)`

**Description**: Execute update for each parameter in an AdamW parameter group.

**You need to implement**:
- Iterate over group['params'], skip those with grad=None
- Lazy init state: step=0, exp_avg=zeros_like(p), exp_avg_sq=zeros_like(p)
- Increment step, fill all 0-D tensors, call `adamw_step_fused`

**Skeleton**:
```python
def _step_adamw(self, group):
    """
    AdamW update: per-parameter execution.

    For each param in group['params']:
    1. Skip if grad is None
    2. Lazy init state: step=0, exp_avg=zeros_like(p), exp_avg_sq=zeros_like(p)
    3. state['step'] += 1
    4. Fill 0-D tensors with group hyperparams
    5. Call adamw_step_fused(p, grad, exp_avg, exp_avg_sq, ...)

    See reference implementation: MuonAdamW._step_adamw
    """
    # TODO: your implementation
    pass
```

---

### 5. `MuonAdamW._step_muon(self, group)`

**Description**: Execute batched update for all parameters in a Muon parameter group.

**You need to implement**:
- Get/create group-level momentum_buffer and second_momentum_buffer (stored in first param's state)
- second_momentum_buffer is factored: tall matrices use `(N, rows, 1)`, wide matrices use `(N, 1, cols)`
- Stack all grads and params
- Compute lr scaling: `lr * max(1, rows/cols)^0.5`
- Call `muon_step_fused`
- Copy back to original params with `torch._foreach_copy_`

**Skeleton**:
```python
def _step_muon(self, group):
    """
    Muon batched update: stack same-shape params then process together.

    1. Get/create state:
       - momentum_buffer: (num_params, *shape)
       - second_momentum_buffer: factored, (num_params, rows, 1) or (num_params, 1, cols)
       (reduce last dim when rows >= cols, otherwise reduce second-to-last dim)
    2. stacked_grads = torch.stack([p.grad for p in params])
    3. stacked_params = torch.stack(params)
    4. lr scaling: lr * max(1, shape[-2] / shape[-1])^0.5
    5. Call muon_step_fused(...)
    6. torch._foreach_copy_(params, stacked_params.unbind(0))

    See reference implementation: MuonAdamW._step_muon
    """
    # TODO: your implementation
    pass
```

---

### 6. `MuonAdamW.step(self)`

**Description**: Iterate over all parameter groups, dispatching to `_step_adamw` or `_step_muon` by kind.

**Skeleton**:
```python
@torch.no_grad()
def step(self):
    """
    Iterate param_groups, dispatch by group['kind']:
    - 'adamw' → self._step_adamw(group)
    - 'muon'  → self._step_muon(group)

    See reference implementation: MuonAdamW.step
    """
    # TODO: your implementation (for loop + if/elif)
    pass
```

---

## Unit Tests

```python
# tests/test_stage04.py
import torch
from nanochat.optim import adamw_step_fused, MuonAdamW

def test_adamw_step_fused_basic():
    """Test adamw_step_fused executes one update step"""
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
    # Parameters should have changed
    assert not torch.allclose(p, p_before)
    # Moments should have been updated
    assert not torch.allclose(exp_avg, torch.zeros_like(exp_avg))
    assert not torch.allclose(exp_avg_sq, torch.zeros_like(exp_avg_sq))

def test_adamw_weight_decay():
    """Test AdamW decoupled weight decay"""
    p = torch.ones(4, 4)
    grad = torch.zeros_like(p)  # zero gradient, only test weight decay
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
    """Bias correction should diminish over multiple steps"""
    p = torch.randn(4, 4)
    grad = torch.randn_like(p)
    exp_avg = torch.zeros_like(p)
    exp_avg_sq = torch.zeros_like(p)
    lr_t = torch.tensor(0.001)
    beta1_t = torch.tensor(0.9)
    beta2_t = torch.tensor(0.999)
    eps_t = torch.tensor(1e-8)
    wd_t = torch.tensor(0.0)
    # Run several steps
    for s in range(1, 10):
        step_t = torch.tensor(float(s))
        adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t)
    assert torch.isfinite(p).all()

def test_muon_adamw_init():
    """Test MuonAdamW initialization"""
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
    """Test MuonAdamW executes one update step"""
    adamw_param = torch.randn(16, requires_grad=True)
    muon_param1 = torch.randn(4, 8, requires_grad=True)
    muon_param2 = torch.randn(4, 8, requires_grad=True)
    param_groups = [
        dict(kind='adamw', params=[adamw_param], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        dict(kind='muon', params=[muon_param1, muon_param2], lr=0.02,
             momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    # Simulate one gradient step
    adamw_param.grad = torch.randn_like(adamw_param)
    muon_param1.grad = torch.randn_like(muon_param1)
    muon_param2.grad = torch.randn_like(muon_param2)
    before_adamw = adamw_param.clone()
    before_muon1 = muon_param1.clone()
    optimizer.step()
    assert not torch.allclose(adamw_param, before_adamw)
    assert not torch.allclose(muon_param1, before_muon1)

def test_muon_adamw_kind_dispatch():
    """Test kind='adamw' and kind='muon' dispatch correctly"""
    adamw_param = torch.randn(8, requires_grad=True)
    muon_param = torch.randn(4, 8, requires_grad=True)
    param_groups = [
        dict(kind='adamw', params=[adamw_param], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        dict(kind='muon', params=[muon_param], lr=0.02, momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    adamw_param.grad = torch.randn_like(adamw_param)
    muon_param.grad = torch.randn_like(muon_param)
    # Should not raise
    optimizer.step()

def test_muon_lr_scaling():
    """Test Muon lr scaling for tall matrices"""
    # When rows > cols, lr should be multiplied by sqrt(rows/cols)
    # This is implemented in _step_muon
    tall_param = torch.randn(16, 4, requires_grad=True)  # rows=16, cols=4
    param_groups = [
        dict(kind='muon', params=[tall_param], lr=0.02, momentum=0.95,
             ns_steps=5, beta2=0.95, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    tall_param.grad = torch.randn_like(tall_param)
    # Should not raise
    optimizer.step()

def test_muon_second_momentum_shape():
    """Test Muon factored second momentum buffer shape"""
    # Tall matrix (rows >= cols): second_momentum shape = (N, rows, 1)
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
    """Verify 0-D tensor dtype and device"""
    param_groups = [
        dict(kind='adamw', params=[torch.randn(4)], lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
    ]
    optimizer = MuonAdamW(param_groups)
    assert optimizer._adamw_step_t.dtype == torch.float32
    assert optimizer._adamw_step_t.device == torch.device("cpu")
    assert optimizer._adamw_step_t.dim() == 0  # 0-D
```
