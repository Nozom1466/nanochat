# Stage 5 — Training Loop & Scaling Laws

> Files: `scripts/base_train.py`
> Prerequisites: Stage 1-4 (model, optimizer)
> Background: Gradient Accumulation, LR Schedule, Chinchilla Scaling Laws

---

## Concepts

nanochat's training loop goes beyond standard forward-backward-update, incorporating an **automated Scaling Laws derivation** system:

**One knob controls everything** (`--depth`):
1. `depth` → parameter count (`model_dim = depth * aspect_ratio`)
2. Parameter count → optimal token count (`target_tokens = target_param_data_ratio * scaling_params`)
3. Token count → optimal batch size (Power Lines: `B_opt ∝ D^0.383`)
4. Batch size → LR scaling (`η ∝ √(B/B_ref)`)
5. All of the above → weight decay scaling (keeping `T_epoch = B/(η·λ·D)` constant)

**Training loop key components**:
- Gradient accumulation (to reach total_batch_size)
- LR schedule: linear warmup → constant → linear warmdown
- Muon momentum warmup: 85% → 95% over the first 300 steps
- Weight decay: linear decay to zero
- Evaluation and checkpointing interleaved

---

## Functions to Implement

### 1. `build_model_meta(depth)` (local function)

**Description**: Build the model on meta device for the given depth.

**You need to implement**:
- `base_dim = depth * aspect_ratio`
- Round up `model_dim` to the nearest multiple of `head_dim`
- `num_heads = model_dim // head_dim`
- Create `GPTConfig`, build `GPT(config)` on meta device

**Skeleton**:
```python
def build_model_meta(depth):
    """
    Build model on meta device (shapes/dtypes only).

    model_dim = ceil(depth * aspect_ratio / head_dim) * head_dim
    num_heads = model_dim // head_dim

    config = GPTConfig(sequence_len, vocab_size, depth, num_heads, num_heads, model_dim, window_pattern)
    with torch.device("meta"): model = GPT(config)

    See reference implementation: base_train.py build_model_meta
    """
    # TODO: your implementation
    pass
```

---

### 2. Scaling Laws Automated Computation (code segment)

**Description**: Full chain derivation from depth → token budget → batch size → lr scale → wd scale.

**You need to implement**:

**Step a** — Optimal token count:
```python
# scaling_params = transformer_matrices + lm_head (excluding embedding)
# target_tokens = target_param_data_ratio * scaling_params
```

**Step b** — Optimal batch size (Power Lines formula):
```python
# batch_size_ratio = target_tokens / D_REF
# predicted_batch_size = B_REF * batch_size_ratio ** 0.383
# total_batch_size = 2 ** round(log2(predicted))  # clamp to nearest power of 2
```

**Step c** — LR scaling:
```python
# batch_lr_scale = (total_batch_size / B_REF) ** 0.5   # η ∝ √(B/B_ref)
```

**Step d** — Weight decay scaling (constant T_epoch):
```python
# weight_decay_scaled = wd_base * sqrt(B/B_ref) * (D_ref/D)
```

**Skeleton**:
```python
"""
Scaling Laws automated computation:

1. target_tokens = target_param_data_ratio * (transformer_matrices + lm_head)
   - Which params for scaling: transformer_matrices + lm_head gives cleanest scaling laws

2. total_batch_size (Power Lines): B_opt = B_REF * (target_tokens / D_REF) ^ 0.383
   - Reference: https://arxiv.org/abs/2505.13738
   - Clamp to nearest power of 2

3. batch_lr_scale = sqrt(total_batch_size / B_REF)
   - Standard AdamW practice: η ∝ √B

4. weight_decay_scaled = wd * sqrt(B/B_ref) * (D_ref/D)
   - Keeps T_epoch = B/(η·λ·D) constant
   - Reference: https://arxiv.org/abs/2405.13698

See reference implementation: base_train.py scaling laws section
"""
```

---

### 3. `get_lr_multiplier(it)` (local function)

**Description**: Compute the LR multiplier for the current step (warmup → constant → warmdown).

**You need to implement**:
- Warmup phase (`it < warmup_iters`): linear from 0 to 1
- Constant phase: return 1.0
- Warmdown phase (last `warmdown_ratio` fraction of steps): linear from 1.0 to `final_lr_frac`

**Skeleton**:
```python
def get_lr_multiplier(it):
    """
    Three-phase LR schedule:
    - warmup: linear 0 → 1, first warmup_ratio * num_iterations steps
    - constant: return 1.0
    - warmdown: linear 1.0 → final_lr_frac, last warmdown_ratio * num_iterations steps

    See reference implementation: get_lr_multiplier
    """
    # TODO: your implementation
    pass
```

---

### 4. `get_muon_momentum(it)` (local function)

**Description**: Muon momentum warmup.

**You need to implement**:
- Linear interpolation from 0.85 to 0.95 over the first 300 steps
- Constant 0.95 afterward

**Skeleton**:
```python
def get_muon_momentum(it):
    """
    Muon momentum warmup: 0.85 → 0.95, linearly over the first 300 steps.
    frac = min(it / 300, 1)
    momentum = (1 - frac) * 0.85 + frac * 0.95

    See reference implementation: get_muon_momentum
    """
    # TODO: your implementation (2-3 lines)
    pass
```

---

### 5. `get_weight_decay(it)` (local function)

**Description**: Weight decay linear decay to zero.

**Skeleton**:
```python
def get_weight_decay(it):
    """
    Weight decay linear decay: wd * (1 - it / num_iterations)
    By end of training wd = 0.

    See reference implementation: get_weight_decay
    """
    # TODO: your implementation (one line)
    pass
```

---

### 6. Training Loop Body (code segment)

**Description**: Core code for a single training step.

**You need to implement**:
```python
# 1. Gradient Accumulation loop
for micro_step in range(grad_accum_steps):
    with autocast_ctx:
        loss = model(x, y)
    train_loss = loss.detach()
    loss = loss / grad_accum_steps  # normalize
    loss.backward()
    x, y, state = next(train_loader)  # prefetch

# 2. Update scheduler
lrm = get_lr_multiplier(step)
for group in optimizer.param_groups:
    group["lr"] = group["initial_lr"] * lrm
    if group['kind'] == 'muon':
        group["momentum"] = get_muon_momentum(step)
        group["weight_decay"] = get_weight_decay(step)

# 3. Optimizer step
optimizer.step()
model.zero_grad(set_to_none=True)
```

**Skeleton**:
```python
"""
Training loop body (per step):

1. Gradient Accumulation:
   for micro_step in range(grad_accum_steps):
       loss = model(x, y) / grad_accum_steps
       loss.backward()
       prefetch next batch

2. Scheduler update:
   lrm = get_lr_multiplier(step)
   For each param_group: lr = initial_lr * lrm
   Muon groups additionally update momentum and weight_decay

3. optimizer.step() + model.zero_grad(set_to_none=True)

Note: loss / grad_accum_steps is needed because .backward() accumulates gradients (sum),
      so we manually divide by the number of steps to get the average gradient.

See reference implementation: base_train.py training step section
"""
```

---

## Unit Tests

```python
# tests/test_stage05.py
import math

def test_lr_schedule_warmup():
    """Test warmup phase: LR grows linearly from 0 to 1"""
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

    # warmup: first 100 steps
    assert get_lr_multiplier(0) < 0.02  # near 0
    assert abs(get_lr_multiplier(49) - 0.5) < 0.02  # ~50%
    assert abs(get_lr_multiplier(99) - 1.0) < 0.02  # ~100%

def test_lr_schedule_constant():
    """Test constant phase: LR = 1.0"""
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
    # constant phase: 100 to 500
    for it in [200, 300, 400, 499]:
        assert get_lr_multiplier(it) == 1.0

def test_lr_schedule_warmdown():
    """Test warmdown phase: LR decays linearly from 1.0 to 0"""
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
    """Test Muon momentum warmup"""
    def get_muon_momentum(it):
        frac = min(it / 300, 1)
        return (1 - frac) * 0.85 + frac * 0.95

    assert get_muon_momentum(0) == 0.85
    assert abs(get_muon_momentum(150) - 0.90) < 0.01
    assert get_muon_momentum(300) == 0.95
    assert get_muon_momentum(1000) == 0.95

def test_weight_decay_schedule():
    """Test weight decay linear decay"""
    num_iterations = 1000
    wd_base = 0.2
    def get_weight_decay(it):
        return wd_base * (1 - it / num_iterations)

    assert get_weight_decay(0) == 0.2
    assert abs(get_weight_decay(500) - 0.1) < 1e-6
    assert abs(get_weight_decay(1000)) < 1e-6

def test_scaling_laws_batch_size():
    """Test batch size computation formula"""
    B_REF = 2**19  # 524288
    D_REF = 1000000  # hypothetical value
    target_tokens = 2000000  # 2x D_REF
    batch_size_ratio = target_tokens / D_REF
    predicted = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted))
    # B_opt should be larger than B_REF (more tokens)
    assert total_batch_size >= B_REF

def test_scaling_laws_lr_scale():
    """Test LR scaling formula"""
    B_REF = 2**19
    # batch size == B_REF → scale = 1.0
    assert abs((B_REF / B_REF) ** 0.5 - 1.0) < 1e-6
    # batch size 4x → scale = 2.0
    assert abs((4 * B_REF / B_REF) ** 0.5 - 2.0) < 1e-6

def test_grad_accum_normalization():
    """Test gradient accumulation loss normalization"""
    import torch
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(n_layer=2, n_embd=64, n_head=4, n_kv_head=4, vocab_size=256, sequence_len=16)
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    model.init_weights()
    idx = torch.randint(0, 256, (2, 8))
    targets = torch.randint(0, 256, (2, 8))
    # Single step full batch
    loss_full = model(idx, targets)
    # Two-step grad accum (manual simulation)
    loss1 = model(idx[:1], targets[:1])
    loss2 = model(idx[1:], targets[1:])
    loss_accum = (loss1 + loss2) / 2
    # Should be close (not exact due to mean vs split mean)
    assert abs(loss_full.item() - loss_accum.item()) < 0.5
```
