# Stage 8 — Supervised Fine-Tuning (SFT) & Reinforcement Learning (RL)

> Files: `scripts/chat_sft.py`, `scripts/chat_rl.py`, `tasks/common.py`
> Key classes/functions: `Task`, `TaskMixture`, `sft_data_generator_bos_bestfit`, `get_batch` (RL rollout)
> Prerequisites: Stage 5 (training loop), Stage 6 (data pipeline), Stage 7 (inference engine)
> Background: SFT loss masking, REINFORCE/GRPO, advantage normalization

---

## Concepts

### SFT (Supervised Fine-Tuning)

nanochat uses a **two-stage post-training** approach: SFT first, then RL.

**SFT data mixture**:
- SmolTalk (460K conversation rows)
- Identity conversations (custom JSONL)
- MMLU × N (100K × N epochs, teaching multiple choice)
- GSM8K × N (8K × N epochs, teaching math + Tool Use)
- SimpleSpelling (spelling), SpellingBee (letter counting)

**`TaskMixture`**: expands all tasks' `(task_idx, local_idx)` pairs into a global index_map, deterministically shuffles (seed=42), ensuring different tasks are uniformly interleaved during training.

**SFT DataLoader (`sft_data_generator_bos_bestfit`)**:
- Similar to Stage 6's pretrain DataLoader but with key differences:
  - Data source is conversations, not documents
  - **BOS-aligned Best-Fit Pad Packing**: when no conversation fits the remaining space, **pad** with BOS tokens (no cropping), set targets to -1
  - Tracks epoch progress (`consumed` vs `cursor`)
  - Supports `num_iterations` early stopping or full-epoch training

**Optimizer warm-start**:
- Load optimizer state from pretrain checkpoint (momentum buffers, etc.)
- But LR must be saved then restored (because pretrain warmdown reduces LR to ~0)

### RL (Reinforcement Learning)

Simplified GRPO (essentially REINFORCE):
1. **No trust region**: no KL regularization
2. **On-policy**: no PPO ratio+clip needed
3. **DAPO style**: token-level normalization, not sequence-level
4. **Simplified advantage**: `advantage = reward - mean(reward)` (no sigma normalization)

**RL training loop**:
1. For each GSM8K problem, use Engine to generate `num_samples` rollouts
2. Compute reward for each sample (correct=1, incorrect=0)
3. Compute log prob: `logp = -model(x, y, loss_reduction='none')`
4. PG objective: `(logp * advantages).sum() / num_valid_tokens`
5. Loss = `-pg_obj` (minimize)

---

## Functions to Implement

### 1. `TaskMixture.__init__(self, tasks, **kwargs)`

**Description**: Build a multi-task mixture dataset — expand all task examples, deterministically shuffle.

**You need to implement**:
- Store `tasks`, compute `lengths` and `num_conversations`
- Build `index_map`: all `(task_idx, local_idx)` pairs
- Deterministically shuffle `index_map` with `random.Random(42)`

**Skeleton**:
```python
def __init__(self, tasks, **kwargs):
    """
    Build mixture dataset.

    1. self.tasks = tasks
    2. self.lengths = [len(t) for t in tasks]
    3. self.num_conversations = sum(lengths)
    4. self.index_map = [(task_idx, local_idx) for each task, for each local_idx]
    5. random.Random(42).shuffle(self.index_map)  # deterministic shuffle

    Fun trick: passing the same task multiple times → oversampling

    See reference implementation: TaskMixture.__init__
    """
    super().__init__(**kwargs)
    # TODO: your implementation
    pass
```

---

### 2. `TaskMixture.get_example(self, index)`

**Description**: Retrieve a conversation by shuffled index_map lookup.

**You need to implement**:
- Bounds check: `0 <= index < self.num_conversations`
- `task_idx, local_idx = self.index_map[index]`
- `return self.tasks[task_idx][local_idx]`

**Skeleton**:
```python
def get_example(self, index):
    """
    Get conversation from shuffled index_map.

    assert 0 <= index < self.num_conversations
    task_idx, local_idx = self.index_map[index]
    return self.tasks[task_idx][local_idx]

    See reference implementation: TaskMixture.get_example
    """
    # TODO: your implementation
    pass
```

---

### 3. `sft_data_generator_bos_bestfit(split, buffer_size=100)` — BOS-Aligned Pad Packing

**Description**: BOS-aligned DataLoader for SFT conversations, using best-fit packing + padding (no cropping).

**You need to implement**:

**Inner function `refill_buffer()`**:
- Fetch conversations from dataset → tokenize → add to `conv_buffer`
- Advance cursor by `ddp_world_size`; wrap + epoch++ when cursor exceeds bounds

**Main loop**:
- For each row in device_batch_size:
  - Best-fit loop: find largest conversation in buffer that fits ≤ remaining → pop → extend
  - If nothing fits → **pad** remainder (with BOS tokens), record content_len
- Build tensors: `inputs = batch[:, :-1]`, `targets = batch[:, 1:]`
- Mask padding: `targets[i, content_len-1:] = -1`
- Update `last_step`, `approx_progress`, `current_epoch`

**Skeleton**:
```python
def sft_data_generator_bos_bestfit(split, buffer_size=100):
    """
    BOS-aligned SFT DataLoader with best-fit pad packing.

    vs pretrain DataLoader (Stage 6):
    - Data source: conversations (tokenizer.render_conversation) not documents
    - When nothing fits: pad (BOS tokens) instead of cropping
    - Padding targets set to -1 (ignore_index)
    - Track epoch via consumed (actually consumed) vs cursor (prefetched)

    best-fit packing:
    for each row in device_batch_size:
        while row not full:
            refill_buffer()
            find largest conv in buffer that fits ≤ remaining
            if found: pop, extend row
            if not: pad + break

    padding masking:
    for i, content_len in enumerate(row_lengths):
        if content_len < row_capacity:
            targets[i, content_len-1:] = -1

    See reference implementation: sft_data_generator_bos_bestfit
    """
    # TODO: your implementation
    pass
```

---

### 4. Optimizer Warm-Start — Save/Restore LR

**Description**: Load optimizer state from pretrain checkpoint but restore SFT learning rates.

**You need to understand** this key pattern:

```python
# Save current SFT learning rates
base_lrs = [group["lr"] for group in optimizer.param_groups]
# Load pretrain state (this will overwrite LRs!)
optimizer.load_state_dict(optimizer_data)
# Restore SFT learning rates
for group, base_lr in zip(optimizer.param_groups, base_lrs):
    group["lr"] = base_lr
```

**Skeleton**:
```python
# Why is this pattern needed?
# Pretrain warmdown reduces LR to nearly 0
# load_state_dict overwrites SFT param_group metadata with pretrain's
# We only need the momentum buffers, not the old LR

# TODO: implement optimizer loading + LR restoration
# 1. base_lrs = [group["lr"] for group in optimizer.param_groups]
# 2. optimizer.load_state_dict(optimizer_data)
# 3. Restore: for group, base_lr in zip(optimizer.param_groups, base_lrs): ...
```

---

### 5. RL `get_batch()` — Rollout + Reward + Advantage Computation

**Description**: Generate GRPO rollout batch: sample → reward → advantage → build training tensors.

**You need to implement**:
1. Get conversation from task → `render_for_completion` → tokens
2. Use `engine.generate_batch` to sample `num_samples` rollouts
3. For each sample: decode → `task.reward()` → reward
4. Pad sequences (with `assistant_end`), build mask
5. `inputs = ids[:, :-1]`, `targets = ids[:, 1:]`
6. Mask forced tokens: `targets[mask == 0] = -1`
7. Advantage: `advantages = rewards - rewards.mean()`

**Skeleton**:
```python
@torch.no_grad()
def get_batch():
    """
    GRPO rollout generator.

    for each example in cycle(task):
        1. tokens = tokenizer.render_for_completion(conversation)
        2. Sample: engine.generate_batch(tokens, num_samples=...)
        3. Compute reward: task.reward(conversation, generated_text)
        4. Pad: pad with assistant_end to max_length
        5. Build inputs/targets, mask forced tokens (mask==0 → targets=-1)
        6. advantages = rewards - rewards.mean()

    yield sequences, inputs, targets, rewards, advantages

    Key design choices:
    - mask==0 covers prompt tokens and tool use forced tokens
    - advantage uses only (r - mu), no sigma division (DAPO style)

    See reference implementation: get_batch
    """
    # TODO: your implementation
    pass
```

---

### 6. RL Training Loop — PG Loss Computation

**Description**: Compute the REINFORCE/GRPO policy gradient loss.

**You need to implement**:
```python
# Compute log prob (note: model returns NLL, negate it)
logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)  # (B, T)

# Policy gradient objective (note: ignore_index=-1 → those positions already have 0 loss)
pg_obj = (logp * advantages.unsqueeze(-1)).sum()

# Normalize
num_valid = (targets >= 0).sum().clamp(min=1)
pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)

# Minimize the negative objective
loss = -pg_obj
loss.backward()
```

**Skeleton**:
```python
# TODO: implement PG loss
# 1. logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)
# 2. pg_obj = (logp * advantages.unsqueeze(-1)).sum()
# 3. Normalize: / (num_valid * num_passes * examples_per_rank)
# 4. loss = -pg_obj
# 5. loss.backward()
```

---

## Unit Tests

```python
# tests/test_stage08.py
import random
import torch

# --- TaskMixture tests ---

class DummyTask:
    """Simple Task for testing"""
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]

def test_task_mixture_length():
    """Mixture length should equal sum of all task lengths"""
    from tasks.common import TaskMixture
    t1 = DummyTask(["a", "b", "c"])
    t2 = DummyTask(["d", "e"])
    mix = TaskMixture([t1, t2])
    assert len(mix) == 5

def test_task_mixture_deterministic():
    """Same tasks should produce same shuffle"""
    from tasks.common import TaskMixture
    t1 = DummyTask(list(range(10)))
    t2 = DummyTask(list(range(10, 20)))
    mix1 = TaskMixture([t1, t2])
    mix2 = TaskMixture([t1, t2])
    for i in range(20):
        assert mix1[i] == mix2[i]

def test_task_mixture_all_items_present():
    """All original elements must still be present after shuffle"""
    from tasks.common import TaskMixture
    t1 = DummyTask(["a", "b", "c"])
    t2 = DummyTask(["d", "e", "f"])
    mix = TaskMixture([t1, t2])
    items = set(mix[i] for i in range(6))
    assert items == {"a", "b", "c", "d", "e", "f"}

def test_task_mixture_oversample():
    """Passing the same task multiple times → oversampling"""
    from tasks.common import TaskMixture
    t1 = DummyTask(["a"])
    mix = TaskMixture([t1, t1, t1])  # 3x oversampling
    assert len(mix) == 3

def test_task_mixture_get_example_bounds():
    """Out-of-bounds index should raise assertion error"""
    from tasks.common import TaskMixture
    t1 = DummyTask(["a", "b"])
    mix = TaskMixture([t1])
    try:
        mix.get_example(5)
        assert False, "Should have raised"
    except AssertionError:
        pass

# --- SFT DataLoader concepts ---

def test_bestfit_pad_packing():
    """best-fit: select largest that fits; pad when nothing fits"""
    # Simulate: row_capacity = 10, buffer = [3, 7, 5, 12]
    row_capacity = 10
    buffer = [3, 7, 5, 12]  # lengths
    row_len = 0
    used = []
    remaining_buffer = list(buffer)

    while row_len < row_capacity and remaining_buffer:
        remaining = row_capacity - row_len
        best_idx = -1
        best_len = 0
        for i, l in enumerate(remaining_buffer):
            if l <= remaining and l > best_len:
                best_idx = i
                best_len = l
        if best_idx >= 0:
            used.append(remaining_buffer.pop(best_idx))
            row_len += best_len
        else:
            break  # pad

    # Should pack 7 first (largest ≤ 10), then 3 (largest ≤ 3)
    assert used == [7, 3]
    assert row_len == 10  # perfect fit

def test_padding_mask():
    """Padding positions should have targets masked to -1"""
    row_capacity = 8
    content = [1, 2, 3, 4, 5]  # 5 tokens of content
    row = content + [0] * (row_capacity - len(content))  # pad with BOS=0
    targets = torch.tensor(row[1:], dtype=torch.long)
    content_len = len(content)
    targets[content_len-1:] = -1
    # First 4 targets are real, rest are -1
    assert (targets[:content_len-1] >= 0).all()
    assert (targets[content_len-1:] == -1).all()

# --- RL concepts ---

def test_advantage_calculation():
    """advantage = reward - mean(reward)"""
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0])
    mu = rewards.mean()
    advantages = rewards - mu
    assert torch.allclose(advantages, torch.tensor([0.5, -0.5, 0.5, -0.5]))
    assert torch.allclose(advantages.mean(), torch.tensor(0.0), atol=1e-6)

def test_pg_loss_sign():
    """PG loss: positive advantage tokens should be encouraged (increase logp)"""
    logp = torch.tensor([[0.1, 0.2, 0.3]])  # (1, 3)
    advantage = torch.tensor([1.0])  # positive advantage
    pg_obj = (logp * advantage.unsqueeze(-1)).sum()
    loss = -pg_obj
    # positive advantage + positive logp → positive pg_obj → negative loss (good)
    assert loss.item() < 0

def test_mask_forced_tokens():
    """mask==0 positions should have targets set to -1"""
    targets = torch.tensor([[10, 20, 30, 40, 50]])  # (1, 5)
    masks = torch.tensor([[1, 1, 0, 0, 1]])  # 0=forced (prompt or tool output)
    targets_masked = targets.clone()
    targets_masked[masks == 0] = -1
    assert targets_masked[0, 0].item() == 10
    assert targets_masked[0, 1].item() == 20
    assert targets_masked[0, 2].item() == -1  # forced
    assert targets_masked[0, 3].item() == -1  # forced
    assert targets_masked[0, 4].item() == 50

def test_lr_warmstart_restore():
    """optimizer load_state_dict should restore SFT LR"""
    # Simulate: SFT LR = 0.01, pretrain state has LR ~= 0
    sft_lr = 0.01
    param = torch.nn.Parameter(torch.randn(3))
    optimizer = torch.optim.Adam([{'params': [param], 'lr': sft_lr}])
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    # Simulate pretrain state overwriting LR
    state = optimizer.state_dict()
    state['param_groups'][0]['lr'] = 1e-8  # pretrain warmdown → ~0
    optimizer.load_state_dict(state)
    assert optimizer.param_groups[0]["lr"] == 1e-8  # overwritten

    # Restore
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base_lr
    assert optimizer.param_groups[0]["lr"] == sft_lr
```
