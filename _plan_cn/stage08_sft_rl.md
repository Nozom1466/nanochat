# Stage 8 — 监督微调（SFT）与强化学习（RL）

> 文件：`scripts/chat_sft.py`, `scripts/chat_rl.py`, `tasks/common.py`
> 关注类/函数：`Task`, `TaskMixture`, `sft_data_generator_bos_bestfit`, `get_batch`（RL rollout）
> 前置：Stage 5（训练循环）, Stage 6（数据管道）, Stage 7（推理引擎）
> 前置知识：SFT loss masking, REINFORCE/GRPO, advantage normalization

---

## 概念说明

### SFT（监督微调）

nanochat 采用**两阶段后训练**：先 SFT 再 RL。

**SFT 数据混合**：
- SmolTalk（460K 行对话）
- Identity conversations（自定义 JSONL）
- MMLU × N（100K × N epochs，教多选）
- GSM8K × N（8K × N epochs，教数学 + Tool Use）
- SimpleSpelling（拼写）、SpellingBee（字母计数）

**`TaskMixture`**：将多个 Task 的 `(task_idx, local_idx)` 对展开成全局 index_map，确定性 shuffle (seed=42)，确保不同任务在训练中均匀交织。

**SFT DataLoader (`sft_data_generator_bos_bestfit`)**：
- 与 Stage 6 的 pretrain DataLoader 类似，但有关键区别：
  - 数据源是对话而非文档
  - **BOS-aligned Best-Fit Pad Packing**：当没有对话能放入剩余空间时，用 BOS token **填充**（不裁切），target 设为 -1
  - 跟踪 epoch 进度（`consumed` vs `cursor`）
  - 支持 `num_iterations` 提前停止或 epoch 完整训练

**优化器热启动**：
- 从 pretrain checkpoint 加载 optimizer state（动量等）
- 但 LR 必须保存再恢复（因为 pretrain warmdown 把 LR 降到 ~0）

### RL（强化学习）

简化版 GRPO（本质是 REINFORCE）：
1. **删除 trust region**：无 KL 正则
2. **On-policy**：无需 PPO ratio+clip
3. **DAPO style**：token-level normalization，非 sequence-level
4. **简化 advantage**：`advantage = reward - mean(reward)`（无 sigma 归一化）

**RL 训练循环**：
1. 对每个 GSM8K 问题，用 Engine 生成 `num_samples` 个 rollout
2. 计算每个样本的 reward（正确=1，错误=0）
3. 计算 log prob：`logp = -model(x, y, loss_reduction='none')`
4. PG objective：`(logp * advantages).sum() / num_valid_tokens`
5. Loss = `-pg_obj`（最小化）

---

## 挖空函数清单

### 1. `TaskMixture.__init__(self, tasks, **kwargs)`

**功能描述**：构建多任务混合数据集——将所有 task 的 example 展开、确定性 shuffle。

**你需要完成**：
- 保存 `tasks`, 计算 `lengths` 和 `num_conversations`
- 构建 `index_map`: 所有 `(task_idx, local_idx)` 对
- 用 `random.Random(42)` 确定性 shuffle `index_map`

**挖空注释**：
```python
def __init__(self, tasks, **kwargs):
    """
    构建混合数据集。

    1. self.tasks = tasks
    2. self.lengths = [len(t) for t in tasks]
    3. self.num_conversations = sum(lengths)
    4. self.index_map = [(task_idx, local_idx) for each task, for each local_idx]
    5. random.Random(42).shuffle(self.index_map)  # 确定性 shuffle

    Fun trick: 同一个 task 传入多次 → 过采样

    参考 reference 实现中的 TaskMixture.__init__
    """
    super().__init__(**kwargs)
    # TODO: 你的实现
    pass
```

---

### 2. `TaskMixture.get_example(self, index)`

**功能描述**：根据 shuffled index_map 获取对应的对话。

**你需要完成**：
- 边界检查：`0 <= index < self.num_conversations`
- `task_idx, local_idx = self.index_map[index]`
- `return self.tasks[task_idx][local_idx]`

**挖空注释**：
```python
def get_example(self, index):
    """
    从 shuffled index_map 获取对话。

    assert 0 <= index < self.num_conversations
    task_idx, local_idx = self.index_map[index]
    return self.tasks[task_idx][local_idx]

    参考 reference 实现中的 TaskMixture.get_example
    """
    # TODO: 你的实现
    pass
```

---

### 3. `sft_data_generator_bos_bestfit(split, buffer_size=100)` — BOS-Aligned Pad Packing

**功能描述**：SFT 对话的 BOS-aligned DataLoader，使用 best-fit packing + pad（不裁切）。

**你需要完成**：

**内部函数 `refill_buffer()`**：
- 从 dataset 取对话 → tokenize → 加入 `conv_buffer`
- cursor 按 `ddp_world_size` 步进，cursor 越界时 wrap + epoch++

**主循环**：
- 对每个 device_batch_size 的行：
  - 循环 best-fit：找 buffer 中最大且 <= remaining 的对话 → pop → extend
  - 无法放入 → **pad** remainder（用 BOS tokens），标记 content_len
- 构建 tensors：`inputs = batch[:, :-1]`, `targets = batch[:, 1:]`
- Mask padding: `targets[i, content_len-1:] = -1`
- 更新 `last_step`, `approx_progress`, `current_epoch`

**挖空注释**：
```python
def sft_data_generator_bos_bestfit(split, buffer_size=100):
    """
    BOS-aligned SFT DataLoader with best-fit pad packing.

    vs pretrain DataLoader (Stage 6):
    - 数据源: 对话（tokenizer.render_conversation）而非文档
    - 放不下时: 填充 padding（BOS tokens）而非裁切
    - padding targets 设为 -1 (ignore_index)
    - 按 consumed（实际消耗）vs cursor（预取）跟踪 epoch

    best-fit packing:
    for each row in device_batch_size:
        while row not full:
            refill_buffer()
            找 buffer 中最大且 <= remaining 的对话
            如果找到: pop, extend row
            如果没有: pad + break

    padding masking:
    for i, content_len in enumerate(row_lengths):
        if content_len < row_capacity:
            targets[i, content_len-1:] = -1

    参考 reference 实现中的 sft_data_generator_bos_bestfit
    """
    # TODO: 你的实现
    pass
```

---

### 4. 优化器热启动 — 保存/恢复 LR

**功能描述**：从 pretrain checkpoint 加载 optimizer state 但恢复 SFT 的 LR。

**你需要完成**：理解以下关键 pattern：

```python
# 保存当前 SFT 的 LR
base_lrs = [group["lr"] for group in optimizer.param_groups]
# 加载 pretrain state（会覆盖 LR！）
optimizer.load_state_dict(optimizer_data)
# 恢复 SFT 的 LR
for group, base_lr in zip(optimizer.param_groups, base_lrs):
    group["lr"] = base_lr
```

**挖空注释**：
```python
# 为什么需要这个 pattern？
# pretrain warmdown 会把 LR 降到几乎 0
# load_state_dict 会用 pretrain 的 param_group metadata 覆盖 SFT 的
# 我们只需要动量 buffer，不需要旧的 LR

# TODO: 实现加载 optimizer + 恢复 LR
# 1. base_lrs = [group["lr"] for group in optimizer.param_groups]
# 2. optimizer.load_state_dict(optimizer_data)
# 3. 恢复: for group, base_lr in zip(optimizer.param_groups, base_lrs): ...
```

---

### 5. RL `get_batch()` — Rollout + Reward + Advantage 计算

**功能描述**：生成 GRPO rollout batch：采样 → 奖励 → advantage → 构建训练 tensors。

**你需要完成**：
1. 从 task 取 conversation → `render_for_completion` → tokens
2. 用 `engine.generate_batch` 采样 `num_samples` 个 rollout
3. 对每个样本：decode → `task.reward()` → reward
4. Pad sequences（用 `assistant_end`），构建 mask
5. `inputs = ids[:, :-1]`, `targets = ids[:, 1:]`
6. Mask forced tokens: `targets[mask == 0] = -1`
7. Advantage: `advantages = rewards - rewards.mean()`

**挖空注释**：
```python
@torch.no_grad()
def get_batch():
    """
    GRPO rollout generator。

    for each example in cycle(task):
        1. tokens = tokenizer.render_for_completion(conversation)
        2. 采样: engine.generate_batch(tokens, num_samples=...)
        3. 计算 reward: task.reward(conversation, generated_text)
        4. Pad: 用 assistant_end pad 到 max_length
        5. 构建 inputs/targets, mask forced tokens (mask==0 → targets=-1)
        6. advantages = rewards - rewards.mean()

    yield sequences, inputs, targets, rewards, advantages

    关键设计:
    - mask==0 覆盖 prompt tokens 和 tool use forced tokens
    - advantage 只用 (r - mu)，不除 sigma（DAPO style）

    参考 reference 实现中的 get_batch
    """
    # TODO: 你的实现
    pass
```

---

### 6. RL 训练循环 — PG Loss 计算

**功能描述**：计算 REINFORCE/GRPO 的 policy gradient loss。

**你需要完成**：
```python
# 计算 log prob（注意 model 返回 NLL，要取负）
logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)  # (B, T)

# Policy gradient objective（注意 ignore_index=-1 → 这些位置的 loss 已经是 0）
pg_obj = (logp * advantages.unsqueeze(-1)).sum()

# 归一化
num_valid = (targets >= 0).sum().clamp(min=1)
pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)

# 最小化负的 objective
loss = -pg_obj
loss.backward()
```

**挖空注释**：
```python
# TODO: 实现 PG loss
# 1. logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)
# 2. pg_obj = (logp * advantages.unsqueeze(-1)).sum()
# 3. 归一化: / (num_valid * num_passes * examples_per_rank)
# 4. loss = -pg_obj
# 5. loss.backward()
```

---

## 单元测试

```python
# tests/test_stage08.py
import random
import torch

# --- TaskMixture tests ---

class DummyTask:
    """用于测试的简单 Task"""
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        return self.data[idx]

def test_task_mixture_length():
    """混合数据集长度应等于所有 task 长度之和"""
    from tasks.common import TaskMixture
    t1 = DummyTask(["a", "b", "c"])
    t2 = DummyTask(["d", "e"])
    mix = TaskMixture([t1, t2])
    assert len(mix) == 5

def test_task_mixture_deterministic():
    """同样的 tasks 应该产生同样的 shuffle"""
    from tasks.common import TaskMixture
    t1 = DummyTask(list(range(10)))
    t2 = DummyTask(list(range(10, 20)))
    mix1 = TaskMixture([t1, t2])
    mix2 = TaskMixture([t1, t2])
    for i in range(20):
        assert mix1[i] == mix2[i]

def test_task_mixture_all_items_present():
    """shuffle 后所有原始元素必须仍然存在"""
    from tasks.common import TaskMixture
    t1 = DummyTask(["a", "b", "c"])
    t2 = DummyTask(["d", "e", "f"])
    mix = TaskMixture([t1, t2])
    items = set(mix[i] for i in range(6))
    assert items == {"a", "b", "c", "d", "e", "f"}

def test_task_mixture_oversample():
    """同一 task 传入多次 → 过采样"""
    from tasks.common import TaskMixture
    t1 = DummyTask(["a"])
    mix = TaskMixture([t1, t1, t1])  # 3x oversampling
    assert len(mix) == 3

def test_task_mixture_get_example_bounds():
    """越界 index 应该 assert error"""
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
    """best-fit: 选最大的能放进去的；放不下则 pad"""
    # 模拟: row_capacity = 10, buffer = [3, 7, 5, 12]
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

    # 应该先放 7（最大且 <=10），再放 3（最大且 <=3）
    assert used == [7, 3]
    assert row_len == 10  # 完美填充

def test_padding_mask():
    """padding 位置的 targets 应被 mask 为 -1"""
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
    """PG loss: 正 advantage 的 token 应该被鼓励（增大 logp）"""
    logp = torch.tensor([[0.1, 0.2, 0.3]])  # (1, 3)
    advantage = torch.tensor([1.0])  # 正 advantage
    pg_obj = (logp * advantage.unsqueeze(-1)).sum()
    loss = -pg_obj
    # 正 advantage + 正 logp → 正 pg_obj → 负 loss（好的）
    assert loss.item() < 0

def test_mask_forced_tokens():
    """mask==0 的位置 target 应该被设为 -1"""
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
    """optimizer load_state_dict 后应该恢复 SFT 的 LR"""
    # 模拟: SFT LR = 0.01, pretrain state 中 LR ~= 0
    sft_lr = 0.01
    param = torch.nn.Parameter(torch.randn(3))
    optimizer = torch.optim.Adam([{'params': [param], 'lr': sft_lr}])
    base_lrs = [g["lr"] for g in optimizer.param_groups]

    # 模拟 pretrain state 覆盖 LR
    state = optimizer.state_dict()
    state['param_groups'][0]['lr'] = 1e-8  # pretrain warmdown → ~0
    optimizer.load_state_dict(state)
    assert optimizer.param_groups[0]["lr"] == 1e-8  # 被覆盖了

    # 恢复
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base_lr
    assert optimizer.param_groups[0]["lr"] == sft_lr
```
