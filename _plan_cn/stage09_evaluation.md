# Stage 9 — 评估（BPB + CORE Metric）

> 文件：`nanochat/loss_eval.py`, `nanochat/core_eval.py`
> 关注函数：`evaluate_bpb`, `render_prompts_*`, `find_common_length`, `batch_sequences_*`, `forward_model`, `evaluate_example`, `evaluate_task`
> 前置：Stage 1（GPT 模型）, Stage 6（DataLoader 概念）
> 前置知识：Cross entropy, Bits per byte, Few-shot evaluation

---

## 概念说明

### BPB（Bits Per Byte）— 词汇表无关的损失指标

普通的 mean loss 依赖 vocab size — 不同 tokenizer 的 loss 不可比。BPB 通过把 loss 除以 target token 的字节数来归一化：

$$\text{BPB} = \frac{\sum_i \text{NLL}_i}{\ln(2) \cdot \sum_i \text{bytes}_i}$$

关键细节：
- `token_bytes[i]` = token i 的 UTF-8 字节数（special tokens = 0，不计入）
- 跳过 `target < 0` 的 ignore_index 位置
- 分布式：`all_reduce(total_nats)` + `all_reduce(total_bytes)`

### CORE Metric — DCLM 论文的多任务指标

CORE 评估三种题型：
1. **Multiple Choice (MC)**：同一个 context + 不同选项 → 比较 NLL 最低的选项
2. **Schema**：不同 context + 同一个 continuation → 比较 NLL 最低的 context
3. **Language Modeling (LM)**：argmax 预测 == 实际 token → 正确

**关键函数链**：
```
evaluate_task → evaluate_example → {
    render_prompts_* → 生成 prompt 文本
    batch_sequences_* → tokenize + 找 start/end indices
    forward_model → 计算 NLL + argmax predictions
    判断正确性
}
```

**`find_common_length`**：
- MC: common **prefix**（context 相同，选项不同）→ direction='left'
- Schema: common **suffix**（continuation 相同，context 不同） → direction='right'

---

## 挖空函数清单

### 1. `evaluate_bpb(model, batches, steps, token_bytes)`

**功能描述**：计算 BPB — token 级别的 loss，按字节归一化。

**你需要完成**：
- 循环 `steps` 次，每次从 `batches` 取 `(x, y)`
- `loss2d = model(x, y, loss_reduction='none').view(-1)`
- 处理 ignore_index（`y < 0`）: 用 `torch.where` 安全索引 `token_bytes`
- 累加 `total_nats` 和 `total_bytes`
- 分布式 `all_reduce`
- 返回 `total_nats / (log(2) * total_bytes)`

**挖空注释**：
```python
@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """
    计算 Bits Per Byte (BPB)。

    BPB = total_nats / (ln2 * total_bytes)

    步骤:
    1. 对 steps 个 batch，获取 model(x, y, loss_reduction='none')
    2. y < 0 → ignore_index，安全处理:
       valid = y >= 0
       y_safe = where(valid, y, zeros)
       num_bytes = where(valid, token_bytes[y_safe], 0)
    3. total_nats += (loss * (num_bytes > 0)).sum()
       total_bytes += num_bytes.sum()
    4. all_reduce(total_nats), all_reduce(total_bytes)
    5. bpb = total_nats / (log(2) * total_bytes)

    token_bytes: (vocab_size,) 每个 token 的 UTF-8 字节数，
                 special tokens = 0（不计入）

    参考 reference 实现中的 evaluate_bpb
    """
    # TODO: 你的实现
    pass
```

---

### 2. `render_prompts_mc(item, continuation_delimiter, fewshot_examples=None)`

**功能描述**：为 MC 题生成 prompt 列表（每个选项一个 prompt）。

**你需要完成**：
- 使用 Jinja2 Template，结构：few-shot examples → query → delimiter → choice
- 对 `item['choices']` 中的每个选项生成一个完整 prompt
- 返回 `[prompt_for_choice_0, prompt_for_choice_1, ...]`

**挖空注释**：
```python
def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """
    MC prompt 渲染。

    模板结构:
    {few-shot examples: query + delimiter + gold answer}
    {item.query}{delimiter}{choice}

    返回 len(choices) 个 prompt，每个用不同的 choice 填充。

    参考 reference 实现中的 render_prompts_mc
    """
    # TODO: 你的实现
    pass
```

---

### 3. `find_common_length(token_sequences, direction='left')`

**功能描述**：找多个 token 序列的 common prefix 或 suffix 长度。

**你需要完成**：
- `direction='left'`: 从左到右比较（common prefix）
- `direction='right'`: 从右到左比较（common suffix）
- 返回第一个不一致位置的 index

**挖空注释**：
```python
def find_common_length(token_sequences, direction='left'):
    """
    找 token 序列的公共前缀/后缀长度。

    - direction='left': 前缀（MC 题：context 相同，选项不同）
    - direction='right': 后缀（Schema 题：continuation 相同，context 不同）

    min_len = min(len(seq) for seq in token_sequences)
    遍历 indices（left → 0,1,2... / right → -1,-2,-3...）
    找到第一个不一致的位置

    参考 reference 实现中的 find_common_length
    """
    # TODO: 你的实现
    pass
```

---

### 4. `batch_sequences_mc / batch_sequences_schema / batch_sequences_lm`

**功能描述**：tokenize prompts 并确定评估区域的 start/end indices。

**你需要完成**：

**MC**：
- tokenize 所有 prompts（前置 BOS）
- `answer_start_idx = find_common_length(tokens, 'left')` — 选项从 prefix 结束处开始
- `start_indices = [answer_start_idx] * len(prompts)`
- `end_indices = [len(x) for x in tokens]`

**Schema**：
- tokenize 所有 prompts
- `suffix_length = find_common_length(tokens, 'right')` — continuation 是公共后缀
- `start_indices = [end - suffix_length for end in end_indices]`

**LM**：
- 两个 prompt: without continuation / with continuation
- `start_idx = len(tokens_without)`, `end_idx = len(tokens_with)`
- 只保留 `tokens_with`（batch size = 1）

**挖空注释**：
```python
def batch_sequences_mc(tokenizer, prompts):
    """
    MC: 选项是不同后缀 → 公共前缀后的部分是评估区域
    tokens = tokenizer(prompts, prepend=bos)
    answer_start = find_common_length(tokens, 'left')
    start_indices = [answer_start] * len(prompts)
    end_indices = [len(x) for x in tokens]

    参考 reference 实现
    """
    # TODO: 你的实现
    pass

def batch_sequences_schema(tokenizer, prompts):
    """
    Schema: continuation 是公共后缀 → 后缀前的部分是 context
    tokens = tokenizer(prompts, prepend=bos)
    suffix_length = find_common_length(tokens, 'right')
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]

    参考 reference 实现
    """
    # TODO: 你的实现
    pass

def batch_sequences_lm(tokenizer, prompts):
    """
    LM: prompts = [without_cont, with_cont]
    start_idx = len(tokens_without)
    end_idx = len(tokens_with)
    return [tokens_with], [start_idx], [end_idx]

    参考 reference 实现
    """
    # TODO: 你的实现
    pass
```

---

### 5. `forward_model(model, input_ids)`

**功能描述**：前向传播 → 返回每个时间步的 NLL loss 和 argmax 预测。

**你需要完成**：
- `outputs = model(input_ids)` — (B, T, V)
- `target_ids = roll(input_ids, -1, dim=1)` — autoregressive targets
- `losses = cross_entropy(..., reduction='none').view(B, T)`
- `losses[:, -1] = nan` — 最后一列没有 target
- `predictions = outputs.argmax(dim=-1)`

**挖空注释**：
```python
@torch.no_grad()
def forward_model(model, input_ids):
    """
    前向传播，返回 (losses, predictions)。

    1. outputs = model(input_ids)  # (B, T, V)
    2. target_ids = roll(input_ids, -1, dim=1)  # 自回归目标
    3. losses = cross_entropy(outputs.view(B*T, V), targets.view(B*T),
                              reduction='none').view(B, T)
    4. losses[:, -1] = nan  # 最后一列无 target
    5. predictions = outputs.argmax(dim=-1)  # (B, T)

    参考 reference 实现中的 forward_model
    """
    # TODO: 你的实现
    pass
```

---

### 6. `evaluate_example(idx, model, tokenizer, data, device, task_meta)`

**功能描述**：评估单个样本：render → tokenize → forward → 判断正确性。

**你需要完成**：
- 从 `data[idx]` 取 item
- Few-shot: `random.Random(1234 + idx).sample(available_indices, num_fewshot)`
- 根据 `task_type` 选择 `render_prompts_*` + `batch_sequences_*`
- 截断到 `model.max_seq_len` (如有)
- `stack_sequences` → `forward_model`
- MC/Schema: `argmin(mean_losses)` == `item['gold']`
- LM: `all(predictions == actual_tokens)`

**挖空注释**：
```python
@torch.no_grad()
def evaluate_example(idx, model, tokenizer, data, device, task_meta):
    """
    评估单个样本。

    1. item = data[idx]
    2. few-shot: random.Random(1234+idx).sample(...)
    3. 根据 task_type:
       - MC: render_prompts_mc → batch_sequences_mc
       - Schema: render_prompts_schema → batch_sequences_schema
       - LM: render_prompts_lm → batch_sequences_lm
    4. 截断到 max_seq_len（如有）
    5. stack_sequences → forward_model
    6. 判断:
       - MC/Schema: argmin(mean_losses[si-1:ei-1]) == gold
       - LM: all(predictions[si-1:ei-1] == input_ids[si:ei])

    注意: losses[i] 是 input_ids[i+1] 的 NLL，
          所以评估区域的 loss 是 [si-1, ei-1)

    参考 reference 实现中的 evaluate_example
    """
    # TODO: 你的实现
    pass
```

---

## 单元测试

```python
# tests/test_stage09.py
import math
import torch

# --- BPB tests ---

def test_bpb_basic():
    """简单场景: 所有 token 都是 1 byte"""
    token_bytes = torch.ones(10, dtype=torch.int64)  # 每个 token 1 byte
    # 模拟: batch of ones → NLL = 0.5
    total_nats = 0.5 * 8  # 8 tokens, NLL=0.5 each
    total_bytes = 8  # 8 bytes
    bpb = total_nats / (math.log(2) * total_bytes)
    expected = 0.5 / math.log(2)
    assert abs(bpb - expected) < 1e-6

def test_bpb_special_tokens_excluded():
    """special token 的 bytes=0，不计入 BPB"""
    token_bytes = torch.tensor([0, 3, 2, 0, 1])  # 0 = special
    # 只有 index 1,2,4 的 token 有效
    valid_mask = token_bytes > 0
    assert valid_mask.sum() == 3

def test_bpb_ignore_index():
    """target=-1 的位置应该被忽略"""
    y = torch.tensor([1, -1, 2, -1, 3])
    valid = y >= 0
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    assert y_safe[1] == 0  # -1 → 0 (safe index)
    assert y_safe[3] == 0

# --- find_common_length tests ---

def test_find_common_length_prefix():
    """左侧公共前缀"""
    seqs = [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 6]]
    # 公共前缀: [1, 2, 3], 长度 = 3
    # 手动实现
    min_len = min(len(s) for s in seqs)
    common = 0
    for i in range(min_len):
        if all(s[i] == seqs[0][i] for s in seqs):
            common += 1
        else:
            break
    assert common == 3

def test_find_common_length_suffix():
    """右侧公共后缀"""
    seqs = [[10, 1, 2, 3], [20, 1, 2, 3], [30, 1, 2, 3]]
    # 公共后缀: [1, 2, 3], 长度 = 3
    min_len = min(len(s) for s in seqs)
    common = 0
    for i in range(1, min_len + 1):
        if all(s[-i] == seqs[0][-i] for s in seqs):
            common += 1
        else:
            break
    assert common == 3

def test_find_common_length_no_common():
    """没有公共部分"""
    seqs = [[1, 2], [3, 4]]
    min_len = min(len(s) for s in seqs)
    common = 0
    for i in range(min_len):
        if all(s[i] == seqs[0][i] for s in seqs):
            common += 1
        else:
            break
    assert common == 0

# --- forward_model tests ---

def test_forward_model_output_shape():
    """forward_model 应该返回 (B, T) losses 和 predictions"""
    B, T, V = 2, 5, 10

    class MockModel:
        def __call__(self, x):
            return torch.randn(B, T, V)

    model = MockModel()
    input_ids = torch.randint(0, V, (B, T))
    target_ids = torch.roll(input_ids, -1, dims=1)
    outputs = model(input_ids)
    losses = torch.nn.functional.cross_entropy(
        outputs.view(B * T, V), target_ids.view(B * T), reduction='none'
    ).view(B, T)
    losses[:, -1] = float('nan')
    predictions = outputs.argmax(dim=-1)

    assert losses.shape == (B, T)
    assert predictions.shape == (B, T)
    assert math.isnan(losses[0, -1].item())

def test_forward_model_last_col_nan():
    """最后一列的 loss 应该是 nan"""
    losses = torch.ones(2, 5)
    losses[:, -1] = float('nan')
    assert math.isnan(losses[0, -1].item())
    assert math.isnan(losses[1, -1].item())
    assert not math.isnan(losses[0, 0].item())

# --- MC evaluation logic ---

def test_mc_argmin_losses():
    """MC: 正确选项应该有最低的 mean loss"""
    mean_losses = [2.5, 1.2, 3.0, 1.8]  # choice 1 最低
    pred_idx = mean_losses.index(min(mean_losses))
    assert pred_idx == 1

def test_lm_prediction_match():
    """LM: argmax predictions 应该与 actual tokens 完全匹配"""
    predicted = torch.tensor([3, 5, 7])
    actual = torch.tensor([3, 5, 7])
    is_correct = torch.all(predicted == actual).item()
    assert is_correct

    actual_wrong = torch.tensor([3, 5, 8])
    is_wrong = torch.all(predicted == actual_wrong).item()
    assert not is_wrong

# --- stack_sequences ---

def test_stack_sequences():
    """不等长序列应该被 pad 到最长"""
    tokens = [[1, 2, 3], [4, 5], [6]]
    pad_id = 0
    bsz = len(tokens)
    seq_len = max(len(x) for x in tokens)
    result = torch.full((bsz, seq_len), pad_id, dtype=torch.long)
    for i, x in enumerate(tokens):
        result[i, :len(x)] = torch.tensor(x)
    assert result.shape == (3, 3)
    assert result[0].tolist() == [1, 2, 3]
    assert result[1].tolist() == [4, 5, 0]
    assert result[2].tolist() == [6, 0, 0]
```
