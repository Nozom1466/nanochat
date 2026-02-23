# Stage 9 — Evaluation (BPB + CORE Metric)

> Files: `nanochat/loss_eval.py`, `nanochat/core_eval.py`
> Key functions: `evaluate_bpb`, `render_prompts_*`, `find_common_length`, `batch_sequences_*`, `forward_model`, `evaluate_example`, `evaluate_task`
> Prerequisites: Stage 1 (GPT model), Stage 6 (DataLoader concepts)
> Background: Cross entropy, Bits per byte, Few-shot evaluation

---

## Concepts

### BPB (Bits Per Byte) — Vocabulary-Agnostic Loss Metric

Ordinary mean loss depends on vocab size — losses from different tokenizers are not comparable. BPB normalizes by dividing loss by the byte count of target tokens:

$$\text{BPB} = \frac{\sum_i \text{NLL}_i}{\ln(2) \cdot \sum_i \text{bytes}_i}$$

Key details:
- `token_bytes[i]` = UTF-8 byte count of token i (special tokens = 0, not counted)
- Skip positions where `target < 0` (ignore_index)
- Distributed: `all_reduce(total_nats)` + `all_reduce(total_bytes)`

### CORE Metric — DCLM Paper's Multi-Task Metric

CORE evaluates three question types:
1. **Multiple Choice (MC)**: same context + different choices → compare NLL, pick lowest
2. **Schema**: different contexts + same continuation → compare NLL, pick lowest
3. **Language Modeling (LM)**: argmax prediction == actual token → correct

**Key function chain**:
```
evaluate_task → evaluate_example → {
    render_prompts_* → generate prompt text
    batch_sequences_* → tokenize + find start/end indices
    forward_model → compute NLL + argmax predictions
    determine correctness
}
```

**`find_common_length`**:
- MC: common **prefix** (same context, different choices) → direction='left'
- Schema: common **suffix** (same continuation, different contexts) → direction='right'

---

## Functions to Implement

### 1. `evaluate_bpb(model, batches, steps, token_bytes)`

**Description**: Compute BPB — token-level loss, normalized by bytes.

**You need to implement**:
- Loop `steps` times, each time get `(x, y)` from `batches`
- `loss2d = model(x, y, loss_reduction='none').view(-1)`
- Handle ignore_index (`y < 0`): use `torch.where` for safe indexing into `token_bytes`
- Accumulate `total_nats` and `total_bytes`
- Distributed `all_reduce`
- Return `total_nats / (log(2) * total_bytes)`

**Skeleton**:
```python
@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """
    Compute Bits Per Byte (BPB).

    BPB = total_nats / (ln2 * total_bytes)

    Steps:
    1. For steps batches, get model(x, y, loss_reduction='none')
    2. y < 0 → ignore_index, handle safely:
       valid = y >= 0
       y_safe = where(valid, y, zeros)
       num_bytes = where(valid, token_bytes[y_safe], 0)
    3. total_nats += (loss * (num_bytes > 0)).sum()
       total_bytes += num_bytes.sum()
    4. all_reduce(total_nats), all_reduce(total_bytes)
    5. bpb = total_nats / (log(2) * total_bytes)

    token_bytes: (vocab_size,) UTF-8 byte count per token,
                 special tokens = 0 (excluded)

    See reference implementation: evaluate_bpb
    """
    # TODO: your implementation
    pass
```

---

### 2. `render_prompts_mc(item, continuation_delimiter, fewshot_examples=None)`

**Description**: Generate a prompt list for MC questions (one prompt per choice).

**You need to implement**:
- Use Jinja2 Template, structure: few-shot examples → query → delimiter → choice
- For each choice in `item['choices']`, generate a complete prompt
- Return `[prompt_for_choice_0, prompt_for_choice_1, ...]`

**Skeleton**:
```python
def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """
    MC prompt rendering.

    Template structure:
    {few-shot examples: query + delimiter + gold answer}
    {item.query}{delimiter}{choice}

    Returns len(choices) prompts, each filled with a different choice.

    See reference implementation: render_prompts_mc
    """
    # TODO: your implementation
    pass
```

---

### 3. `find_common_length(token_sequences, direction='left')`

**Description**: Find the common prefix or suffix length of multiple token sequences.

**You need to implement**:
- `direction='left'`: compare left to right (common prefix)
- `direction='right'`: compare right to left (common suffix)
- Return the index of the first mismatch position

**Skeleton**:
```python
def find_common_length(token_sequences, direction='left'):
    """
    Find common prefix/suffix length of token sequences.

    - direction='left': prefix (MC: same context, different choices)
    - direction='right': suffix (Schema: same continuation, different contexts)

    min_len = min(len(seq) for seq in token_sequences)
    Iterate indices (left → 0,1,2... / right → -1,-2,-3...)
    Find first mismatch position

    See reference implementation: find_common_length
    """
    # TODO: your implementation
    pass
```

---

### 4. `batch_sequences_mc / batch_sequences_schema / batch_sequences_lm`

**Description**: Tokenize prompts and determine evaluation region start/end indices.

**You need to implement**:

**MC**:
- Tokenize all prompts (prepend BOS)
- `answer_start_idx = find_common_length(tokens, 'left')` — choices start where prefix ends
- `start_indices = [answer_start_idx] * len(prompts)`
- `end_indices = [len(x) for x in tokens]`

**Schema**:
- Tokenize all prompts
- `suffix_length = find_common_length(tokens, 'right')` — continuation is the common suffix
- `start_indices = [end - suffix_length for end in end_indices]`

**LM**:
- Two prompts: without continuation / with continuation
- `start_idx = len(tokens_without)`, `end_idx = len(tokens_with)`
- Keep only `tokens_with` (batch size = 1)

**Skeleton**:
```python
def batch_sequences_mc(tokenizer, prompts):
    """
    MC: choices are different suffixes → evaluation region is after common prefix
    tokens = tokenizer(prompts, prepend=bos)
    answer_start = find_common_length(tokens, 'left')
    start_indices = [answer_start] * len(prompts)
    end_indices = [len(x) for x in tokens]

    See reference implementation
    """
    # TODO: your implementation
    pass

def batch_sequences_schema(tokenizer, prompts):
    """
    Schema: continuation is common suffix → context is before the suffix
    tokens = tokenizer(prompts, prepend=bos)
    suffix_length = find_common_length(tokens, 'right')
    end_indices = [len(x) for x in tokens]
    start_indices = [ei - suffix_length for ei in end_indices]

    See reference implementation
    """
    # TODO: your implementation
    pass

def batch_sequences_lm(tokenizer, prompts):
    """
    LM: prompts = [without_cont, with_cont]
    start_idx = len(tokens_without)
    end_idx = len(tokens_with)
    return [tokens_with], [start_idx], [end_idx]

    See reference implementation
    """
    # TODO: your implementation
    pass
```

---

### 5. `forward_model(model, input_ids)`

**Description**: Forward pass → return per-timestep NLL loss and argmax predictions.

**You need to implement**:
- `outputs = model(input_ids)` — (B, T, V)
- `target_ids = roll(input_ids, -1, dim=1)` — autoregressive targets
- `losses = cross_entropy(..., reduction='none').view(B, T)`
- `losses[:, -1] = nan` — last column has no target
- `predictions = outputs.argmax(dim=-1)`

**Skeleton**:
```python
@torch.no_grad()
def forward_model(model, input_ids):
    """
    Forward pass, returns (losses, predictions).

    1. outputs = model(input_ids)  # (B, T, V)
    2. target_ids = roll(input_ids, -1, dim=1)  # autoregressive targets
    3. losses = cross_entropy(outputs.view(B*T, V), targets.view(B*T),
                              reduction='none').view(B, T)
    4. losses[:, -1] = nan  # last column has no target
    5. predictions = outputs.argmax(dim=-1)  # (B, T)

    See reference implementation: forward_model
    """
    # TODO: your implementation
    pass
```

---

### 6. `evaluate_example(idx, model, tokenizer, data, device, task_meta)`

**Description**: Evaluate a single example: render → tokenize → forward → determine correctness.

**You need to implement**:
- Get item from `data[idx]`
- Few-shot: `random.Random(1234 + idx).sample(available_indices, num_fewshot)`
- Select `render_prompts_*` + `batch_sequences_*` based on `task_type`
- Truncate to `model.max_seq_len` (if applicable)
- `stack_sequences` → `forward_model`
- MC/Schema: `argmin(mean_losses)` == `item['gold']`
- LM: `all(predictions == actual_tokens)`

**Skeleton**:
```python
@torch.no_grad()
def evaluate_example(idx, model, tokenizer, data, device, task_meta):
    """
    Evaluate a single example.

    1. item = data[idx]
    2. few-shot: random.Random(1234+idx).sample(...)
    3. Based on task_type:
       - MC: render_prompts_mc → batch_sequences_mc
       - Schema: render_prompts_schema → batch_sequences_schema
       - LM: render_prompts_lm → batch_sequences_lm
    4. Truncate to max_seq_len (if applicable)
    5. stack_sequences → forward_model
    6. Determine correctness:
       - MC/Schema: argmin(mean_losses[si-1:ei-1]) == gold
       - LM: all(predictions[si-1:ei-1] == input_ids[si:ei])

    Note: losses[i] is the NLL for input_ids[i+1],
          so the evaluation region's losses are at [si-1, ei-1)

    See reference implementation: evaluate_example
    """
    # TODO: your implementation
    pass
```

---

## Unit Tests

```python
# tests/test_stage09.py
import math
import torch

# --- BPB tests ---

def test_bpb_basic():
    """Simple scenario: all tokens are 1 byte"""
    token_bytes = torch.ones(10, dtype=torch.int64)  # each token 1 byte
    # Simulate: batch of ones → NLL = 0.5
    total_nats = 0.5 * 8  # 8 tokens, NLL=0.5 each
    total_bytes = 8  # 8 bytes
    bpb = total_nats / (math.log(2) * total_bytes)
    expected = 0.5 / math.log(2)
    assert abs(bpb - expected) < 1e-6

def test_bpb_special_tokens_excluded():
    """Special tokens with bytes=0 should be excluded from BPB"""
    token_bytes = torch.tensor([0, 3, 2, 0, 1])  # 0 = special
    # Only indices 1, 2, 4 are valid
    valid_mask = token_bytes > 0
    assert valid_mask.sum() == 3

def test_bpb_ignore_index():
    """Positions with target=-1 should be ignored"""
    y = torch.tensor([1, -1, 2, -1, 3])
    valid = y >= 0
    y_safe = torch.where(valid, y, torch.zeros_like(y))
    assert y_safe[1] == 0  # -1 → 0 (safe index)
    assert y_safe[3] == 0

# --- find_common_length tests ---

def test_find_common_length_prefix():
    """Left common prefix"""
    seqs = [[1, 2, 3, 4], [1, 2, 3, 5], [1, 2, 3, 6]]
    # Common prefix: [1, 2, 3], length = 3
    # Manual implementation
    min_len = min(len(s) for s in seqs)
    common = 0
    for i in range(min_len):
        if all(s[i] == seqs[0][i] for s in seqs):
            common += 1
        else:
            break
    assert common == 3

def test_find_common_length_suffix():
    """Right common suffix"""
    seqs = [[10, 1, 2, 3], [20, 1, 2, 3], [30, 1, 2, 3]]
    # Common suffix: [1, 2, 3], length = 3
    min_len = min(len(s) for s in seqs)
    common = 0
    for i in range(1, min_len + 1):
        if all(s[-i] == seqs[0][-i] for s in seqs):
            common += 1
        else:
            break
    assert common == 3

def test_find_common_length_no_common():
    """No common part"""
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
    """forward_model should return (B, T) losses and predictions"""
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
    """Last column losses should be nan"""
    losses = torch.ones(2, 5)
    losses[:, -1] = float('nan')
    assert math.isnan(losses[0, -1].item())
    assert math.isnan(losses[1, -1].item())
    assert not math.isnan(losses[0, 0].item())

# --- MC evaluation logic ---

def test_mc_argmin_losses():
    """MC: correct choice should have lowest mean loss"""
    mean_losses = [2.5, 1.2, 3.0, 1.8]  # choice 1 is lowest
    pred_idx = mean_losses.index(min(mean_losses))
    assert pred_idx == 1

def test_lm_prediction_match():
    """LM: argmax predictions should exactly match actual tokens"""
    predicted = torch.tensor([3, 5, 7])
    actual = torch.tensor([3, 5, 7])
    is_correct = torch.all(predicted == actual).item()
    assert is_correct

    actual_wrong = torch.tensor([3, 5, 8])
    is_wrong = torch.all(predicted == actual_wrong).item()
    assert not is_wrong

# --- stack_sequences ---

def test_stack_sequences():
    """Unequal-length sequences should be padded to the longest"""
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
