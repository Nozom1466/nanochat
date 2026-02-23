# Stage 6 — Data Pipeline (Dataset + DataLoader + Tokenizer)

> Files: `nanochat/dataloader.py`, `nanochat/dataset.py`, `nanochat/tokenizer.py`
> Key functions: `_document_batches`, `tokenizing_distributed_data_loader_with_state_bos_bestfit`
> Prerequisites: None (can be completed independently)
> Background: Parquet format, BPE tokenization, DDP data sharding

---

## Concepts

nanochat's data pipeline covers the full flow from raw text to GPU tensors:

**Dataset** (`dataset.py`):
- fineweb-edu-100b parquet shards (~1822 files)
- Last shard is val, rest are train

**DataLoader** (`dataloader.py`):
- **BOS-aligned Best-Fit Cropping** — the core innovation:
  - Each row starts with a BOS token (model always sees the beginning context of a document)
  - Selects the **largest** document from the buffer that fits entirely (Best-Fit)
  - When nothing fits, crops the shortest document to fill remaining space
  - 100% utilization (zero padding), ~35% of tokens are cropped
- Online tokenization: read raw text → parallel BPE encoding
- DDP sharding: each rank reads non-overlapping row groups
- Double buffering: `row_buffer → cpu_buffer (pinned) → gpu_buffer`, single HtoD copy

**Tokenizer** (`tokenizer.py`):
- GPT-4 style BPE, vocab_size=32768
- 9 special tokens: `<|bos|>`, `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`, `<|python_start|>`, `<|python_end|>`, `<|output_start|>`, `<|output_end|>`

---

## Functions to Implement

### 1. `_document_batches(split, resume_state_dict, tokenizer_batch_size)`

**Description**: Infinite iterator that reads document batches from parquet files. Handles DDP sharding and multi-epoch cycling.

**You need to implement**:
- Get parquet file list; train uses `paths[:-1]`, val uses `paths[-1:]`
- Handle resume: restore position from `(pq_idx, rg_idx, epoch)`
- DDP sharding: each rank reads row groups at indices `rank, rank + world_size, rank + 2*world_size, ...`
- When dataset is exhausted, `epoch += 1` and cycle continues
- Each yield: `(text_batch, (pq_idx, rg_idx, epoch))`

**Skeleton**:
```python
def _document_batches(split, resume_state_dict, tokenizer_batch_size):
    """
    Infinite iterator: parquet → text batches.

    DDP sharding: each rank reads row_group[rank], row_group[rank + world_size], ...
    Multi-epoch: restarts from beginning when dataset is exhausted, epoch += 1
    Resume: restores from (pq_idx, rg_idx, epoch) triple

    train/val split: train = parquet_paths[:-1], val = parquet_paths[-1:]

    yield (text_batch: list[str], (pq_idx, rg_idx, epoch))

    See reference implementation: _document_batches
    """
    # TODO: your implementation
    pass
```

---

### 2. `tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, B, T, split, ...)`

**Description**: Core implementation of the BOS-aligned Best-Fit data loader.

**You need to implement**:

**Memory layout** (pre-allocated, zero-copy):
- `row_buffer`: `(B, T+1)` — build each row's token sequence
- `cpu_buffer`: `2*B*T` pinned memory — flattened inputs and targets
- `gpu_buffer`: `2*B*T` device memory — final output
- views: `cpu_inputs = cpu_buffer[:B*T].view(B,T)`, `cpu_targets`, `inputs`, `targets`

**Best-Fit algorithm** (for each row `row_idx`):
```
while pos < row_capacity (= T + 1):
    1. Ensure buffer has enough documents
    2. Find the largest document from doc_buffer that fits entirely (best_idx)
    3. If found: remove that document, append to row
    4. If not found: remove shortest document, crop to fill remaining space
```

**Output**:
- `cpu_inputs = row_buffer[:, :-1]`
- `cpu_targets = row_buffer[:, 1:]`
- Single `gpu_buffer.copy_(cpu_buffer, non_blocking=True)`
- yield `(inputs, targets, state_dict)`

**Skeleton**:
```python
def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split, tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None, buffer_size=1000
):
    """
    BOS-aligned Best-Fit dataloader.

    Memory layout (pre-allocated):
    - row_buffer: (B, T+1) for building token sequences
    - cpu_buffer: 2*B*T, pinned, [inputs | targets]
    - gpu_buffer: 2*B*T, device, [inputs | targets]

    Best-Fit algorithm (per row):
    1. Find largest document in doc_buffer that fits entirely → remove and append
    2. Repeat until nothing fits
    3. When nothing fits, remove shortest document and crop to fill

    Key properties:
    - Each row starts with BOS
    - 100% utilization (zero padding)
    - ~35% of tokens discarded due to cropping

    Output: inputs (B,T), targets (B,T), state_dict

    See reference implementation: tokenizing_distributed_data_loader_with_state_bos_bestfit
    """
    # TODO: your implementation
    pass
```

---

## Unit Tests

```python
# tests/test_stage06.py
import torch

def test_best_fit_basic():
    """Test Best-Fit algorithm core logic"""
    # Simulate Best-Fit: find largest document that fits from the list
    docs = [[1,2,3], [1,2], [1,2,3,4,5]]  # lengths 3, 2, 5
    remaining = 4

    # Should select length-3 doc (largest that fits ≤ 4)
    best_idx = -1
    best_len = 0
    for i, doc in enumerate(docs):
        if len(doc) <= remaining and len(doc) > best_len:
            best_idx = i
            best_len = len(doc)
    assert best_idx == 0  # length 3
    assert best_len == 3

def test_best_fit_no_fit():
    """Test cropping logic when no document fits"""
    docs = [[1]*10, [1]*20, [1]*5]
    remaining = 3

    # None can fit entirely
    best_idx = -1
    for i, doc in enumerate(docs):
        if len(doc) <= remaining:
            best_idx = i
    assert best_idx == -1  # none found

    # Should crop the shortest
    shortest_idx = min(range(len(docs)), key=lambda i: len(docs[i]))
    assert shortest_idx == 2  # length 5

def test_row_starts_with_bos():
    """Verify each row starts with a BOS token"""
    # Simulate: BOS token id = 0
    bos = 0
    docs = [[bos, 1, 2, 3], [bos, 4, 5]]  # all docs start with BOS
    row = []
    for doc in docs:
        row.extend(doc)
    # First token should be BOS
    assert row[0] == bos
    # Second doc's BOS is also present
    assert row[4] == bos

def test_100_percent_utilization():
    """Verify BOS-aligned Best-Fit has zero padding"""
    T = 16
    row_capacity = T + 1
    # Simulate filling one row
    docs = [[0, 1, 2, 3], [0, 4, 5], [0, 6, 7, 8, 9, 10, 11, 12, 13, 14]]
    row = []
    pos = 0
    doc_idx = 0
    while pos < row_capacity and doc_idx < len(docs):
        doc = docs[doc_idx]
        remaining = row_capacity - pos
        if len(doc) <= remaining:
            row.extend(doc)
            pos += len(doc)
            doc_idx += 1
        else:
            row.extend(doc[:remaining])
            pos += remaining
    # Should fill exactly row_capacity
    assert len(row) == row_capacity

def test_inputs_targets_shift():
    """Test inputs/targets are shifted views of row_buffer"""
    row_buffer = torch.tensor([[0, 1, 2, 3, 4]])  # (1, T+1) = (1, 5)
    T = 4
    inputs = row_buffer[:, :-1]   # (1, 4) = [0, 1, 2, 3]
    targets = row_buffer[:, 1:]   # (1, 4) = [1, 2, 3, 4]
    assert inputs.shape == (1, T)
    assert targets.shape == (1, T)
    # targets[i] = inputs[i+1]
    assert (inputs[0, 1:] == targets[0, :-1]).all()

def test_pinned_memory_layout():
    """Test double-buffer memory layout"""
    B, T = 2, 4
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=False)  # pin_memory needs CUDA
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    # Verify views don't allocate new memory
    assert cpu_inputs.data_ptr() == cpu_buffer.data_ptr()
    assert cpu_targets.data_ptr() == cpu_buffer.data_ptr() + B * T * cpu_buffer.element_size()

def test_ddp_shard_no_overlap():
    """Test DDP shards don't overlap"""
    world_size = 4
    num_row_groups = 20
    # Row groups read by each rank
    for rank in range(world_size):
        indices = list(range(rank, num_row_groups, world_size))
        for other_rank in range(world_size):
            if other_rank != rank:
                other_indices = list(range(other_rank, num_row_groups, world_size))
                # Should have no intersection
                assert len(set(indices) & set(other_indices)) == 0

def test_train_val_split():
    """Test train/val parquet shard split"""
    # Simulate 10 parquet files
    paths = [f"file_{i}.parquet" for i in range(10)]
    train_paths = paths[:-1]  # first 9
    val_paths = paths[-1:]    # last 1
    assert len(train_paths) == 9
    assert len(val_paths) == 1
    assert val_paths[0] == "file_9.parquet"
```
