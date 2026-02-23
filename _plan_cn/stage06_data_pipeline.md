# Stage 6 — 数据管线（Dataset + DataLoader + Tokenizer）

> 文件：`nanochat/dataloader.py`, `nanochat/dataset.py`, `nanochat/tokenizer.py`
> 关注函数：`_document_batches`, `tokenizing_distributed_data_loader_with_state_bos_bestfit`
> 前置：无（可独立完成）
> 前置知识：Parquet 格式, BPE 分词, DDP 数据分片

---

## 概念说明

nanochat 的数据管线从原始文本到 GPU 张量的完整流程：

**Dataset** (`dataset.py`):
- fineweb-edu-100b 的 parquet 分片（~1822 个）
- 最后一个分片为 val，其余为 train

**DataLoader** (`dataloader.py`):
- **BOS-aligned Best-Fit Cropping** — 核心创新：
  - 每行以 BOS token 开头（模型总能看到文档的开头上下文）
  - 从文档缓冲区中选择能完全放入的**最大**文档（Best-Fit）
  - 放不下时裁剪最短文档填满剩余空间
  - 100% 利用率（零 padding），~35% token 被裁剪
- 在线 tokenization：读取原始文本 → 并行 BPE 编码
- DDP 分片：各 rank 读不重叠的 row group
- 双缓冲：`row_buffer → cpu_buffer (pinned) → gpu_buffer` 单次 HtoD copy

**Tokenizer** (`tokenizer.py`):
- GPT-4 风格 BPE，vocab_size=32768
- 9 个 special tokens: `<|bos|>`, `<|user_start|>`, `<|user_end|>`, `<|assistant_start|>`, `<|assistant_end|>`, `<|python_start|>`, `<|python_end|>`, `<|output_start|>`, `<|output_end|>`

---

## 挖空函数清单

### 1. `_document_batches(split, resume_state_dict, tokenizer_batch_size)`

**功能描述**：无限迭代器，从 parquet 文件中读取文档 batch。处理 DDP 分片和多 epoch 循环。

**你需要完成**：
- 获取 parquet 文件列表，train 用 `paths[:-1]`，val 用 `paths[-1:]`
- 处理 resume：从 `(pq_idx, rg_idx, epoch)` 恢复位置
- DDP 分片：每个 rank 只读 `rg_idx = rank, rank + world_size, rank + 2*world_size, ...` 的 row group
- dataset 结束后 `epoch += 1`，循环继续
- 每次 yield `(text_batch, (pq_idx, rg_idx, epoch))`

**挖空注释**：
```python
def _document_batches(split, resume_state_dict, tokenizer_batch_size):
    """
    无限迭代器：parquet → 文本 batch。

    DDP 分片: 每个 rank 读 row_group[rank], row_group[rank + world_size], ...
    多 epoch: dataset 耗尽后重新开始，epoch += 1
    Resume: 从 (pq_idx, rg_idx, epoch) 三元组恢复

    train/val 切分: train = parquet_paths[:-1], val = parquet_paths[-1:]

    yield (text_batch: list[str], (pq_idx, rg_idx, epoch))

    参考 reference 实现中的 _document_batches
    """
    # TODO: 你的实现
    pass
```

---

### 2. `tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, B, T, split, ...)`

**功能描述**：BOS-aligned Best-Fit 数据加载器的核心实现。

**你需要完成**：

**内存布局**（预分配，零拷贝）：
- `row_buffer`: `(B, T+1)` — 构建每行的 token 序列
- `cpu_buffer`: `2*B*T` pinned memory — 平铺 inputs 和 targets
- `gpu_buffer`: `2*B*T` device memory — 最终输出
- views: `cpu_inputs = cpu_buffer[:B*T].view(B,T)`, `cpu_targets`, `inputs`, `targets`

**Best-Fit 算法**（对每一行 `row_idx`）：
```
while pos < row_capacity (= T + 1):
    1. 确保缓冲区有足够文档
    2. 从 doc_buffer 中找到 能完全放入 的最大文档 (best_idx)
    3. 如果找到: 取出该文档，追加到 row 中
    4. 如果没找到: 取出最短文档，裁剪填满剩余空间
```

**产出**：
- `cpu_inputs = row_buffer[:, :-1]`
- `cpu_targets = row_buffer[:, 1:]`
- 单次 `gpu_buffer.copy_(cpu_buffer, non_blocking=True)`
- yield `(inputs, targets, state_dict)`

**挖空注释**：
```python
def tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, B, T, split, tokenizer_threads=4, tokenizer_batch_size=128,
    device="cuda", resume_state_dict=None, buffer_size=1000
):
    """
    BOS-aligned Best-Fit dataloader。

    内存布局（预分配）:
    - row_buffer: (B, T+1) 构建 token 序列
    - cpu_buffer: 2*B*T, pinned, [inputs | targets]
    - gpu_buffer: 2*B*T, device, [inputs | targets]

    Best-Fit 算法 (每行):
    1. 从 doc_buffer 中找能完全放入的最大文档 → 取出放入
    2. 重复直到放不下
    3. 放不下时，取最短文档裁剪填满

    关键属性:
    - 每行以 BOS 开头
    - 100% 利用率（零 padding）
    - ~35% token 因裁剪丢弃

    产出: inputs (B,T), targets (B,T), state_dict

    参考 reference 实现中的 tokenizing_distributed_data_loader_with_state_bos_bestfit
    """
    # TODO: 你的实现
    pass
```

---

## 单元测试

```python
# tests/test_stage06.py
import torch

def test_best_fit_basic():
    """测试 Best-Fit 算法的核心逻辑"""
    # 模拟 Best-Fit: 从文档列表中找最大的能放入的
    docs = [[1,2,3], [1,2], [1,2,3,4,5]]  # 长度 3, 2, 5
    remaining = 4

    # 应该选长度 3 的（最大且 <= 4）
    best_idx = -1
    best_len = 0
    for i, doc in enumerate(docs):
        if len(doc) <= remaining and len(doc) > best_len:
            best_idx = i
            best_len = len(doc)
    assert best_idx == 0  # 长度 3 的
    assert best_len == 3

def test_best_fit_no_fit():
    """测试所有文档都放不下时的裁剪逻辑"""
    docs = [[1]*10, [1]*20, [1]*5]
    remaining = 3

    # 没有能完全放入的
    best_idx = -1
    for i, doc in enumerate(docs):
        if len(doc) <= remaining:
            best_idx = i
    assert best_idx == -1  # 没找到

    # 应该裁剪最短的
    shortest_idx = min(range(len(docs)), key=lambda i: len(docs[i]))
    assert shortest_idx == 2  # 长度 5 的

def test_row_starts_with_bos():
    """验证每行以 BOS token 开头"""
    # 模拟：BOS token id = 0
    bos = 0
    docs = [[bos, 1, 2, 3], [bos, 4, 5]]  # 所有文档以 BOS 开头
    row = []
    for doc in docs:
        row.extend(doc)
    # 第一个 token 应该是 BOS
    assert row[0] == bos
    # 第二个文档的 BOS 也在其中
    assert row[4] == bos

def test_100_percent_utilization():
    """验证 BOS-aligned Best-Fit 是零 padding 的"""
    T = 16
    row_capacity = T + 1
    # 模拟填充一行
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
    # 应该正好填满 row_capacity
    assert len(row) == row_capacity

def test_inputs_targets_shift():
    """测试 inputs/targets 是 row_buffer 的移位关系"""
    row_buffer = torch.tensor([[0, 1, 2, 3, 4]])  # (1, T+1) = (1, 5)
    T = 4
    inputs = row_buffer[:, :-1]   # (1, 4) = [0, 1, 2, 3]
    targets = row_buffer[:, 1:]   # (1, 4) = [1, 2, 3, 4]
    assert inputs.shape == (1, T)
    assert targets.shape == (1, T)
    # targets[i] = inputs[i+1]
    assert (inputs[0, 1:] == targets[0, :-1]).all()

def test_pinned_memory_layout():
    """测试双缓冲的内存布局"""
    B, T = 2, 4
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=False)  # pin_memory 需要 CUDA
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)
    # 验证 view 不创建新内存
    assert cpu_inputs.data_ptr() == cpu_buffer.data_ptr()
    assert cpu_targets.data_ptr() == cpu_buffer.data_ptr() + B * T * cpu_buffer.element_size()

def test_ddp_shard_no_overlap():
    """测试 DDP 分片不重叠"""
    world_size = 4
    num_row_groups = 20
    # 每个 rank 读取的 row groups
    for rank in range(world_size):
        indices = list(range(rank, num_row_groups, world_size))
        for other_rank in range(world_size):
            if other_rank != rank:
                other_indices = list(range(other_rank, num_row_groups, world_size))
                # 不应有交集
                assert len(set(indices) & set(other_indices)) == 0

def test_train_val_split():
    """测试 train/val 的 parquet 分片划分"""
    # 模拟 10 个 parquet 文件
    paths = [f"file_{i}.parquet" for i in range(10)]
    train_paths = paths[:-1]  # 前 9 个
    val_paths = paths[-1:]    # 最后 1 个
    assert len(train_paths) == 9
    assert len(val_paths) == 1
    assert val_paths[0] == "file_9.parquet"
```
