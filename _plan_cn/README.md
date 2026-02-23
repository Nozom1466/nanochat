# nanochat 自学计划

> 通过 **填空 + 单元测试** 的方式，系统学习 LLM 从预训练到对话的完整流程。
> 每个 Stage 对应一个 `.md` 文件，包含挖空函数的完整说明和可运行的测试。

---

## 学习路线图

```
Stage 1-3: GPT 模型架构
  ├── Stage 1: GPT 骨架（__init__, forward, init_weights）
  ├── Stage 2: 注意力（RoPE, GQA, 滑动窗口, Soft Capping）
  └── Stage 3: MLP & Norm（ReLU², RMSNorm, Block 残差）

Stage 4: 优化器
  └── MuonAdamW（AdamW ∪ Muon + Polar Express + NorMuon）

Stage 5: 训练循环
  └── base_train.py（Scaling Laws 自动化, LR/WD 调度, 梯度累积）

Stage 6: 数据管道
  └── BOS-Aligned Best-Fit Cropping DataLoader

Stage 7: 推理引擎
  └── KV Cache + Prefill→Clone→Decode + Tool Use 状态机

Stage 8: SFT & RL
  ├── TaskMixture + BOS-Aligned Pad Packing
  └── GRPO (简化 REINFORCE) on GSM8K

Stage 9: 评估
  ├── BPB (Bits Per Byte)
  └── CORE Metric (MC / Schema / LM)

Stage 10: 加速
  ├── FP8 训练 (tensorwise dynamic scaling)
  ├── Flash Attention (FA3 / SDPA fallback)
  └── torch.compile
```

---

## 各 Stage 文件

| Stage | 文件 | 主题 | 源代码 | 挖空数 |
|:---:|:---|:---|:---|:---:|
| 1 | [stage01_gpt_architecture.md](stage01_gpt_architecture.md) | GPT 骨架 | `gpt.py` | 7 |
| 2 | [stage02_attention.md](stage02_attention.md) | 注意力机制 | `gpt.py` | 4 |
| 3 | [stage03_mlp_norm.md](stage03_mlp_norm.md) | MLP & Norm | `gpt.py` | 5 |
| 4 | [stage04_optimizer.md](stage04_optimizer.md) | MuonAdamW | `optim.py` | 6 |
| 5 | [stage05_training_loop.md](stage05_training_loop.md) | 训练循环 | `base_train.py` | 6 |
| 6 | [stage06_data_pipeline.md](stage06_data_pipeline.md) | 数据管道 | `dataloader.py` | 2 |
| 7 | [stage07_inference_engine.md](stage07_inference_engine.md) | 推理引擎 | `engine.py` | 6 |
| 8 | [stage08_sft_rl.md](stage08_sft_rl.md) | SFT & RL | `chat_sft.py`, `chat_rl.py` | 6 |
| 9 | [stage09_evaluation.md](stage09_evaluation.md) | 评估 | `loss_eval.py`, `core_eval.py` | 6 |
| 10 | [stage10_acceleration.md](stage10_acceleration.md) | 加速 | `fp8.py`, `flash_attention.py` | 9 |

**总计：57 个挖空函数**

---

## 建议学习顺序

### 第一阶段：理解模型（Stage 1→2→3）
先搭建 GPT 骨架，再深入 Attention 和 MLP。完成后可以 `forward()` 跑通。

### 第二阶段：训练 pipeline（Stage 4→5→6）
优化器 → 训练循环 → 数据。完成后可以 `python -m scripts.base_train` 跑训练。

### 第三阶段：推理和对话（Stage 7→8）
推理引擎 → SFT → RL。完成后可以和模型对话。

### 第四阶段：评估和加速（Stage 9→10）
评估指标 → FP8/FA 加速。完成后理解完整训练 pipeline。

---

## 如何使用

1. 阅读每个 Stage 的概念说明
2. 找到源代码中对应的函数，对照挖空注释填写
3. 运行单元测试验证实现：`pytest tests/test_stageXX.py -v`
4. 参考 reference 实现对比自己的方案

---

## 环境准备

```bash
cd nanochat
pip install -e .
# 运行某个 Stage 的测试
pytest tests/test_stage01.py -v
```
