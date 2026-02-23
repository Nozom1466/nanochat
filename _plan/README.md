# nanochat Self-Study Plan

> Learn the complete LLM pipeline — from pretraining to chat — through **fill-in-the-blank functions + unit tests**.
> Each Stage corresponds to a `.md` file containing full descriptions of blanked functions and runnable tests.

---

## Learning Roadmap

```
Stage 1-3: GPT Model Architecture
  ├── Stage 1: GPT Skeleton (__init__, forward, init_weights)
  ├── Stage 2: Attention (RoPE, GQA, Sliding Window, Soft Capping)
  └── Stage 3: MLP & Norm (ReLU², RMSNorm, Block Residual)

Stage 4: Optimizer
  └── MuonAdamW (AdamW ∪ Muon + Polar Express + NorMuon)

Stage 5: Training Loop
  └── base_train.py (Scaling Laws Automation, LR/WD Scheduling, Gradient Accumulation)

Stage 6: Data Pipeline
  └── BOS-Aligned Best-Fit Cropping DataLoader

Stage 7: Inference Engine
  └── KV Cache + Prefill→Clone→Decode + Tool Use State Machine

Stage 8: SFT & RL
  ├── TaskMixture + BOS-Aligned Pad Packing
  └── GRPO (Simplified REINFORCE) on GSM8K

Stage 9: Evaluation
  ├── BPB (Bits Per Byte)
  └── CORE Metric (MC / Schema / LM)

Stage 10: Acceleration
  ├── FP8 Training (tensorwise dynamic scaling)
  ├── Flash Attention (FA3 / SDPA fallback)
  └── torch.compile
```

---

## Stage Files

| Stage | File | Topic | Source Code | # Functions |
|:---:|:---|:---|:---|:---:|
| 1 | [stage01_gpt_architecture.md](stage01_gpt_architecture.md) | GPT Skeleton | `gpt.py` | 7 |
| 2 | [stage02_attention.md](stage02_attention.md) | Attention | `gpt.py` | 4 |
| 3 | [stage03_mlp_norm.md](stage03_mlp_norm.md) | MLP & Norm | `gpt.py` | 5 |
| 4 | [stage04_optimizer.md](stage04_optimizer.md) | MuonAdamW | `optim.py` | 6 |
| 5 | [stage05_training_loop.md](stage05_training_loop.md) | Training Loop | `base_train.py` | 6 |
| 6 | [stage06_data_pipeline.md](stage06_data_pipeline.md) | Data Pipeline | `dataloader.py` | 2 |
| 7 | [stage07_inference_engine.md](stage07_inference_engine.md) | Inference Engine | `engine.py` | 6 |
| 8 | [stage08_sft_rl.md](stage08_sft_rl.md) | SFT & RL | `chat_sft.py`, `chat_rl.py` | 6 |
| 9 | [stage09_evaluation.md](stage09_evaluation.md) | Evaluation | `loss_eval.py`, `core_eval.py` | 6 |
| 10 | [stage10_acceleration.md](stage10_acceleration.md) | Acceleration | `fp8.py`, `flash_attention.py` | 9 |

**Total: 57 functions to implement**

---

## Suggested Learning Order

### Phase 1: Understanding the Model (Stage 1→2→3)
Build the GPT skeleton first, then dive into Attention and MLP. After completion, you can run `forward()` end-to-end.

### Phase 2: Training Pipeline (Stage 4→5→6)
Optimizer → Training Loop → Data. After completion, you can run `python -m scripts.base_train` to train.

### Phase 3: Inference and Chat (Stage 7→8)
Inference Engine → SFT → RL. After completion, you can chat with the model.

### Phase 4: Evaluation and Acceleration (Stage 9→10)
Evaluation metrics → FP8/FA acceleration. After completion, you'll understand the full training pipeline.

---

## How to Use

1. Read the concept explanations for each Stage
2. Find the corresponding functions in the source code, fill in following the skeleton comments
3. Run unit tests to verify your implementation: `pytest tests/test_stageXX.py -v`
4. Compare your solution against the reference implementation

---

## Environment Setup

```bash
cd nanochat
pip install -e .
# Run tests for a specific Stage
pytest tests/test_stage01.py -v
```
