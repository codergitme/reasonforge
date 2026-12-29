# ReasonForge

**A Dual-Axis Test-Time-Compute Thinking Transformer designed to train on real code & logic in under 10 hours**, grounded in modern LLM research and benchmarked against Hugging Face open-source models.

ReasonForge decouples **unique parameter count** from **effective reasoning depth** and **explicit thinking length** using a `1 : 2 : 1` **Prelude → Recurrent Thinking Core → Coda** architecture paired with **Muon + AdamW**, **WSD scheduling**, **`<think>...</think>` CoT**, **s1 budget forcing**, and **GRPO** with verifiable code/math/logic rewards.

---

## Architecture Overview

```mermaid
flowchart LR
    In["Input Tokens"] --> Emb["Tied Embedding"]
    Emb --> Pre["Prelude (L_P blocks)"]
    Pre --> Core["Thinking Core (L_C blocks, looped R times)"]
    Pre -. "anchor e & v0" .-> Core
    Core --> Coda["Coda (L_O blocks)"]
    Coda --> Head["Final RMSNorm + Tied LM Head + Soft-Cap 30"]
    Head --> AxisB["Axis B: explicit think-tag CoT + Wait forcing + Best-of-N verifier"]
```

* **Backbone:** RoPE (`theta=50000`), GQA (`3:1`–`5:1`), per-head QK-Norm, PyTorch SDPA (FlashAttention-2/3 compatible), ResV value residuals (`v0` anchor), sandwich RMSNorm (pre+post), bias-free SwiGLU, final-logit soft-capping (`30.0`).
* **Axis A (Latent Test-Time Compute):** Weight-tied Thinking Core looped `R` times with `[0.5*I | 0.5*I]` input-injection adapter, LogNormal-Poisson randomized `R` + Truncated BPTT (`k` loops), adaptive KL/entropy/halt-head early exit, and exact per-loop KV caching.
* **Axis B (Explicit Test-Time Compute):** `<think>...</think><answer>...</answer>` generation, s1-style `min_think_tokens` / `max_think_tokens` budget forcing (`"Wait"` continuation), and Best-of-N selection via Python unit-test execution or majority vote.
* **Training Recipe:** Stage-1 Pretrain (**Muon** on 2D hidden weights + **AdamW** on embeddings/head/norms/scalars, **WSD** schedule + quality annealing) → Stage-2 Reasoning SFT (assistant-only loss masking) → Stage-3 **GRPO** (critic-free RL with verifiable rewards).

---

## Presets & Under-10-Hour BF16 Token Budgets

| Preset | Target Hardware | `d_model` | `P/C/O` | `h / h_kv` | Unique Params | Eff. Params (`R=4`) | `L_eff` (`R=4`) | 10h BF16 Budget (35–50% MFU) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`tiny`** | CPU smoke test | 256 | `1/2/1` | `4/2` | **4.33M** | 5.91M (`R=2`) | 6 (`R=2`) | Local smoke testing |
| **`small`** | 1×A100 / 1×H100 | 768 | `4/8/4` | `12/4` | **127.06M** | 278.13M | 40 | **3.4B–7.4B** (1×A100) / **10.7B–23.4B** (1×H100) |
| **`base`** | 1×H100 / 8×H100 | 1,280 | `4/8/4` | `20/4` | **365.12M** | 813.51M | 40 | **3.7B–8.1B** (1×H100) / **29.4B–65.0B** (8×H100) |
| **`large`** | 8×H100 | 2,048 | `6/12/6` | `16/4` | **1.19B** | 2.81B | 60 | **8.7B–19.9B** (8×H100) |

*Lower bound assumes `R=3, k=2` T-BPTT at 35% MFU; upper bound assumes `R=1` at 50% MFU. H100 FP8 training can roughly double token throughput.*

---

## Quickstart

### 1. Install
```bash
pip install -e ".[train,bench,dev]"
# Or for editable install without build isolation in an existing venv:
pip install --no-build-isolation --no-deps -e .
```

### 2. CPU Smoke Tests (Zero Downloads)
```bash
# Stage-1 Pretrain (Muon + AdamW + WSD on offline synthetic code/math/logic)
bash scripts/train_pretrain.sh cpu_smoke

# Stage-2 SFT + Stage-3 GRPO reasoning smoke run
bash scripts/train_reasoning.sh cpu_smoke

# Fast benchmark suite (saves JSON + Markdown report)
bash scripts/run_benchmarks.sh cpu_smoke
```

### 3. Full Under-10-Hour GPU Training Launchers
```bash
bash scripts/train_pretrain.sh 1xA100   # small (127M) on 1xA100 80GB
bash scripts/train_pretrain.sh 1xH100   # base (365M) on 1xH100 80GB
bash scripts/train_pretrain.sh 8xH100   # large (1.19B) or base overtrain on 8xH100

# Stage-2 SFT & Stage-3 GRPO post-training
bash scripts/train_reasoning.sh 1xH100

# Full benchmark & HF baseline comparison (SmolLM2, Qwen2.5-Coder, DeepSeek-R1-Distill)
bash scripts/run_benchmarks.sh gpu_full
```

---

## Measured CPU Smoke Benchmark Snapshot

Real measurements from `benchmark.py --presets tiny --loops 1,2,4,8 --fast` (freshly initialized `ReasonForge-tiny`, 4.33M unique params, 4-vCPU / no-GPU VM; full report in [`benchmarks/cpu_smoke.md`](benchmarks/cpu_smoke.md)):

| Model | Loops (`R`) | FLOPs/tok | Val PPL | Decode (tok/s) | Peak Mem (MB) |
|---|---:|---:|---:|---:|---:|
| `ReasonForge-tiny` | `1` | 26.0M | 4,655.86 | 48.0 | 312.1 |
| `ReasonForge-tiny` | `2` | 35.4M | 4,624.91 | 10.1 | 312.3 |
| `ReasonForge-tiny` | `4` | 54.3M | 4,676.63 | 2.1 | 312.3 |
| `ReasonForge-tiny` | `8` | 92.1M | 4,721.26 | 1.9 | 312.3 |

> **Note:** This verification VM is CPU-only (`no GPU`). The numbers above confirm end-to-end execution and flat peak memory across `R=1→8`. Full `<10h` GPU checkpoints (`small`, `base`, `large`) are **config-ready and not yet trained**.

---

## Documentation

* [`docs/LITERATURE_REVIEW.md`](docs/LITERATURE_REVIEW.md) — Verified citations, arXiv IDs, key equations, and adopt-vs-reject matrix.
* [`docs/ARCHITECTURE_DECISION.md`](docs/ARCHITECTURE_DECISION.md) — Concrete ReasonForge blueprint, exact presets, `<10h` token budgets, and training recipe.
* [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Deep implementation spec with Mermaid diagrams grounded in `config.py`, `model.py`, and `thinking.py`.
* [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — First-principles design reasoning, risks, failure modes, and falsifiable ablations (`H1`–`H5`).
* [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Evaluation methodology, HF open-source baseline comparison matrix, and reproducible benchmark commands.
