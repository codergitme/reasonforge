# ReasonForge Benchmarks & Evaluation Guide

This document defines the reproducible evaluation methodology, open-source comparison matrix, GPU benchmark commands (`HumanEval`, `MBPP`, `GSM8K`, `MATH-500`), and **real measured baseline numbers** from running [`benchmark.py`](../src/reasonforge/benchmark.py) on this CPU VM.

> **Status Note:** This VM is CPU-only (`4 vCPU`, `15 GB RAM`, no GPU). Therefore, full `<10h` GPU-trained ReasonForge checkpoints (`small`, `base`, `large`) are **config-ready / projected** and have **not yet been trained** here. The measured section below reflects a genuine end-to-end execution of the benchmark harness on a freshly initialized `ReasonForge-tiny` model (`4.33M` unique params) to validate throughput, memory invariance across recurrent depth `R`, Axis A/B sweeps, and executable scoring.

---

## 1. Benchmark Methodology

The harness ([`src/reasonforge/benchmark.py`](../src/reasonforge/benchmark.py)) evaluates both **ReasonForge** checkpoints/presets and **Hugging Face causal LMs** (`transformers`) along four dimensions:

1. **Static & Efficiency Metrics**
   - **Unique parameters** vs. **effective parameters** (`P + R * C + O` executed weights).
   - **Active FLOPs/token** (`6 * N` for standard dense Transformers; `ReasonForge.estimate_flops_per_token(num_loops=R)` for recurrent depth).
   - **Prefill throughput** (`tok/s`), **decode throughput** (`tok/s`), **decode latency** (`ms/tok`), and **peak memory** (`MB` — `cuda.max_memory_allocated` on GPU, `ru_maxrss` on CPU).
2. **Validation Perplexity / NLL (`Axis A`)**
   - Evaluated on the deterministic held-out code + math + logic corpus (`VALIDATION_TEXTS` in [`src/reasonforge/eval_tasks.py`](../src/reasonforge/eval_tasks.py)).
   - For ReasonForge, sweeps latent recurrent loop depth **`R = 1, 2, 4, 8`** (and `16` on GPU) to measure perplexity, latency, FLOPs/token, and memory as depth scales.
3. **Executable Task Accuracy**
   - 21 self-contained problems across `easy`, `medium`, and `hard` difficulties:
     - **Code (7):** `fizzbuzz_sum`, `is_palindrome`, `two_sum`, `balanced_parens`, `merge_intervals`, `lis_length`, `eval_rpn` — executed inside an isolated, timeout-bounded subprocess (`python -I`, `RLIMIT_CPU`, `512 MB` `RLIMIT_AS`).
     - **Math (7):** linear equation, arithmetic series, modular exponentiation, GCD/LCM, combinatorics, 2nd-order recurrence, positive Diophantine count.
     - **Logic (7):** propositional evaluation, modus tollens, XOR chain, 4-task linear ordering, knights & knaves, 3-SAT assignment counting, transitive implication chain.
   - Reports unbiased `pass@1` / `pass@k` (HumanEval estimator: `compute_pass_at_k(n, c, k)`), math/logic exact-match (`EM`), and `<think>...</think>` format compliance.
4. **Explicit Test-Time Compute (`Axis B`)**
   - Uses `ThinkingEngine` to sweep `max_think_tokens` budget forcing and **Best-of-$N$** parallel sampling scored by `evaluate_completion`.

---

## 2. Comparison Matrix: ReasonForge Presets vs. Open-Source Baselines

| Model | Role / Type | Unique Params | Eff. Params | `L_eff` | Active FLOPs/tok | Target Hardware / Budget |
|---|---|---:|---:|---:|---:|---|
| **`ReasonForge-tiny`** | Local CPU smoke test | **4.33M** | 5.91M (`R=2`) | 6 | 35.4 MF (`R=2`) | CPU / CI smoke (<1 min) |
| **`ReasonForge-small`** | 1:2:1 recurrent + CoT | **127.06M** | 278.13M (`R=4`) | 40 | 1.17 GF (`R=3,k=2`) | 1×A100 80GB (`3.1B–7.4B` tok in 10h) |
| **`ReasonForge-base`** | 1:2:1 recurrent + CoT | **365.12M** | 813.51M (`R=4`) | 40 | 3.39 GF (`R=3,k=2`) | 1×H100 (`3.4B–8.1B` tok) / 8×H100 (`27B–65B` tok) |
| **`ReasonForge-large`** | 1:2:1 recurrent + CoT | **1.19B** | 2.81B (`R=4`) | 60 | 11.48 GF (`R=3,k=2`) | 8×H100 (`7.9B–19.9B` tok in 10h) |
| `HuggingFaceTB/SmolLM2-135M` | Dense pretrained peer | ~135M | ~135M | 30 | ~0.81 GF | Trained on 2T tokens (reference) |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | Dense instruct peer | ~360M | ~360M | 32 | ~2.16 GF | Trained on 4T tokens (reference) |
| `HuggingFaceTB/SmolLM2-1.7B` | Dense pretrained peer | ~1.7B | ~1.7B | 24 | ~10.2 GF | Trained on 11T tokens (reference) |
| `Qwen/Qwen2.5-Coder-0.5B-Instruct` | Code specialist | ~494M | ~494M | 24 | ~2.96 GF | 5.5T tokens (code reference) |
| `Qwen/Qwen2.5-Coder-1.5B` | Code specialist | ~1.54B | ~1.54B | 28 | ~9.24 GF | 5.5T tokens (code reference) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` | Reasoning `<think>` ref | ~1.78B | ~1.78B | 28 | ~10.68 GF | Distilled CoT reasoning reference |

*All ReasonForge parameter counts and FLOPs match the implemented `model.py` (`count_parameters()` / `estimate_flops_per_token()`). Standard dense baseline FLOPs use `6 * N`.*

---

## 3. Running Benchmarks

### Fast CPU Smoke Test (this VM)
```bash
./scripts/run_benchmarks.sh cpu_smoke
```
Or include a small HF model (downloads weights on demand):
```bash
./scripts/run_benchmarks.sh cpu_smoke "HuggingFaceTB/SmolLM2-135M"
```

### Full GPU Comparison (after training)
```bash
./scripts/run_benchmarks.sh gpu_full \
  "HuggingFaceTB/SmolLM2-135M,HuggingFaceTB/SmolLM2-360M-Instruct,Qwen/Qwen2.5-Coder-0.5B-Instruct,deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" \
  checkpoints/base_final
```

This writes both structured JSON (`benchmarks/gpu_full.json`) and a Markdown report (`benchmarks/gpu_full.md`).

### Running Standard Open Benchmarks on GPU (`HumanEval`, `MBPP`, `GSM8K`, `MATH-500`)

Once a ReasonForge checkpoint is trained and exported to HF-compatible weights (or wrapped via `lm_eval`'s custom model API), run:

```bash
# Code generation: HumanEval & MBPP (via EvalPlus for strict unit tests)
pip install evalplus
evalplus.evaluate --model <hf_or_checkpoint_dir> --dataset humaneval --backend hf --greedy
evalplus.evaluate --model <hf_or_checkpoint_dir> --dataset mbpp --backend hf --greedy

# Math & reasoning: GSM8K & MATH-500 (via EleutherAI lm-evaluation-harness)
pip install lm-eval
lm_eval --model hf --model_args pretrained=<hf_or_checkpoint_dir>,dtype=bfloat16 \
  --tasks gsm8k,hendrycks_math --batch_size auto --output_path benchmarks/lm_eval/
```

For **Axis A / Axis B Pareto sweeps**, evaluate the same checkpoint across:
- `R ∈ {1, 2, 4, 8, 16}` (fixed depth) and adaptive halting `τ ∈ {1e-3, 5e-4, 1e-4}`.
- `max_think_tokens ∈ {0, 128, 256, 512, 1024}` with s1 budget forcing (`min_think_tokens` + `"Wait"` continuation).
- Best-of-$N$ with `N ∈ {1, 4, 8, 16}` scored by executable unit tests (code) or exact-match / majority vote (math & logic).

---

## 4. Measured Results (CPU Smoke Run)

Measured directly on this VM using:
```bash
PYTHONPATH=src /home/antigravity/.venvs/reasonforge/bin/python -m reasonforge.benchmark \
  --presets tiny --loops 1,2,4,8 --fast --device cpu --dtype fp32 \
  --output-json benchmarks/cpu_smoke.json --output-md benchmarks/cpu_smoke.md
```

- **Timestamp:** `2026-12-29T11:03:43Z`
- **Host:** `Linux-6.18.65-x86_64-with-glibc2.39` | CPUs: `4` | PyTorch: `2.16.0+cpu` | CUDA: `False`
- **Mode:** `fast_cpu` | Prefill: `64` tok | Decode: `24` tok | Tasks: `3` (1 code, 1 math, 1 logic)

### 4.1 Model Comparison (`fresh_init`)

| Model | Source | Unique | Effective | FLOPs/tok | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Peak Mem (MB) | Val PPL | Code pass@1 | Math EM | Logic EM | `<think>` Fmt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ReasonForge-tiny` | fresh_init | 4.33M | 5.91M | 35.4 MF | 1298.2 | 10.1 | 99.01 | 312.3 | 4624.91 | 0.0% | 0.0% | 0.0% | 0.0% |

*Interpretation:* Fresh random weights yield validation NLL `8.4392` (PPL `4624.91`), right near uniform entropy over `vocab_size = 4,096` (`ln(4096) ≈ 8.32`). Task accuracy is `0.0%` as expected before training.

### 4.2 Axis A — Latent Recurrent Depth Scaling (`R`)

| Loops (`R`) | Eff. Params | FLOPs/tok | Val NLL | Val PPL | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Peak Mem (MB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.33M | 26.0 MF | 8.4459 | 4655.86 | 2239.1 | 48.0 | 20.81 | 312.1 |
| 2 | 5.91M | 35.4 MF | 8.4392 | 4624.91 | 1298.2 | 10.1 | 99.01 | 312.3 |
| 4 | 9.06M | 54.3 MF | 8.4503 | 4676.63 | 82.6 | 2.1 | 468.86 | 312.3 |
| 8 | 15.36M | 92.1 MF | 8.4598 | 4721.26 | 218.3 | 1.9 | 514.62 | 312.3 |

*Key Verified Property:* Effective parameter count scales `4.33M → 15.36M` (`3.55×`) and FLOPs/token scales `26.0 MF → 92.1 MF` as `R` grows from `1 → 8`, while **peak memory stays essentially constant (`312.1–312.3 MB`)** due to weight-tying and `R`-independent KV-cache design.

### 4.3 Axis B — Explicit Test-Time Compute Scaling (`ThinkingEngine`)

| Think Budget | Best-of-N | Loops (`R`) | Tasks | Accuracy | Total Gen Tokens | Wall Time (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 2 | 2 | 0.0% | 24 | 38.891 |
| 0 | 2 | 2 | 2 | 0.0% | 40 | 16.464 |
| 16 | 1 | 2 | 2 | 0.0% | 26 | 2.199 |
| 16 | 2 | 2 | 2 | 0.0% | 39 | 4.366 |

*(Wall time variance on CPU includes Python subprocess startup and shared-VM scheduling; GPU runs in `bf16` with `use_cache=True` will be orders of magnitude faster.)*

---

## 5. Planned Trained-Model Targets (Not Yet Measured)

The following rows are **placeholders** to be populated after running the `<10h` GPU training stages (`scripts/train_pretrain.sh` and `scripts/train_reasoning.sh`):

| Checkpoint | Stage | Tokens | Val PPL (`R=1` → `R=4` → `R=8`) | HumanEval `pass@1` | MBPP `pass@1` | GSM8K | MATH-500 | Local Suite (21) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `small` (127M) | Pretrain + SFT + GRPO | 3.5B–6.0B (1×A100) | *TBD (GPU)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `base` (365M) | Pretrain + SFT + GRPO | 4.5B–8.0B (1×H100) | *TBD (GPU)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `base` (365M) | Pretrain + SFT + GRPO | 30B–55B (8×H100) | *TBD (GPU)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `large` (1.19B) | Pretrain + SFT + GRPO | 9B–17B (8×H100) | *TBD (GPU)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
