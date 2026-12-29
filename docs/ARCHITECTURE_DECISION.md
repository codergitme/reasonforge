# ReasonForge Architecture Decision & Blueprint

> **Design Goal:** A clean, hackable, modern decoder-only Transformer that (1) trains in **under 10 hours** on realistic GPU hardware (1×A100, 1×H100, or 8×H100) to generate real Python code and multi-step logic, and (2) scales performance at inference along **two orthogonal axes of test-time compute**: **latent recurrent depth** and **explicit chain-of-thought**.

For verified citations, equations, and the adopt-vs-reject rationale behind every decision below, see [`LITERATURE_REVIEW.md`](./LITERATURE_REVIEW.md).

---

## 1. High-Level Architecture: Hybrid Dual-Axis Test-Time Compute

ReasonForge decouples **parameter count** from **serial computation depth** and **reasoning trace length**:

```text
Input tokens x = (x_1, ..., x_T)
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ Token Embedding (tied with LM Head)                      │
└──────────────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ PRELUDE  (L_P unique Transformer blocks, run once)       │ ──► e (anchor representation)
│   RMSNorm → GQA + RoPE + QK-Norm + ResV → Sandwich Norm  │     V_0 (value residual anchor)
│   RMSNorm → SwiGLU FFN → Sandwich Norm                   │
└──────────────────────────────────────────────────────────┘
   │
   ▼   s_0 = e + optional small noise (or zero-centered init)
┌──────────────────────────────────────────────────────────┐
│ THINKING CORE  (L_C unique blocks, weight-tied × R)      │ ◄── Axis A: Latent Test-Time Compute
│   for t = 1 ... R:                                       │     • Train: random R ~ LogNormal-Poisson
│     u_t = Adapter(concat[RMSNorm(s_{t-1}), e])           │       with truncated BPTT (last k loops)
│     s_t = CoreBlocks(u_t, value_anchor=V_0, kv_cache_t)  │     • Infer: scale R > R_train OR
│     if adaptive_halt and KL(p_t, p_{t-1}) < tau: break   │       per-token KL / entropy halting
└──────────────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ CODA  (L_O unique Transformer blocks, run once)          │
└──────────────────────────────────────────────────────────┘
   │
   ▼
┌──────────────────────────────────────────────────────────┐
│ Final RMSNorm → Tied LM Head → Logit Soft-Cap (c = 30.0) │
└──────────────────────────────────────────────────────────┘
   │
   ▼   Autoregressive generation with:
   ├── Axis B1: Explicit <think> ... </think> CoT
   ├── Axis B2: Budget Forcing (suppress </think> + inject "Wait", or force-close)
   └── Axis B3: Best-of-N parallel sampling + verifier / unit-test scoring
```

### Key Architectural Invariants
1. **Prelude–Core–Coda (`1:2:1` layer split):** Keeps ~50% of block parameters in the reusable thinking core and ~50% in dedicated input/output encoders, mirroring Huginn-0125's validated stability.
2. **Input Injection Adapter:** At every loop step $t$, `u_t = W_adapter([RMSNorm(s_{t-1}); e])` where `W_adapter` has shape `(2d, d)`.
   * **Initialization:** Initialize the `s_{t-1}` half near identity (scaled so early training behaves as a clean residual pass) and the `e` half near small/zero or $0.5 I$, ensuring smooth gradient flow at step 0.
   * Crucially, because `e` enters every step of the loop, the **Prelude always receives gradients** even under truncated BPTT.
3. **Sandwich RMSNorm:** Every attention and SwiGLU sublayer uses pre-norm *and* post-norm RMSNorm (`x = x + norm_post(sublayer(norm_pre(x)))`), preventing residual explosion over $R = 16+$ inference loops.
4. **QK-Norm + RoPE + GQA + ResV:**
   * Per-head RMSNorm on $Q$ and $K$ before RoPE and dot-product attention.
   * RoPE with base $\theta = 50{,}000$.
   * Grouped-Query Attention (3:1 to 5:1 query-to-KV ratio) using native PyTorch SDPA (`enable_gqa=True` / FlashAttention-2/3 backend).
   * Value Residual Learning (`ResFormer`): $V_\ell \leftarrow (1 - \lambda_\ell) V_\ell + \lambda_\ell V_0$, with one learnable scalar $\lambda_\ell$ per layer ($\lambda_\ell$ initialized at `0.5` for layer $>0$, disabled at layer 0 where $V_0$ is captured).
5. **SwiGLU FFN & Bias-Free Linear Layers:** All linear projections are bias-free (`bias=False`). `d_ff` is aligned to multiples of 256 for Tensor Core efficiency.
6. **Tied Embeddings + Final-Logit Soft-Cap:** `lm_head.weight` is tied to `embed_tokens.weight`. Output logits are soft-capped via `30.0 * tanh(logits / 30.0)` when `logit_softcap > 0`.
7. **Adaptive Halting (Axis A inference control):**
   * Supports two modes:
     * **Fixed depth `num_loops=R`:** Deterministic test-time scaling (e.g., `R=2, 4, 8, 16`).
     * **Adaptive KL/entropy halting:** After a minimum warm-up depth `min_loops`, compare consecutive draft distributions (or learned lightweight halting head `Linear(d, 1)`) and halt tokens/sequences once $\mathrm{KL}(p_t \| p_{t-1}) < \tau$ (default $\tau = 5 \times 10^{-4}$).
8. **KV-Cache Semantics for Recurrent Depth:** During autoregressive decoding with `kv_cache`, each loop step uses the latest state's K/V entries (keeping cache memory **$O(L_P + L_C + L_O)$**, *independent of $R$*!).

---

## 2. Explicit Reasoning Axis (Axis B)

### Special Tokens
All tokenizer builds/wrappers reserve a consistent control vocabulary:
* `<|bos|>`, `<|eos|>`, `<|pad|>`
* `<|user|>`, `<|assistant|>`, `<|system|>`, `<|end_turn|>`
* `<think>`, `</think>` — delimits explicit chain-of-thought reasoning
* `<|code|>`, `<|/code|>` — optional code block delimiters
* `<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>` — fill-in-the-middle code completion (future-ready)

### Test-Time Controls
1. **Budget Forcing (s1-style):**
   * `max_think_tokens` cap: if `</think>` has not been emitted by the cap, inject `</think>\n` and force the final answer.
   * `min_think_tokens` floor: if the model emits `</think>` before `min_think_tokens`, suppress it and append `\nWait, let me double-check that.\n` (configurable continuation string) to induce self-correction.
2. **Best-of-$N$ + Verifier Scoring:**
   * Sample $N$ independent completions (leveraging GQA + small KV cache) at temperature $T \in [0.6, 0.8]$.
   * Score using either: (a) **executable Python unit-test verifier** (for code tasks), (b) **exact-match / regex extractor + majority vote** (for math/logic), or (c) **sequence log-prob / optional outcome verifier** fallback.

---

## 3. Training Curriculum (3 Stages)

| Stage | Objective | Data Mix / Source | Optimizer & Schedule |
|---|---|---|---|
| **Stage 1: Pretraining** | Next-token CE with randomized latent loop depth $R \sim \text{LogNormal-Poisson}$ + T-BPTT ($k$ bwd loops) | High-signal mix: **40% Educational Web** (FineWeb-Edu), **35% Code** (Python-Edu / Stack-Edu / StarCoderData), **15% Math** (FineMath / OpenWebMath), **10% Logic/Synthetic** (puzzles, algorithms, traces). **Annealing phase (last 15%)**: shift to 45% Code, 25% Math, 15% Logic/CoT, 15% Edu Web. | **Muon (2D hidden) + AdamW (embed/head/norms/scalars)**, **WSD** schedule (3% warmup, 82% stable, 15% cooldown decay), `bf16` autocast, packed sequences. |
| **Stage 2: Reasoning SFT** | Supervised fine-tuning with `<think>...</think>` CoT + code solutions; **loss masked to assistant tokens only** (optional 1.2× weight on final answer after `</think>`). | Curated mix: OpenR1-Math-220k, OpenThoughts2-1M subset, SmolTalk/KodCode Python solutions, synthetic `<think>` logic traces. | **AdamW** (cosine decay, peak LR ~`1e-4` to `3e-4`, 2 epochs), fixed or higher mean $R$ (e.g., $R_{\text{mean}}=4$). |
| **Stage 3: GRPO RL** | Critic-free **Group Relative Policy Optimization** ($G=8$ rollouts/prompt, KL penalty $\beta=0.04$, clip $\epsilon=0.2$). | Verifiable tasks: Python functions with unit tests, arithmetic/math exact-match, propositional/deductive logic puzzles. | **AdamW** (low LR ~`1e-5` to `2e-5`). Reward = `0.8 * correctness + 0.1 * valid_format + 0.1 * think_length_bonus_or_penalty`. |

---

## 4. Model Presets & Exact 10-Hour Token Budgets

### 4.1 Exact Preset Specifications
All parameter counts include tied embeddings (`V * d`), all `P + C + O` blocks (GQA QKV+O, QK-Norm, SwiGLU, 4 sandwich RMSNorms, ResV scalar), input-injection adapter (`2d²`), final RMSNorm, and halting head (`d + 1`).

| Preset | Target Hardware | `d_model` | `P / C / O` | `n_heads / n_kv` (`d_head`) | `d_ff` | `vocab_size` | `seq_len` | Unique Params | Eff. Params (`R=4`) | `L_eff` (`R=4`) | Default `R_train` / `k_bptt` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tiny`** | CPU smoke test | 256 | 1 / 2 / 1 | 4 / 2 (64) | 768 | 4,096 | 512 | **4.33M** | 5.91M (`R=2`) | 6 (`R=2`) | 2 / 2 |
| **`small`** | 1×A100 / consumer GPU | 768 | 4 / 8 / 4 | 12 / 4 (64) | 2,048 | 32,768 | 2,048 | **127.06M** | 278.13M | 40 | 3 / 2 (infer up to 16) |
| **`base`** | 1×H100 (or 8×H100) | 1,280 | 4 / 8 / 4 | 20 / 4 (64) | 3,840 | 49,152 | 2,048 | **365.12M** | 813.51M | 40 | 3 / 2 (infer up to 16) |
| **`large`** | 8×H100 | 2,048 | 6 / 12 / 6 | 16 / 4 (128) | 5,632 | 49,152 | 4,096 | **1.19B** | 2.81B | 60 | 3 / 2 (infer up to 16) |

*Note:* For **`base`** (`365.1M` unique), the 8-layer core has `149.4M` params (`18.68M` per block) and non-core (`P+O+emb+adapter`) has `215.7M` params. At inference, bumping `R` from 1 → 4 → 8 → 16 scales executed depth from **16 → 40 → 72 → 136 layers** with zero extra weights!

### 4.2 Realistic 10-Hour Token Budgets (BF16, 35%–50% MFU)
Computed from dense BF16 Tensor Core peaks (`A100 80GB SXM = 312 TFLOPs/s`, `H100 80GB SXM = 989 TFLOPs/s`, `8×H100 = 7,912 TFLOPs/s`) using:
* `R=1` standard baseline: $6 N_{\text{unique}}$ FLOPs/token
* `R=3, k=2` recurrent-depth w/ truncated BPTT: $2 N_{\text{eff}}(3) + 4 N_{\text{eff}}(2)$ FLOPs/token
* `R=4, k=2` recurrent-depth w/ truncated BPTT: $2 N_{\text{eff}}(4) + 4 N_{\text{eff}}(2)$ FLOPs/token

| Model | FLOPs/tok (`R=1` / `R=3,k=2` / `R=4,k=2`) | 1×A100 80GB (10h, 35–50% MFU) | 1×H100 80GB (10h, 35–50% MFU) | 8×H100 80GB (10h, 35–50% MFU) |
|---|---|---|---|---|
| **`small` (127M)** | 0.76 / 1.16 / 1.27 GF | **3.1B – 7.4B** tokens | **9.8B – 23.4B** tokens | **78.8B – 186.8B** tokens |
| **`base` (365M)** | 2.19 / 3.39 / 3.69 GF | **1.1B – 2.6B** tokens | **3.4B – 8.1B** tokens | **27.1B – 65.0B** tokens |
| **`large` (1.19B)** | 7.15 / 11.48 / 12.56 GF | 0.3B – 0.8B tokens | 1.0B – 2.5B tokens | **7.9B – 19.9B** tokens |

> **Practical Takeaway for `<10h` Runs:**
> * **1×A100 80GB:** Train **`small` (127M)** for **3.5B–6.0B tokens** (~1.4×–2.4× Chinchilla on unique params, with `R=3, k=2`).
> * **1×H100 80GB:** Train **`small` (127M)** for **12B–20B tokens** (heavily overtrained!) OR **`base` (365M)** for **4.5B–8.0B tokens** in `bf16` (or ~**8B–15B tokens** if H100 FP8 kernels are enabled).
> * **8×H100 80GB:** Train **`base` (365M)** for **30B–55B tokens** (4×–7.5× Chinchilla — *tens of billions of tokens!*) OR **`large` (1.19B)** for **9B–17B tokens** in `bf16`.
> * *Effective sample efficiency bonus:* With **Muon** (~1.35× faster convergence than AdamW) and **ResFormer value residuals** (~20% less data for equal loss), these raw token budgets correspond to significantly stronger models than vanilla AdamW GPT baselines.

---

## 5. Exact Training Recipe & Hyperparameters

| Hyperparameter | `tiny` | `small` (127M) | `base` (365M) | `large` (1.19B) |
|---|---:|---:|---:|---:|
| **Precision** | `fp32` (CPU) | `bf16` | `bf16` | `bf16` |
| **Optimizer** | AdamW | Muon + AdamW | Muon + AdamW | Muon + AdamW |
| **Muon LR / momentum / WD** | — | `0.02` / `0.95` / `0.01` | `0.02` / `0.95` / `0.01` | `0.015` / `0.95` / `0.01` |
| **AdamW LR / betas / WD** | `1e-3` / (0.9, 0.95) / `0.05` | `3e-3` / (0.9, 0.95) / `0.01` | `1.5e-3` / (0.9, 0.95) / `0.01` | `1e-3` / (0.9, 0.95) / `0.01` |
| **Newton–Schulz steps** | — | 5 (in `bf16`) | 5 (in `bf16`) | 5 (in `bf16`) |
| **Schedule** | WSD (10% / 70% / 20%) | WSD (3% / 82% / 15%) | WSD (3% / 82% / 15%) | WSD (3% / 82% / 15%) |
| **Global batch (tokens)** | 8K | 262K (128×2K) | 524K (256×2K) | 1.05M (256×4K) |
| **Gradient clip norm** | 1.0 | 1.0 | 1.0 | 1.0 |
| **Dropout** | 0.0 | 0.0 | 0.0 | 0.0 |
| **RMSNorm $\varepsilon$** | `1e-6` | `1e-6` | `1e-6` | `1e-6` |
| **RoPE $\theta$** | `50000.0` | `50000.0` | `50000.0` | `50000.0` |
| **Final logit soft-cap** | `30.0` | `30.0` | `30.0` | `30.0` |
| **Data packing** | Document-packed | Document-packed | Document-packed | Document-packed |

### Stability & Logging Requirements
* **Per-step diagnostics:** loss, grad norm, LR (Muon & AdamW), tokens/sec, estimated MFU, sampled `r_loops`, and max absolute logit.
* **Muon routing check:** Log parameter counts assigned to Muon vs. AdamW at startup to guarantee `embed_tokens`, `lm_head`, norms, scalar ResV gates, and halting head stay on AdamW.
* **Checkpointing:** Atomic save of model weights, optimizer state, scheduler step, RNG state, and config YAML (supports seamless resume from WSD stable phase into annealing).

---

## 6. Benchmark & Ablation Plan

### 6.1 Suite of Evaluations (Automated & Reproducible)
1. **Language Modeling & Perplexity:** Held-out validation loss (bits-per-byte & perplexity) on Edu Web, Python code, and math traces — evaluated across latent loop counts **`R = 1, 2, 4, 8, 16`** to plot the **Axis-A test-time scaling curve**.
2. **Code Generation (Pass@1 & Pass@k):**
   * Local executable Python unit-test suite (fast smoke eval for CI/CPU + full eval for GPU runs).
   * Standard open benchmarks: **HumanEval**, **MBPP**.
3. **Math & Logic Reasoning:**
   * Synthetic/procedural deductive logic & arithmetic benchmark (exact-match, controllable depth/difficulty).
   * Standard open benchmarks: **GSM8K**, **MATH-500** (subset/full).
4. **Dual-Axis Test-Time Compute Curve:**
   * Sweep **Axis A** (`R = 1, 2, 4, 8, 16` and adaptive halting $\tau \in \{10^{-3}, 5\times10^{-4}, 10^{-4}\}$).
   * Sweep **Axis B** (`max_think_tokens` $\in \{0, 128, 256, 512, 1024\}$, budget forcing `"Wait"`, and **Best-of-$N$** with $N \in \{1, 4, 8, 16\}$).
   * Plot **Accuracy vs. Total Inference FLOPs** to show the Pareto frontier of latent loops vs. explicit tokens vs. parallel sampling.

### 6.2 Open-Source Hugging Face Reference Baselines
Compare ReasonForge checkpoints (normalized by parameter count and estimated training FLOPs) against:
* `HuggingFaceTB/SmolLM2-135M` & `SmolLM2-360M` (closest parameter peers to `small` / `base`)
* `HuggingFaceTB/SmolLM2-1.7B` (closest peer to `large`)
* `Qwen/Qwen2.5-Coder-0.5B` & `Qwen2.5-Coder-1.5B` (code specialists)
* `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (reasoning / `<think>` CoT reference)

### 6.3 Required Architecture Ablations (on `small` / short token budget)
1. **Recurrent Depth vs. Non-Recurrent (`R=1`):** Verify that randomized $R$ + T-BPTT monotonically reduces perplexity as inference $R$ grows beyond $R_{\text{train}}$.
2. **Muon + AdamW vs. Pure AdamW:** Measure steps/tokens to reach identical validation loss.
3. **ResV (Value Residual) On vs. Off:** Measure loss improvement and stability at higher $R$.
4. **QK-Norm + Sandwich RMSNorm:** Verify no loss spikes at Muon peak LR `0.02`.
