# ReasonForge Literature Review

> **Scope:** Research synthesis for designing **ReasonForge** — a modern decoder-only Transformer engineered for (1) high-efficiency pretraining on code, math, and logic in **under 10 hours** on accessible single- or multi-GPU hardware (1×A100, 1×H100, 8×H100), and (2) **dual-axis test-time compute scaling** combining latent recurrent depth with explicit chain-of-thought reasoning.

---

## Table of Contents

1. [Core Transformer & Efficiency Innovations](#1-core-transformer--efficiency-innovations)
2. [Optimization & Learning Rate Schedules](#2-optimization--learning-rate-schedules)
3. [Scaling Laws & Under-10-Hour Token Budgets](#3-scaling-laws--under-10-hour-token-budgets)
4. [Thinking Models & Test-Time Compute Scaling](#4-thinking-models--test-time-compute-scaling)
5. [Code, Logic, and Reasoning Datasets & Open Baselines](#5-code-logic-and-reasoning-datasets--open-baselines)
6. [Summary Decision Matrix: Adopt vs. Reject](#6-summary-decision-matrix-adopt-vs-reject)

---

## 1. Core Transformer & Efficiency Innovations

### 1.1 Foundational Decoder-Only Backbone
* **Attention Is All You Need** — Vaswani et al. (2017), [arXiv:1706.03762](https://arxiv.org/abs/1706.03762).
  * Established scaled dot-product multi-head self-attention and residual Transformer blocks as a parallelizable alternative to RNNs:
    $$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}}\right)V$$
  * Modern LLMs retain the causal decoder-only skeleton while replacing absolute sinusoidal positions, LayerNorm, ReLU FFNs, and full MHA with the components below.

### 1.2 Positional Encoding: RoPE
* **RoFormer: Enhanced Transformer with Rotary Position Embedding** — Su et al. (2021), [arXiv:2104.09864](https://arxiv.org/abs/2104.09864).
  * Rotates pairs of query and key dimensions by a position-dependent angle $\theta_i = b^{-2i/d_h}$ so the dot product $\langle R_m q, R_n k \rangle$ depends strictly on the relative displacement $m - n$.
  * Preserves long-range decay, supports variable sequence lengths, and is zero-parameter. We follow modern code/reasoning practice with base $\theta = 50{,}000$ (matching Huginn-0125) and note that YaRN / NTK-aware scaling can extend context during post-training if needed.

### 1.3 Normalization: RMSNorm & Sandwich Normalization
* **Root Mean Square Layer Normalization** — Zhang & Sennrich (2019), [arXiv:1910.07467](https://arxiv.org/abs/1910.07467).
  * Drops mean-centering invariance from LayerNorm, normalizing solely by RMS:
    $$\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \varepsilon}} \odot \gamma$$
  * Achieves equivalent convergence while reducing normalization wall-clock overhead by 7–64% depending on architecture.
* **Gemma 2: Improving Open Language Models at a Practical Size** — Gemma Team / Riviere et al. (2024), [arXiv:2408.00118](https://arxiv.org/abs/2408.00118).
  * Uses **sandwich normalization** (pre-norm *and* post-norm RMSNorm around both attention and MLP sublayers): $x \leftarrow x + \mathrm{RMSNorm}(f(\mathrm{RMSNorm}(x)))$.
  * This is especially critical for **recurrent-depth** architectures, where repeated application of the same block can otherwise cause exponential residual-stream growth.

### 1.4 Attention Stability: QK-Norm & Logit Soft-Capping
* **Query-Key Normalization for Transformers** — Henry et al. (2020), *Findings of EMNLP 2020*; **Scaling Vision Transformers to 22 Billion Parameters** — Dehghani et al. (2023), [arXiv:2302.05442](https://arxiv.org/abs/2302.05442).
  * Normalizing $Q$ and $K$ per head with RMSNorm immediately before dot-product attention bounds attention logits by Cauchy–Schwarz regardless of weight-matrix singular-value growth.
  * Prevents attention entropy collapse and loss spikes at high learning rates — particularly essential when combining **Muon** (which aggressively updates weight spectra) with **weight-tied loops**.
* **Logit Soft-Capping** — Gemma 2, Riviere et al. (2024), [arXiv:2408.00118](https://arxiv.org/abs/2408.00118).
  * Soft-caps logits via $\ell \leftarrow c \cdot \tanh(\ell / c)$ with $c_{\text{attn}} = 50.0$ for self-attention logits and $c_{\text{final}} = 30.0$ for final output vocabulary logits.
  * **Engineering tradeoff:** Attention soft-capping is incompatible with stock FlashAttention-2/SDPA kernels unless a custom Triton/FlexAttention kernel is used, whereas **final-logit soft-capping** ($c = 30.0$) is virtually free and prevents overconfident output spikes in `bf16` and GRPO RL. We therefore adopt **QK-Norm** inside attention (100% FlashAttention/SDPA compatible) and **optional final-logit soft-capping** at the LM head.

### 1.5 KV-Cache & Attention Efficiency: GQA vs. MLA
* **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** — Ainslie et al. (2023), [arXiv:2305.13245](https://arxiv.org/abs/2305.13245).
  * Shares each K/V head across $G = n_h / n_{kv}$ query heads. Achieves near-MHA quality with dramatically smaller KV cache and higher autoregressive decode throughput — a major win for **Best-of-$N$** and **GRPO rollout generation**.
* **DeepSeek-V2** — DeepSeek-AI (2024), [arXiv:2405.04434](https://arxiv.org/abs/2405.04434); **DeepSeek-V3 Technical Report** — DeepSeek-AI (2024), [arXiv:2412.19437](https://arxiv.org/abs/2412.19437).
  * Introduced **Multi-head Latent Attention (MLA)** (low-rank joint compression of K/V with decoupled RoPE, achieving 93.3% KV-cache reduction at 236B scale) and **DeepSeekMoE** (fine-grained + shared experts, auxiliary-loss-free load balancing in V3, plus **Multi-Token Prediction (MTP)** and FP8 training).
  * **Assessment at our scale (125M–1.2B, <10h):** MLA's matrix-absorption kernels and MoE's all-to-all routing add significant implementation complexity and kernel overhead while providing smaller relative returns below ~3B parameters. In contrast, GQA (e.g., 4:1 or 5:1 ratio) maps natively to PyTorch `F.scaled_dot_product_attention(..., enable_gqa=True)` and FlashAttention-2/3. We **adopt GQA** now and **defer MLA/MoE** to a future >3B multi-node tier.

### 1.6 Feed-Forward Networks: SwiGLU
* **GLU Variants Improve Transformer** — Shazeer (2020), [arXiv:2002.05202](https://arxiv.org/abs/2002.05202).
  * Replaces the standard two-matrix GELU MLP with a three-matrix gated linear unit:
    $$\mathrm{SwiGLU}(x) = \bigl(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}$$
  * Uses hidden width $d_{\text{ff}} \approx \frac{8}{3} d$ (rounded up to a multiple of 256 for Tensor Core alignment) to match parameter count with a $4d$ standard MLP while consistently improving perplexity across code and reasoning tasks. No linear biases anywhere.

### 1.7 Hardware-Aware Attention: FlashAttention-2 / FlashAttention-3
* **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning** — Dao (2023), [arXiv:2307.08691](https://arxiv.org/abs/2307.08691).
  * IO-aware tiled attention achieving up to 230 TFLOPs/s (73% peak) on A100 and 1.7–3.0× speedup over FlashAttention-1 via sequence-length parallelism and reduced non-matmul FLOPs.
* **FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision** — Shah et al. / Dao (2024), [arXiv:2407.08608](https://arxiv.org/abs/2407.08608).
  * Exploits Hopper (H100) TMA/WGMMA asynchronous pipelines and optional FP8 attention.
* **Adoption:** Use PyTorch's native `F.scaled_dot_product_attention` (which automatically dispatches FlashAttention-2/cuDNN SDPA on CUDA and efficient kernels on CPU), with a clean plug-in path for `flash_attn` v2/v3 when installed.

### 1.8 Cross-Layer Information Flow: Value Residual Learning (ResFormer)
* **Value Residual Learning** — Zhou et al. (2024), [arXiv:2410.17897](https://arxiv.org/abs/2410.17897).
  * Adds a direct learned scalar-weighted residual from the first layer's value projection $V_0$ into all subsequent layers:
    $$V_\ell \leftarrow (1 - \lambda_\ell) V_\ell + \lambda_\ell V_0$$
  * Prevents attention concentration / dilution of early token identity in deep stacks. On 20B SlimPajama tokens, ResFormer matches vanilla Transformer validation loss with **16.1% fewer parameters** and **20.3% less training data** at virtually zero memory or FLOP overhead (just 1 scalar per layer).
  * **Natural synergy with recurrent depth:** Inside a looped core, maintaining an anchor to the initial token values $V_0$ (from the first prelude/core pass) helps prevent representation drift across many loop iterations $R$.

---

## 2. Optimization & Learning Rate Schedules

### 2.1 Muon Optimizer (Hybrid with AdamW)
* **Muon: An optimizer for hidden layers in neural networks** — Jordan et al. (2024), [kellerjordan.github.io/posts/muon](https://kellerjordan.github.io/posts/muon/) & [modded-nanogpt](https://github.com/kellerjordan/modded-nanogpt).
  * Applies Nesterov SGD-momentum to 2D hidden-layer weight matrices, then approximately orthogonalizes each momentum matrix via **5 bfloat16 iterations of a tuned quintic Newton–Schulz polynomial** (replacing expensive exact SVD):
    $$O_t = \mathrm{NS}_5\!\left(\mu M_t + (1 - \mu) G_t\right), \qquad W_{t+1} = W_t - \eta \cdot 0.2\sqrt{\max(A, B)}\, O_t$$
  * Achieved a **~1.35× wall-clock speedup** over tuned AdamW on NanoGPT speedruns and has been validated up to trillion-parameter scale (Moonlight, Kimi K2).
  * **Hybrid routing rule (critical):** Muon applies *only* to 2D hidden linear matrices (`attn.wq/wk/wv/wo`, `mlp.w_gate/w_up/w_down`, `adapter`). Token embeddings (`embed_tokens`), output head (`lm_head`), all 1D norms, scalar gates, and biases **must** stay on **AdamW** (because embeddings receive sparse one-hot gradients rather than dense matrix activations).
  * **Memory bonus:** Muon stores only *one* momentum buffer per 2D matrix (half the optimizer state of AdamW's $m, v$ buffers).
  * **Fallback:** Pure AdamW remains supported via config flag for CPU/smoke tests, SFT/GRPO fine-tuning (where Muon shows smaller gains than from-scratch pretraining), and ablation baselines.

### 2.2 Warmup–Stable–Decay (WSD) Learning Rate Schedule
* **MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies** — Hu et al. (2024), [arXiv:2404.06395](https://arxiv.org/abs/2404.06395).
  * Splits training into three phases:
    1. **Warmup:** Linear ramp from $0 \to \eta_{\max}$ over ~2–5% of steps.
    2. **Stable:** Constant $\eta_{\max}$ over ~75–85% of steps — allowing checkpoints at *any* budget to branch into decay without restarting training.
    3. **Decay (Cooldown / Annealing):** Rapid decay (e.g., $1 - \sqrt{t}$ or linear/cosine) down to $\eta_{\min} \approx 0$ over the final 10–20% of steps, paired with **data quality annealing** (upsampling curated code, math, and reasoning traces, as validated by Llama 3 and SmolLM2).
  * Ideal for a **<10h budget** where wall-clock throughput may vary by hardware: you can stop the stable phase at hour 8 and run a clean 2-hour high-quality annealing decay regardless of exact step count.

---

## 3. Scaling Laws & Under-10-Hour Token Budgets

### 3.1 Chinchilla vs. Overtraining (Inference-Optimal Scaling)
* **Training Compute-Optimal Large Language Models (Chinchilla)** — Hoffmann et al. (2022), [arXiv:2203.15556](https://arxiv.org/abs/2203.15556).
  * Showed that training compute $C \approx 6ND$ should be split evenly as $N$ and $D$ scale, yielding **$D \approx 20N$** tokens per parameter for pure pretraining compute optimality (validated on C4 and GitHub code).
* **The Llama 3 Herd of Models** — Grattafiori et al. / Meta (2024), [arXiv:2407.21783](https://arxiv.org/abs/2407.21783); **SmolLM2** — Allal et al. (2025), [arXiv:2502.02737](https://arxiv.org/abs/2502.02737).
  * Both demonstrated that **overtraining** far past $20N$ (e.g., Llama 3 8B on 15T tokens; SmolLM2-1.7B on ~11T tokens) produces dramatically stronger small models for inference and post-training.
  * For a **fixed <10h training wall-clock**, smaller unique-parameter models (`small` ~127M, `base` ~365M) reach **multiple× Chinchilla** on single H100 or 8×H100 nodes while fitting comfortably in memory and supporting long test-time thinking loops.

### 3.2 Hardware Peak FLOPs & Realistic 10-Hour Budgets (BF16)
Using dense BF16 Tensor Core peaks and realistic **35–50% MFU** (Model FLOPs Utilization):
* **NVIDIA A100 80GB SXM:** 312 TFLOPs/s BF16 peak $\Rightarrow$ $1.12 \times 10^{19}$ raw FLOPs in 10h.
* **NVIDIA H100 80GB SXM:** 989 TFLOPs/s BF16 peak $\Rightarrow$ $3.56 \times 10^{19}$ raw FLOPs in 10h.
* **8× NVIDIA H100 80GB SXM:** 7,912 TFLOPs/s BF16 peak $\Rightarrow$ $2.85 \times 10^{20}$ raw FLOPs in 10h.

For standard non-recurrent training ($R=1$), $D = \frac{\text{FLOPs}_{10\text{h}} \times \text{MFU}}{6 N}$. For recurrent-depth training with average loop count $R$ and truncated BPTT depth $k$ (following Geiping et al., 2025):
$$\text{FLOPs/tok}(R, k) \approx 2 N_{\text{eff}}(R) + 4 N_{\text{eff}}(k)$$
where $N_{\text{eff}}(r) = N_{\text{non-core}} + r \cdot N_{\text{core}}$. Exact preset tables are detailed in [`ARCHITECTURE_DECISION.md`](./ARCHITECTURE_DECISION.md#4-model-presets--exact-10-hour-token-budgets).

---

## 4. Thinking Models & Test-Time Compute Scaling

### 4.1 Explicit Chain-of-Thought & RL with Verifiable Rewards
* **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models** — Wei et al. (2022), [arXiv:2201.11903](https://arxiv.org/abs/2201.11903).
  * Demonstrated that generating intermediate natural-language steps unlocks multi-step arithmetic, commonsense, and symbolic reasoning.
* **DeepSeekMath** — Shao et al. (2024), [arXiv:2402.03300](https://arxiv.org/abs/2402.03300).
  * Introduced **Group Relative Policy Optimization (GRPO)**, removing the separate critic/value model required by PPO by normalizing rewards within a sampled group $\{o_1, \dots, o_G\}$:
    $$A_i = \frac{r_i - \mathrm{mean}(\{r_1, \dots, r_G\})}{\mathrm{std}(\{r_1, \dots, r_G\}) + \varepsilon}$$
  * Cuts RL memory overhead almost in half — critical for single-GPU / 8-GPU reasoning post-training.
* **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** — DeepSeek-AI (2025), [arXiv:2501.12948](https://arxiv.org/abs/2501.12948).
  * Demonstrated that RL with verifiable rule-based rewards (code unit tests, exact math equivalence, format tags `<think>...</think>`) spontaneously induces self-verification, backtracking, and reflection. Also proved that **small distilled models** (1.5B–7B) trained on curated long-CoT traces retain strong reasoning capabilities.

### 4.2 Test-Time Scaling Controls & Search
* **s1: Simple test-time scaling** — Muennighoff et al. (2025), [arXiv:2501.19393](https://arxiv.org/abs/2501.19393).
  * Introduced **s1K** (1,000 high-difficulty, diverse, high-quality reasoning traces) and **budget forcing**: controlling test-time thinking length by either (a) forcibly appending `</think>` to halt early, or (b) suppressing `</think>` and injecting `"Wait"` to force double-checking and self-correction (boosting AIME24 on s1-32B from 50% to 57%).
* **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters** — Snell et al. (2024), [arXiv:2408.03314](https://arxiv.org/abs/2408.03314).
  * Formalizes compute-optimal allocation between **parallel sampling / verifier scoring** (Best-of-$N$, majority voting, process/outcome reward models) and **sequential revision** (iterated refinement), showing that smaller models with optimal test-time compute can outperform models 14× larger on hard math/logic prompts.

### 4.3 Latent Reasoning & Recurrent-Depth Transformers
* **Universal Transformers** — Dehghani et al. (2018), [arXiv:1807.03819](https://arxiv.org/abs/1807.03819).
  * Weight-tied recurrent Transformer layers with Adaptive Computation Time (ACT) halting; theoretically Turing-complete and stronger on algorithmic/copying tasks requiring length generalization.
* **Looped Transformers as Programmable Computers** — Giannou et al. (2023), [arXiv:2301.13196](https://arxiv.org/abs/2301.13196).
  * Constructively proves that a shallow looped Transformer (13 layers) can emulate a general-purpose instruction-set computer, executing iterative algorithms, calculators, and loops by reusing weights across depth.
* **Training Large Language Models to Reason in a Continuous Latent Space (Coconut)** — Hao et al. (2024), [arXiv:2412.06769](https://arxiv.org/abs/2412.06769).
  * Feeds the final hidden state back as the next input embedding directly in continuous space, allowing superposition / BFS-like search over multiple reasoning paths before committing to a token.
  * *Why we prefer recurrent depth over pure Coconut for pretraining:* Coconut requires multi-stage curriculum SFT to swap CoT tokens for latent tokens, whereas **recurrent depth** trains end-to-end on *any* raw pretraining corpus (no special latent supervision needed) and scales depth orthogonally to token count.
* **Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn-0125)** — Geiping et al. (2025), [arXiv:2502.05171](https://arxiv.org/abs/2502.05171).
  * The foundational blueprint for ReasonForge's latent compute axis:
    * **Prelude–Core–Coda** topology (`2-4-2` in Huginn-0125): non-recurrent prelude $P$ encodes tokens to latent space; weight-tied core $C$ iterates $R$ times; non-recurrent coda $O$ decodes back to logits.
    * **Input injection adapter:** Each loop iteration combines the evolving latent state $s_t$ with the original prelude output $e = P(x)$ via a learned projection `adapter([s_t; e])` so the core never forgets the input.
    * **Randomized recurrence depth during training:** Samples $r$ from a **log-normal Poisson** distribution per batch so the model learns a depth-invariant fixed point that generalizes smoothly to larger $R$ at inference (e.g., trained at mean $r=32$, evaluated up to $r=64$).
    * **Truncated backpropagation through time (T-BPTT):** Backpropagates only through the last $k$ iterations (e.g., $k=8$ in Huginn-0125; $k=2$–$4$ for our <10h budgets), making activation memory independent of $r$. The prelude *still* receives gradients every step via input injection.
    * **Adaptive per-token halting:** Early-exits at inference when the KL divergence between consecutive loop outputs drops below a threshold (e.g., $5 \times 10^{-4}$).
    * **Result:** At 3.5B parameters / 800B tokens, scaling $R$ at test time improved GSM8K CoT up to **34.80%** (vs. OLMo-7B's 6.07%), performing compute equivalent to a 50B-parameter model without extra tokens.

---

## 5. Code, Logic, and Reasoning Datasets & Open Baselines

### 5.1 Pretraining & Reasoning Data Sources (Hugging Face)
| Stage | Dataset | Domain & Notes |
|---|---|---|
| Pretraining (Web) | **FineWeb-Edu** | High-quality educational web text filtered by LLM quality classifiers. |
| Pretraining (Code) | **Stack-Edu / StarCoderData / Python-Edu** | Deduplicated, educational-score-filtered multi-language code (Python priority). |
| Pretraining (Math) | **FineMath / OpenWebMath** | Mathematical web pages, LaTeX derivations, worked solutions. |
| Stage-2 SFT (CoT) | **OpenR1-Math-220k** | Verified DeepSeek-R1 math reasoning traces (`open-r1/OpenR1-Math-220k`). |
| Stage-2 SFT (Mix) | **OpenThoughts2-1M** | Curated open reasoning traces spanning math, code, and puzzles (`open-thoughts/OpenThoughts2-1M`). |
| Stage-2 SFT (Code/Chat) | **SmolTalk / KodCode** | Compact, high-signal instruction & executable Python problem-solution pairs. |
| Stage-3 GRPO (RL) | Synthetic / Verified Suites | Python unit-test problems, symbolic logic puzzles, arithmetic/GSM8K-style exact-match prompts. |

### 5.2 Reference Open-Source Baselines
For rigorous apples-to-apples benchmarking at small/sub-2B scales:
* **SmolLM2-135M / 360M / 1.7B** — Allal et al. (2025), [arXiv:2502.02737](https://arxiv.org/abs/2502.02737). Fully open data & recipes; trained with WSD + GQA on up to 11T tokens.
* **Qwen2.5-Coder-0.5B / 1.5B** — Hui et al. (2024). Strongest open small code specialists.
* **DeepSeek-R1-Distill-Qwen-1.5B** — DeepSeek-AI (2025), [arXiv:2501.12948](https://arxiv.org/abs/2501.12948). Gold-standard reference for small explicit-CoT reasoning models.
* **MobileLLM-R1-360M / 950M** — Meta (2025), [arXiv:2509.24945](https://arxiv.org/abs/2509.24945). Demonstrates that sub-billion models trained on ~2–4T curated math/code/science tokens achieve strong reasoning when data is aggressively resampled.

---

## 6. Summary Decision Matrix: Adopt vs. Reject

| Technique | Decision | Rationale |
|---|---|---|
| **RoPE** ($\theta = 50{,}000$) | **ADOPT** | Zero-param relative position encoding; clean length extrapolation. |
| **GQA** (3:1 to 5:1) | **ADOPT** | Near-MHA quality, 3–5× smaller KV cache, native PyTorch SDPA support. |
| **SwiGLU** ($d_{\text{ff}} \approx \frac{8}{3}d$, no bias) | **ADOPT** | Proven quality win over GELU/ReLU on code and math. |
| **RMSNorm (Sandwich)** | **ADOPT** | Essential stability anchor for weight-tied recurrent-depth loops. |
| **QK-Norm** (per-head RMSNorm) | **ADOPT** | Prevents attention logit explosion under Muon + deep recurrence; FA2-compatible. |
| **Final-Logit Soft-Capping** ($c=30$) | **ADOPT** | Virtually free; improves calibration & stabilizes `bf16` + GRPO. |
| **Attention Logit Soft-Capping** | **REJECT (default)** | Breaks stock SDPA/FlashAttention-2 kernels; QK-Norm already bounds logits. |
| **Value Residual (ResFormer)** | **ADOPT** | +20% data efficiency at ~0 cost; anchors token identity across loops. |
| **Prelude–Core–Coda Recurrent Depth** | **ADOPT** | Core Axis-A test-time compute: arbitrary effective depth at fixed unique params. |
| **Input Injection + T-BPTT + Random $R$** | **ADOPT** | Makes recurrent depth trainable with bounded VRAM & smooth test-time scaling. |
| **Adaptive Entropy / KL Halting** | **ADOPT** | Saves inference FLOPs on easy tokens; spends loops on hard logic/code tokens. |
| **Explicit `<think>...</think>` + Budget Forcing** | **ADOPT** | Core Axis-B test-time compute: interpretable CoT + controllable `"Wait"` revision. |
| **Best-of-$N$ + Verifier Scoring** | **ADOPT** | Parallel test-time scaling using unit-test execution / reward scoring. |
| **Muon + AdamW Hybrid** | **ADOPT** | ~1.35× faster pretraining convergence on 2D matrices; half the state VRAM. |
| **WSD LR Schedule + Annealing** | **ADOPT** | Flexible stopping/resuming under <10h wall-clock budgets + quality cooldown. |
| **GRPO (with verifiable rewards)** | **ADOPT** | Critic-free RL suited to exact math, logic, and unit-test code rewards. |
| **MLA (DeepSeek-V2)** | **DEFER (>3B)** | High kernel complexity; GQA is faster and simpler below 2B params. |
| **Fine-grained MoE (DeepSeek-V3)** | **DEFER (>3B)** | Routing/all-to-all overhead & load balancing hurt single-GPU <10h throughput. |
| **Pure Coconut Latent-Token SFT** | **REJECT** | Requires complex curriculum; recurrent depth already trains end-to-end on raw text. |
| **FP8 Training (mandatory)** | **OPTIONAL (H100)** | `bf16` is portable across A100/H100/CPU; FP8 can be enabled on H100 to ~1.7× token budget. |
