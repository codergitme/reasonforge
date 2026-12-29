# ReasonForge Design Methodology & First-Principles Reasoning

> **Status & Epistemic Note:** This document captures our *design reasoning before empirical GPU training and benchmarking*. It explains **how** we derived ReasonForge from published evidence, **why** we believe dual-axis test-time compute is the right bet for a `<10h` training budget, and **which concrete hypotheses could prove us wrong**.

---

## Table of Contents

1. [The Core Constraint: Real Code & Logic in Under 10 Hours](#1-the-core-constraint-real-code--logic-in-under-10-hours)
2. [From Literature to Design Decisions](#2-from-literature-to-design-decisions)
3. [Compute-Budget Tradeoffs: Chinchilla vs. Overtraining vs. Recurrence](#3-compute-budget-tradeoffs-chinchilla-vs-overtraining-vs-recurrence)
4. [Why Dual-Axis Test-Time Compute?](#4-why-dual-axis-test-time-compute)
5. [Key Risks, Failure Modes & Mitigations](#5-key-risks-failure-modes--mitigations)
6. [Falsifiable Hypotheses & Ablation Plan](#6-falsifiable-hypotheses--ablation-plan)

---

## 1. The Core Constraint: Real Code & Logic in Under 10 Hours

A frontier LLM is trained on tens of trillions of tokens across thousands of GPUs for months. Under a **single-node, `<10 hour` training budget** (1×A100, 1×H100, or 8×H100), you cannot win by sheer parameter count or raw pretraining FLOPs alone. You only get roughly:

* `1.5e19` usable BF16 FLOPs on **1×H100** (at 42% MFU)
* `1.2e20` usable BF16 FLOPs on **8×H100** (at 42% MFU)
* `4.7e18` usable BF16 FLOPs on **1×A100** (at 42% MFU)

To make a model trained inside that box generate *real Python code* and perform *multi-step logical reasoning*, every architectural, optimization, and data decision must maximize **capability per training FLOP** and **unlock extra compute at inference time** when the problem is hard.

That leads to three first-principles design pillars:
1. **Extract maximum intelligence per training FLOP** (modern dense Transformer backbone + Muon optimizer + ResV value residuals + WSD data annealing).
2. **Decouple model size from effective reasoning depth** (weight-tied recurrent-depth Thinking Core looped `R` times at test time).
3. **Turn verifiable domains (code & math/logic) into a training & inference multiplier** (explicit `<think>...</think>` CoT + s1 budget forcing + GRPO with unit-test/exact-match rewards + Best-of-N verification).

---

## 2. From Literature to Design Decisions

The diagram below traces how verified findings from the literature converged into ReasonForge's implemented components — and which tempting ideas we intentionally rejected or deferred.

```mermaid
flowchart LR
    subgraph CoreLit["Core Efficiency & Stability"]
        L1["RoFormer (Su 2021)"]
        L2["GQA (Ainslie 2023)"]
        L3["SwiGLU (Shazeer 2020)"]
        L4["RMSNorm & Gemma 2 (2019/2024)"]
        L5["QK-Norm (Henry 2020 / ViT-22B)"]
        L6["ResFormer (Zhou 2024)"]
        L7["DeepSeek-V2/V3 MLA & MoE (2024)"]
    end

    subgraph OptLit["Optimization & Schedules"]
        O1["Muon (Jordan 2024)"]
        O2["MiniCPM WSD (Hu 2024)"]
    end

    subgraph ReasonLit["Test-Time Compute & RL"]
        R1["Huginn-0125 (Geiping 2025)"]
        R2["Universal / Looped Transformers"]
        R3["Coconut (Hao 2024)"]
        R4["CoT + DeepSeek-R1 / GRPO (2025)"]
        R5["s1 Budget Forcing (Muennighoff 2025)"]
        R6["Test-Time Optimal Compute (Snell 2024)"]
    end

    subgraph Adopt["ADOPTED in ReasonForge"]
        A1["RoPE + GQA + SwiGLU (SDPA-native)"]
        A2["Sandwich RMSNorm + QK-Norm + Final Soft-Cap 30"]
        A3["ResV Value Anchor v0 (1 scalar/layer)"]
        A4["Muon (2D hidden) + AdamW (embed/head/norms)"]
        A5["WSD + Late Quality Annealing"]
        A6["1:2:1 Prelude-Core-Coda + Adapter + T-BPTT"]
        A7["Explicit think-tag CoT + Wait Forcing + Best-of-N + GRPO"]
    end

    subgraph Reject["REJECTED / DEFERRED"]
        X1["Attention Soft-Cap (breaks FA2 kernels)"]
        X2["MLA & Fine-Grained MoE (overhead < 3B)"]
        X3["Pure Coconut SFT (needs latent curriculum)"]
    end

    L1 --> A1
    L2 --> A1
    L3 --> A1
    L4 --> A2
    L5 --> A2
    L6 --> A3
    L7 -. "defer >3B" .-> X2
    L4 -. "attn cap only" .-> X1

    O1 --> A4
    O2 --> A5

    R1 --> A6
    R2 --> A6
    R3 -. "prefer end-to-end loops" .-> X3
    R4 --> A7
    R5 --> A7
    R6 --> A7
```

### Why Reject Complex Ideas That Look Impressive on Paper?
* **MLA & MoE (DeepSeek-V2/V3):** Brilliant at 200B–671B scale across hundreds of GPUs, where KV-cache bandwidth and dense FFN FLOPs dominate. Below ~1.2B parameters on a single node in `<10h`, custom MLA absorption kernels and MoE routing/load-balancing add bugs, kernel-launch overhead, and poor GPU utilization. **GQA** achieves most of the KV-cache win with zero custom CUDA code.
* **Attention Logit Soft-Capping:** While Gemma 2 uses soft-capping inside attention, it disables PyTorch's fast stock FlashAttention-2/cuDNN SDPA kernel. **QK-Norm** bounds attention logits *before* SDPA with full kernel compatibility, and **final-logit soft-capping (`30.0`)** keeps output logits calibrated at negligible cost.
* **Pure Coconut (latent token feedback):** Feeding hidden states back as input embeddings is conceptually elegant, but requires multi-stage curriculum SFT to bridge language and latent space. **Recurrent depth (Huginn-0125)** trains end-to-end on *any* raw pretraining text with standard cross-entropy loss — far simpler and more robust for a `<10h` run.

---

## 3. Compute-Budget Tradeoffs: Chinchilla vs. Overtraining vs. Recurrence

Given a fixed 10-hour compute budget `C = FLOPs_10h * MFU`, we face a fundamental three-way allocation choice: **more unique parameters `N`**, **more tokens `D`**, or **more recurrent depth `R`**.

```mermaid
flowchart TD
    Budget["Fixed <10h GPU Compute Budget C"] --> Q1{"What is the primary bottleneck?"}
    Q1 -- "Model capacity / depth on logic" --> Rec["Parameter-sharing via Core Loops (R > 1)\nHigher effective depth at fixed unique N"]
    Q1 -- "Memorizing syntax / idioms / facts" --> Over["Overtrain smaller N past Chinchilla (D >> 20N)\nBetter tokens/param & fast inference"]
    Q1 -- "General breadth (large node: 8xH100)" --> ScaleN["Scale unique N (base 365M or large 1.19B)\nBalanced with 10B-65B high-signal tokens"]

    Rec --> SweetSpot["ReasonForge Sweet Spot:\n1:2:1 unique split + random R (mean 3, T-BPTT k=2)\n+ Data quality annealing in final 15% WSD"]
    Over --> SweetSpot
    ScaleN --> SweetSpot
```

### Honest Reading of the Looped-Model Tradeoff
A critical nuance from recent meta-analyses of looped Transformers:
* **At fixed parameter count `N`**, looping `R` times consistently **beats** a non-looped model (because it gets more compute and effective depth per token).
* **At fixed training compute `C`**, a single recurrence is typically worth *slightly less* than a brand-new unique layer of fresh parameters — **unless** either (a) parameter memory/bandwidth is limiting, (b) the task is inherently algorithmic/iterative (loops, arithmetic carry propagation, deductive chains), or (c) you plan to **scale `R` higher at test time than during training**.

Because ReasonForge specifically targets **algorithmic code, math, and logic** *and* uses **test-time depth scaling**, the recurrent core is a principled bet — **but we explicitly test it against `R=1` at matched compute in our ablation plan** rather than assuming victory!

---

## 4. Why Dual-Axis Test-Time Compute?

Why implement *both* latent recurrent depth (**Axis A**) and explicit `<think>...</think>` chain-of-thought (**Axis B**) instead of just one? Because they have **complementary strengths and failure modes**:

| Property | Axis A: Latent Recurrent Depth | Axis B: Explicit `<think>` CoT + Best-of-N |
|---|---|---|
| **Where compute happens** | Continuous hidden state (`d_model` vector) | Discrete token sequence (vocabulary space) |
| **Parallel / BFS-like search?** | Yes — can hold superposed hypotheses implicitly | No — commits greedily to one token at a time |
| **Exact symbolic scratchpad?** | Weak on long exact arithmetic / multi-line code | Strong — explicitly writes variables, proofs, tests |
| **Context window cost** | **Zero extra tokens** | Uses context tokens (`max_think_tokens`) |
| **Training data requirement** | Works on **any raw pretraining text** | Needs CoT traces (SFT) + verifiable rewards (GRPO) |
| **Controllable at inference?** | Loop count `R` / KL halting threshold `tau` | `min_think_tokens` / `max_think_tokens` / `"Wait"` / `N` samples |

```mermaid
flowchart TD
    HardPrompt["Hard Code / Logic Problem"] --> AxisA["Axis A: Latent Recurrent Core (R loops)\nDeep parallel representation refinement\nZero extra context tokens"]
    AxisA --> AxisB1["Axis B1: Explicit think-tag CoT\nStep-by-step symbolic decomposition\n& self-verification"]
    AxisB1 --> AxisB2["Axis B2: s1 Budget Forcing\nSuppress early think_end + inject Wait\nwhen problem needs double-checking"]
    AxisB2 --> AxisB3["Axis B3: Best-of-N + Verifier\nRun Python unit tests / exact math check\nPick verified winner"]
    AxisB3 --> Correct["Higher Accuracy per Unique Parameter"]

    RL["Stage-3 GRPO with Verifiable Rewards"] -. "teaches Axis B to write\nconcise, checkable think traces" .-> AxisB1
    Pre["Randomized R + T-BPTT Pretraining"] -. "teaches Axis A to converge\nto a stable fixed point" .-> AxisA
```

**Reinforcing synergy:** When Stage-3 GRPO rewards the model for passing Python unit tests and exact-match logic checks, it incentivizes the model to allocate *both* its latent depth (better token logits at critical branching points like loop invariants or edge cases) *and* its explicit `<think>` scratchpad (clean decomposition and self-correction).

---

## 5. Key Risks, Failure Modes & Mitigations

Being intellectually honest before running GPU experiments means naming every way this design could fail:

1. **Risk: Residual / logit explosion at high inference `R` (`R = 8, 16 >> R_train = 3`).**
   * *Mitigation:* Sandwich RMSNorm (pre+post around both attn and MLP), QK-Norm before RoPE, ResV anchor `v0`, input injection `Adapter([RMSNorm(s_{t-1}); e])`, and final-logit soft-capping (`30.0`).
   * *Signal to watch:* Perplexity turning *worse* when bumping `R` from `3 -> 4 -> 8`, or norm of `s_t` growing monotonically with `t`.

2. **Risk: Muon instability on weight-tied recurrent matrices.**
   * *Why:* Orthogonalized momentum updates apply full spectral steps to matrices that are multiplied `R` times sequentially, which can amplify instabilities faster than AdamW.
   * *Mitigation:* Strictly keep `embed_tokens`, `lm_head`, norms, `res_v_lambda`, and `halt_head` on AdamW; use QK-Norm; clip grad norm at `1.0`; keep a clean `--optimizer adamw` fallback for ablations.

3. **Risk: T-BPTT (`k=2`) starves early loops of credit assignment.**
   * *Why:* If the Core only gets gradients through its last 2 iterations, it might learn a "2-step sharpener" rather than a true fixed-point solver that improves steadily over `R = 8` or `16`.
   * *Mitigation:* Randomized `R ~ LogNormal-Poisson` ensures the Core is trained across many different depths, and Prelude anchor `e` + `v0` stay attached in the graph. Still, `k=2` vs. `k=4` should be ablated on `small` before committing an 8×H100 run.

4. **Risk: Adaptive halting collapses (always halts at `min_loops` or always hits `max_loops`).**
   * *Mitigation:* `halt_kl_weight = 0.01` regularizes `halt_head` toward a uniform prior across loop steps during training. At inference, `ThinkingEngine.forward_adaptive()` also supports parameter-free **KL divergence convergence** (`KL(p_t || p_{t-1}) < 5e-4`), which works even if `halt_head` is unused.

5. **Risk: Small models (`127M`–`365M`) producing incoherent `<think>` traces in GRPO.**
   * *Why:* Pure RL-from-zero (R1-Zero) works best at large base-model scales. Smaller models often loop or emit degenerate text under RL without a warm start.
   * *Mitigation:* Always run **Stage-2 SFT** on curated `<think>...</think><answer>...</answer>` traces (e.g. OpenR1-Math / OpenThoughts2 / KodCode) *before* Stage-3 GRPO, and include a format reward term (`+0.1` for valid tags).

6. **Risk: Exact per-loop KV-cache memory growth at high `R`.**
   * *Honest note:* Our current [`KVCache`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L33-L70) caches Core K/V separately per loop index for *exact* equivalence with uncached forward passes (`O(L_P + R*L_C + L_O)`). At very long contexts + `R=16`, this could bottleneck decode VRAM; switching to a shared latest-loop cache is a clean future optimization.

---

## 6. Falsifiable Hypotheses & Ablation Plan

Before scaling to an 8×H100 10-hour run, these four hypotheses should be tested on `small` (127M unique) over a short controlled budget (~1–2h on 1×H100):

| ID | Hypothesis | Mechanism | How to Test | What Would Disprove It |
|---|---|---|---|---|
| **H1** | **Test-time depth scaling works** | Random `R` + input injection + sandwich norm learns a contractive fixed point | Evaluate held-out code+math PPL & Pass@1 across `R = 1, 2, 4, 8, 16` | PPL plateaus or degrades for `R > R_train` |
| **H2** | **Recurrence beats `R=1` at matched unique `N`** | Shared core adds serial computation depth without extra parameters | Compare `small` (`R=3, k=2`) vs `small` (`R=1`) on synthetic logic & Python tasks | No accuracy gain over `R=1` despite 1.5× training FLOPs |
| **H3** | **Muon + AdamW converges faster than pure AdamW** | Orthogonalized 2D matrix momentum improves conditioning | Match steps/wall-clock vs validation loss (`lr_muon=0.02` vs tuned AdamW) | Pure AdamW reaches equal loss in fewer wall-clock minutes or Muon diverges |
| **H4** | **ResV value anchor improves deep-loop stability** | Anchoring `V` to `v0` prevents early-token dilution across loops | Ablate `use_value_residual=True` vs `False` at `R = 4, 8` | Identical loss and gradient stability at high `R` |
| **H5** | **Dual-axis beats single-axis at fixed inference FLOPs** | Latent depth + concise `<think>` + Best-of-N outperforms either alone | Plot Pareto frontier: Accuracy vs. total inference FLOPs across `(R, max_think_tokens, N)` | Pure Axis B (`R=1`, longer CoT) dominates everywhere on the Pareto curve |

> **Summary Principle:** Every architectural piece in ReasonForge is included to satisfy a testable hypothesis under a strict `<10h` compute budget. If an ablation disproves a piece (e.g., if `k=2` T-BPTT hurts `H1`, or `R=1` dominates `H5`), the modular config flags (`default_loops`, `tbptt_loops`, `use_value_residual`, `use_adaptive_halt`, `logit_softcap`, optimizer selection) let us turn it off cleanly without rewriting the codebase.
