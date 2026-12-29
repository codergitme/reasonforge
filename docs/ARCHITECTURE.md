# ReasonForge Architecture Specification

> **Grounded Implementation Reference:** This document describes the exact architecture implemented in [`src/reasonforge/config.py`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/config.py), [`src/reasonforge/model.py`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py), and [`src/reasonforge/thinking.py`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/thinking.py).
>
> For literature citations, see [`LITERATURE_REVIEW.md`](./LITERATURE_REVIEW.md). For first-principles reasoning and falsifiable hypotheses, see [`METHODOLOGY.md`](./METHODOLOGY.md).

---

## Table of Contents

1. [Macro Architecture: 1:2:1 Prelude–Core–Coda](#1-macro-architecture-121-preludecorecoda)
2. [Inside a Single TransformerBlock](#2-inside-a-single-transformerblock)
3. [Input Injection Adapter & Truncated BPTT Flow](#3-input-injection-adapter--truncated-bptt-flow)
4. [Exact Per-Loop KV Cache Layout](#4-exact-per-loop-kv-cache-layout)
5. [Dual-Axis Test-Time Compute (`ThinkingEngine`)](#5-dual-axis-test-time-compute-thinkingengine)
6. [Tensor Shape Walkthrough](#6-tensor-shape-walkthrough)
7. [Model Presets, Parameter Breakdown & 10-Hour GPU Budgets](#7-model-presets-parameter-breakdown--10-hour-gpu-budgets)
8. [Initialization, Regularization & Numerics](#8-initialization-regularization--numerics)

---

## 1. Macro Architecture: 1:2:1 Prelude–Core–Coda

[`ReasonForge`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L291-L324) partitions a decoder-only Transformer into three functional groups with a **`1 : 2 : 1` layer ratio** (`n_prelude : n_core : n_coda`):

* **Prelude (`self.prelude`):** `L_P` unique [`TransformerBlock`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L255-L289) layers, executed once per token to encode raw token embeddings into a latent anchor `e` and capture the first layer's value projection `v0` (for ResV value residuals).
* **Recurrent Thinking Core (`self.core`):** `L_C` unique weight-tied blocks executed `R` times (`loop_idx = 0 ... R-1`). Before each pass, the input-injection `adapter` fuses the RMS-normalized evolving state `s_{t-1}` with the immutable Prelude anchor `e`.
* **Coda (`self.coda`):** `L_O` unique blocks, executed once to decode the refined latent state `s_R` back to token representations before `final_norm`, the tied `lm_head`, and final-logit soft-capping.

```mermaid
flowchart TD
    In["input_ids (B, T)"] --> Emb["embed_tokens (V x d_model, tied with lm_head)"]
    Emb --> Pre["Prelude: L_P unique TransformerBlocks"]
    Pre --> AnchorE["Anchor e (B, T, d_model)"]
    Pre --> AnchorV0["Value Anchor v0 (B, n_kv, T, d_head)"]

    AnchorE --> InitS["s_0 = e"]

    subgraph CoreLoop["Weight-Tied Thinking Core (repeated R times)"]
        direction TB
        InitS --> NormS["functional RMSNorm(s_{t-1})"]
        AnchorE --> Concat["concat([s_norm, e], dim=-1) -> (B, T, 2d)"]
        NormS --> Concat
        Concat --> Adapter["adapter Linear(2d -> d, bias=False)"]
        Adapter --> CoreBlocks["Core: L_C unique TransformerBlocks (shared weights)"]
        AnchorV0 -.-> CoreBlocks
        CoreBlocks --> Halt["halt_head Linear(d -> 1) (optional)"]
        CoreBlocks --> NextS["s_t (B, T, d_model)"]
        NextS --> Check{"t < R - 1?"}
        Check -- "Yes (next loop)" --> NormS
    end

    Check -- "No (exit loop)" --> Coda["Coda: L_O unique TransformerBlocks"]
    AnchorV0 -.-> Coda
    Coda --> FinalNorm["final_norm RMSNorm(d_model)"]
    FinalNorm --> LMHead["lm_head (tied weights -> V logits)"]
    LMHead --> SoftCap["logit soft-cap: 30.0 * tanh(logits / 30.0)"]
    SoftCap --> Out["ReasonForgeOutput(logits, loss, lm_loss, aux_loss, num_loops, halt_probs, cache)"]
```

### Why `1 : 2 : 1`?
* Half of all unique Transformer blocks reside in the reusable Core (`L_C = 2 * L_P = 2 * L_O`), maximizing effective depth gained per loop step.
* Dedicated Prelude and Coda layers insulate the recurrent dynamical system from raw vocabulary embedding geometry and output softmax calibration.

---

## 2. Inside a Single `TransformerBlock`

Every block in Prelude, Core, and Coda uses identical [`TransformerBlock`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L255-L289) components with **bias-free linear projections**, **sandwich RMSNorm**, **QK-Norm**, **RoPE**, **GQA**, **ResV**, and **SwiGLU**.

```mermaid
flowchart TD
    X["Input x (B, T, d_model)"] --> PreAttnNorm["attn_norm: RMSNorm(d_model)"]
    X --> Add1["Residual Add (+)"]

    subgraph AttnMod["Attention (RoPE + GQA + QK-Norm + ResV + SDPA)"]
        direction TB
        PreAttnNorm --> QProj["q_proj: d -> n_heads * d_head"]
        PreAttnNorm --> KProj["k_proj: d -> n_kv * d_head"]
        PreAttnNorm --> VProj["v_proj: d -> n_kv * d_head"]

        QProj --> QNorm["q_norm: RMSNorm(d_head)"]
        KProj --> KNorm["k_norm: RMSNorm(d_head)"]

        QNorm --> RoPE["apply_rope(q, k, cos, sin) [theta=50000]"]
        KNorm --> RoPE

        VProj --> ResV{"is_first_layer?"}
        ResV -- "Yes (Prelude[0])" --> CapV0["capture v0 = v"]
        ResV -- "No (all later layers)" --> MixV["v = (1 - lam) * v + lam * v0 [lam = sigmoid(res_v_lambda)]"]

        RoPE --> KVCat["concat past_kv (if cached)"]
        CapV0 --> KVCat
        MixV --> KVCat

        KVCat --> RepeatKV["repeat_interleave(n_rep) for GQA"]
        RepeatKV --> SDPA["F.scaled_dot_product_attention"]
        SDPA --> OProj["o_proj: n_heads * d_head -> d"]
    end

    OProj --> PostAttnNorm["attn_post_norm: RMSNorm(d_model)"]
    PostAttnNorm --> Drop1["resid_dropout"]
    Drop1 --> Add1

    Add1 --> PreMLPNorm["mlp_norm: RMSNorm(d_model)"]
    Add1 --> Add2["Residual Add (+)"]

    subgraph MLPMod["SwiGLU Feed-Forward Network"]
        direction TB
        PreMLPNorm --> WGate["w_gate: d -> d_ff"]
        PreMLPNorm --> WUp["w_up: d -> d_ff"]
        WGate --> SiLU["F.silu"]
        SiLU --> Mul["Elementwise Multiply (*)"]
        WUp --> Mul
        Mul --> WDown["w_down: d_ff -> d"]
    end

    WDown --> PostMLPNorm["mlp_post_norm: RMSNorm(d_model)"]
    PostMLPNorm --> Drop2["resid_dropout"]
    Drop2 --> Add2
    Add2 --> Y["Output x_out (B, T, d_model)"]
```

### Sublayer Equations
* **Sandwich RMSNorm** (applied in `fp32` internally for numerical stability, then cast back to input dtype):
  $$x' = x + \mathrm{Drop}\!\Bigl(\mathrm{RMSNorm}_{\text{post}}\bigl(\mathrm{Attn}(\mathrm{RMSNorm}_{\text{pre}}(x))\bigr)\Bigr)$$
  $$y = x' + \mathrm{Drop}\!\Bigl(\mathrm{RMSNorm}_{\text{post}}\bigl(\mathrm{SwiGLU}(\mathrm{RMSNorm}_{\text{pre}}(x'))\bigr)\Bigr)$$
* **QK-Norm before RoPE:** Per-head `RMSNorm(d_head)` bounds query and key magnitudes before rotary encoding and scaled dot-product attention, preventing logit spikes under high Muon learning rates and deep loops.
* **ResV (Value Residual Learning):** Every layer after `prelude[0]` maintains a single scalar parameter `res_v_lambda` initialized to `0.0` (`sigmoid(0.0) = 0.5`):
  $$V_\ell \leftarrow (1 - \sigma(\lambda_\ell)) V_\ell + \sigma(\lambda_\ell) V_0$$
  Because `v0` is captured once in `prelude[0]`, **every loop iteration** of the Thinking Core retains direct access to early token identity.
* **SwiGLU FFN:**
  $$\mathrm{SwiGLU}(x) = \bigl(\mathrm{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\bigr) W_{\text{down}}$$

---

## 3. Input Injection Adapter & Truncated BPTT Flow

During training (`num_loops=None`), [`ReasonForge.sample_train_loops()`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L365-L372) draws an integer loop count `R` from a **LogNormal-Poisson** distribution centered around `default_loops` (`sigma = 0.25`, clamped to `[1, max_loops]`).

To keep activation memory and backward compute bounded regardless of how large `R` is sampled, [`ReasonForge.forward()`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L529-L545) applies **Truncated BPTT (T-BPTT)**: the recurrent state `s` is detached via `s = s.detach()` for all iterations `t < loops - tbptt_loops`, keeping only the final `k = tbptt_loops` loops in the backward graph.

```mermaid
flowchart LR
    subgraph PreGrad["Prelude (ALWAYS receives gradients)"]
        E["e = Prelude(x)"]
        V0["v0 (from prelude[0])"]
    end

    subgraph WarmLoops["Early Loops: t < R - k (detached state)"]
        direction LR
        S0["s_0 = e"] --> D1["s_0.detach()"]
        D1 --> C1["Core pass 0"]
        C1 --> D2["s_1.detach()"]
        D2 --> CDots["..."]
        CDots --> Dk["s_{R-k-1}.detach()"]
    end

    subgraph BpttLoops["Final k Loops: t >= R - k (full autograd)"]
        direction LR
        Ck1["Core pass R-k"] --> Ck2["Core pass R-k+1"]
        Ck2 --> CkLast["... Core pass R-1"]
    end

    Dk --> Ck1
    CkLast --> CodaGrad["Coda + LM Head + CE Loss"]

    E -. "input injection (gradient path alive!)" .-> Ck1
    E -. "input injection (gradient path alive!)" .-> Ck2
    E -. "input injection (gradient path alive!)" .-> CkLast
    V0 -. "value anchor (gradient path alive!)" .-> Ck1
    V0 -. "value anchor (gradient path alive!)" .-> CodaGrad
```

### Critical Gradient-Flow Property
* **Why Prelude never stops learning:** Even when `s` is detached before the final `k` loops, **both** the Prelude anchor `e` (injected through `self.adapter`) and the value anchor `v0` (mixed through `res_v_lambda`) enter every single loop iteration **without being detached**. Thus, every training step updates Prelude, Adapter, Core, Coda, and Embeddings simultaneously.
* **Adapter initialization (`[0.5 * I | 0.5 * I]`):** At step 0, `adapter([RMSNorm(s_{t-1}); e])` equals `0.5 * RMSNorm(s_{t-1}) + 0.5 * e`, guaranteeing well-conditioned identity-like residual propagation from the first forward pass.

---

## 4. Exact Per-Loop KV Cache Layout

[`KVCache`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L33-L70) stores cached key/value tensors partitioned into three arrays:
* `prelude`: list of length `n_prelude`
* `core`: 2D list of shape `[num_loops][n_core]`
* `coda`: list of length `n_coda`

```mermaid
sequenceDiagram
    participant Gen as generate(use_cache=True)
    participant Mod as ReasonForge.forward
    participant Cache as KVCache

    Note over Gen,Cache: Phase 1 — Prefill prompt (seq_len = P)
    Gen->>Mod: forward(prompt_ids, num_loops=R, use_cache=True)
    Mod->>Cache: Write prelude[0..L_P-1] K,V (len P)
    loop t = 0 .. R-1
        Mod->>Cache: Write core[t][0..L_C-1] K,V (len P)
    end
    Mod->>Cache: Write coda[0..L_O-1] K,V (len P)
    Mod-->>Gen: logits[:, -1, :] + cache

    Note over Gen,Cache: Phase 2 — Decode step (seq_len = 1, position_offset = P)
    Gen->>Mod: forward(next_tok, num_loops=R, past_key_values=cache)
    Mod->>Cache: Read & concat prelude[0..L_P-1] (len P+1)
    loop t = 0 .. R-1
        Mod->>Cache: Read & concat core[t][0..L_C-1] (len P+1)
    end
    Mod->>Cache: Read & concat coda[0..L_O-1] (len P+1)
    Mod-->>Gen: exact logits[:, -1, :] + updated cache
```

### Memory & Correctness Tradeoff
* **Exact mathematical equivalence:** Because each loop iteration `t` attends to the exact keys and values produced at loop index `t` for all preceding tokens, cached decoding matches uncached full-sequence forward passes to floating-point precision (`max_diff ≈ 1.56e-6` to `1.91e-6` in `fp32` smoke tests across `R=1, 2, 4`).
* **Memory footprint:** Cache size scales as `O((L_P + R * L_C + L_O) * n_kv_heads * d_head * T)`. Thanks to **GQA** (`3:1` to `5:1` ratio), KV cache memory remains small even at `R=4`–`8`. (A future optional shared-cache mode that keeps only the latest loop state reduces cache size to `O(L_P + L_C + L_O)` at the cost of approximate decoding.)

---

## 5. Dual-Axis Test-Time Compute (`ThinkingEngine`)

[`ThinkingEngine`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/thinking.py#L69-L390) exposes two orthogonal test-time compute knobs configured via [`ThinkingConfig`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/thinking.py#L29-L54):

* **Axis A — Latent Recurrent Depth (`forward_adaptive`, `generate_adaptive`):** Spends more serial depth *inside the hidden state* before emitting each token, optionally exiting early when predictions converge.
* **Axis B — Explicit Chain-of-Thought (`generate_with_budget`, `best_of_n`):** Spends more *emitted reasoning tokens* inside `<think>...</think><answer>...</answer>`, enforces s1-style thinking budgets, and scales parallel breadth with Best-of-N selection.

```mermaid
stateDiagram-v2
    [*] --> PromptEncoding

    state "Axis A: Per-Token Latent Loop (forward_adaptive)" as AxisA {
        [*] --> CoreStep
        CoreStep --> CheckMin: loops_used >= min_loops?
        CheckMin --> CoreStep: No
        CheckMin --> CheckStop: Yes
        CheckStop --> Halt: "halt_prob >= halt_threshold\nOR KL(p_t || p_{t-1}) < kl_threshold\nOR H(p_t) < entropy_threshold\nOR loops_used == max_loops"
        CheckStop --> CoreStep: Continue looping
        Halt --> [*]
    }

    PromptEncoding --> InThink: emit or ensure think_start token
    InThink --> AxisA: predict next token
    AxisA --> BudgetCheck: sampled tok_id

    state "Axis B: s1 Budget Forcing" as BudgetCheck {
        [*] --> CheckMax
        CheckMax --> ForceClose: "think_tokens >= max_think_tokens"
        CheckMax --> CheckEarly: below max
        CheckEarly --> InjectWait: "tok == think_end and think_tokens < min_think_tokens"
        CheckEarly --> EmitToken: normal token
    }

    InjectWait --> InThink: append wait_text
    ForceClose --> InAnswer: append think_end token
    EmitToken --> InAnswer: tok == think_end
    EmitToken --> InThink: still thinking
    InAnswer --> Done: tok == eos or max_new_tokens
    Done --> BestOfN: "repeat N times -> verifier_fn or majority vote"
    BestOfN --> [*]
```

### Halting Auxiliary Loss (Training)
When `use_adaptive_halt=True`, [`ReasonForge._compute_halt_aux_loss()`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L405-L418) applies a lightweight linear `halt_head` (`d_model -> 1`) to each core loop output `s_t`, producing `halt_logits` of shape `(B, T, R)`. It computes a KL-divergence regularization term against a uniform prior across the `R` steps, scaled by `halt_kl_weight / B` (default `0.01`), preventing the halting gate from collapsing to step 0 or step `R`.

---

## 6. Tensor Shape Walkthrough

Example for **`small`** preset (`B = 4`, `T = 2048`, `d = 768`, `h = 12`, `h_kv = 4`, `d_head = 64`, `d_ff = 2048`, `V = 32768`, `P/C/O = 4/8/4`, `R = 3`):

| Stage | Tensor | Shape | Notes |
|---|---|---|---|
| Input | `input_ids` | `(4, 2048)` | `torch.long` |
| Embedding | `x` | `(4, 2048, 768)` | Tied with `lm_head.weight` |
| Prelude `[0]` | `v0` | `(4, 4, 2048, 64)` | Saved value residual anchor |
| Prelude out | `e` | `(4, 2048, 768)` | Immutable anchor injected every loop |
| Adapter in | `cat([s_norm, e])` | `(4, 2048, 1536)` | `2 * d_model` |
| Adapter out | `h` | `(4, 2048, 768)` | Fed into `core[0]` |
| Attention `q` | `q` | `(4, 12, 2048, 64)` | Per-head RMSNorm + RoPE |
| Attention `k, v` | `k, v` | `(4, 4, 2048, 64)` | Expanded 3× for SDPA (`n_rep = 3`) |
| SwiGLU hidden | `silu(gate) * up` | `(4, 2048, 2048)` | `d_ff = 2048` |
| Halt logits | `halt_logits` | `(4, 2048, 3)` | Stacked across `R = 3` loops |
| Logits | `logits` | `(4, 2048, 32768)` | Soft-capped at `±30.0` |

---

## 7. Model Presets, Parameter Breakdown & 10-Hour GPU Budgets

All parameter counts below are verified directly against `ReasonForge(ReasonForgeConfig.from_preset(name)).count_parameters()` (see board report #8):

| Preset | Target Hardware | `d_model` | `P/C/O` | `h / h_kv` (`d_h`) | `d_ff` | `V` | `T_max` | Unique Params | Core Params | Eff. Params (`R=4`) | `L_eff` (`R=4`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tiny`** | CPU smoke test | 256 | `1/2/1` | `4/2` (64) | 768 | 4,096 | 512 | **4.33M** | 1.58M | 5.91M (`R=2`) | 6 (`R=2`) |
| **`small`** | 1×A100 / consumer | 768 | `4/8/4` | `12/4` (64) | 2,048 | 32,768 | 2,048 | **127.06M** | 50.36M | 278.13M | 40 |
| **`base`** | 1×H100 / 8×H100 | 1,280 | `4/8/4` | `20/4` (64) | 3,840 | 49,152 | 2,048 | **365.12M** | 149.46M | 813.51M | 40 |
| **`large`** | 8×H100 | 2,048 | `6/12/6` | `16/4` (128) | 5,632 | 49,152 | 4,096 | **1,191.39M** | 541.17M | 2,814.89M | 60 |

### Realistic 10-Hour BF16 Token Budgets (35%–50% MFU)

Using `FLOPs/tok = 2 * N_eff(R) + 4 * N_eff(min(R, k))` from [`estimate_flops_per_token()`](file:///home/antigravity/codergitme/reasonforge/src/reasonforge/model.py#L622-L639):

| Preset | `FLOPs/tok` (`R=1` / `R=3,k=2`) | 1×A100 80GB (312 TF) | 1×H100 80GB (989 TF) | 8×H100 80GB (7,912 TF) |
|---|---:|---:|---:|---:|
| **`small` (127M)** | `0.76 / 1.17 GF` | **3.4B – 7.4B** tokens | **10.7B – 23.4B** tokens | **85.6B – 186.8B** tokens |
| **`base` (365M)** | `2.19 / 3.39 GF` | **1.2B – 2.6B** tokens | **3.7B – 8.1B** tokens | **29.4B – 65.0B** tokens |
| **`large` (1.19B)** | `7.15 / 11.48 GF` | 0.3B – 0.8B tokens | 1.1B – 2.5B tokens | **8.7B – 19.9B** tokens |

*Note:* Lower bound of each range assumes `R=3, k=2` at 35% MFU; upper bound assumes `R=1` at 50% MFU. H100 FP8 training can roughly double these token counts.

---

## 8. Initialization, Regularization & Numerics

* **Standard linear & embedding init:** Normal distribution $\mathcal{N}(0, 0.02^2)$. Biases (present only in `halt_head`) initialized to `0.0`.
* **Residual output scaling:** `attn.o_proj.weight` and `mlp.w_down.weight` scaled by $1 / \sqrt{2 \cdot L_{\text{unique}}}$ (`n_unique_layers = n_prelude + n_core + n_coda`) to keep initial residual-stream variance constant with depth.
* **Adapter init:** Exact `[0.5 * I | 0.5 * I]` block matrix (no randomness).
* **RMSNorm precision:** Always upcast to `fp32` inside `RMSNorm.forward()` and `_functional_rms_norm()` to prevent underflow/overflow in `bf16` / `fp16`.
* **Final-logit soft-capping:** `30.0 * tanh(logits / 30.0)` prevents exploding cross-entropy gradients and stabilizes GRPO policy ratios.
* **RoPE buffers:** Registered with `persistent=False` so saved checkpoints do not bloat with recomputable sin/cos tables.
* **Activation checkpointing:** Supported via `model.gradient_checkpointing = True` during uncached training (`cache is None`).
