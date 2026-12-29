"""ReasonForge model: Prelude -> Recurrent Thinking Core -> Coda Transformer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from reasonforge.config import ReasonForgeConfig


@dataclass
class ReasonForgeOutput:
    """Output container returned by ReasonForge.forward()."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    lm_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    num_loops: int = 1
    halt_probs: torch.Tensor | None = None
    past_key_values: KVCache | None = None

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


class KVCache:
    """Exact KV cache storing Prelude, per-loop Core, and Coda key/value tensors.

    Storing Core K/V per loop index guarantees that cached autoregressive decoding
    produces logits mathematically equivalent to uncached full-sequence forward passes.
    """

    def __init__(self, n_prelude: int, n_core: int, n_coda: int, num_loops: int) -> None:
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.num_loops = num_loops
        self.prelude: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_prelude
        self.core: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [
            [None] * n_core for _ in range(num_loops)
        ]
        self.coda: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_coda

    @property
    def seq_len(self) -> int:
        if self.n_prelude > 0 and self.prelude[0] is not None:
            return int(self.prelude[0][0].shape[2])
        if self.num_loops > 0 and self.n_core > 0 and self.core[0][0] is not None:
            return int(self.core[0][0][0].shape[2])
        if self.n_coda > 0 and self.coda[0] is not None:
            return int(self.coda[0][0].shape[2])
        return 0

    def ensure_loops(self, num_loops: int) -> None:
        while len(self.core) < num_loops:
            self.core.append([None] * self.n_core)
        self.num_loops = max(self.num_loops, num_loops)

    def reset(self) -> None:
        self.prelude = [None] * self.n_prelude
        self.core = [[None] * self.n_core for _ in range(self.num_loops)]
        self.coda = [None] * self.n_coda


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def _functional_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm used for input injection normalization."""
    orig_dtype = x.dtype
    x_fp32 = x.float()
    return (x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)).to(orig_dtype)


def precompute_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float = 50000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Positional Embeddings (RoPE)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (max_seq_len, head_dim)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors of shape (B, H, T, D)."""
    cos_b = cos.unsqueeze(0).unsqueeze(0).to(q.dtype)
    sin_b = sin.unsqueeze(0).unsqueeze(0).to(q.dtype)
    q_rot = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_rot = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_rot, k_rot


class Attention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, ResV value residual, and SDPA."""

    def __init__(self, config: ReasonForgeConfig, is_first_layer: bool = False) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout
        self.is_first_layer = is_first_layer

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(config.d_model, q_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # ResV value residual gate: sigmoid(0.0) == 0.5 at init, bounded in (0, 1).
        if config.use_value_residual and not is_first_layer:
            self.res_v_lambda: nn.Parameter | None = nn.Parameter(torch.zeros(()))
        else:
            self.res_v_lambda = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = x.shape

        q = self.q_proj(x).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # QK-Norm before RoPE for stable attention logits across deep loops.
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_rope(q, k, cos, sin)

        # Value Residual Learning (ResFormer): anchor layer 0 captures v0; later layers mix it in.
        captured_v0 = v0
        if self.is_first_layer:
            captured_v0 = v
        elif self.res_v_lambda is not None and v0 is not None:
            lam = torch.sigmoid(self.res_v_lambda).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0.to(v.dtype)

        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.shape[2]
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_kv = (k, v)
        kv_len = k.shape[2]

        # Build SDPA mask only when needed so unmasked prefill uses the fast causal kernel.
        attn_bias: torch.Tensor | None = None
        is_causal = False
        if attention_mask is not None:
            # Accept bool mask (True = attend) or additive float mask, or 2D (B, kv_len) pad mask.
            if attention_mask.dim() == 2:
                # Pad mask: 1 = keep, 0 = mask out.
                pad_mask = attention_mask[:, -kv_len:].to(torch.bool).unsqueeze(1).unsqueeze(2)
                q_pos = torch.arange(past_len, past_len + q_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(kv_len, device=x.device).unsqueeze(0)
                causal = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                attn_bias = causal & pad_mask
            elif attention_mask.dtype == torch.bool:
                attn_bias = attention_mask
            else:
                attn_bias = attention_mask.to(q.dtype)
        elif past_len == 0:
            is_causal = True
        elif q_len > 1:
            q_pos = torch.arange(past_len, past_len + q_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=x.device).unsqueeze(0)
            attn_bias = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        else:
            # Single-token decode attends to all past + current KV tokens.
            is_causal = False

        dropout_p = self.dropout if self.training else 0.0
        if self.n_rep > 1:
            k_sdpa = k.repeat_interleave(self.n_rep, dim=1)
            v_sdpa = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_sdpa = k
            v_sdpa = v

        out = F.scaled_dot_product_attention(
            q,
            k_sdpa,
            v_sdpa,
            attn_mask=attn_bias,
            dropout_p=dropout_p,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.n_heads * self.head_dim)
        return self.o_proj(out), captured_v0, new_kv


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, config: ReasonForgeConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Pre+Post Sandwich RMSNorm Transformer block (Attention + SwiGLU)."""

    def __init__(self, config: ReasonForgeConfig, is_first_layer: bool = False) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = Attention(config, is_first_layer=is_first_layer)
        self.attn_post_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config)
        self.mlp_post_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.resid_dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, captured_v0, new_kv = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            v0=v0,
            attention_mask=attention_mask,
            past_kv=past_kv,
        )
        x = x + self.resid_dropout(self.attn_post_norm(attn_out))
        mlp_out = self.mlp(self.mlp_norm(x))
        x = x + self.resid_dropout(self.mlp_post_norm(mlp_out))
        return x, captured_v0, new_kv


class ReasonForge(nn.Module):
    """Prelude -> weight-tied Recurrent Thinking Core -> Coda Transformer."""

    def __init__(self, config: ReasonForgeConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.prelude = nn.ModuleList(
            [TransformerBlock(config, is_first_layer=(i == 0)) for i in range(config.n_prelude)]
        )
        self.adapter = nn.Linear(2 * config.d_model, config.d_model, bias=False)
        self.core = nn.ModuleList(
            [TransformerBlock(config, is_first_layer=False) for _ in range(config.n_core)]
        )
        self.coda = nn.ModuleList(
            [TransformerBlock(config, is_first_layer=False) for _ in range(config.n_coda)]
        )
        self.final_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.halt_head: nn.Linear | None = (
            nn.Linear(config.d_model, 1, bias=True) if config.use_adaptive_halt else None
        )

        # Register RoPE tables as non-persistent buffers so checkpoints stay compact.
        cos, sin = precompute_rope_cache(config.max_seq_len, config.head_dim, theta=config.rope_theta)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

        self._init_weights()
        if config.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self) -> None:
        std = 0.02
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

        # Initialize input-injection adapter as a clean 50/50 residual blend [0.5*I | 0.5*I]
        # so early training flows gradients smoothly through both s_{t-1} and prelude anchor e.
        d = self.config.d_model
        with torch.no_grad():
            self.adapter.weight.zero_()
            eye = torch.eye(d, dtype=self.adapter.weight.dtype)
            self.adapter.weight[:, :d].copy_(0.5 * eye)
            self.adapter.weight[:, d:].copy_(0.5 * eye)

        # Slight depth-scaled init on residual output projections.
        depth_scale = 1.0 / math.sqrt(2.0 * max(1, self.config.n_unique_layers))
        for block in (*self.prelude, *self.core, *self.coda):
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std * depth_scale)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=std * depth_scale)

    def _get_rope(
        self, seq_len: int, position_offset: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = position_offset + seq_len
        if needed > self._rope_cos.shape[0]:
            cos, sin = precompute_rope_cache(
                needed, self.config.head_dim, theta=self.config.rope_theta, device=device
            )
            self._rope_cos = cos
            self._rope_sin = sin
        return (
            self._rope_cos[position_offset:needed].to(device),
            self._rope_sin[position_offset:needed].to(device),
        )

    def sample_train_loops(self, device: torch.device | None = None) -> int:
        """Sample recurrent depth R ~ LogNormal-Poisson centered around default_loops."""
        mean_r = float(self.config.default_loops)
        sigma = 0.25
        mu = math.log(max(mean_r, 1.0)) - 0.5 * sigma * sigma
        rate = float(torch.exp(torch.normal(mu, sigma, size=())).item())
        sampled = int(torch.poisson(torch.tensor(max(rate, 0.5))).item())
        return max(1, min(self.config.max_loops, sampled))

    def _run_block(
        self,
        block: TransformerBlock,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        v0: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None,
        use_ckpt: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        if use_ckpt:
            def _fn(h: torch.Tensor, v_anchor: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
                out, cap, _ = block(h, cos=cos, sin=sin, v0=v_anchor, attention_mask=attention_mask, past_kv=None)
                return out, cap

            out, cap = grad_checkpoint(_fn, x, v0, use_reentrant=False)
            return out, cap, (x, x)
        return block(x, cos=cos, sin=sin, v0=v0, attention_mask=attention_mask, past_kv=past_kv)

    def _inject(self, s: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        s_norm = _functional_rms_norm(s, eps=self.config.rms_norm_eps)
        return self.adapter(torch.cat([s_norm, e], dim=-1))

    def _project_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(self.final_norm(h))
        softcap = self.config.logit_softcap
        if softcap and softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)
        return logits

    def _compute_halt_aux_loss(self, halt_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert per-loop halt logits (B, T, R) into probabilities and KL/ponder aux loss."""
        halt_probs = torch.sigmoid(halt_logits)
        weight = self.config.halt_kl_weight
        if weight <= 0 or halt_logits.shape[-1] <= 1:
            return halt_probs, halt_logits.new_zeros(())

        # Geometric/uniform soft prior encouraging moderate, well-calibrated halting.
        r_steps = halt_logits.shape[-1]
        log_q = F.log_softmax(halt_logits.float(), dim=-1)
        prior = torch.full((r_steps,), 1.0 / r_steps, device=halt_logits.device, dtype=torch.float32)
        kl = F.kl_div(log_q, prior.expand_as(log_q), reduction="batchmean")
        aux_loss = (kl / max(1, halt_logits.shape[0])) * weight
        return halt_probs, aux_loss.to(halt_logits.dtype)

    def forward_prelude(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Run embeddings and Prelude blocks, returning (e, v0, cos, sin)."""
        _, seq_len = input_ids.shape
        position_offset = cache.seq_len if cache is not None else 0
        cos, sin = self._get_rope(seq_len, position_offset, input_ids.device)
        x = self.embed_tokens(input_ids)
        v0: torch.Tensor | None = None
        use_ckpt = self.training and self.gradient_checkpointing and cache is None

        for idx, block in enumerate(self.prelude):
            past_kv = cache.prelude[idx] if cache is not None else None
            x, cap_v0, new_kv = self._run_block(
                block, x, cos, sin, v0, attention_mask, past_kv, use_ckpt=use_ckpt
            )
            if idx == 0:
                v0 = cap_v0
            if cache is not None:
                cache.prelude[idx] = new_kv
        return x, v0, cos, sin

    def forward_core_step(
        self,
        s: torch.Tensor,
        e: torch.Tensor,
        v0: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int,
        attention_mask: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Execute a single pass of the weight-tied Thinking Core."""
        h = self._inject(s, e)
        use_ckpt = self.training and self.gradient_checkpointing and cache is None
        for idx, block in enumerate(self.core):
            past_kv = cache.core[loop_idx][idx] if cache is not None else None
            h, _, new_kv = self._run_block(
                block, h, cos, sin, v0, attention_mask, past_kv, use_ckpt=use_ckpt
            )
            if cache is not None:
                cache.core[loop_idx][idx] = new_kv
        return h

    def forward_coda(
        self,
        s: torch.Tensor,
        v0: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: KVCache | None = None,
    ) -> torch.Tensor:
        """Run Coda blocks and project to vocabulary logits."""
        h = s
        use_ckpt = self.training and self.gradient_checkpointing and cache is None
        for idx, block in enumerate(self.coda):
            past_kv = cache.coda[idx] if cache is not None else None
            h, _, new_kv = self._run_block(
                block, h, cos, sin, v0, attention_mask, past_kv, use_ckpt=use_ckpt
            )
            if cache is not None:
                cache.coda[idx] = new_kv
        return self._project_logits(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        tbptt_loops: int | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
    ) -> ReasonForgeOutput | tuple[Any, ...]:
        if num_loops is None:
            if past_key_values is not None:
                loops = past_key_values.num_loops
            elif self.training:
                loops = self.sample_train_loops(input_ids.device)
            else:
                loops = self.config.default_loops
        else:
            loops = int(num_loops)

        if loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {loops}")

        k_bptt = self.config.tbptt_loops if tbptt_loops is None else int(tbptt_loops)

        cache: KVCache | None = None
        if use_cache:
            if past_key_values is None:
                cache = KVCache(
                    self.config.n_prelude, self.config.n_core, self.config.n_coda, loops
                )
            else:
                cache = past_key_values
                cache.ensure_loops(loops)

        e, v0, cos, sin = self.forward_prelude(input_ids, attention_mask=attention_mask, cache=cache)

        s = e
        halt_logits_list: list[torch.Tensor] = []
        for t in range(loops):
            # Truncated BPTT: detach recurrent state before the final k_bptt loops.
            # Prelude anchor `e` and value anchor `v0` remain attached so Prelude always trains.
            if self.training and k_bptt > 0 and t < loops - k_bptt:
                s = s.detach()
            s = self.forward_core_step(
                s,
                e,
                v0,
                cos,
                sin,
                loop_idx=t,
                attention_mask=attention_mask,
                cache=cache,
            )
            if self.halt_head is not None:
                halt_logits_list.append(self.halt_head(s).squeeze(-1))

        halt_probs: torch.Tensor | None = None
        aux_loss: torch.Tensor | None = None
        if halt_logits_list:
            halt_logits = torch.stack(halt_logits_list, dim=-1)  # (B, T, R)
            halt_probs, aux_loss = self._compute_halt_aux_loss(halt_logits)

        logits = self.forward_coda(s, v0, cos, sin, attention_mask=attention_mask, cache=cache)

        lm_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            total_loss = lm_loss + aux_loss if aux_loss is not None else lm_loss

        output = ReasonForgeOutput(
            logits=logits,
            loss=total_loss,
            lm_loss=lm_loss,
            aux_loss=aux_loss,
            num_loops=loops,
            halt_probs=halt_probs,
            past_key_values=cache,
        )
        if return_dict:
            return output
        return (
            output.logits,
            output.loss,
            output.lm_loss,
            output.aux_loss,
            output.num_loops,
            output.halt_probs,
            output.past_key_values,
        )

    def count_parameters(self, num_loops: int | None = None) -> dict[str, int]:
        """Return parameter breakdown matching unique vs. effective (loop-unrolled) counts."""
        loops = self.config.default_loops if num_loops is None else int(num_loops)

        def _sum_unique(mod: nn.Module) -> int:
            seen: set[int] = set()
            total = 0
            for p in mod.parameters():
                if id(p) not in seen:
                    seen.add(id(p))
                    total += p.numel()
            return total

        unique_params = _sum_unique(self)
        embedding_params = self.embed_tokens.weight.numel()
        prelude_params = _sum_unique(self.prelude)
        core_params = _sum_unique(self.core)
        coda_params = _sum_unique(self.coda)
        adapter_params = _sum_unique(self.adapter)

        effective_params = unique_params + max(0, loops - 1) * core_params
        non_embedding_params = unique_params - embedding_params

        return {
            "unique_params": unique_params,
            "effective_params": effective_params,
            "non_embedding_params": non_embedding_params,
            "prelude_params": prelude_params,
            "core_params": core_params,
            "coda_params": coda_params,
            "embedding_params": embedding_params,
            "adapter_params": adapter_params,
        }

    def estimate_flops_per_token(
        self,
        num_loops: int | None = None,
        tbptt_loops: int | None = None,
    ) -> int:
        """Estimate FLOPs per token for forward+backward training.

        Without T-BPTT: 6 * N_eff(R).
        With T-BPTT (k backward loops): 2 * N_eff(R) + 4 * N_eff(min(R, k)).
        """
        loops = self.config.default_loops if num_loops is None else int(num_loops)
        n_eff_r = self.count_parameters(num_loops=loops)["effective_params"]
        if tbptt_loops is None:
            return 6 * n_eff_r
        k = max(1, min(loops, int(tbptt_loops)))
        n_eff_k = self.count_parameters(num_loops=k)["effective_params"]
        return 2 * n_eff_r + 4 * n_eff_k

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
    ) -> torch.Tensor:
        if temperature <= 0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        scaled = logits / temperature
        if top_k > 0:
            k = min(top_k, scaled.size(-1))
            threshold = torch.topk(scaled, k, dim=-1).values[..., -1:]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
            probs = F.softmax(sorted_logits, dim=-1)
            cumprobs = torch.cumsum(probs, dim=-1)
            remove = cumprobs > top_p
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            scaled = torch.zeros_like(scaled).scatter(-1, sorted_indices, sorted_logits)
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        num_loops: int | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressive text generation with optional exact KV cache."""
        was_training = self.training
        self.eval()
        try:
            loops = self.config.default_loops if num_loops is None else int(num_loops)
            eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
            seq = input_ids.clone()
            bsz = seq.size(0)
            finished = torch.zeros(bsz, dtype=torch.bool, device=seq.device)

            if use_cache:
                out = self.forward(seq, num_loops=loops, use_cache=True)
                cache = out.past_key_values
                next_logits = out.logits[:, -1, :]
            else:
                cache = None
                next_logits = self.forward(seq, num_loops=loops, use_cache=False).logits[:, -1, :]

            for step in range(max_new_tokens):
                next_tok = self._sample_next_token(
                    next_logits, temperature=temperature, top_p=top_p, top_k=top_k
                )
                if eos_id is not None:
                    next_tok = torch.where(
                        finished.unsqueeze(1),
                        torch.full_like(next_tok, self.config.pad_token_id),
                        next_tok,
                    )
                seq = torch.cat([seq, next_tok], dim=1)
                if eos_id is not None:
                    finished = finished | (next_tok.squeeze(1) == eos_id)
                    if bool(finished.all()):
                        break
                if step + 1 < max_new_tokens:
                    if use_cache:
                        out = self.forward(
                            next_tok,
                            num_loops=loops,
                            past_key_values=cache,
                            use_cache=True,
                        )
                        cache = out.past_key_values
                        next_logits = out.logits[:, -1, :]
                    else:
                        next_logits = self.forward(
                            seq, num_loops=loops, use_cache=False
                        ).logits[:, -1, :]
            return seq
        finally:
            if was_training:
                self.train()
