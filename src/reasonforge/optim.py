"""Optimizers and learning rate schedules for ReasonForge.

Implements:
- ``zeropower_via_newtonschulz5``: 5-step quintic Newton-Schulz orthogonalization.
- ``Muon``: MomentUm Orthogonalized by Newton-Schulz for 2D hidden matrices.
- ``MuonAdamW`` / ``build_optimizer``: Hybrid optimizer routing 2D hidden weight
  matrices to Muon and embeddings, LM head, norms, 1D params, scalar gates, and
  halting heads to AdamW (with tied-weight deduplication).
- ``WSDScheduler``: Warmup-Stable-Decay learning rate schedule with linear warmup,
  flat stable plateau, and configurable cosine/sqrt/linear cooldown decay.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the orthogonal polar factor of a 2D matrix ``G``.

    Uses the quintic Newton-Schulz iteration from Keller Jordan's modded-nanogpt:
        X_{k+1} = a X_k + (b A_k + c A_k^2) X_k,  A_k = X_k X_k^T
    with tuned coefficients (a=3.4445, b=-4.7750, c=2.0315) that converge in 5
    steps in low precision while keeping singular values well-conditioned.
    """
    if G.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(G.shape)}")

    a, b, c = (3.4445, -4.7750, 2.0315)
    # Use bfloat16 on CUDA for Tensor Core throughput; float32 on CPU for accuracy/speed.
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype=work_dtype)

    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.mT

    # Ensure spectral norm is at most 1 via Frobenius norm upper bound.
    norm = X.norm()
    if norm == 0:
        return torch.zeros_like(G)
    X = X / (norm + eps)

    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.mT
    return X.to(dtype=G.dtype)


class Muon(torch.optim.Optimizer):
    """Muon optimizer (MomentUm Orthogonalized by Newton-Schulz).

    Intended strictly for 2D hidden linear weight matrices. Uses Nesterov momentum
    followed by 5-step quintic Newton-Schulz orthogonalization and aspect-ratio
    LR scaling ``max(1, rows / cols) ** 0.5``.
    """

    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        eps: float = 1e-7,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps}")

        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            eps = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)

                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1.0 - momentum)
                update = grad.lerp(buf, momentum) if nesterov else buf

                if update.ndim == 2:
                    update = zeropower_via_newtonschulz5(update, steps=ns_steps, eps=eps)
                    # Shape-scaled LR preserves RMS update scale across wide/tall matrices.
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                else:
                    # Graceful fallback if a user passes a non-2D tensor directly to Muon.
                    update = update / (update.norm() + eps)
                    scale = 1.0

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                p.add_(update, alpha=-lr * scale)

        return loss


def _is_adamw_only_name(name: str) -> bool:
    """Return True if a parameter name should always be routed to AdamW."""
    low = name.lower()
    adamw_keywords = (
        "embed",
        "wte",
        "wpe",
        "tok_emb",
        "lm_head",
        "norm",
        "bias",
        "res_v",
        "value_res",
        "lambda",
        "gate_scalar",
        "halt",
    )
    return any(k in low for k in adamw_keywords)


def split_muon_adamw_params(
    model: nn.Module,
) -> Tuple[List[nn.Parameter], List[nn.Parameter], Dict[str, int]]:
    """Split unique model parameters into Muon (2D hidden) vs AdamW groups.

    Deduplicates tied parameters (e.g., ``embed_tokens.weight`` tied with
    ``lm_head.weight``) by tensor identity and guarantees embeddings, LM head,
    normalization weights, 1D vectors, scalar gates, and halting heads go to AdamW.
    """
    embedding_ids = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                embedding_ids.add(id(p))

    seen_ids = set()
    muon_params: List[nn.Parameter] = []
    adamw_params: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        if param.ndim == 2 and pid not in embedding_ids and not _is_adamw_only_name(name):
            muon_params.append(param)
        else:
            adamw_params.append(param)

    stats = {
        "muon_params": sum(p.numel() for p in muon_params),
        "adamw_params": sum(p.numel() for p in adamw_params),
        "muon_tensors": len(muon_params),
        "adamw_tensors": len(adamw_params),
    }
    return muon_params, adamw_params, stats


class MuonAdamW:
    """Combined Muon + AdamW optimizer with a unified PyTorch-style interface."""

    def __init__(
        self,
        muon: Optional[Muon],
        adamw: Optional[torch.optim.AdamW],
        routing_stats: Optional[Dict[str, int]] = None,
    ) -> None:
        self.muon = muon
        self.adamw = adamw
        self.routing_stats = routing_stats or {}
        self._optimizers: List[torch.optim.Optimizer] = []
        if self.muon is not None:
            self._optimizers.append(self.muon)
        if self.adamw is not None:
            self._optimizers.append(self.adamw)

        # Store base LRs so WSDScheduler can scale each optimizer cleanly.
        for opt in self._optimizers:
            for group in opt.param_groups:
                group.setdefault("initial_lr", group["lr"])

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        for opt in self._optimizers:
            groups.extend(opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self._optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for opt in self._optimizers:
            opt.step()
        return loss

    def state_dict(self) -> Dict[str, Any]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
            "routing_stats": dict(self.routing_stats),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if self.muon is not None and state_dict.get("muon") is not None:
            self.muon.load_state_dict(state_dict["muon"])
        if self.adamw is not None and state_dict.get("adamw") is not None:
            self.adamw.load_state_dict(state_dict["adamw"])
        if "routing_stats" in state_dict:
            self.routing_stats = dict(state_dict["routing_stats"])

    def get_lrs(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self.muon is not None and self.muon.param_groups:
            out["muon"] = float(self.muon.param_groups[0]["lr"])
        if self.adamw is not None and self.adamw.param_groups:
            out["adamw"] = float(self.adamw.param_groups[0]["lr"])
        return out


def build_optimizer(
    model: nn.Module,
    lr_muon: float = 0.02,
    lr_adamw: float = 3e-3,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    momentum: float = 0.95,
    ns_steps: int = 5,
    use_muon: bool = True,
    adamw_weight_decay: Optional[float] = None,
    fused: Optional[bool] = None,
) -> MuonAdamW:
    """Build the hybrid Muon + AdamW optimizer for a ReasonForge model.

    If ``use_muon=False`` or ``lr_muon <= 0``, all trainable parameters are
    placed in AdamW (useful for Stage-2 SFT, Stage-3 GRPO, or ablation runs).
    """
    if adamw_weight_decay is None:
        adamw_weight_decay = weight_decay

    if use_muon and lr_muon > 0.0:
        muon_params, adamw_params, stats = split_muon_adamw_params(model)
    else:
        seen = set()
        adamw_params = []
        for p in model.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                adamw_params.append(p)
        muon_params = []
        stats = {
            "muon_params": 0,
            "adamw_params": sum(p.numel() for p in adamw_params),
            "muon_tensors": 0,
            "adamw_tensors": len(adamw_params),
        }

    muon_opt: Optional[Muon] = None
    if muon_params:
        muon_opt = Muon(
            muon_params,
            lr=lr_muon,
            momentum=momentum,
            nesterov=True,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )

    adamw_opt: Optional[torch.optim.AdamW] = None
    if adamw_params:
        # Split AdamW into decayed (>=2D) and non-decayed (1D norms/scalars/biases).
        decay_group = [p for p in adamw_params if p.ndim >= 2]
        no_decay_group = [p for p in adamw_params if p.ndim < 2]
        groups: List[Dict[str, Any]] = []
        if decay_group:
            groups.append({"params": decay_group, "weight_decay": adamw_weight_decay})
        if no_decay_group:
            groups.append({"params": no_decay_group, "weight_decay": 0.0})

        kwargs: Dict[str, Any] = dict(lr=lr_adamw, betas=betas, eps=eps)
        if fused is not None:
            kwargs["fused"] = fused
        elif adamw_params[0].is_cuda:
            kwargs["fused"] = True
        adamw_opt = torch.optim.AdamW(groups, **kwargs)

    logger.info(
        "Optimizer routing: Muon=%d params (%d tensors, lr=%.2e) | AdamW=%d params (%d tensors, lr=%.2e)",
        stats["muon_params"],
        stats["muon_tensors"],
        lr_muon if muon_opt else 0.0,
        stats["adamw_params"],
        stats["adamw_tensors"],
        lr_adamw if adamw_opt else 0.0,
    )
    return MuonAdamW(muon=muon_opt, adamw=adamw_opt, routing_stats=stats)


class WSDScheduler:
    """Warmup-Stable-Decay (WSD) learning rate scheduler (MiniCPM / Hu et al. 2024).

    Phases:
    1. Warmup: linear ramp from ``0`` (or ``warmup_start_ratio``) to ``1.0`` over ``warmup_steps``.
    2. Stable: constant ``1.0`` until ``total_steps - decay_steps``.
    3. Decay: smooth cooldown from ``1.0`` to ``min_lr_ratio`` using ``cosine``, ``sqrt``, or ``linear``.
    """

    def __init__(
        self,
        optimizer: MuonAdamW | torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: Optional[int] = None,
        decay_steps: Optional[int] = None,
        warmup_ratio: float = 0.03,
        decay_ratio: float = 0.15,
        min_lr_ratio: float = 0.1,
        decay_type: str = "cosine",
        last_step: int = -1,
    ) -> None:
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        if decay_type not in ("cosine", "sqrt", "linear"):
            raise ValueError(f"Unsupported decay_type: {decay_type!r}. Use 'cosine', 'sqrt', or 'linear'.")

        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = (
            int(warmup_steps)
            if warmup_steps is not None
            else max(1, int(round(total_steps * warmup_ratio)))
            if warmup_ratio > 0
            else 0
        )
        self.decay_steps = (
            int(decay_steps)
            if decay_steps is not None
            else max(1, int(round(total_steps * decay_ratio)))
            if decay_ratio > 0
            else 0
        )
        # Clamp so warmup + decay never exceed total_steps.
        if self.warmup_steps + self.decay_steps > self.total_steps:
            overflow = self.warmup_steps + self.decay_steps - self.total_steps
            self.decay_steps = max(0, self.decay_steps - overflow)
            if self.warmup_steps > self.total_steps:
                self.warmup_steps = self.total_steps

        self.stable_end = self.total_steps - self.decay_steps
        self.min_lr_ratio = float(min_lr_ratio)
        self.decay_type = decay_type

        self.base_lrs: List[float] = []
        for group in self.optimizer.param_groups:
            base = float(group.setdefault("initial_lr", group["lr"]))
            self.base_lrs.append(base)

        self.current_step = int(last_step)
        self._last_scale = 1.0
        self._last_lrs: List[float] = list(self.base_lrs)

        # Initialize LRs for step 0 if starting fresh.
        if last_step < 0:
            self._apply_step(0)
        else:
            self._apply_step(last_step)

    def get_lr_scale(self, step: int) -> float:
        """Compute the multiplicative LR factor for a given step index."""
        if step < 0:
            return 0.0
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        if step < self.stable_end or self.decay_steps == 0:
            return 1.0

        progress = min(1.0, float(step - self.stable_end) / float(max(1, self.decay_steps)))
        if self.decay_type == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        elif self.decay_type == "sqrt":
            decay = max(0.0, 1.0 - math.sqrt(progress))
        else:  # linear
            decay = 1.0 - progress

        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * decay

    def _apply_step(self, step: int) -> None:
        scale = self.get_lr_scale(step)
        self._last_scale = scale
        self._last_lrs = []
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            lr = base_lr * scale
            group["lr"] = lr
            self._last_lrs.append(lr)

    def step(self, step: Optional[int] = None) -> float:
        """Advance scheduler by one step (or jump to ``step``) and return scale."""
        if step is None:
            self.current_step += 1
        else:
            self.current_step = int(step)
        self._apply_step(self.current_step)
        return self._last_scale

    def get_last_lr(self) -> List[float]:
        return list(self._last_lrs)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "current_step": self.current_step,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "decay_steps": self.decay_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "decay_type": self.decay_type,
            "base_lrs": list(self.base_lrs),
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.current_step = int(state_dict["current_step"])
        self.total_steps = int(state_dict.get("total_steps", self.total_steps))
        self.warmup_steps = int(state_dict.get("warmup_steps", self.warmup_steps))
        self.decay_steps = int(state_dict.get("decay_steps", self.decay_steps))
        self.stable_end = self.total_steps - self.decay_steps
        self.min_lr_ratio = float(state_dict.get("min_lr_ratio", self.min_lr_ratio))
        self.decay_type = str(state_dict.get("decay_type", self.decay_type))
        if "base_lrs" in state_dict and len(state_dict["base_lrs"]) == len(self.base_lrs):
            self.base_lrs = list(state_dict["base_lrs"])
        self._apply_step(self.current_step)
