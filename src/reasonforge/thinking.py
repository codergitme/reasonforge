"""Dual-axis test-time compute engine for ReasonForge.

Axis A (Latent Recurrent Depth):
    Scales serial depth via the weight-tied Thinking Core, with optional adaptive
    early exit using draft-distribution KL divergence, entropy, or the learned
    halting gate.

Axis B (Explicit Chain-of-Thought):
    Explicit <think>...</think><answer>...</answer> generation, s1-style budget
    forcing (min_think_tokens suppression + "Wait" continuation, max_think_tokens
    forced close), and Best-of-N sampling with custom verifier or self-consistency
    majority vote.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from reasonforge.model import ReasonForge


@dataclass
class ThinkingConfig:
    """Controls for Axis A (latent loops) and Axis B (explicit CoT / Best-of-N)."""

    # Axis A: latent recurrent depth
    num_loops: int | None = None
    adaptive_halt: bool = False
    min_loops: int = 1
    max_loops: int = 16
    kl_threshold: float = 5e-4
    entropy_threshold: float = 0.0
    halt_threshold: float = 0.9

    # Axis B: explicit <think>...</think> + s1 budget forcing
    max_new_tokens: int = 128
    min_think_tokens: int = 0
    max_think_tokens: int | None = None
    wait_text: str = "\nWait, let me double-check that.\n"
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 0
    use_cache: bool = True

    # Best-of-N
    num_samples: int = 1


@dataclass
class BestOfNResult:
    """Output returned by ThinkingEngine.best_of_n()."""

    best_text: str
    best_score: float
    best_index: int
    candidates: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    answers: list[str | None] = field(default_factory=list)
    avg_loops: float = 0.0


class ThinkingEngine:
    """Orchestrates Axis A (latent loops) and Axis B (explicit CoT) inference."""

    def __init__(self, model: ReasonForge, tokenizer: Any | None = None) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = model.config

    # ------------------------------------------------------------------
    # Text parsing helpers
    # ------------------------------------------------------------------
    def extract_thinking(self, text: str) -> str | None:
        start = re.escape(self.cfg.think_start_token)
        end = re.escape(self.cfg.think_end_token)
        m = re.search(rf"{start}(.*?){end}", text, flags=re.DOTALL)
        return m.group(1).strip() if m else None

    def extract_answer(self, text: str) -> str | None:
        a_start = re.escape(self.cfg.answer_start_token)
        a_end = re.escape(self.cfg.answer_end_token)
        m = re.search(rf"{a_start}(.*?){a_end}", text, flags=re.DOTALL)
        if m:
            return m.group(1).strip()
        t_end = re.escape(self.cfg.think_end_token)
        if self.cfg.think_end_token in text:
            after = re.split(t_end, text, maxsplit=1)[-1].strip()
            return after or None
        return text.strip() or None

    def _encode(self, text: str, device: torch.device) -> torch.Tensor:
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required for text-based ThinkingEngine methods.")
        ids = self.tokenizer.encode(text)
        return torch.tensor([ids], dtype=torch.long, device=device)

    def _decode(self, token_ids: list[int]) -> str:
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required for text-based ThinkingEngine methods.")
        return str(self.tokenizer.decode(token_ids))

    def _encode_special_or_text(self, text: str) -> list[int]:
        if self.tokenizer is None:
            return []
        return list(self.tokenizer.encode(text))

    # ------------------------------------------------------------------
    # Axis A: Adaptive latent recurrent depth
    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward_adaptive(
        self,
        input_ids: torch.Tensor,
        min_loops: int = 1,
        max_loops: int | None = None,
        kl_threshold: float = 5e-4,
        entropy_threshold: float = 0.0,
        halt_threshold: float = 0.9,
    ) -> tuple[torch.Tensor, int]:
        """Run Prelude -> Core loop with early exit -> Coda for the current input.

        Exits after `min_loops` when any enabled stopping criterion fires on the
        last token:
          - KL(p_t || p_{t-1}) < kl_threshold
          - H(p_t) < entropy_threshold (when > 0)
          - sigmoid(halt_head(s_t)) >= halt_threshold (when halt_head exists)
        """
        was_training = self.model.training
        self.model.eval()
        try:
            r_max = self.cfg.max_loops if max_loops is None else int(max_loops)
            r_min = max(1, min(int(min_loops), r_max))

            e, v0, cos, sin = self.model.forward_prelude(input_ids)
            s = e
            prev_log_probs: torch.Tensor | None = None
            logits: torch.Tensor | None = None
            loops_used = 0

            for t in range(r_max):
                s = self.model.forward_core_step(s, e, v0, cos, sin, loop_idx=t)
                loops_used = t + 1
                need_draft = (
                    (loops_used >= r_min and loops_used < r_max)
                    and (kl_threshold > 0 or entropy_threshold > 0)
                )
                halt_now = False

                if self.model.halt_head is not None and loops_used >= r_min and loops_used < r_max:
                    halt_prob = float(torch.sigmoid(self.model.halt_head(s[:, -1, :])).mean().item())
                    if halt_prob >= halt_threshold:
                        halt_now = True

                if need_draft:
                    draft_logits = self.model._project_logits(s[:, -1:, :])
                    log_p = F.log_softmax(draft_logits.float(), dim=-1)
                    p = log_p.exp()
                    if prev_log_probs is not None and kl_threshold > 0:
                        kl = float((p * (log_p - prev_log_probs)).sum(dim=-1).mean().item())
                        if kl < kl_threshold:
                            halt_now = True
                    if entropy_threshold > 0:
                        ent = float(-(p * log_p).sum(dim=-1).mean().item())
                        if ent < entropy_threshold:
                            halt_now = True
                    prev_log_probs = log_p

                if halt_now:
                    break

            logits = self.model.forward_coda(s, v0, cos, sin)
            return logits, loops_used
        finally:
            if was_training:
                self.model.train()

    @torch.no_grad()
    def generate_adaptive(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 0,
        min_loops: int = 1,
        max_loops: int | None = None,
        kl_threshold: float = 5e-4,
        entropy_threshold: float = 0.0,
        halt_threshold: float = 0.9,
        eos_token_id: int | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Autoregressive generation with per-token Axis-A adaptive loop exit."""
        was_training = self.model.training
        self.model.eval()
        try:
            eos_id = self.cfg.eos_token_id if eos_token_id is None else eos_token_id
            seq = input_ids.clone()
            loop_counts: list[int] = []

            for _ in range(max_new_tokens):
                logits, loops_used = self.forward_adaptive(
                    seq,
                    min_loops=min_loops,
                    max_loops=max_loops,
                    kl_threshold=kl_threshold,
                    entropy_threshold=entropy_threshold,
                    halt_threshold=halt_threshold,
                )
                loop_counts.append(loops_used)
                next_tok = self.model._sample_next_token(
                    logits[:, -1, :],
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
                seq = torch.cat([seq, next_tok], dim=1)
                if eos_id is not None and bool((next_tok == eos_id).all()):
                    break

            avg_loops = sum(loop_counts) / max(1, len(loop_counts))
            return seq, avg_loops
        finally:
            if was_training:
                self.model.train()

    # ------------------------------------------------------------------
    # Axis B: Explicit <think>...</think> + s1 budget forcing
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_with_budget(
        self,
        prompt: str,
        config: ThinkingConfig | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Generate with explicit <think>...</think> and s1-style budget forcing."""
        tcfg = config or ThinkingConfig()
        device = next(self.model.parameters()).device

        prompt_ids = self._encode(prompt, device=device)
        think_start_ids = self._encode_special_or_text(self.cfg.think_start_token)
        think_end_ids = self._encode_special_or_text(self.cfg.think_end_token)
        wait_ids = self._encode_special_or_text(tcfg.wait_text)

        think_end_single = think_end_ids[0] if len(think_end_ids) == 1 else None
        loops = self.cfg.default_loops if tcfg.num_loops is None else int(tcfg.num_loops)

        seq = prompt_ids
        if think_start_ids and self.cfg.think_start_token not in prompt:
            seq = torch.cat(
                [seq, torch.tensor([think_start_ids], dtype=torch.long, device=device)], dim=1
            )

        generated: list[int] = []
        in_think = True
        think_tokens = 0
        waits_injected = 0
        forced_close = False
        loop_history: list[int] = []

        was_training = self.model.training
        self.model.eval()
        try:
            for _ in range(tcfg.max_new_tokens):
                # Enforce max_think_tokens cap by injecting </think>\n when exceeded.
                if (
                    in_think
                    and tcfg.max_think_tokens is not None
                    and think_tokens >= tcfg.max_think_tokens
                ):
                    close_ids = self._encode_special_or_text(f"{self.cfg.think_end_token}\n")
                    if close_ids:
                        close_t = torch.tensor([close_ids], dtype=torch.long, device=device)
                        seq = torch.cat([seq, close_t], dim=1)
                        generated.extend(close_ids)
                    in_think = False
                    forced_close = True
                    continue

                if tcfg.adaptive_halt:
                    logits, loops_used = self.forward_adaptive(
                        seq,
                        min_loops=tcfg.min_loops,
                        max_loops=tcfg.max_loops,
                        kl_threshold=tcfg.kl_threshold,
                        entropy_threshold=tcfg.entropy_threshold,
                        halt_threshold=tcfg.halt_threshold,
                    )
                    loop_history.append(loops_used)
                else:
                    logits = self.model.forward(seq, num_loops=loops, use_cache=False).logits
                    loop_history.append(loops)

                next_tok = self.model._sample_next_token(
                    logits[:, -1, :],
                    temperature=tcfg.temperature,
                    top_p=tcfg.top_p,
                    top_k=tcfg.top_k,
                )
                tok_id = int(next_tok.item())

                # Suppress early </think> before min_think_tokens and append wait continuation.
                if (
                    in_think
                    and think_end_single is not None
                    and tok_id == think_end_single
                    and think_tokens < tcfg.min_think_tokens
                ):
                    if wait_ids:
                        wait_t = torch.tensor([wait_ids], dtype=torch.long, device=device)
                        seq = torch.cat([seq, wait_t], dim=1)
                        generated.extend(wait_ids)
                        think_tokens += len(wait_ids)
                        waits_injected += 1
                    continue

                seq = torch.cat([seq, next_tok], dim=1)
                generated.append(tok_id)
                if in_think:
                    think_tokens += 1
                    if think_end_single is not None and tok_id == think_end_single:
                        in_think = False
                if tok_id == self.cfg.eos_token_id:
                    break
        finally:
            if was_training:
                self.model.train()

        completion = self._decode(generated)
        meta = {
            "think_tokens": think_tokens,
            "waits_injected": waits_injected,
            "forced_close": forced_close,
            "avg_loops": sum(loop_history) / max(1, len(loop_history)),
            "extracted_thinking": self.extract_thinking(completion),
            "extracted_answer": self.extract_answer(completion),
        }
        return completion, meta

    # ------------------------------------------------------------------
    # Axis B: Best-of-N with verifier or self-consistency
    # ------------------------------------------------------------------
    @torch.no_grad()
    def best_of_n(
        self,
        prompt: str,
        n: int = 4,
        config: ThinkingConfig | None = None,
        verifier_fn: Callable[[str], float] | None = None,
    ) -> BestOfNResult:
        """Sample N completions and select the winner via verifier_fn or self-consistency."""
        tcfg = config or ThinkingConfig()
        candidates: list[str] = []
        answers: list[str | None] = []
        loop_avgs: list[float] = []

        for _ in range(max(1, int(n))):
            text, meta = self.generate_with_budget(prompt, config=tcfg)
            candidates.append(text)
            answers.append(meta["extracted_answer"])
            loop_avgs.append(float(meta["avg_loops"]))

        if verifier_fn is not None:
            scores = [float(verifier_fn(c)) for c in candidates]
        else:
            # Self-consistency majority vote over extracted answers.
            non_empty = [a for a in answers if a is not None]
            counts = Counter(non_empty)
            scores = [
                float(counts[a]) / max(1, len(candidates)) if a is not None else 0.0
                for a in answers
            ]

        best_idx = max(range(len(candidates)), key=lambda i: scores[i])
        return BestOfNResult(
            best_text=candidates[best_idx],
            best_score=scores[best_idx],
            best_index=best_idx,
            candidates=candidates,
            scores=scores,
            answers=answers,
            avg_loops=sum(loop_avgs) / max(1, len(loop_avgs)),
        )
