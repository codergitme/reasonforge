"""GRPO (Group Relative Policy Optimization) trainer for ReasonForge Stage-3 RL.

Inspired by DeepSeek-R1:
1. For each verifiable prompt, sample a group of ``G`` completions from the policy.
2. Score each completion with verifiable rewards:
   - ``format_reward``: valid ``<think>...</think><answer>...</answer>`` tags.
   - ``math_exact_reward``: normalized exact match against expected answer.
   - ``code_exec_reward``: isolated subprocess execution with unit-test timeout.
3. Group-normalize advantages: ``A_i = (r_i - mean(r)) / (std(r) + eps)``.
4. Optimize the clipped PPO/GRPO surrogate objective with the exact Schulman k3
   KL penalty against a frozen reference policy.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .config import ReasonForgeConfig
from .data import ReasonForgeTokenizer, VerifiableTask, generate_verifiable_tasks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("reasonforge.grpo")

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def format_reward(text: str) -> float:
    """Reward valid, ordered ``<think>...</think><answer>...</answer>`` formatting."""
    think_m = _THINK_RE.search(text)
    ans_m = _ANSWER_RE.search(text)
    if think_m and ans_m and think_m.end() <= ans_m.start():
        if think_m.group(1).strip() and ans_m.group(1).strip():
            return 1.0
        return 0.5
    if think_m or ans_m:
        return 0.25
    return 0.0


def _extract_answer_text(text: str) -> str:
    m = _ANSWER_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def math_exact_reward(text: str, expected: str) -> float:
    """Exact-match reward for math, arithmetic, and boolean/symbolic logic tasks."""
    ans = _extract_answer_text(text)
    exp = expected.strip()

    if ans.lower() == exp.lower():
        return 1.0

    # Numeric fallback: compare last number extracted from answer text.
    nums_ans = re.findall(r"-?\d+(?:\.\d+)?", ans)
    nums_exp = re.findall(r"-?\d+(?:\.\d+)?", exp)
    if nums_ans and nums_exp:
        try:
            if abs(float(nums_ans[-1]) - float(nums_exp[-1])) < 1e-6:
                return 1.0
        except ValueError:
            pass

    # Boolean / keyword fallback.
    if exp.lower() in ("true", "false", "even", "odd"):
        if re.search(rf"\b{re.escape(exp.lower())}\b", ans.lower()):
            return 1.0

    return 0.0


def _extract_python_code(text: str) -> str:
    ans = _extract_answer_text(text)
    fence = _CODE_FENCE_RE.search(ans)
    if fence:
        return fence.group(1).strip()
    fence_all = _CODE_FENCE_RE.search(text)
    if fence_all:
        return fence_all.group(1).strip()
    return ans


def code_exec_reward(text: str, test_code: str, timeout: float = 2.0) -> float:
    """Execute extracted Python solution + unit tests in an isolated subprocess."""
    code = _extract_python_code(text)
    if not code or "def " not in code:
        return 0.0

    script = f"{code}\n\n{test_code}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return 1.0 if proc.returncode == 0 else 0.0
    except subprocess.TimeoutExpired:
        return 0.0
    except Exception:
        return 0.0


def compute_verifiable_reward(
    task: VerifiableTask,
    completion_text: str,
    code_timeout: float = 2.0,
) -> Dict[str, float]:
    """Compute composite GRPO reward aligned with ARCHITECTURE_DECISION.md.

    ``reward = 0.8 * correctness + 0.1 * format + 0.1 * concise_think_bonus``.
    """
    fmt = format_reward(completion_text)
    if task.task_type == "code" and task.test_code:
        correct = code_exec_reward(completion_text, task.test_code, timeout=code_timeout)
    else:
        correct = math_exact_reward(completion_text, task.expected_answer)

    think_m = _THINK_RE.search(completion_text)
    think_len = len(think_m.group(1).strip()) if think_m else 0
    length_bonus = 1.0 if 10 <= think_len <= 1024 else (0.5 if think_len > 0 else 0.0)

    total = 0.8 * correct + 0.1 * fmt + 0.1 * length_bonus
    return {
        "reward": float(total),
        "correct": float(correct),
        "format": float(fmt),
        "length_bonus": float(length_bonus),
    }


def compute_group_advantages(
    rewards: Sequence[float],
    group_size: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Group-relative advantage normalization: ``(r - mean_g) / (std_g + eps)``."""
    r = torch.tensor(rewards, dtype=torch.float32).view(-1, group_size)
    mean = r.mean(dim=-1, keepdim=True)
    std = r.std(dim=-1, keepdim=True, unbiased=False)
    adv = (r - mean) / (std + eps)
    return adv.view(-1)


def schulman_k3_kl(log_p: torch.Tensor, log_ref: torch.Tensor, clamp: float = 10.0) -> torch.Tensor:
    """Unbiased, non-negative Schulman k3 KL estimator: ``exp(d) - d - 1``."""
    diff = (log_ref - log_p).clamp(min=-clamp, max=clamp)
    return torch.exp(diff) - diff - 1.0


def grpo_surrogate_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute clipped GRPO policy loss + Schulman k3 KL penalty.

    Args:
        policy_logprobs: ``(B, T)`` per-token log-probs from current policy.
        old_logprobs: ``(B, T)`` per-token log-probs from sampling policy (detached).
        ref_logprobs: ``(B, T)`` per-token log-probs from frozen reference policy.
        advantages: ``(B,)`` group-normalized advantages.
        token_mask: ``(B, T)`` 1.0 on generated completion tokens, 0.0 elsewhere.
    """
    log_ratio = (policy_logprobs - old_logprobs.detach()).clamp(min=-10.0, max=10.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(-1)  # (B, 1)

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_loss_tok = -torch.minimum(surr1, surr2)

    kl_tok = schulman_k3_kl(policy_logprobs, ref_logprobs.detach())
    total_tok = pg_loss_tok + kl_coef * kl_tok

    denom = token_mask.sum().clamp(min=1.0)
    loss = (total_tok * token_mask).sum() / denom
    pg_mean = (pg_loss_tok * token_mask).sum() / denom
    kl_mean = (kl_tok * token_mask).sum() / denom
    clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * token_mask).sum() / denom

    return loss, {
        "pg_loss": float(pg_mean.item()),
        "kl": float(kl_mean.item()),
        "clip_frac": float(clip_frac.item()),
    }


def _sequence_token_logprobs(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    num_loops: Optional[int] = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities for ``input_ids[:, 1:]`` given ``input_ids[:, :-1]``."""
    out = model(input_ids[:, :-1], num_loops=num_loops)
    logits = out.logits
    log_probs = F.log_softmax(logits.float(), dim=-1)
    targets = input_ids[:, 1:].unsqueeze(-1)
    return torch.gather(log_probs, dim=-1, index=targets).squeeze(-1)


class GRPOTrainer:
    """Critic-free GRPO trainer for ReasonForge."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: ReasonForgeTokenizer,
        ref_model: Optional[torch.nn.Module] = None,
        lr: float = 2e-5,
        weight_decay: float = 0.01,
        kl_coef: float = 0.04,
        clip_eps: float = 0.2,
        group_size: int = 4,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
        grad_clip: float = 1.0,
        num_loops: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        if ref_model is None:
            self.ref_model = copy.deepcopy(model).to(self.device)
        else:
            self.ref_model = ref_model.to(self.device)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)

        self.kl_coef = kl_coef
        self.clip_eps = clip_eps
        self.group_size = group_size
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.grad_clip = grad_clip
        self.num_loops = num_loops

        # Deduplicate tied params for AdamW.
        seen = set()
        params = []
        for p in self.model.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
        self.optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)

    def _format_prompt(self, task: VerifiableTask) -> List[int]:
        text = f"<|user|>\n{task.prompt}\n<|end_turn|>\n<|assistant|>\n<think>\n"
        return [self.tokenizer.bos_token_id] + self.tokenizer.encode(text)

    def train_step(self, tasks: Sequence[VerifiableTask]) -> Dict[str, float]:
        """Run one GRPO optimization step over a batch of verifiable tasks."""
        t0 = time.perf_counter()
        self.model.eval()

        all_seqs: List[List[int]] = []
        prompt_lens: List[int] = []
        rewards: List[float] = []
        correct_scores: List[float] = []
        fmt_scores: List[float] = []

        for task in tasks:
            p_ids = self._format_prompt(task)
            prompt_t = torch.tensor([p_ids] * self.group_size, dtype=torch.long, device=self.device)
            with torch.no_grad():
                gen_out = self.model.generate(
                    prompt_t,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_p=0.95,
                    num_loops=self.num_loops,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                )
            for g in range(self.group_size):
                seq = gen_out[g].tolist()
                comp_ids = seq[len(p_ids) :]
                comp_text = "<think>\n" + self.tokenizer.decode(comp_ids, skip_special_tokens=False)
                r_info = compute_verifiable_reward(task, comp_text)
                all_seqs.append(seq)
                prompt_lens.append(len(p_ids))
                rewards.append(r_info["reward"])
                correct_scores.append(r_info["correct"])
                fmt_scores.append(r_info["format"])

        # Right-pad group batch to max length.
        pad_id = self.tokenizer.pad_token_id
        max_len = max(len(s) for s in all_seqs)
        batch_ids = torch.full((len(all_seqs), max_len), pad_id, dtype=torch.long, device=self.device)
        token_mask = torch.zeros((len(all_seqs), max_len - 1), dtype=torch.float32, device=self.device)
        for i, (seq, plen) in enumerate(zip(all_seqs, prompt_lens)):
            batch_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=self.device)
            start = max(0, plen - 1)
            end = max(start, len(seq) - 1)
            token_mask[i, start:end] = 1.0

        advantages = compute_group_advantages(rewards, group_size=self.group_size).to(self.device)

        with torch.no_grad():
            old_logp = _sequence_token_logprobs(self.model, batch_ids, num_loops=self.num_loops)
            ref_logp = _sequence_token_logprobs(self.ref_model, batch_ids, num_loops=self.num_loops)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        policy_logp = _sequence_token_logprobs(self.model, batch_ids, num_loops=self.num_loops)
        loss, stats = grpo_surrogate_loss(
            policy_logprobs=policy_logp,
            old_logprobs=old_logp,
            ref_logprobs=ref_logp,
            advantages=advantages,
            token_mask=token_mask,
            clip_eps=self.clip_eps,
            kl_coef=self.kl_coef,
        )
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip).item())
        self.optimizer.step()

        dt = max(1e-6, time.perf_counter() - t0)
        return {
            "loss": float(loss.item()),
            "pg_loss": stats["pg_loss"],
            "kl": stats["kl"],
            "clip_frac": stats["clip_frac"],
            "mean_reward": float(sum(rewards) / len(rewards)),
            "mean_correct": float(sum(correct_scores) / len(correct_scores)),
            "mean_format": float(sum(fmt_scores) / len(fmt_scores)),
            "grad_norm": grad_norm,
            "step_sec": dt,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ReasonForge Stage-3 GRPO RL Trainer")
    parser.add_argument("--preset", type=str, default="tiny")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional pretrained/SFT model.pt path.")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--prompts-per-step", type=int, default=2)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--kl-coef", type=float, default=0.04)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--num-loops", type=int, default=None)
    parser.add_argument("--tokenizer", type=str, default="byte")
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    from .model import ReasonForge

    args = build_arg_parser().parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ReasonForgeConfig.from_yaml(args.config) if args.config else ReasonForgeConfig.from_preset(args.preset)
    tokenizer = ReasonForgeTokenizer(args.tokenizer)
    tokenizer.sync_config(config)

    model = ReasonForge(config).to(device)
    if args.checkpoint is not None:
        sd = torch.load(args.checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=True)
        logger.info("Loaded starting weights from %s", args.checkpoint)

    tasks = generate_verifiable_tasks(num_tasks=max(32, args.steps * args.prompts_per_step * 2), seed=args.seed)
    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        lr=args.lr,
        kl_coef=args.kl_coef,
        clip_eps=args.clip_eps,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        num_loops=args.num_loops or config.default_loops,
        device=device,
    )

    logger.info(
        "GRPO start | preset=%s device=%s steps=%d G=%d prompts/step=%d max_new=%d kl=%.3f",
        args.config or args.preset,
        device,
        args.steps,
        args.group_size,
        args.prompts_per_step,
        args.max_new_tokens,
        args.kl_coef,
    )

    history: List[Dict[str, Any]] = []
    idx = 0
    for step in range(1, args.steps + 1):
        batch_tasks = [tasks[(idx + i) % len(tasks)] for i in range(args.prompts_per_step)]
        idx += args.prompts_per_step
        metrics = trainer.train_step(batch_tasks)
        metrics["step"] = step
        history.append(metrics)
        logger.info(
            "grpo %3d/%d | loss=%.4f (pg=%.4f kl=%.4f clip=%.2f) | reward=%.3f (ok=%.2f fmt=%.2f) | gnorm=%.3f | %.2fs",
            step,
            args.steps,
            metrics["loss"],
            metrics["pg_loss"],
            metrics["kl"],
            metrics["clip_frac"],
            metrics["mean_reward"],
            metrics["mean_correct"],
            metrics["mean_format"],
            metrics["grad_norm"],
            metrics["step_sec"],
        )

    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out_dir / "model.pt")
        (out_dir / "config.json").write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
        (out_dir / "grpo_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        logger.info("Saved GRPO checkpoint to %s", out_dir)

    return history[-1] if history else {}


if __name__ == "__main__":
    main()
