"""Tests for ThinkingEngine (Axis A & B) and GRPO rewards + 1-step training smoke."""

from __future__ import annotations

import pytest
import torch

from reasonforge.config import ReasonForgeConfig
from reasonforge.data import ReasonForgeTokenizer, generate_verifiable_tasks
from reasonforge.model import ReasonForge
from reasonforge.rl_grpo import (
    GRPOTrainer,
    code_exec_reward,
    compute_group_advantages,
    format_reward,
    grpo_surrogate_loss,
    math_exact_reward,
    schulman_k3_kl,
)
from reasonforge.thinking import ThinkingConfig, ThinkingEngine


def _make_tiny_engine() -> tuple[ReasonForge, ReasonForgeTokenizer, ThinkingEngine]:
    torch.manual_seed(0)
    tok = ReasonForgeTokenizer(name_or_path=None)
    cfg = ReasonForgeConfig.from_preset("tiny", vocab_size=tok.vocab_size, max_seq_len=128)
    model = ReasonForge(cfg)
    model.eval()
    engine = ThinkingEngine(model, tok)
    return model, tok, engine


def test_thinking_engine_axis_a_adaptive() -> None:
    _, tok, engine = _make_tiny_engine()
    ids = torch.tensor([tok.encode("def add(a, b):", add_bos=True)], dtype=torch.long)

    logits, loops_used = engine.forward_adaptive(ids, min_loops=1, max_loops=4, kl_threshold=1e-4)
    assert logits.shape == (1, ids.shape[1], tok.vocab_size)
    assert 1 <= loops_used <= 4

    out_ids, avg_loops = engine.generate_adaptive(
        ids,
        max_new_tokens=6,
        temperature=0.0,
        min_loops=1,
        max_loops=4,
    )
    assert out_ids.shape[1] == ids.shape[1] + 6
    assert 1.0 <= avg_loops <= 4.0


def test_thinking_engine_axis_b_budget_and_best_of_n() -> None:
    _, _, engine = _make_tiny_engine()
    cfg = ThinkingConfig(
        num_loops=2,
        max_new_tokens=16,
        min_think_tokens=2,
        max_think_tokens=6,
        temperature=0.8,
    )
    text, info = engine.generate_with_budget("Solve 2 + 2:", config=cfg)
    assert isinstance(text, str) and len(text) > 0
    assert isinstance(info, dict)

    bon = engine.best_of_n(
        "Solve 2 + 2:",
        n=2,
        config=ThinkingConfig(num_loops=1, max_new_tokens=10, temperature=0.9),
        verifier_fn=lambda s: float(len(s)),
    )
    assert len(bon.candidates) == 2
    assert len(bon.scores) == 2
    assert 0 <= bon.best_index < 2
    assert bon.best_text == bon.candidates[bon.best_index]


def test_grpo_rewards_and_math_helpers() -> None:
    good = "<think>Compute 6 * 7 = 42.</think><answer>42</answer>"
    bad_fmt = "The answer is 42"

    assert format_reward(good) > format_reward(bad_fmt)
    assert math_exact_reward(good, "42") == pytest.approx(1.0)
    assert math_exact_reward("<think>oops</think><answer>41</answer>", "42") == pytest.approx(0.0)

    # Code execution reward: pass, fail, and timeout.
    pass_text = "<think>ok</think><answer>```python\ndef add(a, b):\n    return a + b\n```</answer>"
    fail_text = "<think>bad</think><answer>```python\ndef add(a, b):\n    return a - b\n```</answer>"
    hang_text = "<think>hang</think><answer>```python\ndef add(a, b):\n    while True: pass\n```</answer>"
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0"

    assert code_exec_reward(pass_text, tests, timeout=2.0) == pytest.approx(1.0)
    assert code_exec_reward(fail_text, tests, timeout=2.0) == pytest.approx(0.0)
    assert code_exec_reward(hang_text, tests, timeout=0.5) == pytest.approx(0.0)

    # Group advantage normalization & KL sanity.
    adv = compute_group_advantages([0.0, 1.0, 0.0, 1.0], group_size=2)
    assert adv.shape == (4,)
    assert torch.isfinite(adv).all()
    assert adv[:2].mean().item() == pytest.approx(0.0, abs=1e-5)

    lp = torch.tensor([-1.0, -0.5])
    assert torch.allclose(schulman_k3_kl(lp, lp), torch.zeros_like(lp), atol=1e-6)

    loss, stats = grpo_surrogate_loss(
        policy_logprobs=torch.tensor([[-1.0, -0.5], [-0.8, -0.6]]),
        old_logprobs=torch.tensor([[-1.0, -0.5], [-0.8, -0.6]]),
        ref_logprobs=torch.tensor([[-1.1, -0.6], [-0.9, -0.7]]),
        advantages=torch.tensor([1.0, -1.0]),
        token_mask=torch.tensor([[1.0, 1.0], [1.0, 1.0]]),
        clip_eps=0.2,
        kl_coef=0.04,
    )
    assert torch.isfinite(loss)
    assert "kl" in stats


def test_grpo_trainer_one_step_smoke() -> None:
    torch.manual_seed(0)
    tok = ReasonForgeTokenizer(name_or_path=None)
    cfg = ReasonForgeConfig.from_preset("tiny", vocab_size=tok.vocab_size, max_seq_len=128)
    model = ReasonForge(cfg)

    trainer = GRPOTrainer(
        model=model,
        tokenizer=tok,
        group_size=2,
        max_new_tokens=8,
        temperature=0.8,
        num_loops=1,
        device=torch.device("cpu"),
    )
    tasks = generate_verifiable_tasks(num_tasks=2, seed=0)
    metrics = trainer.train_step(tasks)
    assert isinstance(metrics, dict)
    assert "loss" in metrics
    assert "mean_reward" in metrics
