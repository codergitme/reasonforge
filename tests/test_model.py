"""Tests for ReasonForge config presets, model forward/backward, T-BPTT, and KV cache."""

from __future__ import annotations

import pytest
import torch

from reasonforge.config import PRESETS, ReasonForgeConfig
from reasonforge.model import ReasonForge

EXPECTED_UNIQUE_PARAMS_M = {
    "tiny": 4.33,
    "small": 127.06,
    "base": 365.12,
    "large": 1191.39,
}

EXPECTED_EFFECTIVE_PARAMS_M = {
    "tiny": (2, 5.91),
    "small": (4, 278.13),
    "base": (4, 813.51),
    "large": (4, 2814.89),
}


@pytest.mark.parametrize("preset_name", list(PRESETS))
def test_config_presets_and_yaml_roundtrip(preset_name: str, tmp_path) -> None:
    cfg = ReasonForgeConfig.from_preset(preset_name)
    assert cfg.preset_name == preset_name
    assert cfg.n_unique_layers == cfg.n_prelude + cfg.n_core + cfg.n_coda
    assert cfg.effective_layers(4) == cfg.n_prelude + 4 * cfg.n_core + cfg.n_coda

    yaml_path = tmp_path / f"{preset_name}.yaml"
    cfg.to_yaml(yaml_path)
    loaded = ReasonForgeConfig.from_yaml(yaml_path)
    assert loaded == cfg


@pytest.mark.parametrize("preset_name", ["tiny", "small", "base", "large"])
def test_preset_parameter_counts_match_docs(preset_name: str) -> None:
    cfg = ReasonForgeConfig.from_preset(preset_name)
    # Build on meta device for fast, zero-memory exact parameter counting on large presets.
    with torch.device("meta"):
        model = ReasonForge(cfg)

    loops, expected_eff_m = EXPECTED_EFFECTIVE_PARAMS_M[preset_name]
    counts = model.count_parameters(num_loops=loops)
    expected_unique_m = EXPECTED_UNIQUE_PARAMS_M[preset_name]

    assert counts["unique_params"] / 1e6 == pytest.approx(expected_unique_m, abs=0.15)
    assert counts["effective_params"] / 1e6 == pytest.approx(expected_eff_m, abs=0.25)
    assert counts["unique_params"] == (
        counts["prelude_params"]
        + counts["core_params"]
        + counts["coda_params"]
        + (counts["unique_params"] - counts["prelude_params"] - counts["core_params"] - counts["coda_params"])
    )
    assert counts["effective_params"] > counts["unique_params"]

    flops_r1 = model.estimate_flops_per_token(num_loops=1)
    flops_r3 = model.estimate_flops_per_token(num_loops=3)
    assert flops_r3 > flops_r1 > 0


def test_forward_backward_tbptt_gradient_flow() -> None:
    torch.manual_seed(0)
    cfg = ReasonForgeConfig.from_preset("tiny", max_seq_len=64, default_loops=4, tbptt_loops=2)
    model = ReasonForge(cfg)
    model.train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()
    out = model(input_ids, labels=labels, num_loops=4, tbptt_loops=2)

    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.num_loops == 4
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.lm_loss is not None and torch.isfinite(out.lm_loss)
    assert out.aux_loss is not None and torch.isfinite(out.aux_loss)
    assert out.halt_probs is not None

    out.loss.backward()

    # Check gradients reach every architectural component.
    has_grad = {name: (p.grad is not None and p.grad.abs().sum().item() > 0) for name, p in model.named_parameters()}
    assert has_grad["embed_tokens.weight"], "missing gradient on token embeddings"
    assert any(k.startswith("prelude.") and v for k, v in has_grad.items()), "missing grad in prelude"
    assert any(k.startswith("adapter.") and v for k, v in has_grad.items()), "missing grad in adapter"
    assert any(k.startswith("core.") and v for k, v in has_grad.items()), "missing grad in core"
    assert any(k.startswith("coda.") and v for k, v in has_grad.items()), "missing grad in coda"
    assert any("res_v_lambda" in k and v for k, v in has_grad.items()), "missing grad on ResV scalars"
    assert any("halt_head" in k and v for k, v in has_grad.items()), "missing grad on halt head"


def test_randomized_loop_sampling() -> None:
    torch.manual_seed(42)
    cfg = ReasonForgeConfig.from_preset("tiny", max_seq_len=32, default_loops=3, max_loops=8)
    model = ReasonForge(cfg)
    model.train()

    seen = {model.sample_train_loops() for _ in range(50)}
    assert all(1 <= r <= cfg.max_loops for r in seen)
    assert len(seen) > 1, "expected randomized loop counts during training"


@pytest.mark.parametrize("num_loops", [1, 2, 4])
def test_kv_cache_matches_uncached(num_loops: int) -> None:
    torch.manual_seed(123)
    cfg = ReasonForgeConfig.from_preset("tiny", max_seq_len=64)
    model = ReasonForge(cfg)
    model.eval()

    input_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    prompt = input_ids[:, :7]
    tail = input_ids[:, 7:]

    with torch.no_grad():
        full_out = model(input_ids, num_loops=num_loops, use_cache=False)

        prefill_out = model(prompt, num_loops=num_loops, use_cache=True)
        kv = prefill_out.past_key_values
        assert kv is not None and kv.seq_len == 7

        decode_logits = [prefill_out.logits[:, -1:, :]]
        for t in range(tail.shape[1]):
            step_out = model(
                tail[:, t : t + 1],
                num_loops=num_loops,
                past_key_values=kv,
                use_cache=True,
            )
            decode_logits.append(step_out.logits)
            kv = step_out.past_key_values

        cached_tail = torch.cat(decode_logits[:-1], dim=1)
        max_diff = (full_out.logits[:, 6:-1, :] - cached_tail).abs().max().item()
        assert max_diff < 1e-4, f"KV cache mismatch for R={num_loops}: max_diff={max_diff}"


def test_greedy_generate_cached_equals_uncached() -> None:
    torch.manual_seed(7)
    cfg = ReasonForgeConfig.from_preset("tiny", max_seq_len=64)
    model = ReasonForge(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 6))
    with torch.no_grad():
        out_cached = model.generate(prompt, max_new_tokens=8, temperature=0.0, num_loops=2, use_cache=True)
        out_uncached = model.generate(prompt, max_new_tokens=8, temperature=0.0, num_loops=2, use_cache=False)

    assert torch.equal(out_cached, out_uncached)
