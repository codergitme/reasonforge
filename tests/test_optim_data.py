"""Tests for MuonAdamW optimizer routing, WSDScheduler, tokenizer, and datasets."""

from __future__ import annotations

import pytest
import torch

from reasonforge.config import ReasonForgeConfig
from reasonforge.data import (
    ReasonForgeTokenizer,
    SyntheticCodeLogicDataset,
    pack_sequences,
)
from reasonforge.model import ReasonForge
from reasonforge.optim import (
    MuonAdamW,
    WSDScheduler,
    build_optimizer,
    split_muon_adamw_params,
    zeropower_via_newtonschulz5,
)


def test_newtonschulz5_output_shape_and_finite() -> None:
    torch.manual_seed(0)
    g = torch.randn(32, 64)
    orth = zeropower_via_newtonschulz5(g, steps=5)
    assert orth.shape == g.shape
    assert torch.isfinite(orth).all()


def test_muon_adamw_routing_no_duplicates() -> None:
    cfg = ReasonForgeConfig.from_preset("tiny")
    model = ReasonForge(cfg)
    muon_params, adamw_params, routing_info = split_muon_adamw_params(model)
    assert isinstance(routing_info, dict)

    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}
    assert muon_ids.isdisjoint(adamw_ids), "duplicate param routed to both Muon and AdamW"
    assert len(muon_params) > 0
    assert len(adamw_params) > 0
    assert all(p.ndim == 2 for p in muon_params)

    unique_model_ids = {id(p) for p in model.parameters() if p.requires_grad}
    assert (muon_ids | adamw_ids) == unique_model_ids

    # Tied token embedding / lm_head must be in AdamW, not Muon.
    assert id(model.embed_tokens.weight) in adamw_ids

    opt = build_optimizer(model, lr_muon=0.02, lr_adamw=1e-3, weight_decay=0.01)
    assert isinstance(opt, MuonAdamW)

    # One step should update without error.
    x = torch.randint(0, cfg.vocab_size, (2, 8))
    out = model(x, labels=x, num_loops=2)
    out.loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def test_wsd_scheduler_phases() -> None:
    p = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([p], lr=1.0)
    sched = WSDScheduler(
        opt,
        total_steps=100,
        warmup_steps=10,
        decay_steps=20,
        min_lr_ratio=0.1,
        decay_type="cosine",
    )

    scales = []
    for _ in range(100):
        sched.step()
        scales.append(opt.param_groups[0]["lr"])

    # Warmup increases monotonically toward 1.0.
    assert scales[0] < scales[4] < scales[9]
    assert scales[9] == pytest.approx(1.0, abs=1e-6)
    # Stable plateau stays at 1.0.
    assert scales[20] == pytest.approx(1.0, abs=1e-6)
    assert scales[79] == pytest.approx(1.0, abs=1e-6)
    # Decay decreases to min_lr_ratio.
    assert scales[85] < 1.0
    assert scales[99] == pytest.approx(0.1, abs=1e-2)


def test_tokenizer_special_tokens_and_roundtrip() -> None:
    tok = ReasonForgeTokenizer(name_or_path=None)
    assert tok.vocab_size > 256
    for attr in ("pad_token_id", "bos_token_id", "eos_token_id", "think_start_id", "think_end_id", "answer_start_id", "answer_end_id"):
        val = getattr(tok, attr)
        assert isinstance(val, int) and 0 <= val < tok.vocab_size

    sample = "<think>2 + 2 = 4</think><answer>4</answer>"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_token_id
    assert ids[-1] == tok.eos_token_id
    assert tok.think_start_id in ids
    assert tok.think_end_id in ids
    assert tok.answer_start_id in ids
    assert tok.answer_end_id in ids

    decoded = tok.decode(ids, skip_special_tokens=False)
    assert "<think>" in decoded and "</think>" in decoded
    assert "2 + 2 = 4" in decoded and "<answer>4</answer>" in decoded


def test_synthetic_dataset_pretrain_and_sft_masking() -> None:
    tok = ReasonForgeTokenizer(name_or_path=None)

    pretrain_ds = SyntheticCodeLogicDataset(tok, seq_len=64, num_samples=8, mode="pretrain", seed=0)
    assert len(pretrain_ds) > 0
    item = pretrain_ds[0]
    assert item["input_ids"].shape == (64,)
    assert item["labels"].shape == (64,)
    assert (item["labels"] != -100).any()

    sft_ds = SyntheticCodeLogicDataset(tok, seq_len=128, num_samples=8, mode="sft", seed=0)
    assert len(sft_ds) > 0
    sft_item = sft_ds[0]
    labels = sft_item["labels"]
    # Assistant-only masking: prompt prefix must be masked with -100 and response tokens unmasked.
    assert (labels == -100).any(), "expected masked prompt/pad tokens in SFT labels"
    assert (labels != -100).any(), "expected unmasked assistant tokens in SFT labels"
    assert labels[0].item() == -100, "expected BOS/prompt prefix to be masked"


def test_pack_sequences() -> None:
    packed = pack_sequences(
        token_lists=[[1, 2, 3], [4, 5], [6, 7, 8, 9]],
        seq_len=6,
        eos_token_id=99,
        pad_token_id=0,
        drop_last=False,
    )
    assert len(packed) >= 2
    assert all(len(row) == 6 for row in packed)
    # EOS separator should be present.
    flat = [t for row in packed for t in row]
    assert 99 in flat
