"""Unified benchmark harness for ReasonForge and open-source Hugging Face models.

Measures:
- Static & efficiency metrics: unique params, effective params, FLOPs/token,
  prefill & decode throughput (tok/s), decode latency (ms/tok), peak memory (MB)
- Deterministic code + math + logic validation NLL / Perplexity
  (including **Axis A**: ReasonForge sweep across latent loop depths R=1,2,4,8)
- Executable task accuracy (pass@1, pass@k, math/logic exact match, <think> format compliance)
- **Axis B**: Test-time compute scaling across thinking budgets / Best-of-N via ThinkingEngine

Outputs structured JSON (``--output-json``) and clean Markdown tables (``--output-md``).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from reasonforge.eval_tasks import (
    EvalTask,
    compute_pass_at_k,
    evaluate_completion,
    get_eval_tasks,
    get_validation_texts,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _select_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _select_dtype(dtype_arg: str, device: torch.device) -> torch.dtype:
    if dtype_arg == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
    return mapping[dtype_arg]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _rss_mb() -> float:
    # On Linux, ru_maxrss is in kilobytes
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / 1024.0


def _reset_peak_mem(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        return float(torch.cuda.memory_allocated(device)) / (1024.0 * 1024.0)
    return _rss_mb()


def _peak_mem_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
    return _rss_mb()


def _byte_encode(text: str, vocab_size: int) -> list[int]:
    """Simple deterministic UTF-8 byte tokenization fallback for offline ReasonForge models."""
    offset = 16  # leave room for control/special tokens
    usable = max(1, vocab_size - offset)
    return [offset + (b % usable) for b in text.encode("utf-8")]


def _byte_decode(token_ids: list[int], vocab_size: int) -> str:
    offset = 16
    raw = bytearray()
    for tid in token_ids:
        val = int(tid) - offset
        if 0 <= val < 256:
            raw.append(val)
    return raw.decode("utf-8", errors="ignore")


def _load_reasonforge_checkpoint_or_preset(
    preset: str | None,
    checkpoint: str | None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Any, Any, str, str]:
    """Load a ReasonForge model from checkpoint path or fresh preset.

    Returns ``(model, config, label, source_mode)``.
    """
    from reasonforge.config import ReasonForgeConfig
    from reasonforge.model import ReasonForge

    if checkpoint:
        ckpt_path = Path(checkpoint)
        if ckpt_path.is_dir():
            cfg_path = ckpt_path / "config.json"
            weights_path = ckpt_path / "model.pt"
        else:
            cfg_path = ckpt_path.parent / "config.json"
            weights_path = ckpt_path

        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as f:
                raw_cfg = json.load(f)
            if isinstance(raw_cfg, dict) and "config" in raw_cfg:
                raw_cfg = raw_cfg["config"]
            cfg = ReasonForgeConfig(**raw_cfg)
        elif preset:
            cfg = ReasonForgeConfig.from_preset(preset)
        else:
            raise ValueError(f"Could not find config.json alongside checkpoint {checkpoint}")

        model = ReasonForge(cfg)
        state = torch.load(weights_path, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=False)
        label = f"ReasonForge-{cfg.name if hasattr(cfg, 'name') and cfg.name else ckpt_path.name}"
        source_mode = "checkpoint"
    else:
        assert preset is not None
        cfg = ReasonForgeConfig.from_preset(preset)
        model = ReasonForge(cfg)
        label = f"ReasonForge-{preset}"
        source_mode = "fresh_init"

    model.to(device=device, dtype=dtype)
    model.eval()
    return model, cfg, label, source_mode


def _measure_rf_ppl(
    model: Any,
    cfg: Any,
    texts: list[str],
    num_loops: int,
    max_seq_len: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute token-weighted NLL and perplexity on held-out validation texts."""
    total_nll = 0.0
    total_toks = 0
    seq_cap = min(max_seq_len, int(cfg.max_seq_len))

    with torch.no_grad():
        for txt in texts:
            ids = _byte_encode(txt, int(cfg.vocab_size))[:seq_cap]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=x, labels=x, num_loops=num_loops)
            loss_val = float(out.lm_loss.item() if out.lm_loss is not None else out.loss.item())
            n_pred = len(ids) - 1
            total_nll += loss_val * n_pred
            total_toks += n_pred

    mean_nll = total_nll / max(1, total_toks)
    ppl = math.exp(min(mean_nll, 20.0))
    return {"nll": round(mean_nll, 4), "ppl": round(ppl, 2), "val_tokens": total_toks}


def _measure_rf_throughput(
    model: Any,
    cfg: Any,
    num_loops: int,
    prefill_len: int,
    decode_tokens: int,
    device: torch.device,
) -> dict[str, float]:
    """Measure prefill & decode throughput (tok/s) and latency (ms/tok) for ReasonForge."""
    seq_len = min(prefill_len, int(cfg.max_seq_len) - decode_tokens)
    seq_len = max(16, seq_len)
    prompt = torch.randint(16, min(256, int(cfg.vocab_size)), (1, seq_len), device=device)

    _reset_peak_mem(device)
    with torch.no_grad():
        # Warmup
        _ = model(input_ids=prompt[:, : min(16, seq_len)], num_loops=num_loops)
        _sync(device)

        # Prefill timing
        t0 = time.perf_counter()
        _ = model(input_ids=prompt, num_loops=num_loops)
        _sync(device)
        prefill_s = max(1e-9, time.perf_counter() - t0)

        # Decode timing (uses model.generate with KV cache)
        gen_prompt = prompt[:, : min(32, seq_len)]
        t1 = time.perf_counter()
        _ = model.generate(
            gen_prompt,
            max_new_tokens=decode_tokens,
            temperature=0.8,
            num_loops=num_loops,
            use_cache=True,
        )
        _sync(device)
        decode_s = max(1e-9, time.perf_counter() - t1)

    peak_mb = _peak_mem_mb(device)
    return {
        "prefill_len": seq_len,
        "decode_tokens": decode_tokens,
        "prefill_tok_per_s": round(seq_len / prefill_s, 1),
        "decode_tok_per_s": round(decode_tokens / decode_s, 1),
        "decode_latency_ms_per_tok": round((decode_s * 1000.0) / max(1, decode_tokens), 2),
        "peak_memory_mb": round(peak_mb, 1),
    }


def _evaluate_rf_tasks(
    model: Any,
    cfg: Any,
    tasks: list[EvalTask],
    num_loops: int,
    max_new_tokens: int,
    device: torch.device,
    n_samples: int = 1,
    k_values: tuple[int, ...] = (1,),
) -> dict[str, Any]:
    """Run executable code/math/logic tasks on ReasonForge."""
    by_cat: dict[str, dict[str, Any]] = {
        "code": {"total": 0, "pass1": 0.0, "format_ok": 0},
        "math": {"total": 0, "pass1": 0.0, "format_ok": 0},
        "logic": {"total": 0, "pass1": 0.0, "format_ok": 0},
    }
    pass_k_sums: dict[int, float] = {k: 0.0 for k in k_values}

    with torch.no_grad():
        for task in tasks:
            ids = _byte_encode(task.prompt, int(cfg.vocab_size))
            max_prompt = max(16, int(cfg.max_seq_len) - max_new_tokens)
            ids = ids[:max_prompt]
            x = torch.tensor([ids], dtype=torch.long, device=device)

            correct = 0
            fmt_ok_count = 0
            for _ in range(n_samples):
                out_ids = model.generate(
                    x,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7 if n_samples > 1 else 0.0,
                    num_loops=num_loops,
                    use_cache=True,
                )
                gen_tokens = out_ids[0, len(ids) :].tolist()
                text = _byte_decode(gen_tokens, int(cfg.vocab_size))
                ev = evaluate_completion(task, text, timeout=2.0)
                if ev["passed"]:
                    correct += 1
                if ev["format_ok"]:
                    fmt_ok_count += 1

            p1 = compute_pass_at_k(n_samples, correct, 1)
            for k in k_values:
                pass_k_sums[k] += compute_pass_at_k(n_samples, correct, k)

            bucket = by_cat.setdefault(task.category, {"total": 0, "pass1": 0.0, "format_ok": 0})
            bucket["total"] += 1
            bucket["pass1"] += p1
            bucket["format_ok"] += fmt_ok_count / max(1, n_samples)

    total_tasks = max(1, len(tasks))
    return {
        "n_tasks": len(tasks),
        "n_samples": n_samples,
        "pass_at_k": {f"pass@{k}": round(pass_k_sums[k] / total_tasks, 4) for k in k_values},
        "code_pass1": round(by_cat["code"]["pass1"] / max(1, by_cat["code"]["total"]), 4)
        if by_cat["code"]["total"]
        else None,
        "math_em": round(by_cat["math"]["pass1"] / max(1, by_cat["math"]["total"]), 4)
        if by_cat["math"]["total"]
        else None,
        "logic_em": round(by_cat["logic"]["pass1"] / max(1, by_cat["logic"]["total"]), 4)
        if by_cat["logic"]["total"]
        else None,
        "format_compliance": round(sum(b["format_ok"] for b in by_cat.values()) / total_tasks, 4),
    }


def _evaluate_axis_b(
    model: Any,
    cfg: Any,
    tasks: list[EvalTask],
    think_budgets: list[int],
    best_of_n_values: list[int],
    num_loops: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Measure Axis B explicit test-time compute scaling via ThinkingEngine."""
    results: list[dict[str, Any]] = []
    if not tasks:
        return results

    try:
        from reasonforge.thinking import ThinkingConfig, ThinkingEngine
    except Exception as exc:  # pragma: no cover - defensive
        return [{"status": "skipped", "error": str(exc)}]

    # Build lightweight wrapper tokenizer matching _byte_encode/_byte_decode
    class _ByteTok:
        def __init__(self, vocab_size: int) -> None:
            self.vocab_size = vocab_size

        def encode(self, text: str) -> list[int]:
            return _byte_encode(text, self.vocab_size)

        def decode(self, ids: list[int]) -> str:
            return _byte_decode(ids, self.vocab_size)

    tok = _ByteTok(int(cfg.vocab_size))
    engine = ThinkingEngine(model, tokenizer=tok)

    for budget in think_budgets:
        for n in best_of_n_values:
            t0 = time.perf_counter()
            passed_count = 0
            total_gen_tokens = 0
            max_new = max(8, budget + 16)
            tcfg = ThinkingConfig(
                num_loops=num_loops,
                max_new_tokens=max_new,
                max_think_tokens=budget,
                temperature=0.7 if n > 1 else 0.0,
                use_cache=True,
                num_samples=n,
            )
            for task in tasks:
                prompt_str = task.prompt[:256]

                def _verifier(completion_text: str, _task: EvalTask = task) -> float:
                    return float(evaluate_completion(_task, completion_text, timeout=1.5)["score"])

                if n > 1:
                    bon = engine.best_of_n(
                        prompt_str,
                        n=n,
                        config=tcfg,
                        verifier_fn=_verifier,
                    )
                    best_text = bon.best_text
                    total_gen_tokens += sum(len(tok.encode(c)) for c in bon.candidates)
                    passed_count += 1 if bon.best_score >= 1.0 else 0
                else:
                    best_text, _meta = engine.generate_with_budget(prompt_str, config=tcfg)
                    total_gen_tokens += len(tok.encode(best_text))
                    ev = evaluate_completion(task, best_text, timeout=1.5)
                    if ev["passed"]:
                        passed_count += 1

            elapsed_s = max(1e-6, time.perf_counter() - t0)
            results.append(
                {
                    "max_think_tokens": budget,
                    "best_of_n": n,
                    "num_loops": num_loops,
                    "tasks": len(tasks),
                    "accuracy": round(passed_count / len(tasks), 4),
                    "total_gen_tokens": total_gen_tokens,
                    "wall_time_s": round(elapsed_s, 3),
                }
            )
    return results


def benchmark_reasonforge(
    preset: str | None,
    checkpoint: str | None,
    loops: list[int],
    val_texts: list[str],
    tasks: list[EvalTask],
    prefill_len: int,
    decode_tokens: int,
    task_max_new_tokens: int,
    think_budgets: list[int],
    best_of_n_values: list[int],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Run full static + Axis A + task + Axis B benchmark on a ReasonForge model."""
    model, cfg, label, source_mode = _load_reasonforge_checkpoint_or_preset(
        preset=preset, checkpoint=checkpoint, device=device, dtype=dtype
    )
    default_r = int(cfg.default_loops)
    param_counts = model.count_parameters(num_loops=default_r)
    flops_default = float(model.estimate_flops_per_token(num_loops=default_r))

    # Axis A sweep across loop depths
    axis_a: list[dict[str, Any]] = []
    for r in loops:
        r_params = model.count_parameters(num_loops=r)
        r_flops = float(model.estimate_flops_per_token(num_loops=r))
        ppl_res = _measure_rf_ppl(model, cfg, val_texts, r, prefill_len, device)
        tput_res = _measure_rf_throughput(model, cfg, r, prefill_len, decode_tokens, device)
        axis_a.append(
            {
                "num_loops": r,
                "effective_params": int(r_params["effective_params"]),
                "active_flops_per_tok": r_flops,
                **ppl_res,
                **tput_res,
            }
        )

    # Pick default_r entry for main summary row (or closest loop depth)
    summary_loop = min(axis_a, key=lambda d: abs(d["num_loops"] - default_r))

    # Task accuracy at default loop depth
    task_res = _evaluate_rf_tasks(
        model=model,
        cfg=cfg,
        tasks=tasks,
        num_loops=default_r,
        max_new_tokens=task_max_new_tokens,
        device=device,
        n_samples=1,
        k_values=(1,),
    )

    # Axis B sweep on small slice of tasks
    axis_b = _evaluate_axis_b(
        model=model,
        cfg=cfg,
        tasks=tasks[: min(2, len(tasks))],
        think_budgets=think_budgets,
        best_of_n_values=best_of_n_values,
        num_loops=default_r,
        device=device,
    )

    result = {
        "name": label,
        "family": "reasonforge",
        "source_mode": source_mode,
        "status": "ok",
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "unique_params": int(param_counts["unique_params"]),
        "effective_params": int(param_counts["effective_params"]),
        "default_loops": default_r,
        "active_flops_per_tok": flops_default,
        "prefill_tok_per_s": summary_loop["prefill_tok_per_s"],
        "decode_tok_per_s": summary_loop["decode_tok_per_s"],
        "decode_latency_ms_per_tok": summary_loop["decode_latency_ms_per_tok"],
        "peak_memory_mb": summary_loop["peak_memory_mb"],
        "val_nll": summary_loop["nll"],
        "val_ppl": summary_loop["ppl"],
        "tasks": task_res,
        "axis_a": axis_a,
        "axis_b": axis_b,
    }

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def benchmark_hf_model(
    model_id: str,
    val_texts: list[str],
    tasks: list[EvalTask],
    prefill_len: int,
    decode_tokens: int,
    task_max_new_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Benchmark an open-source Hugging Face causal LM via transformers."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        return {"name": model_id, "family": "hf", "status": "error", "error": str(exc)}

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            trust_remote_code=False,
        )
        model.to(device)
        model.eval()
    except Exception as exc:
        return {
            "name": model_id,
            "family": "hf",
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }

    unique_params = sum(p.numel() for p in model.parameters())
    flops_per_tok = float(6 * unique_params)

    # 1. Validation PPL
    total_nll = 0.0
    total_toks = 0
    with torch.no_grad():
        for txt in val_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=prefill_len)
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            out = model(input_ids=input_ids, labels=input_ids)
            n_pred = int(input_ids.shape[1] - 1)
            total_nll += float(out.loss.item()) * n_pred
            total_toks += n_pred
    val_nll = total_nll / max(1, total_toks)
    val_ppl = math.exp(min(val_nll, 20.0))

    # 2. Throughput & Latency
    vocab_size = int(getattr(model.config, "vocab_size", 32000))
    prompt = torch.randint(10, min(1000, vocab_size), (1, prefill_len), device=device)
    _reset_peak_mem(device)
    with torch.no_grad():
        _ = model(input_ids=prompt[:, : min(16, prefill_len)])
        _sync(device)

        t0 = time.perf_counter()
        _ = model(input_ids=prompt)
        _sync(device)
        prefill_s = max(1e-9, time.perf_counter() - t0)

        gen_prompt = prompt[:, : min(32, prefill_len)]
        t1 = time.perf_counter()
        _ = model.generate(
            gen_prompt,
            max_new_tokens=decode_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        _sync(device)
        decode_s = max(1e-9, time.perf_counter() - t1)

    peak_mb = _peak_mem_mb(device)

    # 3. Executable Tasks
    by_cat: dict[str, dict[str, Any]] = {
        "code": {"total": 0, "pass1": 0.0, "format_ok": 0},
        "math": {"total": 0, "pass1": 0.0, "format_ok": 0},
        "logic": {"total": 0, "pass1": 0.0, "format_ok": 0},
    }
    with torch.no_grad():
        for task in tasks:
            if hasattr(tokenizer, "apply_chat_template") and getattr(
                tokenizer, "chat_template", None
            ):
                try:
                    formatted = tokenizer.apply_chat_template(
                        [{"role": "user", "content": task.prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                except Exception:
                    formatted = task.prompt
            else:
                formatted = task.prompt
            enc = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=512).to(
                device
            )
            in_len = int(enc["input_ids"].shape[1])
            gen_ids = model.generate(
                **enc,
                max_new_tokens=task_max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            text = tokenizer.decode(gen_ids[0, in_len:], skip_special_tokens=True)
            ev = evaluate_completion(task, text, timeout=2.0)
            b = by_cat.setdefault(task.category, {"total": 0, "pass1": 0.0, "format_ok": 0})
            b["total"] += 1
            b["pass1"] += 1.0 if ev["passed"] else 0.0
            b["format_ok"] += 1.0 if ev["format_ok"] else 0.0

    total_tasks = max(1, len(tasks))
    result = {
        "name": model_id,
        "family": "hf",
        "source_mode": "pretrained_hf",
        "status": "ok",
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "unique_params": int(unique_params),
        "effective_params": int(unique_params),
        "default_loops": 1,
        "active_flops_per_tok": flops_per_tok,
        "prefill_tok_per_s": round(prefill_len / prefill_s, 1),
        "decode_tok_per_s": round(decode_tokens / decode_s, 1),
        "decode_latency_ms_per_tok": round((decode_s * 1000.0) / max(1, decode_tokens), 2),
        "peak_memory_mb": round(peak_mb, 1),
        "val_nll": round(val_nll, 4),
        "val_ppl": round(val_ppl, 2),
        "tasks": {
            "n_tasks": len(tasks),
            "n_samples": 1,
            "pass_at_k": {
                "pass@1": round(sum(b["pass1"] for b in by_cat.values()) / total_tasks, 4)
            },
            "code_pass1": round(by_cat["code"]["pass1"] / max(1, by_cat["code"]["total"]), 4)
            if by_cat["code"]["total"]
            else None,
            "math_em": round(by_cat["math"]["pass1"] / max(1, by_cat["math"]["total"]), 4)
            if by_cat["math"]["total"]
            else None,
            "logic_em": round(by_cat["logic"]["pass1"] / max(1, by_cat["logic"]["total"]), 4)
            if by_cat["logic"]["total"]
            else None,
            "format_compliance": round(
                sum(b["format_ok"] for b in by_cat.values()) / total_tasks, 4
            ),
        },
        "axis_a": [],
        "axis_b": [],
    }

    del model, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Markdown Report Formatting
# ---------------------------------------------------------------------------


def _fmt_params(n: int) -> str:
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    return f"{n:,}"


def _fmt_flops(f: float) -> str:
    if f >= 1e9:
        return f"{f / 1e9:.2f} GF"
    if f >= 1e6:
        return f"{f / 1e6:.1f} MF"
    return f"{f:.0f} F"


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.1f}%"


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render benchmark JSON payload as a clean Markdown comparison report."""
    env = payload["environment"]
    lines: list[str] = [
        "# ReasonForge Benchmark Report",
        "",
        f"- **Timestamp:** `{payload['timestamp']}`",
        f"- **Host:** `{env['platform']}` | CPUs: `{env['cpu_count']}` | PyTorch: `{env['torch_version']}` | CUDA: `{env['cuda_available']}`",
        f"- **Mode:** `{payload['config']['mode']}` | Prefill: `{payload['config']['prefill_len']}` tok | Decode: `{payload['config']['decode_tokens']}` tok | Tasks: `{payload['config']['n_tasks']}`",
        "",
        "## 1. Model Comparison",
        "",
        "| Model | Source | Unique | Effective | FLOPs/tok | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Peak Mem (MB) | Val PPL | Code pass@1 | Math EM | Logic EM | `<think>` Fmt |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for m in payload["models"]:
        if m.get("status") != "ok":
            lines.append(
                f"| `{m['name']}` | error | — | — | — | — | — | — | — | — | — | — | — | {m.get('error', '')[:40]} |"
            )
            continue
        t = m["tasks"]
        lines.append(
            f"| `{m['name']}` | {m['source_mode']} | {_fmt_params(m['unique_params'])} | "
            f"{_fmt_params(m['effective_params'])} | {_fmt_flops(m['active_flops_per_tok'])} | "
            f"{m['prefill_tok_per_s']:.1f} | {m['decode_tok_per_s']:.1f} | "
            f"{m['decode_latency_ms_per_tok']:.2f} | {m['peak_memory_mb']:.1f} | "
            f"{m['val_ppl']:.2f} | {_fmt_pct(t['code_pass1'])} | {_fmt_pct(t['math_em'])} | "
            f"{_fmt_pct(t['logic_em'])} | {_fmt_pct(t['format_compliance'])} |"
        )

    # Axis A tables
    rf_axis_a = [m for m in payload["models"] if m.get("status") == "ok" and m.get("axis_a")]
    if rf_axis_a:
        lines.extend(["", "## 2. Axis A — Latent Recurrent Depth Scaling (`R`)", ""])
        for m in rf_axis_a:
            lines.append(f"### `{m['name']}` ({m['source_mode']})")
            lines.append("")
            lines.append(
                "| Loops (`R`) | Eff. Params | FLOPs/tok | Val NLL | Val PPL | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Peak Mem (MB) |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for row in m["axis_a"]:
                lines.append(
                    f"| {row['num_loops']} | {_fmt_params(row['effective_params'])} | "
                    f"{_fmt_flops(row['active_flops_per_tok'])} | {row['nll']:.4f} | "
                    f"{row['ppl']:.2f} | {row['prefill_tok_per_s']:.1f} | "
                    f"{row['decode_tok_per_s']:.1f} | {row['decode_latency_ms_per_tok']:.2f} | "
                    f"{row['peak_memory_mb']:.1f} |"
                )
            lines.append("")

    # Axis B tables
    rf_axis_b = [m for m in payload["models"] if m.get("status") == "ok" and m.get("axis_b")]
    if rf_axis_b:
        lines.extend(["## 3. Axis B — Explicit Test-Time Compute Scaling", ""])
        for m in rf_axis_b:
            lines.append(f"### `{m['name']}` ({m['source_mode']})")
            lines.append("")
            lines.append(
                "| Think Budget | Best-of-N | Loops (`R`) | Tasks | Accuracy | Total Gen Tokens | Wall Time (s) |"
            )
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for row in m["axis_b"]:
                if row.get("status") == "skipped":
                    lines.append(f"| — | — | — | — | skipped ({row.get('error', '')}) | — | — |")
                else:
                    lines.append(
                        f"| {row['max_think_tokens']} | {row['best_of_n']} | {row['num_loops']} | "
                        f"{row['tasks']} | {_fmt_pct(row['accuracy'])} | {row['total_gen_tokens']} | "
                        f"{row['wall_time_s']:.3f} |"
                    )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _parse_csv_ints(val: str) -> list[int]:
    return [int(x.strip()) for x in val.split(",") if x.strip()]


def _parse_csv_strs(val: str) -> list[str]:
    return [x.strip() for x in val.split(",") if x.strip()]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark ReasonForge vs Hugging Face models.")
    p.add_argument(
        "--presets",
        type=str,
        default="tiny",
        help="Comma-separated ReasonForge presets to benchmark (e.g. tiny,small). Empty to skip.",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Optional ReasonForge checkpoint path (dir with model.pt+config.json, or .pt file).",
    )
    p.add_argument(
        "--hf-models",
        type=str,
        default="",
        help=(
            "Comma-separated Hugging Face model IDs (e.g. "
            "HuggingFaceTB/SmolLM2-135M,Qwen/Qwen2.5-Coder-0.5B-Instruct)."
        ),
    )
    p.add_argument("--loops", type=str, default="1,2,4,8", help="Axis A loop depths to sweep.")
    p.add_argument(
        "--think-budgets", type=str, default="0,64", help="Axis B max_think_tokens sweep."
    )
    p.add_argument("--best-of-n", type=str, default="1,2", help="Axis B Best-of-N sweep.")
    p.add_argument("--prefill-len", type=int, default=128)
    p.add_argument("--decode-tokens", type=int, default=64)
    p.add_argument("--task-max-new-tokens", type=int, default=128)
    p.add_argument("--max-tasks", type=int, default=21, help="Max tasks from eval_tasks.")
    p.add_argument(
        "--fast",
        action="store_true",
        help="CPU-friendly fast smoke mode (shorter seqs, fewer decode tokens, 3 tasks).",
    )
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument(
        "--dtype", type=str, default="auto", choices=["auto", "fp32", "bf16", "fp16"]
    )
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--output-md", type=str, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = _select_device(args.device)
    dtype = _select_dtype(args.dtype, device)

    if args.fast:
        prefill_len = min(args.prefill_len, 64)
        decode_tokens = min(args.decode_tokens, 24)
        task_max_new_tokens = min(args.task_max_new_tokens, 32)
        n_tasks = min(args.max_tasks, 3)
        think_budgets = [0, 16]
        best_of_n_values = [1, 2]
        mode = "fast_cpu"
    else:
        prefill_len = args.prefill_len
        decode_tokens = args.decode_tokens
        task_max_new_tokens = args.task_max_new_tokens
        n_tasks = args.max_tasks
        think_budgets = _parse_csv_ints(args.think_budgets)
        best_of_n_values = _parse_csv_ints(args.best_of_n)
        mode = "full"

    loops = _parse_csv_ints(args.loops)
    val_texts = get_validation_texts()
    # Select balanced slice (1 code, 1 math, 1 logic when n_tasks=3)
    if n_tasks == 3:
        tasks = (
            get_eval_tasks(categories=["code"], limit=1)
            + get_eval_tasks(categories=["math"], limit=1)
            + get_eval_tasks(categories=["logic"], limit=1)
        )
    else:
        tasks = get_eval_tasks(limit=n_tasks)

    results: list[dict[str, Any]] = []

    if args.checkpoint:
        print(f"[bench] Benchmarking ReasonForge checkpoint: {args.checkpoint}", flush=True)
        res = benchmark_reasonforge(
            preset=None,
            checkpoint=args.checkpoint,
            loops=loops,
            val_texts=val_texts,
            tasks=tasks,
            prefill_len=prefill_len,
            decode_tokens=decode_tokens,
            task_max_new_tokens=task_max_new_tokens,
            think_budgets=think_budgets,
            best_of_n_values=best_of_n_values,
            device=device,
            dtype=dtype,
        )
        results.append(res)

    for preset in _parse_csv_strs(args.presets):
        print(f"[bench] Benchmarking ReasonForge preset: {preset}", flush=True)
        res = benchmark_reasonforge(
            preset=preset,
            checkpoint=None,
            loops=loops,
            val_texts=val_texts,
            tasks=tasks,
            prefill_len=prefill_len,
            decode_tokens=decode_tokens,
            task_max_new_tokens=task_max_new_tokens,
            think_budgets=think_budgets,
            best_of_n_values=best_of_n_values,
            device=device,
            dtype=dtype,
        )
        results.append(res)

    for model_id in _parse_csv_strs(args.hf_models):
        print(f"[bench] Benchmarking HF model: {model_id}", flush=True)
        res = benchmark_hf_model(
            model_id=model_id,
            val_texts=val_texts,
            tasks=tasks,
            prefill_len=prefill_len,
            decode_tokens=decode_tokens,
            task_max_new_tokens=task_max_new_tokens,
            device=device,
            dtype=dtype,
        )
        results.append(res)

    payload: dict[str, Any] = {
        "timestamp": _now_iso(),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": str(device),
            "dtype": str(dtype).replace("torch.", ""),
        },
        "config": {
            "mode": mode,
            "prefill_len": prefill_len,
            "decode_tokens": decode_tokens,
            "task_max_new_tokens": task_max_new_tokens,
            "n_tasks": len(tasks),
            "loops": loops,
            "think_budgets": think_budgets,
            "best_of_n": best_of_n_values,
        },
        "models": results,
    }

    md = render_markdown_report(payload)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[bench] Wrote JSON report: {out_p}", flush=True)

    if args.output_md:
        out_p = Path(args.output_md)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(md, encoding="utf-8")
        print(f"[bench] Wrote Markdown report: {out_p}", flush=True)
    else:
        print("\n" + md)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
