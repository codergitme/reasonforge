"""CLI training pipeline for ReasonForge (Stage-1 pretraining & Stage-2 SFT).

Features:
- Supports ``--mode pretrain`` (packed LM pretraining with Muon + AdamW and WSD
  schedule) and ``--mode sft`` (assistant-only loss masking on
  ``<think>...</think><answer>...</answer>``).
- Supports ``--data-source synthetic`` (zero-download offline smoke/dev runs) and
  ``--data-source hf`` (Hugging Face streaming datasets).
- Supports ``fp32``, ``bf16``, ``fp16`` autocast, gradient accumulation,
  ``--compile``, ``--grad-checkpointing``, and ``--ddp``.
- Logs step, loss, lm_loss, aux_loss, lr, grad_norm, tokens/sec, avg_loops, ETA.
- Atomic checkpoint saving (``model.pt``, ``config.json``, ``metrics.json``,
  ``trainer_state.pt``) with full resume support.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from .config import ReasonForgeConfig
from .data import HFStreamingDataset, ReasonForgeTokenizer, SyntheticCodeLogicDataset
from .model import ReasonForge
from .optim import MuonAdamW, WSDScheduler, build_optimizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("reasonforge.train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_save_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_torch(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    save_dir: Path,
    model: ReasonForge,
    config: ReasonForgeConfig,
    optimizer: MuonAdamW,
    scheduler: WSDScheduler,
    step: int,
    metrics: List[Dict[str, Any]],
) -> None:
    """Atomically save model weights, config, metrics, and trainer state."""
    save_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DDP) else model
    _atomic_save_torch(save_dir / "model.pt", raw_model.state_dict())
    _atomic_save_json(save_dir / "config.json", config.to_dict())
    _atomic_save_json(save_dir / "metrics.json", metrics)
    _atomic_save_torch(
        save_dir / "trainer_state.pt",
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "rng_python": random.getstate(),
        },
    )


def load_checkpoint(
    resume_path: Path,
    model: ReasonForge,
    optimizer: Optional[MuonAdamW] = None,
    scheduler: Optional[WSDScheduler] = None,
    map_location: str | torch.device = "cpu",
) -> Tuple[int, List[Dict[str, Any]]]:
    """Load model (and optionally optimizer/scheduler) state from a checkpoint dir."""
    ckpt_dir = resume_path if resume_path.is_dir() else resume_path.parent
    model_file = ckpt_dir / "model.pt" if resume_path.is_dir() else resume_path
    state_dict = torch.load(model_file, map_location=map_location, weights_only=True)
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.load_state_dict(state_dict, strict=True)

    step = 0
    metrics: List[Dict[str, Any]] = []
    trainer_file = ckpt_dir / "trainer_state.pt"
    if trainer_file.exists():
        ts = torch.load(trainer_file, map_location=map_location, weights_only=False)
        step = int(ts.get("step", 0))
        if optimizer is not None and "optimizer" in ts:
            optimizer.load_state_dict(ts["optimizer"])
        if scheduler is not None and "scheduler" in ts:
            scheduler.load_state_dict(ts["scheduler"])
        if "rng_torch" in ts:
            torch.set_rng_state(ts["rng_torch"].cpu())
        if "rng_python" in ts:
            random.setstate(ts["rng_python"])

    metrics_file = ckpt_dir / "metrics.json"
    if metrics_file.exists():
        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        except Exception:
            metrics = []

    return step, metrics


def _get_autocast_ctx(device: torch.device, dtype_str: str):
    if dtype_str == "fp32" or device.type == "cpu" and dtype_str == "fp16":
        return nullcontext()
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def _format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "?"
    s = int(round(seconds))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


@torch.no_grad()
def evaluate(
    model: ReasonForge,
    val_loader: DataLoader,
    device: torch.device,
    dtype_str: str,
    max_batches: int = 8,
    num_loops: Optional[int] = None,
) -> Dict[str, float]:
    """Run a lightweight validation pass and return loss, lm_loss, aux_loss, ppl."""
    raw_model = model.module if isinstance(model, DDP) else model
    was_training = raw_model.training
    raw_model.eval()

    total_loss = 0.0
    total_lm = 0.0
    total_aux = 0.0
    count = 0

    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with _get_autocast_ctx(device, dtype_str):
            out = raw_model(input_ids, labels=labels, num_loops=num_loops)
        total_loss += float(out.loss.item())
        total_lm += float(out.lm_loss.item()) if out.lm_loss is not None else float(out.loss.item())
        total_aux += float(out.aux_loss.item()) if out.aux_loss is not None else 0.0
        count += 1

    if was_training:
        raw_model.train()

    if count == 0:
        return {"val_loss": float("nan"), "val_lm_loss": float("nan"), "val_aux_loss": 0.0, "val_ppl": float("nan")}

    mean_loss = total_loss / count
    mean_lm = total_lm / count
    mean_aux = total_aux / count
    return {
        "val_loss": mean_loss,
        "val_lm_loss": mean_lm,
        "val_aux_loss": mean_aux,
        "val_ppl": math.exp(min(20.0, mean_lm)),
    }


def _preset_defaults(preset: str, mode: str) -> Dict[str, float]:
    """Default optimizer hyperparameters aligned with ARCHITECTURE_DECISION.md."""
    if mode == "sft":
        return {"lr_muon": 0.0, "lr_adamw": 2e-4, "weight_decay": 0.01}
    table = {
        "tiny": {"lr_muon": 0.0, "lr_adamw": 1e-3, "weight_decay": 0.05},
        "small": {"lr_muon": 0.02, "lr_adamw": 3e-3, "weight_decay": 0.01},
        "base": {"lr_muon": 0.02, "lr_adamw": 1.5e-3, "weight_decay": 0.01},
        "large": {"lr_muon": 0.015, "lr_adamw": 1e-3, "weight_decay": 0.01},
    }
    return table.get(preset, {"lr_muon": 0.02, "lr_adamw": 3e-3, "weight_decay": 0.01})


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ReasonForge Training Pipeline (Pretrain & SFT)")
    parser.add_argument("--mode", choices=["pretrain", "sft"], default="pretrain")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--preset", type=str, default="tiny", help="Model preset name (tiny, small, base, large).")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile.")
    parser.add_argument("--grad-checkpointing", action="store_true", help="Enable activation checkpointing if supported.")
    parser.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel.")
    parser.add_argument("--data-source", choices=["synthetic", "hf"], default="synthetic")
    parser.add_argument("--tokenizer", type=str, default="byte", help="HF tokenizer name or 'byte' for offline.")
    parser.add_argument("--num-samples", type=int, default=256, help="Synthetic dataset size.")
    parser.add_argument("--save-dir", type=str, default="checkpoints/run")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint directory or model.pt to resume from.")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-muon", type=float, default=None)
    parser.add_argument("--lr-adamw", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--no-muon", action="store_true", help="Disable Muon and train all params with AdamW.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--decay-ratio", type=float, default=0.15)
    parser.add_argument("--decay-type", choices=["cosine", "sqrt", "linear"], default="cosine")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-loops", type=int, default=None, help="Override recurrent loop depth (None = random during train).")
    parser.add_argument("--tbptt-loops", type=int, default=None, help="Override truncated BPTT depth.")
    return parser


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = build_arg_parser().parse_args(argv)

    # Distributed setup
    rank = 0
    world_size = 1
    local_rank = 0
    if args.ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed + rank)

    # Config & tokenizer
    if args.config is not None:
        config = ReasonForgeConfig.from_yaml(args.config)
    else:
        config = ReasonForgeConfig.from_preset(args.preset)

    if args.seq_len > config.max_seq_len:
        if is_main:
            logger.warning("Clamping seq_len %d -> config.max_seq_len %d", args.seq_len, config.max_seq_len)
        args.seq_len = config.max_seq_len

    tokenizer = ReasonForgeTokenizer(args.tokenizer)
    tokenizer.sync_config(config)

    # Model
    model = ReasonForge(config).to(device)
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    param_info = model.count_parameters()
    if is_main:
        logger.info(
            "ReasonForge [%s] mode=%s device=%s dtype=%s | unique=%.2fM eff=%.2fM | FLOPs/tok=%.3fGF",
            args.config or args.preset,
            args.mode,
            device,
            args.dtype,
            param_info["unique_params"] / 1e6,
            param_info["effective_params"] / 1e6,
            model.estimate_flops_per_token() / 1e9,
        )

    # Datasets
    if args.data_source == "synthetic":
        train_ds = SyntheticCodeLogicDataset(
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            num_samples=args.num_samples,
            mode=args.mode,
            seed=args.seed,
        )
        val_ds = SyntheticCodeLogicDataset(
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            num_samples=max(32, args.num_samples // 8),
            mode=args.mode,
            seed=args.seed + 10_000,
        )
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if args.ddp else None
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            drop_last=False,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    else:
        train_ds_iter = HFStreamingDataset(
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            seed=args.seed + rank,
        )
        train_loader = DataLoader(train_ds_iter, batch_size=args.batch_size)
        val_ds = SyntheticCodeLogicDataset(
            tokenizer=tokenizer,
            seq_len=args.seq_len,
            num_samples=64,
            mode=args.mode,
            seed=args.seed + 99_999,
        )
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        sampler = None

    # Optimizer & WSD schedule
    defaults = _preset_defaults(args.preset, args.mode)
    lr_muon = 0.0 if args.no_muon else (args.lr_muon if args.lr_muon is not None else defaults["lr_muon"])
    lr_adamw = args.lr_adamw if args.lr_adamw is not None else defaults["lr_adamw"]
    weight_decay = args.weight_decay if args.weight_decay is not None else defaults["weight_decay"]

    optimizer = build_optimizer(
        model=model,
        lr_muon=lr_muon,
        lr_adamw=lr_adamw,
        weight_decay=weight_decay,
        use_muon=(not args.no_muon and lr_muon > 0.0),
    )
    scheduler = WSDScheduler(
        optimizer=optimizer,
        total_steps=args.max_steps,
        warmup_ratio=args.warmup_ratio,
        decay_ratio=args.decay_ratio,
        decay_type=args.decay_type,
    )

    # Optional resume
    start_step = 0
    metrics_history: List[Dict[str, Any]] = []
    if args.resume is not None:
        start_step, metrics_history = load_checkpoint(
            Path(args.resume),
            model=model,
            optimizer=optimizer if args.mode != "sft" else None,
            scheduler=scheduler if args.mode != "sft" else None,
            map_location=device,
        )
        if args.mode == "sft":
            start_step = 0
        if is_main:
            logger.info("Resumed from %s at step %d", args.resume, start_step)

    if args.ddp:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)

    if args.compile and hasattr(torch, "compile"):
        if is_main:
            logger.info("Compiling model with torch.compile...")
        model = torch.compile(model)

    scaler = (
        torch.amp.GradScaler("cuda")
        if (args.dtype == "fp16" and device.type == "cuda")
        else None
    )

    # Training loop
    model.train()
    save_dir = Path(args.save_dir)
    train_iter = iter(train_loader)
    epoch = 0
    t_start = time.perf_counter()
    total_tokens = 0
    last_metrics: Dict[str, Any] = {}

    def next_batch() -> Dict[str, torch.Tensor]:
        nonlocal train_iter, epoch
        try:
            return next(train_iter)
        except StopIteration:
            epoch += 1
            if sampler is not None:
                sampler.set_epoch(epoch)
            train_iter = iter(train_loader)
            return next(train_iter)

    for step in range(start_step + 1, args.max_steps + 1):
        step_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_lm = 0.0
        step_aux = 0.0
        step_loops: List[int] = []
        step_tokens = 0

        for _ in range(args.grad_accum):
            batch = next_batch()
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            step_tokens += int(input_ids.numel()) * world_size

            with _get_autocast_ctx(device, args.dtype):
                out = model(
                    input_ids,
                    labels=labels,
                    num_loops=args.num_loops,
                    tbptt_loops=args.tbptt_loops,
                )
                loss = out.loss / args.grad_accum

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_loss += float(out.loss.item()) / args.grad_accum
            step_lm += (float(out.lm_loss.item()) if out.lm_loss is not None else float(out.loss.item())) / args.grad_accum
            step_aux += (float(out.aux_loss.item()) if out.aux_loss is not None else 0.0) / args.grad_accum
            if out.num_loops is not None:
                step_loops.append(int(out.num_loops))

        if scaler is not None:
            scaler.unscale_(optimizer.adamw if optimizer.adamw is not None else optimizer._optimizers[0])

        unique_params = [p for g in optimizer.param_groups for p in g["params"]]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(unique_params, args.grad_clip).item())

        if scaler is not None:
            for opt in optimizer._optimizers:
                scaler.step(opt)
            scaler.update()
        else:
            optimizer.step()

        scheduler.step(step - 1)

        step_dt = max(1e-6, time.perf_counter() - step_t0)
        total_tokens += step_tokens
        tok_per_sec = step_tokens / step_dt
        elapsed = time.perf_counter() - t_start
        done_steps = step - start_step
        eta = (elapsed / max(1, done_steps)) * (args.max_steps - step)
        avg_loops = sum(step_loops) / len(step_loops) if step_loops else float(config.default_loops)
        lrs = optimizer.get_lrs()

        rec: Dict[str, Any] = {
            "step": step,
            "loss": round(step_loss, 5),
            "lm_loss": round(step_lm, 5),
            "aux_loss": round(step_aux, 6),
            "lr_adamw": lrs.get("adamw", 0.0),
            "lr_muon": lrs.get("muon", 0.0),
            "grad_norm": round(grad_norm, 4),
            "tokens_per_sec": round(tok_per_sec, 1),
            "avg_loops": round(avg_loops, 2),
        }
        last_metrics = rec

        if is_main and (step % args.log_every == 0 or step == 1 or step == args.max_steps):
            lr_str = (
                f"muon={lrs['muon']:.2e} adamw={lrs['adamw']:.2e}"
                if "muon" in lrs and "adamw" in lrs
                else f"lr={next(iter(lrs.values()), 0.0):.2e}"
            )
            logger.info(
                "step %4d/%d | loss=%.4f (lm=%.4f aux=%.4f) | %s | gnorm=%.3f | loops=%.1f | %.0f tok/s | ETA %s",
                step,
                args.max_steps,
                step_loss,
                step_lm,
                step_aux,
                lr_str,
                grad_norm,
                avg_loops,
                tok_per_sec,
                _format_eta(eta),
            )

        if is_main and args.eval_every > 0 and (step % args.eval_every == 0 or step == args.max_steps):
            eval_res = evaluate(
                model=model,
                val_loader=val_loader,
                device=device,
                dtype_str=args.dtype,
                num_loops=args.num_loops or config.default_loops,
            )
            rec.update({k: round(v, 5) for k, v in eval_res.items()})
            logger.info(
                "  [eval step %d] val_loss=%.4f val_lm=%.4f val_ppl=%.2f",
                step,
                eval_res["val_loss"],
                eval_res["val_lm_loss"],
                eval_res["val_ppl"],
            )

        if is_main:
            metrics_history.append(rec)

    if is_main:
        save_checkpoint(
            save_dir=save_dir,
            model=model,
            config=config,
            optimizer=optimizer,
            scheduler=scheduler,
            step=args.max_steps,
            metrics=metrics_history,
        )
        logger.info("Saved checkpoint to %s (total tokens: %d)", save_dir, total_tokens)

    if args.ddp:
        dist.destroy_process_group()

    return last_metrics


if __name__ == "__main__":
    main()
