#!/usr/bin/env bash
set -euo pipefail

# Stage-1 Pretraining launcher for ReasonForge (Muon + AdamW, WSD schedule).
# Usage:
#   ./scripts/train_pretrain.sh <preset>
# Presets: cpu_smoke | 1xA100 | 1xH100 | 8xH100

PRESET="${1:-cpu_smoke}"
PYTHON="${PYTHON:-/home/antigravity/.venvs/reasonforge/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

case "$PRESET" in
  cpu_smoke)
    echo "[ReasonForge] Running CPU smoke pretraining (tiny, synthetic data)..."
    "$PYTHON" -m reasonforge.train \
      --mode pretrain \
      --preset tiny \
      --data-source synthetic \
      --dtype fp32 \
      --seq-len 128 \
      --batch-size 4 \
      --grad-accum 1 \
      --max-steps 10 \
      --eval-every 5 \
      --log-every 1 \
      --save-dir checkpoints/pretrain_cpu_smoke
    ;;

  1xA100)
    # Target: small (127M unique) for ~3.5B-6.0B tokens in <10h on 1xA100 80GB (bf16).
    echo "[ReasonForge] Launching 1xA100 Stage-1 Pretraining (small, 127M)..."
    "$PYTHON" -m reasonforge.train \
      --mode pretrain \
      --config configs/small_1xa100.yaml \
      --preset small \
      --data-source hf \
      --tokenizer HuggingFaceTB/SmolLM2-135M \
      --dtype bf16 \
      --seq-len 2048 \
      --batch-size 16 \
      --grad-accum 8 \
      --max-steps 18000 \
      --warmup-ratio 0.03 \
      --decay-ratio 0.15 \
      --lr-muon 0.02 \
      --lr-adamw 3e-3 \
      --eval-every 500 \
      --log-every 20 \
      --compile \
      --save-dir checkpoints/pretrain_small_1xa100
    ;;

  1xH100)
    # Target: base (365M unique) for ~4.5B-8.0B tokens in <10h on 1xH100 80GB (bf16).
    echo "[ReasonForge] Launching 1xH100 Stage-1 Pretraining (base, 365M)..."
    "$PYTHON" -m reasonforge.train \
      --mode pretrain \
      --config configs/base_1xh100.yaml \
      --preset base \
      --data-source hf \
      --tokenizer HuggingFaceTB/SmolLM2-360M \
      --dtype bf16 \
      --seq-len 2048 \
      --batch-size 32 \
      --grad-accum 8 \
      --max-steps 12000 \
      --warmup-ratio 0.03 \
      --decay-ratio 0.15 \
      --lr-muon 0.02 \
      --lr-adamw 1.5e-3 \
      --eval-every 500 \
      --log-every 20 \
      --compile \
      --save-dir checkpoints/pretrain_base_1xh100
    ;;

  8xH100)
    # Target: large (1.19B unique) for ~9B-17B tokens in <10h on 8xH100 80GB (bf16).
    echo "[ReasonForge] Launching 8xH100 Stage-1 Pretraining (large, 1.19B)..."
    torchrun --standalone --nproc_per_node=8 -m reasonforge.train \
      --mode pretrain \
      --config configs/large_8xh100.yaml \
      --preset large \
      --data-source hf \
      --tokenizer HuggingFaceTB/SmolLM2-1.7B \
      --dtype bf16 \
      --seq-len 4096 \
      --batch-size 8 \
      --grad-accum 4 \
      --max-steps 12000 \
      --warmup-ratio 0.03 \
      --decay-ratio 0.15 \
      --lr-muon 0.015 \
      --lr-adamw 1e-3 \
      --eval-every 500 \
      --log-every 20 \
      --ddp \
      --compile \
      --grad-checkpointing \
      --save-dir checkpoints/pretrain_large_8xh100
    ;;

  *)
    echo "Unknown preset: $PRESET" >&2
    echo "Valid presets: cpu_smoke | 1xA100 | 1xH100 | 8xH100" >&2
    exit 1
    ;;
esac
