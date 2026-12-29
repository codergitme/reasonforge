#!/usr/bin/env bash
set -euo pipefail

# Stage-2 Reasoning SFT + Stage-3 GRPO RL launcher for ReasonForge.
# Usage:
#   ./scripts/train_reasoning.sh <preset> [resume_checkpoint_dir]
# Presets: cpu_smoke | 1xA100 | 1xH100 | 8xH100

PRESET="${1:-cpu_smoke}"
RESUME="${2:-}"
PYTHON="${PYTHON:-/home/antigravity/.venvs/reasonforge/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

RESUME_ARG=()
if [[ -n "$RESUME" ]]; then
  RESUME_ARG=(--resume "$RESUME")
fi

case "$PRESET" in
  cpu_smoke)
    echo "[ReasonForge] Running CPU smoke Stage-2 SFT + Stage-3 GRPO..."
    "$PYTHON" -m reasonforge.train \
      --mode sft \
      --preset tiny \
      --data-source synthetic \
      --dtype fp32 \
      --seq-len 192 \
      --batch-size 4 \
      --max-steps 6 \
      --eval-every 6 \
      --log-every 1 \
      --no-muon \
      "${RESUME_ARG[@]}" \
      --save-dir checkpoints/sft_cpu_smoke

    "$PYTHON" -m reasonforge.rl_grpo \
      --preset tiny \
      --checkpoint checkpoints/sft_cpu_smoke/model.pt \
      --steps 3 \
      --prompts-per-step 2 \
      --group-size 4 \
      --max-new-tokens 16 \
      --save-dir checkpoints/grpo_cpu_smoke
    ;;

  1xA100)
    echo "[ReasonForge] Launching 1xA100 Stage-2 SFT + Stage-3 GRPO (small, 127M)..."
    "$PYTHON" -m reasonforge.train \
      --mode sft \
      --config configs/small_1xa100.yaml \
      --preset small \
      --data-source hf \
      --tokenizer HuggingFaceTB/SmolLM2-135M \
      --dtype bf16 \
      --seq-len 2048 \
      --batch-size 8 \
      --grad-accum 8 \
      --max-steps 2000 \
      --lr-adamw 2e-4 \
      --no-muon \
      "${RESUME_ARG[@]}" \
      --save-dir checkpoints/sft_small_1xa100

    "$PYTHON" -m reasonforge.rl_grpo \
      --config configs/small_1xa100.yaml \
      --checkpoint checkpoints/sft_small_1xa100/model.pt \
      --steps 200 \
      --prompts-per-step 4 \
      --group-size 8 \
      --max-new-tokens 256 \
      --lr 2e-5 \
      --kl-coef 0.04 \
      --save-dir checkpoints/grpo_small_1xa100
    ;;

  1xH100)
    echo "[ReasonForge] Launching 1xH100 Stage-2 SFT + Stage-3 GRPO (base, 365M)..."
    "$PYTHON" -m reasonforge.train \
      --mode sft \
      --config configs/base_1xh100.yaml \
      --preset base \
      --data-source hf \
      --tokenizer HuggingFaceTB/SmolLM2-360M \
      --dtype bf16 \
      --seq-len 2048 \
      --batch-size 16 \
      --grad-accum 8 \
      --max-steps 3000 \
      --lr-adamw 1.5e-4 \
      --no-muon \
      "${RESUME_ARG[@]}" \
      --save-dir checkpoints/sft_base_1xh100

    "$PYTHON" -m reasonforge.rl_grpo \
      --config configs/base_1xh100.yaml \
      --checkpoint checkpoints/sft_base_1xh100/model.pt \
      --steps 300 \
      --prompts-per-step 8 \
      --group-size 8 \
      --max-new-tokens 384 \
      --lr 1.5e-5 \
      --kl-coef 0.04 \
      --save-dir checkpoints/grpo_base_1xh100
    ;;

  8xH100)
    echo "[ReasonForge] Launching 8xH100 Stage-2 SFT + Stage-3 GRPO (large, 1.19B)..."
    torchrun --standalone --nproc_per_node=8 -m reasonforge.train \
      --mode sft \
      --config configs/large_8xh100.yaml \
      --preset large \
      --data-source hf \
      --tokenizer HuggingFaceTB/SmolLM2-1.7B \
      --dtype bf16 \
      --seq-len 4096 \
      --batch-size 4 \
      --grad-accum 8 \
      --max-steps 3000 \
      --lr-adamw 1e-4 \
      --no-muon \
      --ddp \
      --grad-checkpointing \
      "${RESUME_ARG[@]}" \
      --save-dir checkpoints/sft_large_8xh100

    "$PYTHON" -m reasonforge.rl_grpo \
      --config configs/large_8xh100.yaml \
      --checkpoint checkpoints/sft_large_8xh100/model.pt \
      --steps 400 \
      --prompts-per-step 8 \
      --group-size 8 \
      --max-new-tokens 512 \
      --lr 1e-5 \
      --kl-coef 0.04 \
      --save-dir checkpoints/grpo_large_8xh100
    ;;

  *)
    echo "Unknown preset: $PRESET" >&2
    echo "Valid presets: cpu_smoke | 1xA100 | 1xH100 | 8xH100" >&2
    exit 1
    ;;
esac
