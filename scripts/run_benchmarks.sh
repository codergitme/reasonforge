#!/usr/bin/env bash
set -euo pipefail

# Wrapper script for ReasonForge benchmarking.
# Usage:
#   ./scripts/run_benchmarks.sh cpu_smoke [hf_models_csv]
#   ./scripts/run_benchmarks.sh gpu_full  [hf_models_csv] [checkpoint_path]
#
# Examples:
#   ./scripts/run_benchmarks.sh cpu_smoke
#   ./scripts/run_benchmarks.sh cpu_smoke "HuggingFaceTB/SmolLM2-135M"
#   ./scripts/run_benchmarks.sh gpu_full "HuggingFaceTB/SmolLM2-135M,HuggingFaceTB/SmolLM2-360M-Instruct,Qwen/Qwen2.5-Coder-0.5B-Instruct,deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B" checkpoints/base_final

MODE="${1:-cpu_smoke}"
HF_MODELS="${2:-}"
CKPT="${3:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-/home/antigravity/.venvs/reasonforge/bin/python}"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="$(command -v python3)"
fi

OUT_DIR="${REPO_ROOT}/benchmarks"
mkdir -p "${OUT_DIR}"

case "${MODE}" in
  cpu_smoke)
    echo "[run_benchmarks] Running CPU smoke benchmark..."
    CMD=(
      "${PYTHON}" -m reasonforge.benchmark
      --presets "tiny"
      --loops "1,2,4,8"
      --fast
      --device cpu
      --dtype fp32
      --output-json "${OUT_DIR}/cpu_smoke.json"
      --output-md "${OUT_DIR}/cpu_smoke.md"
    )
    if [[ -n "${HF_MODELS}" ]]; then
      CMD+=(--hf-models "${HF_MODELS}")
    fi
    if [[ -n "${CKPT}" ]]; then
      CMD+=(--checkpoint "${CKPT}")
    fi
    "${CMD[@]}"
    ;;

  gpu_full)
    DEFAULT_HF="HuggingFaceTB/SmolLM2-135M,HuggingFaceTB/SmolLM2-360M-Instruct,Qwen/Qwen2.5-Coder-0.5B-Instruct,deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    MODELS="${HF_MODELS:-${DEFAULT_HF}}"
    echo "[run_benchmarks] Running full GPU benchmark..."
    CMD=(
      "${PYTHON}" -m reasonforge.benchmark
      --presets "small,base"
      --loops "1,2,4,8,16"
      --think-budgets "0,128,256,512"
      --best-of-n "1,4,8"
      --prefill-len 512
      --decode-tokens 128
      --task-max-new-tokens 512
      --max-tasks 21
      --hf-models "${MODELS}"
      --device cuda
      --dtype bf16
      --output-json "${OUT_DIR}/gpu_full.json"
      --output-md "${OUT_DIR}/gpu_full.md"
    )
    if [[ -n "${CKPT}" ]]; then
      CMD+=(--checkpoint "${CKPT}")
    fi
    "${CMD[@]}"
    ;;

  *)
    echo "Unknown mode: ${MODE}. Use 'cpu_smoke' or 'gpu_full'." >&2
    exit 1
    ;;
esac
