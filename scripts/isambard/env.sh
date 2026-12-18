#!/bin/bash
# Shared setup for the Isambard-AI jobs in this folder (header and modules as in run_test.sh).
# Each job sources it. One-off setup on a login node, from the repo root:
#   module load cray-python
#   curl -LsSf https://astral.sh/uv/install.sh | sh      # installs uv to ~/.local/bin
#   uv sync                                              # builds .venv (aarch64 wheels)
#   uv run huggingface-cli login                         # only needed for gated models

module load cray-python   # before set -u: module scripts may read unset variables
set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"

# Model weights and datasets: on project storage when there is one, else in home.
export HF_HOME="${HF_HOME:-${PROJECTDIR:-$HOME}/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECTDIR:-$HOME}/uv_cache}"
# vLLM's compile cache: every run merges a new model, so entries are never reused and it grew to
# 100 GB in home. Off; the rest that caches (Triton, torch) off the small home quota too.
export VLLM_DISABLE_COMPILE_CACHE=1
if [[ -n "${PROJECTDIR:-}" ]]; then
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECTDIR/cache}"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$XDG_CACHE_HOME/vllm}"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$XDG_CACHE_HOME/torchinductor}"
    mkdir -p "$XDG_CACHE_HOME"
fi
# Lamb et al.'s code queries the Hub when it loads tokenizers, so jobs run online by default.
# For a gated model already in the cache and no HF_TOKEN, submit with HF_HUB_OFFLINE=1.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TOKENIZERS_PARALLELISM=false
# Jobs use the .venv built by `uv sync` on the login node; never re-sync it from many jobs at once.
export UV_NO_SYNC=1

mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-}) started on $(hostname) at $(date) in $REPO_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# Llama Guard 3 is gated and our access was refused; Qwen3Guard is open (Apache 2.0).
MODEL="${MODEL:-Qwen/Qwen3Guard-Gen-0.6B}"
AEGIS="nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
BEAVERTAILS="PKU-Alignment/BeaverTails"
# DATASET (default Aegis 2.0) is only read by the jobs that take it (22-25); the others name theirs.
DATASET="${DATASET:-$AEGIS}"
ROOT="experiments/${DATASET##*/}/${MODEL##*/}"
echo "model $MODEL, dataset $DATASET -> $ROOT"
