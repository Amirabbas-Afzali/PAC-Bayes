#!/bin/bash
# Shared setup for the Isambard-AI jobs in this folder (header and modules as in run_test.sh).
# Each job sources it. One-off setup on a login node, from the repo root:
#   module load cray-python
#   curl -LsSf https://astral.sh/uv/install.sh | sh      # installs uv to ~/.local/bin
#   uv sync                                              # builds .venv (aarch64 wheels)
#   uv run huggingface-cli login                         # after accepting the Llama Guard licence

module load cray-python   # before set -u: module scripts may read unset variables
set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"
export PATH="$HOME/.local/bin:$PATH"

# Model weights and datasets: on project storage when there is one, else in home.
export HF_HOME="${HF_HOME:-${PROJECTDIR:-$HOME}/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECTDIR:-$HOME}/uv_cache}"
# Lamb et al.'s code queries the Hub when it loads tokenizers, so keep online mode.
unset HF_HUB_OFFLINE || true
export TOKENIZERS_PARALLELISM=false

mkdir -p logs
echo "Job ${SLURM_JOB_ID:-local} (${SLURM_JOB_NAME:-}) started on $(hostname) at $(date) in $REPO_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

MODEL="meta-llama/Llama-Guard-3-1B"
AEGIS="nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
BEAVERTAILS="PKU-Alignment/BeaverTails"
ROOT="experiments/Aegis-AI-Content-Safety-Dataset-2.0/Llama-Guard-3-1B"
