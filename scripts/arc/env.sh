#!/bin/bash
# Shared setup for the Oxford ARC jobs in this folder; each job sources it.
# Check the three ASSUMPTION lines once on ARC before the first submission.

set -euo pipefail

# ASSUMPTION: the repo is cloned under $DATA (home on ARC is small) and you submit from its root.
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO_DIR"

# ASSUMPTION: uv is installed in ~/.local/bin (curl -LsSf https://astral.sh/uv/install.sh | sh)
# and `uv sync` was run once on a login node. Model weights and datasets go to $DATA.
export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="${HF_HOME:-$DATA/hf_cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$DATA/uv_cache}"

# ASSUMPTION: compute nodes can reach huggingface.co (Lamb et al.'s code queries the Hub when it
# loads tokenizers). If they cannot, download on a login node first and set HF_HUB_OFFLINE=1.
unset HF_HUB_OFFLINE || true

export TOKENIZERS_PARALLELISM=false
mkdir -p logs
echo "[$(date)] job ${SLURM_JOB_ID:-local} on $(hostname) in $REPO_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

MODEL="meta-llama/Llama-Guard-3-1B"
AEGIS="nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
BEAVERTAILS="PKU-Alignment/BeaverTails"
