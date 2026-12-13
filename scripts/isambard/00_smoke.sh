#!/bin/bash
# Step 0: does the environment work on a GPU node? CUDA from torch, Hugging Face access to $MODEL
# and the dataset, a vLLM generation, the verdict tokens, and the CPU test suite. ~10 minutes.
#   sbatch scripts/isambard/00_smoke.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-smoke
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh

uv run python src/smoke_check.py --model "$MODEL"

uv run pytest -q
echo "OK: smoke test finished at $(date)"
