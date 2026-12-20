#!/bin/bash
# Chain-rule behavioural certificate for LoRA (src/chain_certify.py): Llama Guard 3 1B, BeaverTails,
# LoRA r = 1, seed 1, n = 8k (task 0: the run of the chain-rule pilot) and n = 25k (task 1).
# Traces code vs disagreement with the trained LoRA; certifies caps tau = 0.05-0.2. No training:
# one calibration Fisher per stage-1 resolution (6, at (A0, B_hat)) and forward passes.
#   -> <run>/chain_certify.json, <run>/chain_w_hat_tau<tau>.npy
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/32_chain_certify.sh
# DATASET=<HF name> runs the same on another dataset (its own calibration prompts and Fisher), e.g. Aegis:
#   DATASET=nvidia/Aegis-AI-Content-Safety-Dataset-2.0 ... sbatch scripts/isambard/32_chain_certify.sh
# ADAPTER=<run tag> (default lora_r1) picks the adapter, e.g. ADAPTER=vera_r256.

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-chaincert
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-1

export MODEL=meta-llama/Llama-Guard-3-1B DATASET="${DATASET:-PKU-Alignment/BeaverTails}"
source scripts/isambard/env.sh
NS=(8000 24984)
TD="$ROOT/sweep/${ADAPTER:-lora_r1}_n_${NS[$SLURM_ARRAY_TASK_ID]}_e6_s_1"
[[ -f "$TD/w.npz" ]] || { echo "No run at $TD" >&2; exit 1; }
# TAUS / EXTRA / OUT override the defaults, e.g. the tau sweep with every frontier point evaluated:
#   TAUS=0.1,0.12,0.15,0.17,0.2,0.3 EXTRA=--eval_frontier OUT=chain_certify_sweep.json sbatch ...
uv run python src/chain_certify.py --traj_dir "$TD" --taus "${TAUS:-0.05,0.1,0.15,0.2}" --m 2000 \
    --ms_report 500,1000 --max_heldout 2000 --batch_size 16 --out_name "${OUT:-chain_certify.json}" ${EXTRA:-}
echo "Job finished at $(date)"
