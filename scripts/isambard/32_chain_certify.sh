#!/bin/bash
# Chain-rule behavioural certificate for LoRA (src/chain_certify.py): Llama Guard 3 1B, BeaverTails,
# LoRA r = 1, seed 1, n = 8k (task 0: the run of the chain-rule pilot) and n = 25k (task 1).
# Caps on disagreement with the trained LoRA (calibration prompts): tau = 0.05 and 0.1. No training:
# one extra calibration Fisher per tau (at (A0, B_hat)) and forward passes for the selection.
#   -> <run>/chain_certify.json, <run>/chain_w_hat_tau<tau>.npy
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/32_chain_certify.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-chaincert
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-1

export MODEL=meta-llama/Llama-Guard-3-1B DATASET=PKU-Alignment/BeaverTails
source scripts/isambard/env.sh
NS=(8000 24984)
TD="$ROOT/sweep/lora_r1_n_${NS[$SLURM_ARRAY_TASK_ID]}_e6_s_1"
[[ -f "$TD/w.npz" ]] || { echo "No run at $TD" >&2; exit 1; }
uv run python src/chain_certify.py --traj_dir "$TD" --taus 0.05,0.1 --m 2000 --ms_report 500,1000 \
    --max_heldout 2000 --batch_size 16
echo "Job finished at $(date)"
