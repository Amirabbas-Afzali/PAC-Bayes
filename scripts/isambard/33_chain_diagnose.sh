#!/bin/bash
# Where does the chain-rule code lose behaviour? (src/chain_diagnose.py; reporting only, no rounding)
# Llama Guard 3 1B, seed 1: {BeaverTails, Aegis} x {LoRA r = 1, VeRA r = 256} x n = {8k, 25k}.
# Per task: two stage-2 calibration Fishers + forward passes of 7 models (~15-30 min).
#   -> <run>/chain_diagnose.json
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/33_chain_diagnose.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-chaindiag
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-7

i=$SLURM_ARRAY_TASK_ID
SETS=(PKU-Alignment/BeaverTails nvidia/Aegis-AI-Content-Safety-Dataset-2.0)
ADS=(lora_r1 vera_r256)
NS=(8000 24984)
export MODEL=meta-llama/Llama-Guard-3-1B DATASET="${SETS[$((i / 4))]}"
source scripts/isambard/env.sh
TD="$ROOT/sweep/${ADS[$(((i / 2) % 2))]}_n_${NS[$((i % 2))]}_e6_s_1"
[[ -f "$TD/w.npz" ]] || { echo "No run at $TD" >&2; exit 1; }
uv run python src/chain_diagnose.py --traj_dir "$TD" --m 2000 --max_heldout 2000 --batch_size 16
echo "Job finished at $(date)"
