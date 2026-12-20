#!/bin/bash
# Three-stage chain-rule certificate (src/chain3_certify.py): B in pi_ref's metric, A - A0 at (A0, B1),
# then B - B1 again at (A_hat, B1), where B acts through the moved A. Llama Guard 3 1B, seed 1:
# {BeaverTails, Aegis} x {LoRA r = 1, VeRA r = 256} x n = {8k, 25k}; every frontier point evaluated.
# Per task: 12 calibration Fishers + forward passes (~2 h).
#   -> <run>/chain3_certify.json
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/34_chain3_certify.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-chain3
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=08:00:00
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
uv run python src/chain3_certify.py --traj_dir "$TD" --m 2000 --ms_report 500,1000 --max_heldout 2000 \
    --batch_size 16 --eval_frontier
echo "Job finished at $(date)"
