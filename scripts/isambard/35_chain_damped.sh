#!/bin/bash
# Two-stage chain-rule certificate with a damped stage 1 (src/chain_certify.py --damps): B's part
# outside the calibration span is kept at a floor precision (lambda = c tr(F) / u) instead of
# dropped. Same 8 runs as job 34; every frontier point evaluated. Per task: 18 calibration Fishers
# (3 dampings x 6 stage-1 resolutions) + forward passes (~3 h).
#   -> <run>/chain_certify_damped.json
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/35_chain_damped.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-chaindamp
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=12:00:00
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
uv run python src/chain_certify.py --traj_dir "$TD" --damps 1e-3,1e-2,1e-1 \
    --taus 0.05,0.1,0.12,0.15,0.17,0.2,0.3 --m 2000 --ms_report 500,1000 --max_heldout 2000 \
    --batch_size 16 --eval_frontier --out_name chain_certify_damped.json
echo "Job finished at $(date)"
