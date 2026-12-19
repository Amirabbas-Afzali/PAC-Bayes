#!/bin/bash
# Feasibility: project trained VeRA / LoRA updates onto pi_ref's LoRA-XS frames (r = 8, 16, 32) in
# closed form (src/frame_projection.py) and measure training / held-out error of each projection.
# Llama Guard 3 1B, seed 1: {Aegis 2.0, BeaverTails} x {VeRA r = 256, LoRA r = 1} x n in {8k, 25k}
# (8 tasks). No training: forward passes only.
#   -> <run>/projection.json, <run>/projected_loraxs_r<r>.npz
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/28_frame_projection.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-project
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-7

DATASETS=(nvidia/Aegis-AI-Content-Safety-Dataset-2.0 PKU-Alignment/BeaverTails)
TAGS=(vera_r256 lora_r1)
NS=(8000 24984)
i=$SLURM_ARRAY_TASK_ID
export MODEL=meta-llama/Llama-Guard-3-1B DATASET=${DATASETS[$(( i / 4 ))]}
TAG=${TAGS[$(( i / 2 % 2 ))]}
N=${NS[$(( i % 2 ))]}
source scripts/isambard/env.sh
TD="$ROOT/sweep/${TAG}_n_${N}_e6_s_1"
[[ -f "$TD/w.npz" ]] || { echo "No run at $TD" >&2; exit 1; }
echo "$TAG, n = $N -> LoRA-XS frames: $TD"
uv run python src/frame_projection.py --traj_dir "$TD" --ranks 8,16,32 --max_heldout 2000 \
    --n_kl 256 --batch_size 16
echo "Job finished at $(date)"
