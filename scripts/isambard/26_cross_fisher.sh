#!/bin/bash
# Cross-dataset calibration prompts: re-certify finished sweep runs with the Fisher (the prior) of
# the SAME model, adapter and seed computed from the OTHER dataset's calibration prompts (Aegis runs
# with BeaverTails' prompts and vice versa). Everything else stays on the run's own dataset: S, the
# training error, the 2,000 fresh prompts for D, the held-out error. No training, no new Fisher.
# 144 tasks: 2 models x 2 datasets x 4 adapters x n in {1k, 4k, 25k} x 3 seeds.
#   -> <run>/select_xfisher.json, <run>/preserve_xfisher.json (tau = 0.05, D on 500/1,000/2,000)
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/26_cross_fisher.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-xfisher
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-143%30

MODELS=(meta-llama/Llama-Guard-3-1B Qwen/Qwen3Guard-Gen-0.6B)
DATASETS=(nvidia/Aegis-AI-Content-Safety-Dataset-2.0 PKU-Alignment/BeaverTails)
TAGS=(loraxs_r2 loraxs_r4 loraxs_r8 tinylora_u4_svdr4_tied)
XNS=(1000 4000 24984)
i=$SLURM_ARRAY_TASK_ID
SEED=$(( i % 3 + 1 ))
N=${XNS[$(( i / 3 % 3 ))]}
TAG=${TAGS[$(( i / 9 % 4 ))]}
d=$(( i / 36 % 2 ))
export MODEL=${MODELS[$(( i / 72 ))]} DATASET=${DATASETS[$d]}
OTHER=${DATASETS[$(( 1 - d ))]}
source scripts/isambard/env.sh

TD="$ROOT/sweep/${TAG}_n_${N}_e6_s_${SEED}"
FD="experiments/${OTHER##*/}/${MODEL##*/}/fisher/${TAG}_s_${SEED}"
echo "$TAG, n = $N, seed $SEED: run $TD, Fisher from ${OTHER##*/}: $FD"
[[ -f "$TD/w.npz" ]] || { echo "No run at $TD" >&2; exit 1; }
[[ -f "$FD/fisher.npz" ]] || { echo "No Fisher at $FD" >&2; exit 1; }

if [[ ! -f "$TD/select_xfisher.json" ]]; then
    uv run python src/select_certify.py --traj_dir "$TD" --fisher_dir "$FD" --exact_top 1 \
        --grad_dtype float32 --grad_batch_size 4 --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --out_name select_xfisher.json
fi
if [[ ! -f "$TD/preserve_xfisher.json" ]]; then
    uv run python src/preserve_certify.py --traj_dir "$TD" --taus 0.05 --m 2000 --ms_report 500,1000 \
        --max_heldout 2000 --n_kl 256 --batch_size 16 \
        --select_name select_xfisher.json --out_name preserve_xfisher.json
fi
echo "Job finished at $(date)"
