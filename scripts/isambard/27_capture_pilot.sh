#!/bin/bash
# Pilot: do more calibration prompts capture more of the trained adapter? (src/calibration_capture.py)
# Llama Guard 3 1B on BeaverTails, runs n = 8k and 25k (seed 1), 4 adapters (task 0-3):
#   LoRA-XS r = 4 (reference), LoRA-XS r = 8, VeRA r = 256, LoRA r = 1.
# Calibration prompts N = 250 ... 16k (8k for VeRA / LoRA, memory) from BeaverTails' 330k_test
# (never used by the sweep), plus 1,000 unseen prompts; 4,000 of each run's own training prompts.
#   -> experiments/BeaverTails/Llama-Guard-3-1B/capture/<adapter tag>_s_1.json
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/27_capture_pilot.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-capture
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --time=10:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --array=0-3

export MODEL=meta-llama/Llama-Guard-3-1B DATASET=PKU-Alignment/BeaverTails
source scripts/isambard/env.sh
SPECS=("lora_xs 4 loraxs_r4" "lora_xs 8 loraxs_r8" "vera 256 vera_r256" "lora 1 lora_r1")
read -r ATYPE R TAG <<< "${SPECS[$SLURM_ARRAY_TASK_ID]}"
RUNS=()
for N in 8000 24984; do
    D="$ROOT/sweep/${TAG}_n_${N}_e6_s_1"
    [[ -f "$D/w.npz" ]] || { echo "No run at $D" >&2; exit 1; }
    RUNS+=("$D")
done
echo "$TAG: runs ${RUNS[*]}"
uv run python src/calibration_capture.py --base_model "$MODEL" --dataset_name "$DATASET" \
    --adapter_type "$ATYPE" --rank "$R" --seed 1 --runs "${RUNS[@]}" \
    --Ns 250,500,1000,2000,4000,8000,16000 --n_unseen 1000 --max_train 4000
echo "Job finished at $(date)"
