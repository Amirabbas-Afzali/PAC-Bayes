#!/bin/bash
# Pilot: chain-rule behavioural code for LoRA (src/chain_rule_pilot.py). One run: Llama Guard 3 1B,
# BeaverTails, LoRA r = 1, n = 8k, seed 1 (the run of the calibration-prompt pilot). Gradients w.r.t.
# A at the model (A0, B) on up to 8k calibration prompts (BeaverTails' test split), 1k unseen and 4k
# of the run's training prompts. Forward/backward passes only.
#   -> experiments/BeaverTails/Llama-Guard-3-1B/sweep/lora_r1_n_8000_e6_s_1/chain_rule_pilot.json
#   HF_HUB_OFFLINE=1 sbatch scripts/isambard/31_chain_rule_pilot.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-chain
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

export MODEL=meta-llama/Llama-Guard-3-1B DATASET=PKU-Alignment/BeaverTails
source scripts/isambard/env.sh
TD="$ROOT/sweep/lora_r1_n_8000_e6_s_1"
[[ -f "$TD/w.npz" ]] || { echo "No run at $TD" >&2; exit 1; }
uv run python src/chain_rule_pilot.py --traj_dir "$TD" --Ns 250,500,1000,2000,4000,8000 \
    --n_unseen 1000 --max_train 4000
echo "Job finished at $(date)"
