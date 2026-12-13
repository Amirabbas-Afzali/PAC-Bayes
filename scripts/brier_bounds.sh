#!/bin/bash
# Brier-score bounds for the run produced by lora_gt.sh.
uv run python src/run_brier_bounds.py \
    --run_dir experiments/Egida/Llama-Guard-3-1B/tinylora_u2_svdr4_tied_n_792_s_1
