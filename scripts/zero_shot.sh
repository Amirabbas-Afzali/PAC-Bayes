#!/bin/bash
# Zero-shot baseline: the judge without an adapter.
uv run python src/eval_baseline.py --base_model meta-llama/Llama-Guard-3-1B --dataset_name HPAI-BSC/Egida
