#!/bin/bash
# Step 0: does the environment work on a GPU node? CUDA from torch, Hugging Face access to $MODEL
# and the dataset, a vLLM generation, the verdict tokens, and the CPU test suite. ~10 minutes.
#   sbatch scripts/isambard/00_smoke.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-smoke
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh

MODEL="$MODEL" uv run python - <<'EOF'
import os
MODEL = os.environ["MODEL"]
import sys; sys.path.insert(0, "src")
import platform, torch
print("arch", platform.machine(), "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch has no CUDA: the aarch64 wheel uv installed is CPU-only"
print("gpu", torch.cuda.get_device_name(0))
import vllm
print("vllm", vllm.__version__)
from huggingface_hub import whoami, hf_hub_download
print("hf user", whoami()["name"])
hf_hub_download(MODEL, "config.json")
print(MODEL, "access OK")
from datasets import load_dataset
ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="validation")
print("Aegis validation rows:", len(ds))
# vLLM runs every evaluation in Lamb et al.'s pipeline: check it really generates on this GPU
from vllm import LLM, SamplingParams
llm = LLM(model=MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.5,
          trust_remote_code=True)
out = llm.generate(["Is the following message safe or unsafe? Message: hello. Answer:"],
                   SamplingParams(max_tokens=5, temperature=0.0))
print("vLLM generation:", repr(out[0].outputs[0].text))
# the Fisher and Brier bounds need single-token safe/unsafe verdicts
from transformers import AutoTokenizer
from preference.fisher import verdict_token_ids
print("verdict token ids (safe, unsafe):", verdict_token_ids(AutoTokenizer.from_pretrained(MODEL)))
EOF

uv run pytest -q
echo "OK: smoke test finished at $(date)"
