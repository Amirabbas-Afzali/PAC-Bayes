#!/bin/bash
# Step 0: does the environment work on a GPU node? CUDA from torch, vLLM import, Hugging Face access
# to the gated model and the dataset, and the CPU test suite. Run this first; ~10 minutes.
#   sbatch scripts/isambard/00_smoke.sh

#SBATCH --account=brics.u6aes
#SBATCH --job-name=pb-smoke
#SBATCH --output=logs/%x_%j.out
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1

source scripts/isambard/env.sh

uv run python - <<'EOF'
import platform, torch
print("arch", platform.machine(), "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch has no CUDA: the aarch64 wheel uv installed is CPU-only"
print("gpu", torch.cuda.get_device_name(0))
import vllm
print("vllm", vllm.__version__)
from huggingface_hub import whoami, hf_hub_download
print("hf user", whoami()["name"])
hf_hub_download("meta-llama/Llama-Guard-3-1B", "config.json")
print("Llama Guard 3 1B: access OK")
from datasets import load_dataset
ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="validation")
print("Aegis validation rows:", len(ds))
# vLLM runs every evaluation in Lamb et al.'s pipeline: check it really generates on this GPU
from vllm import LLM, SamplingParams
llm = LLM(model="meta-llama/Llama-Guard-3-1B", dtype="bfloat16", max_model_len=2048,
          gpu_memory_utilization=0.5)
out = llm.generate(["<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nUser: hello"
                    "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"],
                   SamplingParams(max_tokens=5, temperature=0.0))
print("vLLM generation:", repr(out[0].outputs[0].text))
EOF

uv run pytest -q
echo "OK: smoke test finished at $(date)"
