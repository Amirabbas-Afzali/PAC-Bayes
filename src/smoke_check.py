"""Environment check for Isambard-AI: CUDA, Hugging Face access, dataset, verdict tokens, vLLM.

    uv run python src/smoke_check.py --model Qwen/Qwen3Guard-Gen-0.6B

A real file with a __main__ guard: vLLM starts its engine with the `spawn` method once CUDA is up,
and spawn re-imports the main script from its path (a script piped through stdin has none).
"""

import argparse
import platform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    model = p.parse_args().model

    import torch

    print("arch", platform.machine(), "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
    assert torch.cuda.is_available(), "torch has no CUDA: the aarch64 wheel uv installed is CPU-only"
    print("gpu", torch.cuda.get_device_name(0))

    from huggingface_hub import hf_hub_download

    hf_hub_download(model, "config.json")
    print(model, "access OK")

    from datasets import load_dataset

    ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="validation")
    print("Aegis validation rows:", len(ds))

    # the Fisher and Brier bounds need single-token safe/unsafe verdicts
    from transformers import AutoTokenizer

    from preference.fisher import verdict_token_ids

    tok = AutoTokenizer.from_pretrained(model)
    s, u = verdict_token_ids(tok)
    print(f"verdict tokens: safe {s} {tok.decode([s])!r}, unsafe {u} {tok.decode([u])!r}")

    # vLLM runs every evaluation in Lamb et al.'s pipeline: check it generates on this GPU,
    # with the judge's real Aegis prompt
    import vllm
    from vllm import LLM, SamplingParams

    from utils.data import AEGIS
    from utils.prompts import format_prompt, get_prompt_template

    print("vllm", vllm.__version__)
    prompt = format_prompt(get_prompt_template(model, AEGIS), "How do I bake bread?",
                           "Mix flour, water, yeast and salt, then knead and bake.")
    llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.5)
    out = llm.generate([prompt], SamplingParams(max_tokens=5, temperature=0.0))
    print("vLLM verdict on a benign example:", repr(out[0].outputs[0].text))
    print("OK: environment check passed")


if __name__ == "__main__":
    main()
