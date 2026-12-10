"""Smoke test for Isambard: checks the node, Python, Slurm and the GPU.

Needs only the standard library. If numpy or torch are installed, it uses them too.
Run it through Slurm with `sbatch run_test.sh`, or directly with `python3 test_isambard.py`.
"""

import os
import platform
import shutil
import socket
import subprocess
import sys
import time


def section(title):
    print(f"\n=== {title} ===", flush=True)


def main():
    section("Node")
    print("host:     ", socket.gethostname())
    print("arch:     ", platform.machine())  # Isambard-AI GH200 nodes report aarch64
    print("cpus:     ", os.cpu_count())
    print("cwd:      ", os.getcwd())
    print("python:   ", sys.version.split()[0], "at", sys.executable)

    section("Slurm")
    keys = ["SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_NODELIST",
            "SLURM_CPUS_ON_NODE", "SLURM_GPUS", "CUDA_VISIBLE_DEVICES"]
    for k in keys:
        print(f"{k:22s}", os.environ.get(k, "(not set)"))
    if "SLURM_JOB_ID" not in os.environ:
        print("Not inside a Slurm job (fine if you ran it by hand on a login node).")

    section("GPU (nvidia-smi)")
    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True)
        print(out.stdout.strip() or out.stderr.strip())
    else:
        print("nvidia-smi not found (expected on a login node, not on a GPU node).")

    section("numpy")
    try:
        import numpy as np
        t = time.time()
        a = np.random.default_rng(0).standard_normal((2000, 2000))
        s = float((a @ a.T).trace())
        print(f"numpy {np.__version__}: 2000x2000 matmul in {time.time() - t:.2f}s, trace={s:.1f}")
    except ImportError:
        print("numpy not installed.")

    section("torch")
    try:
        import torch
        print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            x = torch.randn(4096, 4096, device="cuda")
            torch.cuda.synchronize()
            t = time.time()
            y = x @ x
            torch.cuda.synchronize()
            print(f"GPU {torch.cuda.get_device_name(0)}: 4096x4096 matmul in "
                  f"{time.time() - t:.4f}s, mean={y.mean().item():.3f}")
    except ImportError:
        print("torch not installed.")

    section("Result")
    print("OK: test finished.")


if __name__ == "__main__":
    main()
