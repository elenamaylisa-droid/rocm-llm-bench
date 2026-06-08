#!/usr/bin/env python3
"""
GPU Memory Profiling for LLM Inference on AMD MI300X.

Profiles VRAM usage across different model sizes, batch sizes,
and precision settings to map the memory landscape.

Usage:
    python benchmarks/memory.py --model Qwen/Qwen2.5-7B-Instruct
    python benchmarks/memory.py --model Qwen/Qwen2.5-72B-Instruct --tp 4
"""

import argparse
import json
import time
import subprocess
from datetime import datetime
from pathlib import Path

import torch


def get_rocm_memory():
    """Get VRAM usage via rocm-smi."""
    try:
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--csv"],
            capture_output=True, text=True, timeout=10
        )
        lines = result.stdout.strip().split("\n")
        if len(lines) > 1:
            # Parse CSV output
            headers = lines[0].split(",")
            values = lines[1].split(",")
            return dict(zip(headers, values))
    except Exception as e:
        return {"error": str(e)}
    return {}


def get_pytorch_memory():
    """Get PyTorch CUDA/ROCm memory stats."""
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
    }


def profile_model_loading(model_name: str, tensor_parallel: int = 1, dtype: str = "float16"):
    """Profile memory during model loading phases."""
    from vllm import LLM

    phases = {}

    # Baseline
    torch.cuda.reset_peak_memory_stats()
    phases["baseline"] = get_pytorch_memory()

    # Load model
    t0 = time.time()
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel,
        dtype=dtype,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    load_time = time.time() - t0

    phases["after_load"] = get_pytorch_memory()
    phases["after_load"]["load_time_s"] = round(load_time, 2)
    phases["rocm_smi"] = get_rocm_memory()

    # Inference memory
    from vllm import SamplingParams
    prompts = ["What is machine learning? " * 50]
    llm.generate(prompts, SamplingParams(max_tokens=64))

    phases["after_inference"] = get_pytorch_memory()

    return llm, phases


def main():
    parser = argparse.ArgumentParser(description="GPU Memory Profiling")
    parser.add_argument("--model", type=str, required=True, help="Model name")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    print(f"\nMemory Profile: {args.model}")
    print(f"Tensor Parallel: {args.tp}, Dtype: {args.dtype}")
    print("=" * 50)

    llm, phases = profile_model_loading(args.model, args.tp, args.dtype)

    result = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "tensor_parallel": args.tp,
        "dtype": args.dtype,
        "phases": phases,
    }

    print(json.dumps(phases, indent=2, default=str))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    model_slug = args.model.split("/")[-1].lower().replace("-", "_")
    output_path = output_dir / f"mi300x_{model_slug}_memory.json"
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
