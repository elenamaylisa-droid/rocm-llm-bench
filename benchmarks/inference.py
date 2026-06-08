#!/usr/bin/env python3
"""
vLLM Inference Throughput Benchmark for AMD MI300X.

Usage:
    python benchmarks/inference.py --model Qwen/Qwen2.5-7B-Instruct --tp 1 --batch-size 32
    python benchmarks/inference.py --model meta-llama/Llama-3.1-8B-Instruct --tp 1 --batch-size 16
    python benchmarks/inference.py --model Qwen/Qwen2.5-72B-Instruct --tp 4 --batch-size 8
"""

import argparse
import json
import time
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
from vllm import LLM, SamplingParams


def get_gpu_info():
    """Get AMD GPU information via ROCm SMI."""
    info = {}
    try:
        import subprocess
        result = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            info["rocm_smi"] = json.loads(result.stdout)
    except Exception:
        pass

    if torch.cuda.is_available():
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)
        info["total_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_mem / 1e9, 1
        )
    return info


def generate_synthetic_prompts(num_prompts: int, input_len: int):
    """Generate synthetic prompts of approximate token length."""
    base = "Explain the concept of gradient descent in machine learning. "
    prompts = []
    for i in range(num_prompts):
        prompt = base * (input_len // 12) + f" Variant {i}."
        prompts.append(prompt)
    return prompts


def benchmark_inference(
    model_name: str,
    tensor_parallel: int = 1,
    batch_size: int = 32,
    input_len: int = 512,
    output_len: int = 128,
    num_prompts: int = 100,
    dtype: str = "float16",
    quantization: str = None,
):
    """Run vLLM inference benchmark."""
    print(f"\n{'='*60}")
    print(f"ROCm LLM Benchmark — Inference Throughput")
    print(f"{'='*60}")
    print(f"Model: {model_name}")
    print(f"Tensor Parallel: {tensor_parallel}")
    print(f"Batch Size: {batch_size}")
    print(f"Input Length: ~{input_len} tokens")
    print(f"Output Length: {output_len} tokens")
    print(f"Num Prompts: {num_prompts}")
    print(f"Dtype: {dtype}")
    print(f"Quantization: {quantization or 'None'}")
    print(f"{'='*60}\n")

    # GPU info
    gpu_info = get_gpu_info()
    print(f"GPU Info: {json.dumps(gpu_info, indent=2, default=str)}\n")

    # Initialize vLLM engine
    print("Loading model...")
    t0 = time.time()
    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel,
        dtype=dtype,
        quantization=quantization,
        max_model_len=input_len + output_len,
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
    )
    load_time = time.time() - t0
    print(f"Model loaded in {load_time:.1f}s")

    # Generate prompts
    prompts = generate_synthetic_prompts(num_prompts, input_len)

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=output_len,
        ignore_eos=True,
    )

    # Warmup
    print("Warming up...")
    llm.generate(prompts[:2], sampling_params)

    # Benchmark
    print(f"Running benchmark ({num_prompts} prompts, batch={batch_size})...")
    total_tokens = 0
    total_time = 0
    latencies = []

    for batch_start in range(0, num_prompts, batch_size):
        batch = prompts[batch_start:batch_start + batch_size]
        t_start = time.time()
        outputs = llm.generate(batch, sampling_params)
        t_end = time.time()

        batch_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        batch_time = t_end - t_start

        total_tokens += batch_tokens
        total_time += batch_time
        latencies.append(batch_time / len(batch))

    # Results
    throughput = total_tokens / total_time
    avg_latency = sum(latencies) / len(latencies)

    # Memory usage
    peak_memory_gb = 0
    if torch.cuda.is_available():
        peak_memory_gb = round(torch.cuda.max_memory_allocated() / 1e9, 1)

    results = {
        "timestamp": datetime.now().isoformat(),
        "model": model_name,
        "tensor_parallel": tensor_parallel,
        "batch_size": batch_size,
        "input_len": input_len,
        "output_len": output_len,
        "num_prompts": num_prompts,
        "dtype": dtype,
        "quantization": quantization,
        "total_tokens": total_tokens,
        "total_time_s": round(total_time, 2),
        "throughput_tok_s": round(throughput, 1),
        "avg_latency_s": round(avg_latency, 4),
        "peak_memory_gb": peak_memory_gb,
        "model_load_time_s": round(load_time, 1),
        "gpu_info": gpu_info,
    }

    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"Throughput:     {throughput:.1f} tokens/sec")
    print(f"Avg Latency:    {avg_latency:.4f} sec/batch")
    print(f"Total Tokens:   {total_tokens}")
    print(f"Total Time:     {total_time:.2f}s")
    print(f"Peak Memory:    {peak_memory_gb} GB")
    print(f"{'='*60}\n")

    return results


def main():
    parser = argparse.ArgumentParser(description="vLLM Inference Benchmark")
    parser.add_argument("--model", type=str, required=True, help="Model name or path")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--input-len", type=int, default=512, help="Input token length")
    parser.add_argument("--output-len", type=int, default=128, help="Output token length")
    parser.add_argument("--num-prompts", type=int, default=100, help="Number of prompts")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--quantization", type=str, default=None, help="Quantization method")
    parser.add_argument("--output-dir", type=str, default="results", help="Results output directory")
    args = parser.parse_args()

    results = benchmark_inference(
        model_name=args.model,
        tensor_parallel=args.tp,
        batch_size=args.batch_size,
        input_len=args.input_len,
        output_len=args.output_len,
        num_prompts=args.num_prompts,
        dtype=args.dtype,
        quantization=args.quantization,
    )

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    model_slug = args.model.split("/")[-1].lower().replace("-", "_")
    filename = f"mi300x_{model_slug}_inference.json"
    output_path = output_dir / filename

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
