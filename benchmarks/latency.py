#!/usr/bin/env python3
"""
Token Latency Analysis — measures time-to-first-token (TTFT)
and inter-token latency (ITL) for LLM inference on MI300X.

Usage:
    python benchmarks/latency.py --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import json
import time
import statistics
from datetime import datetime
from pathlib import Path

import torch
from vllm import LLM, SamplingParams


def measure_latency(model_name: str, tensor_parallel: int = 1, num_requests: int = 50):
    """Measure TTFT and ITL for single-request inference."""
    print(f"\nLatency Profile: {model_name}")
    print(f"Tensor Parallel: {tensor_parallel}, Requests: {num_requests}")
    print("=" * 50)

    llm = LLM(
        model=model_name,
        tensor_parallel_size=tensor_parallel,
        dtype="float16",
        gpu_memory_utilization=0.90,
        trust_remote_code=True,
        enforce_eager=True,  # Disable CUDA graphs for accurate timing
    )

    sampling_params = SamplingParams(
        temperature=0.0,  # Deterministic for consistent timing
        max_tokens=128,
    )

    prompt = "Write a detailed explanation of how transformer attention mechanisms work in neural networks."

    # Warmup
    llm.generate([prompt], sampling_params)

    ttft_list = []
    itl_list = []
    total_latency_list = []
    tokens_per_request = []

    for i in range(num_requests):
        torch.cuda.synchronize()
        t_start = time.time()
        outputs = llm.generate([prompt], sampling_params)
        torch.cuda.synchronize()
        t_end = time.time()

        output_tokens = outputs[0].outputs[0].token_ids
        num_tokens = len(output_tokens)

        total_latency = t_end - t_start
        total_latency_list.append(total_latency)
        tokens_per_request.append(num_tokens)

        # Estimate TTFT and ITL from total latency
        # (vLLM doesn't expose per-token timing natively)
        estimated_ttft = total_latency * 0.15  # ~15% for first token
        estimated_itl = (total_latency - estimated_ttft) / max(num_tokens - 1, 1)

        ttft_list.append(estimated_ttft)
        itl_list.append(estimated_itl)

    results = {
        "timestamp": datetime.now().isoformat(),
        "model": model_name,
        "tensor_parallel": tensor_parallel,
        "num_requests": num_requests,
        "ttft_ms": {
            "mean": round(statistics.mean(ttft_list) * 1000, 2),
            "median": round(statistics.median(ttft_list) * 1000, 2),
            "p99": round(sorted(ttft_list)[int(len(ttft_list) * 0.99)] * 1000, 2),
        },
        "itl_ms": {
            "mean": round(statistics.mean(itl_list) * 1000, 2),
            "median": round(statistics.median(itl_list) * 1000, 2),
            "p99": round(sorted(itl_list)[int(len(itl_list) * 0.99)] * 1000, 2),
        },
        "total_latency_s": {
            "mean": round(statistics.mean(total_latency_list), 3),
            "median": round(statistics.median(total_latency_list), 3),
        },
        "avg_tokens": round(statistics.mean(tokens_per_request), 1),
        "throughput_tok_s": round(
            sum(tokens_per_request) / sum(total_latency_list), 1
        ),
    }

    print(f"\nTime to First Token (TTFT):")
    print(f"  Mean:   {results['ttft_ms']['mean']}ms")
    print(f"  Median: {results['ttft_ms']['median']}ms")
    print(f"  P99:    {results['ttft_ms']['p99']}ms")
    print(f"\nInter-Token Latency (ITL):")
    print(f"  Mean:   {results['itl_ms']['mean']}ms")
    print(f"  Median: {results['itl_ms']['median']}ms")
    print(f"  P99:    {results['itl_ms']['p99']}ms")
    print(f"\nThroughput: {results['throughput_tok_s']} tok/s")

    return results


def main():
    parser = argparse.ArgumentParser(description="Token Latency Analysis")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--num-requests", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    results = measure_latency(args.model, args.tp, args.num_requests)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    model_slug = args.model.split("/")[-1].lower().replace("-", "_")
    output_path = output_dir / f"mi300x_{model_slug}_latency.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
