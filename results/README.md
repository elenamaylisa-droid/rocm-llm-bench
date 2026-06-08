# Benchmark Results

This directory contains benchmark results from AMD MI300X testing.

## Files

- `mi300x_qwen25_7b_inference.json` — Qwen2.5-7B inference throughput
- `mi300x_*_memory.json` — Memory profiling results
- `mi300x_*_latency.json` — Latency profiling results

## How to Reproduce

```bash
# Inference benchmark
python benchmarks/inference.py --model Qwen/Qwen2.5-7B-Instruct --tp 1 --batch-size 32

# Memory profile
python benchmarks/memory.py --model Qwen/Qwen2.5-7B-Instruct

# Latency profile
python benchmarks/latency.py --model Qwen/Qwen2.5-7B-Instruct

# Generate report
python benchmarks/report.py --results results/
```
