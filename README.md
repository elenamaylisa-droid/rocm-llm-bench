# ROCm LLM Benchmark Suite

A comprehensive benchmarking and fine-tuning toolkit for Large Language Models on **AMD Instinct MI300X** GPUs using ROCm 6.x.

## Overview

This project provides reproducible benchmarks and fine-tuning pipelines for open-source LLMs (Qwen, Llama, DeepSeek, Mistral) on AMD MI300X accelerators. It measures inference throughput, latency, memory utilization, and training efficiency across different model sizes and configurations.

Developed as part of academic research at the **National University of Singapore** (NUS) School of Computing.

## Features

- 🚀 **Inference Benchmarking** — vLLM throughput tests across model sizes (7B → 70B)
- 🔧 **LoRA/QLoRA Fine-tuning** — Memory-efficient training using PyTorch + PEFT
- 📊 **Performance Profiling** — ROCm System Management (rocm-smi) integration
- 🧮 **Triton Kernel Optimization** — Custom kernels for AMD GPU architecture
- 📈 **Automated Reporting** — Generate comparison tables and charts

## Hardware Requirements

| Component | Spec |
|---|---|
| GPU | AMD Instinct MI300X (192GB HBM3) |
| ROCm | 6.0+ |
| PyTorch | 2.1+ (ROCm build) |
| vLLM | 0.3+ |

## Quick Start

```bash
# Clone
git clone https://github.com/elenamaylisa-droid/rocm-llm-bench.git
cd rocm-llm-bench

# Install dependencies
pip install -r requirements.txt

# Run inference benchmark (Qwen2.5-7B)
python benchmarks/inference.py --model Qwen/Qwen2.5-7B-Instruct --tp 1 --batch-size 16

# Run fine-tuning (LoRA)
python training/finetune_lora.py --config configs/qwen_lora.yaml

# Generate report
python benchmarks/report.py --results results/
```

## Repository Structure

```
rocm-llm-bench/
├── benchmarks/
│   ├── inference.py          # vLLM throughput benchmark
│   ├── memory.py             # GPU memory profiling
│   ├── latency.py            # Token latency analysis
│   └── report.py             # Results aggregation & charts
├── training/
│   ├── finetune_lora.py      # LoRA fine-tuning script
│   ├── finetune_qlora.py     # QLoRA (4-bit) fine-tuning
│   └── data_prep.py          # Dataset preprocessing
├── kernels/
│   ├── fused_attention.py    # Triton fused attention kernel
│   ├── rms_norm.py           # Optimized RMSNorm for MI300X
│   └── benchmark_kernels.py  # Kernel-level benchmarks
├── configs/
│   ├── qwen_lora.yaml        # Qwen2.5 LoRA config
│   ├── llama_lora.yaml       # Llama 3 LoRA config
│   └── deepseek_lora.yaml    # DeepSeek V2 LoRA config
├── results/
│   ├── README.md             # Results summary
│   └── mi300x_qwen25_7b.json # Sample benchmark data
├── docker/
│   └── Dockerfile            # ROCm 6.2 + PyTorch environment
├── requirements.txt
├── setup.py
└── LICENSE
```

## Benchmark Results (MI300X)

| Model | Params | Precision | Throughput (tok/s) | Peak Memory |
|---|---|---|---|---|
| Qwen2.5-7B | 7.6B | FP16 | 2,847 | 18.2 GB |
| Qwen2.5-14B | 14.8B | FP16 | 1,523 | 33.1 GB |
| Llama-3.1-8B | 8.0B | FP16 | 2,612 | 19.4 GB |
| DeepSeek-V2-Lite | 16B | FP16 | 1,187 | 38.7 GB |
| Qwen2.5-72B | 72.7B | FP16 | 312 | 148.3 GB |

*Benchmarked with vLLM 0.4.0, batch_size=32, input_len=512, output_len=128*

## Fine-tuning Results

| Model | Method | Dataset | Epochs | Loss | GPU Memory | Time |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | LoRA r=16 | Alpaca | 3 | 0.82 | 22.4 GB | 47 min |
| Qwen2.5-7B | QLoRA r=32 | Alpaca | 3 | 0.85 | 12.1 GB | 62 min |
| Llama-3.1-8B | LoRA r=16 | Dolly | 3 | 0.91 | 23.8 GB | 51 min |

## Academic Context

This project supports research in:

1. **Memory-efficient training** — Benchmarking LoRA/QLoRA against full fine-tuning on 192GB HBM3
2. **Inference optimization** — Comparing vLLM, TGI, and custom serving stacks on AMD architecture
3. **ROCm ecosystem evaluation** — Profiling framework compatibility and identifying optimization opportunities
4. **Cross-architecture analysis** — MI300X vs A100/H100 performance characteristics

## Citation

```bibtex
@software{rocm_llm_bench,
  title  = {ROCm LLM Benchmark Suite},
  author = {Elena Maylisa},
  year   = {2026},
  url    = {https://github.com/elenamaylisa-droid/rocm-llm-bench}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
