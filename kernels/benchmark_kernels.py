#!/usr/bin/env python3
"""Run all kernel benchmarks."""

from kernels.fused_attention import benchmark_attention
from kernels.rms_norm import benchmark_rms_norm


def main():
    print("=" * 60)
    print("Triton Kernel Benchmarks for AMD MI300X")
    print("=" * 60)

    # Attention benchmarks
    for seq_len in [1024, 2048, 4096, 8192]:
        benchmark_attention(batch_size=4, num_heads=32, seq_len=seq_len, head_dim=128)

    # RMSNorm benchmarks
    for hidden_dim in [2048, 4096, 8192]:
        benchmark_rms_norm(batch_size=32, hidden_dim=hidden_dim)


if __name__ == "__main__":
    main()
