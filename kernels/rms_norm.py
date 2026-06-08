#!/usr/bin/env python3
"""
Optimized RMSNorm kernel for AMD MI300X using Triton.

Implements fused RMSNorm with residual connection for transformer layers.
Optimized for the MI300X's memory bandwidth characteristics.

Usage:
    python kernels/rms_norm.py --benchmark
"""

import torch
import triton
import triton.language as tl
import argparse
import time


@triton.jit
def _rms_norm_fwd_kernel(
    X, Y, W, R,    # R = residual (optional)
    stride_x, stride_w,
    N_COLS,
    eps,
    BLOCK_SIZE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
):
    """Triton RMSNorm forward kernel with optional residual add."""
    row = tl.program_id(0)
    X += row * stride_x
    Y += row * stride_x
    if HAS_RESIDUAL:
        R += row * stride_x

    # Compute RMS
    _sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N_COLS, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        _sum += x * x

    rms = tl.sqrt(tl.sum(_sum) / N_COLS + eps)

    # Normalize and apply weight
    for off in range(0, N_COLS, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N_COLS
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)

        y = (x / rms) * w

        if HAS_RESIDUAL:
            r = tl.load(R + cols, mask=mask, other=0.0).to(tl.float32)
            y = y + r

        tl.store(Y + cols, y.to(tl.float16), mask=mask)


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, residual: torch.Tensor = None) -> torch.Tensor:
        N_COLS = x.shape[-1]
        y = torch.empty_like(x)
        grid = (x.shape[0],)

        BLOCK_SIZE = triton.next_power_of_2(N_COLS)
        if BLOCK_SIZE > 4096:
            BLOCK_SIZE = 4096

        _rms_norm_fwd_kernel[grid](
            x, y, self.weight, residual if residual is not None else x,
            x.stride(0), self.weight.stride(0),
            N_COLS, self.eps,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_RESIDUAL=residual is not None,
        )
        return y


def benchmark_rms_norm(batch_size=32, hidden_dim=4096, device="cuda"):
    """Benchmark Triton RMSNorm vs PyTorch implementation."""
    x = torch.randn(batch_size, hidden_dim, dtype=torch.float16, device=device)
    w = torch.ones(hidden_dim, dtype=torch.float16, device=device)

    # Triton RMSNorm
    norm = RMSNorm(hidden_dim).to(device).half()
    for _ in range(100):
        out_triton = norm(x)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(1000):
        out_triton = norm(x)
    torch.cuda.synchronize()
    triton_time = (time.time() - t0) / 1000

    # PyTorch RMSNorm
    def pytorch_rms_norm(x, w, eps=1e-6):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + eps)
        return (x / rms) * w

    for _ in range(100):
        out_pytorch = pytorch_rms_norm(x, w)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(1000):
        out_pytorch = pytorch_rms_norm(x, w)
    torch.cuda.synchronize()
    pytorch_time = (time.time() - t0) / 1000

    print(f"\nRMSNorm Benchmark (batch={batch_size}, dim={hidden_dim})")
    print(f"  Triton:   {triton_time*1000:.3f}ms")
    print(f"  PyTorch:  {pytorch_time*1000:.3f}ms")
    print(f"  Speedup:  {pytorch_time/triton_time:.2f}x")


def main():
    parser = argparse.ArgumentParser(description="RMSNorm Kernel")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    if args.benchmark:
        benchmark_rms_norm()


if __name__ == "__main__":
    main()
