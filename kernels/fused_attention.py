#!/usr/bin/env python3
"""
Fused Multi-Head Attention kernel optimized for AMD MI300X using Triton.

Implements FlashAttention-style tiling for memory-efficient attention
computation on ROCm. Targets the MI300X's 192GB HBM3 and compute units.

Usage:
    python kernels/fused_attention.py --benchmark
"""

import torch
import triton
import triton.language as tl
import argparse
import time


@triton.jit
def _fused_attention_fwd_kernel(
    Q, K, V, O,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    stride_vz, stride_vh, stride_vn, stride_vk,
    stride_oz, stride_oh, stride_om, stride_ok,
    Z, H, N_CTX,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    """Triton kernel for forward pass of fused attention."""
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_z = off_hz // H
    off_h = off_hz % H

    # Block offsets
    qvk_offset = off_z.to(tl.int64) * stride_qz + off_h.to(tl.int64) * stride_qh
    Q_block_ptr = tl.make_block_ptr(
        base=Q + qvk_offset, shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_qm, stride_qk), offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_DMODEL), order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K + qvk_offset, shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_kn, stride_kk), offsets=(0, 0),
        block_shape=(BLOCK_N, BLOCK_DMODEL), order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V + qvk_offset, shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_vn, stride_vk), offsets=(0, 0),
        block_shape=(BLOCK_N, BLOCK_DMODEL), order=(1, 0),
    )

    # Scale
    scale = 1.0 / (BLOCK_DMODEL ** 0.5)

    # Load Q
    q = tl.load(Q_block_ptr, boundary_check=(0, 1))

    # Accumulators
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    # Loop over KV blocks
    for start_n in range(0, start_m * BLOCK_M + BLOCK_M, BLOCK_N):
        k = tl.load(K_block_ptr, boundary_check=(0, 1))
        v = tl.load(V_block_ptr, boundary_check=(0, 1))

        # QK^T
        qk = tl.dot(q, tl.trans(k)) * scale

        # Causal mask
        if IS_CAUSAL:
            causal_mask = (start_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]) >=                           (start_n + tl.arange(0, BLOCK_N)[None, :])
            qk = tl.where(causal_mask, qk, -1e6)

        # Online softmax
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.exp(m_i - m_new)
        beta = tl.exp(qk - m_new[:, None])
        l_new = alpha * l_i + tl.sum(beta, axis=1)

        # Update accumulator
        acc = acc * alpha[:, None] + tl.dot(beta.to(q.dtype), v)
        m_i = m_new
        l_i = l_new

        # Advance pointers
        K_block_ptr = tl.advance(K_block_ptr, (BLOCK_N, 0))
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))

    # Normalize
    acc = acc / l_i[:, None]

    # Store output
    O_block_ptr = tl.make_block_ptr(
        base=O + qvk_offset, shape=(N_CTX, BLOCK_DMODEL),
        strides=(stride_om, stride_ok), offsets=(start_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_DMODEL), order=(1, 0),
    )
    tl.store(O_block_ptr, acc.to(q.dtype), boundary_check=(0, 1))


class FusedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal=False):
        BLOCK_M = 128
        BLOCK_N = 128
        BLOCK_DMODEL = q.shape[-1]

        Z, H, N_CTX, _ = q.shape
        O = torch.empty_like(q)

        grid = (triton.cdiv(N_CTX, BLOCK_M), Z * H, 1)
        _fused_attention_fwd_kernel[grid](
            q, k, v, O,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            O.stride(0), O.stride(1), O.stride(2), O.stride(3),
            Z, H, N_CTX,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            BLOCK_DMODEL=BLOCK_DMODEL,
            IS_CAUSAL=causal,
        )
        return O


def benchmark_attention(batch_size=8, num_heads=32, seq_len=4096, head_dim=128, device="cuda"):
    """Benchmark fused attention vs PyTorch SDPA."""
    q = torch.randn(batch_size, num_heads, seq_len, head_dim, dtype=torch.float16, device=device)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    # Warmup
    for _ in range(5):
        FusedAttention.apply(q, k, v, True)
    torch.cuda.synchronize()

    # Benchmark Triton
    t0 = time.time()
    for _ in range(50):
        out_triton = FusedAttention.apply(q, k, v, True)
    torch.cuda.synchronize()
    triton_time = (time.time() - t0) / 50

    # Benchmark PyTorch SDPA
    for _ in range(5):
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(50):
        out_sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()
    sdpa_time = (time.time() - t0) / 50

    print(f"\nAttention Benchmark (batch={batch_size}, heads={num_heads}, seq={seq_len}, dim={head_dim})")
    print(f"  Triton Fused:  {triton_time*1000:.2f}ms")
    print(f"  PyTorch SDPA:  {sdpa_time*1000:.2f}ms")
    print(f"  Speedup:       {sdpa_time/triton_time:.2f}x")


def main():
    parser = argparse.ArgumentParser(description="Fused Attention Kernel")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    if args.benchmark:
        benchmark_attention()


if __name__ == "__main__":
    main()
