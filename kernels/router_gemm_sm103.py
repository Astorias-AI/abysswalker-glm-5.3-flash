"""SM103 fused BF16 x FP32 -> FP32 MoE router GEMM (deterministic, CUDA-graph safe).

Target site: `DeepseekV2MoE` / `MoEGate.forward` (`deepseek_v2.py:570`), which runs
42 times per forward pass on GLM-5.3-Flash (`x: [M, 4096] bf16`, `w: [288, 4096] fp32`):
stock SGLang runs `hidden_states.float()` (42 separate cast kernels + allocations)
followed by cuBLAS SGEMM `F.linear(x_fp32, w_fp32)` with low SM occupancy on small M.

Provides two deterministic, zero-atomic, CUDA-graph-safe Triton kernels:
  - `bf16x2_tc`: exact 16-bit mantissa decomposition `w ~= w_hi + (1/256) * w_lo`
    (matching SGLang's `bf16_fp32.py` HPC-Ops decomposition, `rel_err < 1.5e-5`,
    never overflows BF16) running on B300 BF16 Tensor Cores with deterministic Split-K.
  - `fp32_ieee`: direct BF16 load -> FP32 `input_precision="ieee"` dot with deterministic
    Split-K (0 extra weight memory, exact FP32 rounding).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

_WEIGHT_SPLIT_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
_PARTIAL_SCRATCH: dict[tuple[torch.device, int, int, int], torch.Tensor] = {}
_SPLIT_SCALE: float = 256.0
_INV_SPLIT_SCALE: float = 1.0 / 256.0


def split_fp32_weight_to_bf16_pair(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompose `[N, K]` FP32 weight into `(w_hi, w_lo)` BF16 pair (`w ~= w_hi + w_lo / 256`).

    Because `|w - bf16(w)| <= 2^-8 * |w|`, `(w - w_hi) * 256` has magnitude `<= |w|`
    and never overflows BF16. Cached by `(data_ptr, _version, shape, device)`.
    """
    if weight.dtype != torch.float32 or weight.ndim != 2:
        raise ValueError(
            f"Expected 2D float32 weight, got shape={tuple(weight.shape)} dtype={weight.dtype}."
        )
    key = (
        weight.data_ptr(),
        int(weight._version),
        tuple(weight.shape),
        weight.device,
    )
    cached = _WEIGHT_SPLIT_CACHE.get(key)
    if cached is not None:
        return cached
    w_contig = weight.contiguous()
    w_hi = w_contig.to(torch.bfloat16)
    w_lo = ((w_contig - w_hi.to(torch.float32)) * _SPLIT_SCALE).to(torch.bfloat16)
    if not (weight.is_cuda and torch.cuda.is_current_stream_capturing()):
        _WEIGHT_SPLIT_CACHE[key] = (w_hi, w_lo)
    return w_hi, w_lo


def router_gemm_bf16_fp32_reference(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Exact stock PyTorch reference: `F.linear(x.float(), weight)`."""
    return F.linear(x.to(torch.float32), weight)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "N", "K"])
    def _router_bf16x2_splitk_kernel(
        x_ptr,  # [M, K] bf16
        whi_ptr,  # [N, K] bf16
        wlo_ptr,  # [N, K] bf16
        out_ptr,  # [SPLIT_K, M, N] fp32 (or [M, N] when SPLIT_K == 1)
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_k = tl.program_id(2).to(tl.int64)

        m_i64 = tl.full((), 0, dtype=tl.int64) + M
        n_i64 = tl.full((), 0, dtype=tl.int64) + N
        k_i64 = tl.full((), 0, dtype=tl.int64) + K

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_m = rm < m_i64
        mask_n = rn < n_i64

        k_per_split = ((k_i64 + SPLIT_K - 1) // SPLIT_K + BLOCK_K - 1) // BLOCK_K * BLOCK_K
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, k_i64)

        acc_hi = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_lo = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        k_off = k_start
        while k_off < k_end:
            rk = k_off + tl.arange(0, BLOCK_K).to(tl.int64)
            mask_k = rk < k_end
            a = tl.load(
                x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            b_hi = tl.load(
                whi_ptr + rk[:, None] * stride_wk + rn[None, :] * stride_wn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            b_lo = tl.load(
                wlo_ptr + rk[:, None] * stride_wk + rn[None, :] * stride_wn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc_hi = tl.dot(a, b_hi, acc=acc_hi, out_dtype=tl.float32)
            acc_lo = tl.dot(a, b_lo, acc=acc_lo, out_dtype=tl.float32)
            k_off += BLOCK_K

        out = acc_hi + (1.0 / 256.0) * acc_lo
        out_ptrs = (
            out_ptr
            + pid_k * stride_os
            + rm[:, None] * stride_om
            + rn[None, :] * stride_on
        )
        tl.store(out_ptrs, out, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit(do_not_specialize=["M", "N", "K"])
    def _router_fp32_ieee_splitk_kernel(
        x_ptr,  # [M, K] bf16
        w_ptr,  # [N, K] fp32
        out_ptr,  # [SPLIT_K, M, N] fp32
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_k = tl.program_id(2).to(tl.int64)

        m_i64 = tl.full((), 0, dtype=tl.int64) + M
        n_i64 = tl.full((), 0, dtype=tl.int64) + N
        k_i64 = tl.full((), 0, dtype=tl.int64) + K

        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask_m = rm < m_i64
        mask_n = rn < n_i64

        k_per_split = ((k_i64 + SPLIT_K - 1) // SPLIT_K + BLOCK_K - 1) // BLOCK_K * BLOCK_K
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, k_i64)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        k_off = k_start
        while k_off < k_end:
            rk = k_off + tl.arange(0, BLOCK_K).to(tl.int64)
            mask_k = rk < k_end
            a = tl.load(
                x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            b = tl.load(
                w_ptr + rk[:, None] * stride_wk + rn[None, :] * stride_wn,
                mask=mask_k[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc=acc, input_precision="ieee", out_dtype=tl.float32)
            k_off += BLOCK_K

        out_ptrs = (
            out_ptr
            + pid_k * stride_os
            + rm[:, None] * stride_om
            + rn[None, :] * stride_on
        )
        tl.store(out_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit(do_not_specialize=["total_elems"])
    def _splitk_det_reduce_kernel(
        partial_ptr,  # [SPLIT_K, total_elems] fp32
        out_ptr,  # [total_elems] fp32
        total_elems,
        stride_s,
        SPLIT_K: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tot_i64 = tl.full((), 0, dtype=tl.int64) + total_elems
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)
        mask = offs < tot_i64
        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(partial_ptr + s * stride_s + offs, mask=mask, other=0.0)
        tl.store(out_ptr + offs, acc, mask=mask)


def _get_partial_buf(
    device: torch.device, split_k: int, m: int, n: int
) -> torch.Tensor:
    m_cap = 256 if m <= 256 else 1 << (m - 1).bit_length()
    key = (device, split_k, m_cap, n)
    buf = _PARTIAL_SCRATCH.get(key)
    if buf is not None:
        return buf[:, :m, :]
    buf = torch.empty((split_k, m_cap, n), dtype=torch.float32, device=device)
    if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        _PARTIAL_SCRATCH[key] = buf
    return buf[:, :m, :]


def router_gemm_bf16_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    mode: Optional[str] = None,
    max_m: int = 256,
) -> torch.Tensor:
    """Compute `x.float() @ weight.T` using fused SM103 Triton kernel for decode M <= max_m.

    Modes:
      - `"bf16x2_tc"` (default): BF16x2 exact mantissa split on BF16 Tensor Cores.
      - `"fp32_ieee"`: exact FP32 IEEE dot from BF16 activation (zero `.float()` copy).
      - `"torch"`: stock `F.linear(x.float(), weight)`.
    """
    eff_mode = (
        mode
        if mode is not None
        else os.environ.get("GLM53_OPT_FUSED_FP32_ROUTER_MODE", "bf16x2_tc")
    ).strip().lower()
    if (
        eff_mode == "torch"
        or not _HAS_TRITON
        or not x.is_cuda
        or not weight.is_cuda
        or x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.float32
        or x.shape[0] <= 0
        or x.shape[0] > max_m
        or x.shape[1] != weight.shape[1]
    ):
        return router_gemm_bf16_fp32_reference(x, weight)

    m, k = int(x.shape[0]), int(weight.shape[1])
    n = int(weight.shape[0])
    device = x.device
    out = torch.empty((m, n), dtype=torch.float32, device=device)

    block_m = 16 if m <= 64 else 32
    block_n = 32
    split_k = 8 if m <= 96 else 4

    partial = _get_partial_buf(device, split_k, m, n)
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n), split_k)

    if eff_mode == "fp32_ieee":
        w_c = weight.contiguous()
        _router_fp32_ieee_splitk_kernel[grid](
            x,
            w_c,
            partial,
            m,
            n,
            k,
            int(x.stride(0)),
            int(x.stride(1)),
            int(w_c.stride(0)),
            int(w_c.stride(1)),
            int(partial.stride(0)),
            int(partial.stride(1)),
            int(partial.stride(2)),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=64,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=3,
        )
    else:
        w_hi, w_lo = split_fp32_weight_to_bf16_pair(weight)
        _router_bf16x2_splitk_kernel[grid](
            x,
            w_hi,
            w_lo,
            partial,
            m,
            n,
            k,
            int(x.stride(0)),
            int(x.stride(1)),
            int(w_hi.stride(0)),
            int(w_hi.stride(1)),
            int(partial.stride(0)),
            int(partial.stride(1)),
            int(partial.stride(2)),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=128,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=3,
        )

    total_elems = m * n
    # partial has stride(0) == m_cap * n, and partial[:, :m, :] is contiguous along (m, n)!
    _splitk_det_reduce_kernel[(triton.cdiv(total_elems, 256),)](
        partial,
        out,
        total_elems,
        int(partial.stride(0)),
        SPLIT_K=split_k,
        BLOCK_E=256,
        num_warps=4,
    )
    return out


def prewarm_router_gemm_sm103(
    device: torch.device,
    *,
    n_experts: int = 288,
    hidden_size: int = 4096,
    mode: Optional[str] = None,
) -> None:
    """Eagerly compile Triton kernels and allocate scratch for decode M buckets (HR-6)."""
    if not (_HAS_TRITON and device.type == "cuda"):
        return
    w = torch.zeros((n_experts, hidden_size), dtype=torch.float32, device=device)
    for m in (12, 72, 120, 384):
        x = torch.zeros((m, hidden_size), dtype=torch.bfloat16, device=device)
        router_gemm_bf16_fp32(x, w, mode=mode, max_m=512)
    # Remove temporary dummy weight entry from cache.
    _WEIGHT_SPLIT_CACHE.pop((w.data_ptr(), int(w._version), tuple(w.shape), device), None)
