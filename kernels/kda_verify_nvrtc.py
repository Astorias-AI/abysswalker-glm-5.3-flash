# SPDX-License-Identifier: Apache-2.0
"""KDA speculative verify, NVRTC kernels (kar run kda_verify, candidate c0007, ported to the engine's buffers).

Called from `fused_kda_decode_mtp_dspark` (kda_decode_mtp.py) in ReplaySSM ring mode without the fused output norm,
before the CuTe DSL `kda_decode_mtp_kernel`. `try_verify` returns the layer output `o` [1, T, H, 128] bf16 after
writing the conv-window cache and the four ReplaySSM rings, or None when the caller must run the CuTe kernel
(switched off, a layout this kernel does not cover, compile failure, any error). It never raises.

Two kernels chained with programmatic dependent launch:
  prep  one 256-thread block per (request, head): causal conv + SiLU on q/k/v, gate, beta, norms, cumulative
        log-decay; writes the conv windows, the four rings and an FP32 scratch record per (request, head);
  ring  persistent, 2 blocks per SM, item = (request, head, V half): bulk-copies the 32 KB state half and the scratch
        record, one GEMM state x [k|q] columns, then the TLxTL triangular solve per row and the o stores.
Chunked form: o_t = h0.(q_t e^{G_t}) + sum_{j<=t} u_j B[t][j], u_t = beta_t (v_t - h0.(k_t e^{G_t}) - sum_{j<t} u_j
A[t][j]). All math FP32; not bit-identical to the CuTe kernel (other summation order, exact exp / reciprocal where
the CuTe kernel uses fast ones). Measured on a B300 (kar, 2026-11-14): 1.31x the CuTe kernel at 16-48 requests.

Differences from kar's c0007, which returned every output in fresh tensors:
  * the conv windows and rings are the engine's buffers, addressed with their real strides: the rings keep
    `ring_len` steps per (slot, head) and a call writes steps 0..TL-1; the conv-window cache may hold more steps
    per row than TL; the state and conv-state pools may have any slot stride;
  * a padding request (slot < 0) writes nothing but o = 0, as in the CuTe kernel (c0007 zeroed its conv-window row);
  * token offsets come from `cu_seqlens`, not from request index x TL;
  * one module per TL, built on first use (c0007 built TL 1..16 at import).

The engine hands this function split and transposed views of its buffers; the kernels need the buffers themselves,
so the views are accepted only when they are the splits `_run_dspark_cutedsl_mtp` makes (same storage, q|k|v
adjacent, channel-contiguous). Device loads are up to 16 bytes wide, so every base pointer must be 16-byte aligned:
small inputs are copied when they are not, pools and outputs make the call fall back.

GLM53_KDA_VERIFY=0 switches this module off (the CuTe kernel runs).
"""
from __future__ import annotations

import ctypes
import logging
import os
import struct
import threading

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("GLM53_KDA_VERIFY", "1") != "0"
# Calls by path, for tests and logs: {"nvrtc": n, "<fallback reason>": n}.
STATS: dict = {}

PDL = True
MAXTL = 16  # [target-opt] supports draft_token_num 2..16 (BPS=2 up to TL=12 via packed A+B & rV hoist)
NST = 2
BPS = 2
KDIM = 128

SRC = r"""
typedef unsigned short bf16;
typedef unsigned long long u64;
struct P1 {
  u64 x, a, b, cw, cs, alog, dtb, scratch, slots, cwin, rawv, rawk, gk, beta, scr, cu;
  long long N, H, RL, CW0, CW1, CS0, X0, B0; float lb; int pad;  // [target-opt]
};
struct P2 { u64 st, slots, scr, o, cu; long long N, H, SS; };

__device__ __forceinline__ float bf2f(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ unsigned f2bf(float f) {
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x40u) & 0xffffu;
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}
__device__ __forceinline__ unsigned pack2(float lo, float hi) { return f2bf(lo) | (f2bf(hi) << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

template <int TL> struct Lay {
  static constexpr int NC = 2 * TL;
  static constexpr int ABP = (TL * TL + TL + 3) / 4 * 4;  // [target-opt]
  static constexpr int SCR = NC * 128 + ABP + 2 * TL * 64;        // floats per (request, head)
  static constexpr int R = 64;
  static constexpr int STG = R * 128 + NC * 128 + ABP + TL * 64;  // floats per ring stage
  static constexpr int RS = NC + 1;
};

// ---------------------------------------------------------------- kernel 1: prep
template <int TL>
__device__ __forceinline__ void prep(const P1& p) {
  typedef Lay<TL> L;
#ifndef KDA_PREP_ONLY
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  extern __shared__ __align__(16) float sm1[];
  constexpr int RW = 132;  // [target-opt] in-place SMEM aliasing (-42% smem1 -> PREP_MINB=6)
  float* sQ = sm1;
  float* sK = sQ + TL * RW;
  float* sG = sK + TL * RW;
  float* sV = sG + TL * RW;
  const int H = (int)p.H, C = H * 128, C3 = 3 * C;
  const int h = blockIdx.x, n = blockIdx.y, tid = threadIdx.x;
  const int s = reinterpret_cast<const int*>(p.slots)[n];
  if (s < 0) return;   // padding request: no conv window, no ring rows; kernel 2 writes o = 0
  const long long sc = reinterpret_cast<const int*>(p.scratch)[n];
  const long long bos = reinterpret_cast<const int*>(p.cu)[n];
  unsigned* cwin = reinterpret_cast<unsigned*>(p.cwin);   // bf16 pairs
  const int proj = tid >> 6, cp = (tid & 63) * 2;

  const long long ringbase = ((long long)s * H + h) * p.RL;
  if (proj < 3) {
    const int ch = proj * C + h * 128 + cp;
    const unsigned* x = reinterpret_cast<const unsigned*>(p.x);
    const unsigned* cs = reinterpret_cast<const unsigned*>(p.cs);
    unsigned raw[TL + 3];
#pragma unroll
    for (int w = 0; w < 3; ++w) raw[w] = cs[((long long)s * p.CS0 + (long long)w * C3 + ch) >> 1];
#pragma unroll
    for (int t = 0; t < TL; ++t) raw[3 + t] = x[((bos + t) * p.X0 + ch) >> 1];
    const float4 w0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.cw) + (long long)ch * 4);
    const float4 w1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.cw) + (long long)(ch + 1) * 4);
    float* dstS = proj == 0 ? sQ : (proj == 1 ? sK : sV);
    unsigned* ring = proj == 1 ? reinterpret_cast<unsigned*>(p.rawk) : reinterpret_cast<unsigned*>(p.rawv);
#pragma unroll
    for (int t = 0; t < TL; ++t) {
      float y0 = bf2f(raw[t] & 0xffffu) * w0.x, y1 = bf2f(raw[t] >> 16) * w1.x;
      y0 = fmaf(bf2f(raw[t + 1] & 0xffffu), w0.y, y0); y1 = fmaf(bf2f(raw[t + 1] >> 16), w1.y, y1);
      y0 = fmaf(bf2f(raw[t + 2] & 0xffffu), w0.z, y0); y1 = fmaf(bf2f(raw[t + 2] >> 16), w1.z, y1);
      y0 = fmaf(bf2f(raw[t + 3] & 0xffffu), w0.w, y0); y1 = fmaf(bf2f(raw[t + 3] >> 16), w1.w, y1);
      const float a0 = y0 * sigm(y0), a1 = y1 * sigm(y1);
      *reinterpret_cast<float2*>(dstS + t * RW + cp) = make_float2(a0, a1);
      if (proj > 0) ring[((ringbase + t) * 128 + cp) >> 1] = pack2(a0, a1);
#pragma unroll
      for (int w = 0; w < 3; ++w)
        cwin[(sc * p.CW0 + (long long)t * p.CW1 + (long long)w * C3 + ch) >> 1] = raw[t + 1 + w];
    }
  } else {
    const float A = __expf(reinterpret_cast<const float*>(p.alog)[h]);
    const float2 db = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(p.dtb) + h * 128 + cp);
    const unsigned* ga = reinterpret_cast<const unsigned*>(p.a);
    float* gk = reinterpret_cast<float*>(p.gk);
#pragma unroll
    for (int t = 0; t < TL; ++t) {
      const unsigned r = ga[((bos + t) * C + h * 128 + cp) >> 1];
      const float g0 = p.lb * sigm(A * (bf2f(r & 0xffffu) + db.x));
      const float g1 = p.lb * sigm(A * (bf2f(r >> 16) + db.y));
      *reinterpret_cast<float2*>(sG + t * RW + cp) = make_float2(g0, g1);
      *reinterpret_cast<float2*>(gk + (ringbase + t) * 128 + cp) = make_float2(g0, g1);
    }
  }
  float* scr = reinterpret_cast<float*>(p.scr) + ((long long)n * H + h) * L::SCR;
  if (tid < TL) {
    const float be = sigm(bf2f(reinterpret_cast<const bf16*>(p.b)[(bos + tid) * p.B0 + h]));
    reinterpret_cast<float*>(p.beta)[ringbase + tid] = be;
    scr[L::NC * 128 + TL * TL + tid] = be;
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  for (int t = warp; t < TL; t += 8) {
    float qq = 0.f, kk = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float qv = sQ[t * RW + lane + 32 * i], kv = sK[t * RW + lane + 32 * i];
      qq = fmaf(qv, qv, qq); kk = fmaf(kv, kv, kk);
    }
#pragma unroll
    for (int off = 16; off; off >>= 1) {
      qq += __shfl_xor_sync(0xffffffffu, qq, off);
      kk += __shfl_xor_sync(0xffffffffu, kk, off);
    }
    const float rq = rsqrtf(qq + 1e-6f) * 0.08838834764831845f, rk = rsqrtf(kk + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) { sQ[t * RW + lane + 32 * i] *= rq; sK[t * RW + lane + 32 * i] *= rk; }
  }
  __syncthreads();
  // factored pair form e^{G_t-G_j} = e^{G_t} e^{-G_j}: exact in fp32 range while TL*|lb| < 80.5
  const bool fact = fabsf(p.lb) * (float)TL < 80.5f;
  if (tid < 128) {
    float G = 0.f;
    float* sVh = scr + L::NC * 128 + L::ABP + (tid >> 6) * TL * 64 + (tid & 63);
#pragma unroll
    for (int t = 0; t < TL; ++t) {
      G += sG[t * RW + tid];
      sG[t * RW + tid] = G;
      const float e = __expf(G);
      const float k_orig = sK[t * RW + tid];
      const float q_orig = sQ[t * RW + tid];
      const float kp = k_orig * e, qp = q_orig * e;
      scr[t * 128 + tid] = kp;
      scr[(TL + t) * 128 + tid] = qp;
      sVh[t * 64] = sV[t * RW + tid];
      if (fact) {
        sK[t * RW + tid] = kp;
        sQ[t * RW + tid] = qp;
        sV[t * RW + tid] = k_orig * __expf(-G);
      }
    }
  }
  __syncthreads();
  if (fact) {
    const float* sKm = sV;
    const float* sKp = sK;
    const float* sQp = sQ;
    for (int pr = tid; pr < TL * TL; pr += 256) {
      const int t = pr / TL, jj = pr % TL;
      if (jj <= t) {
        float sa = 0.f, sb = 0.f;
        const float4* km = reinterpret_cast<const float4*>(sKm + jj * RW);
        const float4* kp = reinterpret_cast<const float4*>(sKp + t * RW);
        const float4* qp = reinterpret_cast<const float4*>(sQp + t * RW);
#pragma unroll 8
        for (int c4 = 0; c4 < 32; ++c4) {
          const float4 m = km[c4], k = kp[c4], q = qp[c4];
          sa = fmaf(m.x, k.x, sa); sa = fmaf(m.y, k.y, sa); sa = fmaf(m.z, k.z, sa); sa = fmaf(m.w, k.w, sa);
          sb = fmaf(m.x, q.x, sb); sb = fmaf(m.y, q.y, sb); sb = fmaf(m.z, q.z, sb); sb = fmaf(m.w, q.w, sb);
        }
        scr[L::NC * 128 + t * TL + jj] = sb;
        if (jj < t) scr[L::NC * 128 + jj * TL + t] = sa;
      }
    }
    return;
  }
  for (int pr = warp; pr < TL * TL; pr += 8) {
    const int t = pr / TL, jj = pr % TL;
    if (jj <= t) {
      float sa = 0.f, sb = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = lane + 32 * i;
        const float kd = sK[jj * RW + c] * __expf(sG[t * RW + c] - sG[jj * RW + c]);
        sa = fmaf(kd, sK[t * RW + c], sa);
        sb = fmaf(kd, sQ[t * RW + c], sb);
      }
#pragma unroll
      for (int off = 16; off; off >>= 1) {
        sa += __shfl_xor_sync(0xffffffffu, sa, off);
        sb += __shfl_xor_sync(0xffffffffu, sb, off);
      }
      if (lane == 0) {
        scr[L::NC * 128 + t * TL + jj] = sb;
        if (jj < t) scr[L::NC * 128 + jj * TL + t] = sa;
      }
    }
  }
}

// ---------------------------------------------------------------- kernel 2: persistent ring
#ifndef KDA_PREP_ONLY   // test builds for GPUs older than sm_100 keep kernel 1 only
__device__ __forceinline__ void bulk(unsigned dst, const char* src, unsigned bytes, unsigned mb) {
  for (unsigned off = 0; off < bytes; off += 16384u) {
    const unsigned sz = bytes - off < 16384u ? bytes - off : 16384u;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst + off), "l"(src + off), "r"(sz), "r"(mb) : "memory");
  }
}

template <int TL>
__device__ __forceinline__ void ring(const P2& p) {
  typedef Lay<TL> L;
  constexpr int R = 64, NC = 2 * TL, NF = 2 * NC, RS = L::RS, STG = L::STG;
  constexpr unsigned SB = R * 128 * 4, WB = (NC * 128 + L::ABP) * 4, VB = TL * 64 * 4;
  extern __shared__ __align__(128) unsigned char sm2[];
  const unsigned mb0 = (unsigned)__cvta_generic_to_shared(sm2);
  float* stages = reinterpret_cast<float*>(sm2 + 128);
  constexpr int AXN = L::ABP;  // [target-opt] A/B/beta only (V hoisted to rV[TL])
  float* sRes = stages + NST * STG;       // 2 x [R][RS]
  float* sAux = sRes + 2 * R * RS;        // 2 x [AXN]
  const unsigned sb0 = (unsigned)__cvta_generic_to_shared(stages);
  const int H = (int)p.H, items = (int)p.N * H * 2;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = lane >> 3, kg = lane & 7;
  const int* slots = reinterpret_cast<const int*>(p.slots);
  const int* cu = reinterpret_cast<const int*>(p.cu);

  auto issue_state = [&](int it, int stg) {
    const int n = it / (2 * H), rem = it % (2 * H), h = rem >> 1, half = rem & 1;
    int s = slots[n]; s = s < 0 ? 0 : s;
    const char* src = reinterpret_cast<const char*>(p.st) +
                      ((long long)s * p.SS + ((long long)h * 128 + half * 64) * 128) * 4;
    const unsigned mb = mb0 + 8 * stg;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(SB + WB + VB) : "memory");
    bulk(sb0 + stg * STG * 4, src, SB, mb);
  };
  auto issue_scr = [&](int it, int stg) {
    const int n = it / (2 * H), rem = it % (2 * H), h = rem >> 1, half = rem & 1;
    const char* src = reinterpret_cast<const char*>(p.scr) + ((long long)n * H + h) * L::SCR * 4;
    const unsigned mb = mb0 + 8 * stg, dst = sb0 + stg * STG * 4 + SB;
    bulk(dst, src, WB, mb);
    bulk(dst + WB, src + WB + half * VB, VB, mb);
  };

  if (tid == 0) {
    for (int i = 0; i < NST; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb0 + 8 * i));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    for (int i = 0; i < NST; ++i) { const int it = blockIdx.x + i * gridDim.x; if (it < items) issue_state(it, i); }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("fence.proxy.async.global;" ::: "memory");
    for (int i = 0; i < NST; ++i) { const int it = blockIdx.x + i * gridDim.x; if (it < items) issue_scr(it, i); }
  }
  __syncthreads();
  bf16* o = reinterpret_cast<bf16*>(p.o);
  int k = 0;
  for (int it = blockIdx.x; it < items; it += gridDim.x, ++k) {
    const int stg = k % NST;
    const unsigned par = (k / NST) & 1;
    { unsigned done = 0;
      while (!done)
        asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
                     : "=r"(done) : "r"(mb0 + 8 * stg), "r"(par) : "memory"); }
    const float* S = stages + stg * STG;
    const float* sW = S + R * 128;
    const float* sA = sW + NC * 128;
    // solve inputs (A | B | beta | V, contiguous) -> double-buffered aux so the stage is free at the one barrier
    float* RB = sRes + (k & 1) * (R * RS);
    float* AX = sAux + (k & 1) * AXN;
    for (int i = tid; i < AXN / 4; i += 256)
      reinterpret_cast<float4*>(AX)[i] = reinterpret_cast<const float4*>(sA)[i];
    constexpr int HC = (TL + 1) / 2;  // [target-opt]
    constexpr int NFP = TL <= 8 ? (4 * TL + 7) / 8 * 8 : (4 * HC + 7) / 8 * 8;
    float accp[NFP];
    if constexpr (TL <= 8) {
      // 4 rows/lane: warps 0-3 / 4-7 take columns [0,TL) / [TL,2TL) over 16 rows each.
      // FFMA2 accumulates even/odd K partials in a pair (no operand duplication), summed afterwards.
      const int rbase = (warp & 3) * 16, cbase = (warp >> 2) * TL;
      unsigned long long acc2[4 * TL];
#pragma unroll
      for (int i = 0; i < 4 * TL; ++i) acc2[i] = 0ull;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ulonglong2 st[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
          st[r] = *reinterpret_cast<const ulonglong2*>(S + (rbase + r * 4 + rg) * 128 + j * 32 + kg * 4);
#pragma unroll
        for (int c = 0; c < TL; ++c) {
          const ulonglong2 w = *reinterpret_cast<const ulonglong2*>(sW + (cbase + c) * 128 + j * 32 + kg * 4);
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            asm("fma.rn.f32x2 %0, %1, %2, %0;" : "+l"(acc2[r * TL + c]) : "l"(st[r].x), "l"(w.x));
            asm("fma.rn.f32x2 %0, %1, %2, %0;" : "+l"(acc2[r * TL + c]) : "l"(st[r].y), "l"(w.y));
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NFP; ++i) {
        if (i < 4 * TL) {
          float lo, hi;
          asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(acc2[i]));
          accp[i] = lo + hi;
        } else {
          accp[i] = 0.f;
        }
      }
#pragma unroll
      for (int lv = 0; lv < 3; ++lv) {
        const int hh = NFP >> (lv + 1), m = 4 >> lv;
        const bool sel = (kg & m) != 0;
#pragma unroll
        for (int i = 0; i < hh; ++i) {
          const float keep = sel ? accp[hh + i] : accp[i], send = sel ? accp[i] : accp[hh + i];
          accp[i] = keep + __shfl_xor_sync(0xffffffffu, send, m);
        }
      }
#pragma unroll
      for (int i = 0; i < NFP / 8; ++i) {
        const int f = kg * (NFP / 8) + i;
        if (f < 4 * TL) {
          const int r = f / TL, c = f % TL;
          RB[(rbase + r * 4 + rg) * RS + cbase + c] = accp[i];
        }
      }
    } else {
      // Column-split 2-pass FFMA2 for TL > 8: 4 rows x ceil(TL/2) cols x 2 passes (-29%..-33% LDS.128, zero spills!).
      const int rbase = (warp & 3) * 16, cbase = (warp >> 2) * TL;
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int coff = pass * HC;
        const int clen = (pass == 0) ? HC : (TL - HC);
        unsigned long long acc2[4 * HC];  // [target-opt]
#pragma unroll
        for (int i = 0; i < 4 * HC; ++i) acc2[i] = 0ull;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ulonglong2 st[4];
#pragma unroll
          for (int r = 0; r < 4; ++r)
            st[r] = *reinterpret_cast<const ulonglong2*>(S + (rbase + r * 4 + rg) * 128 + j * 32 + kg * 4);
#pragma unroll
          for (int c = 0; c < HC; ++c) {
            if (c < clen) {
              const ulonglong2 w = *reinterpret_cast<const ulonglong2*>(sW + (cbase + coff + c) * 128 + j * 32 + kg * 4);
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                asm("fma.rn.f32x2 %0, %1, %2, %0;" : "+l"(acc2[r * HC + c]) : "l"(st[r].x), "l"(w.x));
                asm("fma.rn.f32x2 %0, %1, %2, %0;" : "+l"(acc2[r * HC + c]) : "l"(st[r].y), "l"(w.y));
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < NFP; ++i) {
          if (i < 4 * HC) {
            float lo, hi;
            asm("mov.b64 {%0,%1}, %2;" : "=f"(lo), "=f"(hi) : "l"(acc2[i]));
            accp[i] = lo + hi;
          } else {
            accp[i] = 0.f;
          }
        }
#pragma unroll
        for (int lv = 0; lv < 3; ++lv) {
          const int hh = NFP >> (lv + 1), m = 4 >> lv;
          const bool sel = (kg & m) != 0;
#pragma unroll
          for (int i = 0; i < hh; ++i) {
            const float keep = sel ? accp[hh + i] : accp[i], send = sel ? accp[i] : accp[hh + i];
            accp[i] = keep + __shfl_xor_sync(0xffffffffu, send, m);
          }
        }
#pragma unroll
        for (int i = 0; i < NFP / 8; ++i) {
          const int f = kg * (NFP / 8) + i;
          if (f < 4 * HC) {
            const int r = f / HC, c = f % HC;
            if (c < clen)
              RB[(rbase + r * 4 + rg) * RS + cbase + coff + c] = accp[i];
          }
        }
      }
    }
    // Hoist current item's V-half into dead registers before barrier (drops V from sAux, fitting BPS=2 at TL=12!).
    float rV[TL];
    if (tid < R) {
      const float* sV = sA + L::ABP;
#pragma unroll
      for (int t = 0; t < TL; ++t) rV[t] = sV[t * 64 + tid];
    }
    // The one barrier per item: RB[k&1] and AX[k&1] published, the stage fully read (GEMM + aux copy + rV), and every
    // solver has finished item k-1 (it arrives here after that solve), so buffers [(k+1)&1] are free for item k+1.
    __syncthreads();
    if (tid == 0 && it + NST * gridDim.x < items) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue_state(it + NST * gridDim.x, stg);
      issue_scr(it + NST * gridDim.x, stg);
    }
    if (tid < R) {
      const int n = it / (2 * H), rem = it % (2 * H), h = rem >> 1, v = (rem & 1) * 64 + tid;
      const bool valid = slots[n] >= 0;
      const long long bos = cu[n];
      const float* xAB = AX;
      const float* xBe = xAB + TL * TL;
      float u[TL];
#pragma unroll
      for (int t = 0; t < TL; ++t) {
        float a = rV[t] - RB[tid * RS + t];
#pragma unroll
        for (int jj = 0; jj < t; ++jj) a = fmaf(-xAB[jj * TL + t], u[jj], a);
        u[t] = a * xBe[t];
        float ot = RB[tid * RS + TL + t];
#pragma unroll
        for (int jj = 0; jj <= t; ++jj) ot = fmaf(xAB[t * TL + jj], u[jj], ot);
        o[((bos + t) * H + h) * 128 + v] = valid ? (bf16)f2bf(ot) : (bf16)0;
      }
    }
  }
}

#define RING_MINB (TLV <= 12 ? 2 : 1)
extern "C" __global__ void __launch_bounds__(256, RING_MINB) kda_ring(const P2 p) { ring<TLV>(p); }
#endif
extern "C" __global__ void __launch_bounds__(256, 6) kda_prep(const P1 p) { prep<TLV>(p); }
"""


def _check(err, what):
    if int(err):
        raise RuntimeError(f"{what}: {err}")


def _abp(tl):
    return (tl * tl + tl + 3) // 4 * 4  # [target-opt]


def _scr(tl):
    return 2 * tl * 128 + _abp(tl) + 2 * tl * 64


def _smem1(tl):
    return 4 * tl * 132 * 4  # [target-opt]


def _smem2(tl):
    stg = 64 * 128 + 2 * tl * 128 + _abp(tl) + tl * 64
    return 128 + 4 * (NST * stg + 2 * 64 * (2 * tl + 1) + 2 * _abp(tl))  # [target-opt]


def compile_cubin(tl: int, arch: str, prep_only: bool = False) -> bytes:
    """NVRTC-compile both kernels for `tl` tokens per request; `arch` like "sm_103a".

    prep_only (tests on GPUs older than sm_100): kernel 1 alone, without its dependent-launch signal."""
    from cuda.bindings import nvrtc

    err, prog = nvrtc.nvrtcCreateProgram(SRC.encode(), b"kda_verify.cu", 0, [], [])
    _check(err, "nvrtcCreateProgram")
    opts = [f"--gpu-architecture={arch}".encode(), b"-std=c++17", f"-DTLV={tl}".encode(), f"-DNST={NST}".encode()]
    if prep_only:
        opts.append(b"-DKDA_PREP_ONLY")
    (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    _, n = nvrtc.nvrtcGetProgramLogSize(prog)
    log = b" " * n
    nvrtc.nvrtcGetProgramLog(prog, log)
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
    _, n = nvrtc.nvrtcGetCUBINSize(prog)
    image = b" " * n
    nvrtc.nvrtcGetCUBIN(prog, image)
    return image


class _Module:
    """Both kernels for one TL, loaded into the current device's primary context.

    prep_only is for tests on GPUs older than sm_100: kernel 1 runs, kernel 2 is skipped (o stays unwritten)."""

    def __init__(self, tl, prep_only=False):
        from cuda.bindings import driver

        self.driver = driver
        major, minor = torch.cuda.get_device_capability()
        if major < 10 and not prep_only:
            raise RuntimeError(f"needs sm_100 or newer (FFMA2, bulk copies); this GPU is sm_{major}{minor}")
        image = compile_cubin(tl, f"sm_{major}{minor}{'a' if major >= 9 else ''}", prep_only)
        self.device = torch.device("cuda", torch.cuda.current_device())
        err, dev = driver.cuDeviceGet(self.device.index)
        _check(err, "cuDeviceGet")
        err, self.ctx = driver.cuDevicePrimaryCtxRetain(dev)
        _check(err, "cuDevicePrimaryCtxRetain")
        self.ensure_ctx()
        err, self.mod = driver.cuModuleLoadData(image)
        _check(err, "cuModuleLoadData")
        attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        self.smem1, self.smem2 = _smem1(tl), _smem2(tl)
        fns = []
        for name, sm in (("kda_prep", self.smem1), ("kda_ring", self.smem2)):
            if prep_only and name == "kda_ring":
                fns.append(None)
                continue
            err, fn = driver.cuModuleGetFunction(self.mod, name.encode())
            _check(err, "cuModuleGetFunction")
            (err,) = driver.cuFuncSetAttribute(fn, attr, sm)
            _check(err, "cuFuncSetAttribute")
            fns.append(fn)
        self.prep, self.ring = fns
        self.nsm = torch.cuda.get_device_properties(self.device.index).multi_processor_count

    def ensure_ctx(self):
        err, cur = self.driver.cuCtxGetCurrent()
        if int(cur) != int(self.ctx):
            (err,) = self.driver.cuCtxSetCurrent(self.ctx)
            _check(err, "cuCtxSetCurrent")

    def launch(self, fn, grid, smem, params, stream, pdl):
        if fn is None:  # prep_only
            return
        driver = self.driver
        buf = ctypes.create_string_buffer(params, len(params))
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        if not pdl:
            (err,) = driver.cuLaunchKernel(fn, grid[0], grid[1], 1, 256, 1, 1, smem, stream, ctypes.addressof(argv), 0)
            _check(err, "cuLaunchKernel")
            return
        cfg = driver.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid[0], grid[1], 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = 256, 1, 1
        cfg.sharedMemBytes = smem
        cfg.hStream = stream
        at = driver.CUlaunchAttribute()
        at.id = driver.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        at.value.programmaticStreamSerializationAllowed = 1
        cfg.attrs = [at]
        cfg.numAttrs = 1
        (err,) = driver.cuLaunchKernelEx(cfg, fn, ctypes.addressof(argv), 0)
        _check(err, "cuLaunchKernelEx")


_LOCK = threading.Lock()
_MODULES: dict = {}  # tl -> _Module, or the reason (str) it could not be built


def _module(tl):
    mod = _MODULES.get(tl)
    if mod is None:
        with _LOCK:
            mod = _MODULES.get(tl)
            if mod is None:
                try:
                    mod = _Module(tl)
                    logger.info(
                        "[kda-kar] verify: NVRTC kernels built for %d tokens per request on %s",
                        tl,
                        torch.cuda.get_device_name(),
                    )
                except Exception as exc:  # no NVRTC, unsupported GPU, compile error: the CuTe kernel serves
                    mod = f"build failed: {exc}"
                    logger.warning("[kda-kar] verify: %s; using the CuTe kernel", mod)
                _MODULES[tl] = mod
    return mod


def _no(reason):
    if reason not in STATS:
        logger.warning("[kda-kar] verify: CuTe kernel used (%s)", reason)
    STATS[reason] = STATS.get(reason, 0) + 1
    return None


def _aligned(z):
    # A contiguous view at an odd element offset keeps its pointer through .contiguous(): copy it to a fresh
    # (aligned) allocation. Only for small read-only inputs.
    z = z.contiguous()
    if z.data_ptr() % 16:
        z = z.clone()
    return z


def _split3(q, k, v, step_bytes):
    """True when q, k, v are three equal-layout views one after the other in the same storage."""
    return (
        q.stride() == k.stride() == v.stride()
        and q.shape == k.shape == v.shape
        and q.dtype == k.dtype == v.dtype
        and k.data_ptr() - q.data_ptr() == step_bytes
        and v.data_ptr() - k.data_ptr() == step_bytes
    )


def try_verify(**kwargs):
    """Run the verify step; returns o, or None when the caller must run the CuTe kernel.

    An unexpected error also returns None: the CuTe kernel recomputes every output from inputs this module only
    reads, so a half-finished attempt leaves nothing behind. (A sticky CUDA error would fail there as well.)"""
    if not ENABLED:
        return None
    try:
        return _try_verify(**kwargs)
    except Exception as exc:
        return _no(f"error: {type(exc).__name__}: {exc}")


def _try_verify(
    *,
    x_q,  # [1, T, H, 128] bf16 views of mixed_qkv [T, 3C]
    x_k,
    x_v,
    w_q,  # [C, 4] fp32 splits of conv_weights [3C, 4]
    w_k,
    w_v,
    cs_q,  # [S, C, 3] bf16 transposed splits of conv_states [S, 3, 3C]
    cs_k,
    cs_v,
    g,  # [1, T, H, 128] bf16 gate input
    beta,  # [1, T, H] bf16
    A_log,  # [H] fp32
    dt_bias,  # [C] fp32
    recurrent_state,  # [S, H, 128, 128] fp32, read only
    intermediate_state_indices,  # [>= N] int: conv-window cache row per request
    intermediate_conv_q,  # [R, TLc, C, 3] bf16 transposed splits of the conv-window cache [R, TLc, 3, 3C]
    intermediate_conv_k,
    intermediate_conv_v,
    ssm_state_indices,  # [>= N] int: state slot per request, < 0 for CUDA-graph padding rows
    cu_seqlens,  # [N + 1] int: token offsets
    lower_bound,
    scale,
    replayssm_rawv,  # [S, H, L, 128] bf16
    replayssm_rawk,  # [S, H, L, 128] bf16
    replayssm_g,  # [S, H, L, 128] fp32
    replayssm_beta,  # [S, H, L]      fp32
):
    bf, f32 = torch.bfloat16, torch.float32
    t_all, h = x_q.shape[1], x_q.shape[2]
    n = cu_seqlens.numel() - 1
    if n <= 0 or t_all % n:
        return _no("token count")
    tl = t_all // n
    if not 1 <= tl <= MAXTL:
        return _no(f"{tl} tokens per request (kernel covers 1..{MAXTL})")
    c = h * KDIM
    c3 = 3 * c
    dev = x_q.device
    if abs(float(scale) - KDIM**-0.5) > 1e-7:
        return _no("query scale is not 128^-0.5")

    # token inputs: the q | k | v splits of one [T, >=3C] buffer (3C unfused, or wider when sliced from
    # fused_qkvbfg_a_proj, e.g. 24896 = 3C + H + 2*128; even so bf16-pair loads stay 4-byte aligned).
    # ---- glm53fu hotfix "kda-verify-stride" ----
    x0 = x_q.stride(1) if t_all > 1 else c3
    if not (
        x_q.dtype == bf
        and tuple(x_q.shape) == (1, t_all, h, KDIM)
        and x0 >= c3
        and x0 % 2 == 0
        and tuple(x_q.stride()[2:]) == (KDIM, 1)
        and _split3(x_q, x_k, x_v, 2 * c)
    ):
        return _no("q/k/v are not splits of one [T, >=3C] buffer")
    if not (
        w_q.dtype == f32 and tuple(w_q.shape) == (c, 4) and w_q.is_contiguous() and _split3(w_q, w_k, w_v, 16 * c)
    ):
        return _no("conv weights are not splits of one [3C, 4] buffer")
    if not (
        cs_q.dtype == bf
        and cs_q.dim() == 3
        and tuple(cs_q.shape[1:]) == (c, 3)
        and tuple(cs_q.stride()[1:]) == (1, c3)
        and cs_q.stride(0) % 2 == 0
        and _split3(cs_q, cs_k, cs_v, 2 * c)
    ):
        return _no("conv state is not a [S, 3, 3C] buffer")
    icq = intermediate_conv_q
    if not (
        icq.dtype == bf
        and icq.dim() == 4
        and icq.shape[1] >= tl
        and tuple(icq.shape[2:]) == (c, 3)
        and tuple(icq.stride()[2:]) == (1, c3)
        and icq.stride(0) % 2 == 0
        and icq.stride(1) % 2 == 0
        and _split3(icq, intermediate_conv_k, intermediate_conv_v, 2 * c)
    ):
        return _no("conv-window cache is not a [R, T, 3, 3C] buffer")
    st = recurrent_state
    if not (
        st.dtype == f32
        and st.dim() == 4
        and tuple(st.shape[1:]) == (h, KDIM, KDIM)
        and tuple(st.stride()[1:]) == (KDIM * KDIM, KDIM, 1)
        and st.stride(0) % 4 == 0
    ):
        return _no("state layout")
    rv, rk, rg, rb = replayssm_rawv, replayssm_rawk, replayssm_g, replayssm_beta
    ring_len = rv.shape[2]
    ring4 = (h * ring_len * KDIM, ring_len * KDIM, KDIM, 1)
    if not (
        ring_len >= tl
        and rv.dtype == bf
        and rk.dtype == bf
        and rg.dtype == f32
        and rb.dtype == f32
        and all(tuple(r.shape[1:]) == (h, ring_len, KDIM) and tuple(r.stride()) == ring4 for r in (rv, rk, rg))
        and tuple(rb.shape[1:]) == (h, ring_len)
        and tuple(rb.stride()) == (h * ring_len, ring_len, 1)
    ):
        return _no("ReplaySSM ring layout")
    if not (
        g.dtype == bf
        and tuple(g.shape) == (1, t_all, h, KDIM)
        and beta.dtype == bf
        and tuple(beta.shape) == (1, t_all, h)
        and A_log.dtype == f32
        and A_log.numel() == h
        and dt_bias.dtype == f32
        and dt_bias.numel() == c
    ):
        return _no("gate / beta inputs")
    if intermediate_state_indices.numel() < n or ssm_state_indices.numel() < n:
        return _no("index tensors shorter than the batch")
    pools = (x_q, w_q, cs_q, icq, st, rv, rk, rg, rb)
    if any(z.device != dev for z in pools + (g, beta, A_log, dt_bias)):
        return _no("inputs on different devices")
    if any(z.data_ptr() % 16 for z in pools):
        return _no("a buffer is not 16-byte aligned")

    mod = _module(tl)
    if isinstance(mod, str):
        return _no(mod)
    if dev != mod.device or torch.cuda.current_device() != mod.device.index:
        return _no("inputs on another device than the kernels")

    ga, alog, dtb = (_aligned(z) for z in (g, A_log.reshape(-1), dt_bias.reshape(-1)))
    if beta.stride(2) == 1 and (t_all <= 1 or beta.stride(1) >= h):
        gb = beta
        b0 = beta.stride(1) if t_all > 1 else h  # [target-opt]
    else:
        gb = _aligned(beta)
        b0 = h
    sl = _aligned(ssm_state_indices.reshape(-1).to(torch.int32))
    sci = _aligned(intermediate_state_indices.reshape(-1).to(torch.int32))
    cu = _aligned(cu_seqlens.reshape(-1).to(torch.int32))
    o = torch.empty((1, t_all, h, KDIM), dtype=bf, device=dev)
    scr = torch.empty((n * h * _scr(tl),), dtype=f32, device=dev)

    mod.ensure_ctx()
    stream = mod.driver.CUstream(torch.cuda.current_stream().cuda_stream)
    p1 = struct.pack(
        "16Q8qfi",
        x_q.data_ptr(),
        ga.data_ptr(),
        gb.data_ptr(),
        w_q.data_ptr(),
        cs_q.data_ptr(),
        alog.data_ptr(),
        dtb.data_ptr(),
        sci.data_ptr(),
        sl.data_ptr(),
        icq.data_ptr(),
        rv.data_ptr(),
        rk.data_ptr(),
        rg.data_ptr(),
        rb.data_ptr(),
        scr.data_ptr(),
        cu.data_ptr(),
        n,
        h,
        ring_len,
        icq.stride(0),
        icq.stride(1),
        cs_q.stride(0),
        x0,
        b0,
        float(lower_bound),
        0,
    )
    mod.launch(mod.prep, (h, n), mod.smem1, p1, stream, False)
    p2 = struct.pack("5Q3q", st.data_ptr(), sl.data_ptr(), scr.data_ptr(), o.data_ptr(), cu.data_ptr(), n, h, st.stride(0))
    _bps = BPS if tl <= 12 else 1  # [target-opt]
    mod.launch(mod.ring, (min(n * h * 2, mod.nsm * _bps), 1), mod.smem2, p2, stream, PDL)
    if "nvrtc" not in STATS:
        logger.info(
            "[kda-kar] verify: NVRTC kernels in use (%d requests x %d tokens, %d heads, ring %d, x_stride %d)",
            n, tl, h, ring_len, x0,
        )
    STATS["nvrtc"] = STATS.get("nvrtc", 0) + 1
    return o
