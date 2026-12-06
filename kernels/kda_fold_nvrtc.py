# SPDX-License-Identifier: Apache-2.0
"""KDA ReplaySSM state commit, NVRTC kernel (kar run kda_fold, candidate c0006, ported to write in place).

Called from `commit_kda_replayssm_spec_all_layers` (kda_replayssm_spec_decode.py) before the Triton
`kda_replayssm_exact_fold_kernel`. `fold_all_layers` returns True when it did the fold and False when the caller
must run the Triton kernel (switched off, unsupported layout, compile failure). Same contract as the Triton kernel:

  * h0[layer, slot] is folded in place for every request whose slot is above `null_block_id` and whose accept
    length is positive; other requests are not touched;
  * with track indices, the state right after step `mamba_steps_to_track[j]` is also stored to
    h0[layer, mamba_track_indices[j]] (extra_buffer snapshot), when that step is below the accept length.

Not bit-identical to the Triton kernel: FP32 throughout, but each 128-term dot product is summed in a different
order and the multiply-adds are fused. Measured on a B300 (kar, 2026-11-14): 1.50x the Triton kernel at 16-48
requests, FP32 error 1.00x the PyTorch reference's.

Differences from kar's c0006, which returned the result in a fresh tensor (its evaluator forbade writing inputs):
items are (layer, request, head, V half) with no track rows of their own; the result goes to the slot it was read
from; null and zero-length requests are skipped instead of written; the null id is a parameter (the engine passes
-1). One persistent CTA owns an item from its prefetch to its store and no two items share state memory, so reading
and writing the same pool is safe as long as slots are distinct per call, which the Triton kernel needs as well.

GLM53_KDA_FOLD=0 switches this module off (the Triton kernel runs).
"""
from __future__ import annotations

import ctypes
import logging
import os
import struct
import threading

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("GLM53_KDA_FOLD", "1") != "0"
# Calls by path, for tests and logs: {"nvrtc": n, "<fallback reason>": n}.
STATS: dict = {}

_SRC = r"""
typedef unsigned short bf16;
typedef unsigned long long u64;
struct Params {
  u64 h0, rawv, rawk, gk, beta, slots, accept, trows, tsteps;
  long long S, HV, H, L, K, V, B, NL, VH, NULLID, TRACK;
};
__device__ __forceinline__ float bf2f(bf16 v) { return __uint_as_float(((unsigned)v) << 16); }

#define KP 128
#define NJ 8
#define NTH (RG * 4)
#define RVH (RG * RPT)
#define NW (NTH / 32)
#define RVW ((RVH + 31) / 32)

// item = (layer, request, head, V half), V half fastest so both halves of one (layer, request, head) run at the
// same time and the second ring fetch hits L2.
__device__ __forceinline__ void decode(long long it, const Params& p, int& vh, int& hvi, long long& row,
                                       long long& layer) {
  vh = (int)(it % p.VH);
  long long q = it / p.VH;
  hvi = (int)(q % p.HV);
  q /= p.HV;
  row = q % p.B;
  layer = q / p.B;
}

__device__ __forceinline__ void prefetch(long long it, long long total, const Params& p, float4* sst, int tid) {
  if (it < total) {
    int vh, hvi; long long row, layer;
    decode(it, p, vh, hvi, row, layer);
    const long long slot = reinterpret_cast<const long long*>(p.slots)[row];
    if (slot > p.NULLID && slot < p.S) {
      const long long K = p.K, V = p.V;
      const float* h0 = reinterpret_cast<const float*>(p.h0) + ((layer * p.S + slot) * p.HV + hvi) * V * K;
      const int c = tid & 3, rg = tid >> 2, K4 = (int)(K >> 2);
      const int v0 = vh * RVH;
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        const int r = v0 + rg + RG * i;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int g = j * 4 + c;
          if (r < V && g < K4) {
            const unsigned d = (unsigned)__cvta_generic_to_shared(sst + (i * NJ + j) * NTH + tid);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(h0 + r * K + g * 4) : "memory");
          }
        }
      }
    }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
}

extern "C" __global__ void __launch_bounds__(NTH, MINB) foldh(const Params p) {
  extern __shared__ float4 smem4[];
  float4* sst = smem4;                                        // [RPT*NJ][NTH] float4, thread-private
  float* sk = reinterpret_cast<float*>(smem4 + RPT * NJ * NTH);
  const long long HV = p.HV, K = p.K, V = p.V, L = p.L, S = p.S;
  const long long VK = V * K;
  float* se = sk + L * KP;
  float* sv = se + L * KP;
  float* sb = sv + L * RVH;
  const int tid = threadIdx.x;
  const int c = tid & 3, rg = tid >> 2, K4 = (int)(K >> 2);
  const int warp = tid >> 5, lane = tid & 31;
  const long long* slots = reinterpret_cast<const long long*>(p.slots);
  const int* accept = reinterpret_cast<const int*>(p.accept);
  const long long* trows = reinterpret_cast<const long long*>(p.trows);
  const int* tsteps = reinterpret_cast<const int*>(p.tsteps);
  float* const pool = reinterpret_cast<float*>(p.h0);
  const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
  const long long total = p.NL * p.B * HV * p.VH;

  prefetch(blockIdx.x, total, p, sst, tid);
  for (long long it = blockIdx.x; it < total; it += gridDim.x) {
    int vh, i_hv; long long jrow, layer;
    decode(it, p, vh, i_hv, jrow, layer);
    const int v0 = vh * RVH;
    const long long slot = slots[jrow];
    const bool valid = slot > p.NULLID && slot < S;
    int n = 0, tstep = -1;
    long long trow = -1;
    float* out = pool;
    const bf16* __restrict__ rk = nullptr; const float* __restrict__ gg = nullptr;
    const bf16* __restrict__ rv = nullptr; const float* __restrict__ bb = nullptr;
    if (valid) {
      n = accept[jrow]; if (n > L) n = (int)L; if (n < 0) n = 0;
      if (p.TRACK) {
        trow = trows[jrow];
        tstep = (trow > p.NULLID && trow < S) ? tsteps[jrow] : -1;
      }
      const long long i_h = i_hv / (HV / p.H);
      const long long base = layer * S + slot;
      out = pool + (base * HV + i_hv) * VK;
      rk = reinterpret_cast<const bf16*>(p.rawk) + (base * p.H + i_h) * L * K;
      gg = reinterpret_cast<const float*>(p.gk) + (base * HV + i_hv) * L * K;
      rv = reinterpret_cast<const bf16*>(p.rawv) + (base * HV + i_hv) * L * V;
      bb = reinterpret_cast<const float*>(p.beta) + (base * HV + i_hv) * L;
    }
    // a warp's ring steps T0, T0+NW, ..., T0+NW*(TB-1) are loaded into registers in one batch
    unsigned short kr[TB][4]; float ev[TB][4], vr[TB][RVW], bv[TB];
#define RING_LOAD(T0)                                                                            \
    _Pragma("unroll") for (int u = 0; u < TB; ++u) {                                              \
      const int t = (T0) + NW * u; const bool ok = t < n;                                         \
      _Pragma("unroll") for (int q = 0; q < 4; ++q) {                                             \
        const int k = lane + 32 * q;                                                              \
        kr[u][q] = (ok && k < K) ? __ldg(rk + t * K + k) : (unsigned short)0;                     \
        ev[u][q] = (ok && k < K) ? __ldg(gg + t * K + k) : 0.f;                                   \
      }                                                                                           \
      _Pragma("unroll") for (int w = 0; w < RVW; ++w) {                                           \
        const int v = lane + 32 * w, gv = v0 + v;                                                 \
        vr[u][w] = (ok && v < RVH && gv < V) ? bf2f(__ldg(rv + t * V + gv)) : 0.f;                \
      }                                                                                           \
      bv[u] = (ok && lane == 0) ? __ldg(bb + t) : 0.f;                                            \
    }
#if EARLY
    RING_LOAD(warp)
#endif
    asm volatile("cp.async.wait_group 0;" ::: "memory");      // this thread's slab for item `it` has landed
    float4 h[RPT][NJ];
    unsigned dep = 0;
#pragma unroll
    for (int i = 0; i < RPT; ++i)
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int r = v0 + rg + RG * i, g = j * 4 + c;
        h[i][j] = (valid && r < V && g < K4) ? sst[(i * NJ + j) * NTH + tid] : z4;
        dep |= __float_as_uint(h[i][j].x) | __float_as_uint(h[i][j].y) | __float_as_uint(h[i][j].z) |
               __float_as_uint(h[i][j].w);
      }
    // the next cp.async overwrites the slab: make its issue depend on every value just read from it
    unsigned zero;
    asm volatile("and.b32 %0, %1, 0;" : "=r"(zero) : "r"(dep));
    prefetch(it + gridDim.x + zero, total, p, sst, tid);

    // no slot, or nothing accepted: the engine's kernel returns without writing (block-uniform)
    if (!valid || n == 0) continue;

#if !EARLY
    RING_LOAD(warp)
#endif
    __syncthreads();              // every thread is done reading the previous item's ring
    for (int t0 = warp;;) {
#pragma unroll
      for (int u = 0; u < TB; ++u) {
        const int t = t0 + NW * u;
        if (t < n) {              // warp-uniform
          float kv[4], s2[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) { kv[q] = bf2f(kr[u][q]); s2[q] = kv[q] * kv[q]; }
          float ss = (s2[0] + s2[1]) + (s2[2] + s2[3]);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          const float nrm = sqrtf(ss + 1e-6f);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int k = lane + 32 * q;
            sk[t * KP + k] = kv[q] / nrm;
            se[t * KP + k] = expf(ev[u][q]);
          }
#pragma unroll
          for (int w = 0; w < RVW; ++w) {
            const int v = lane + 32 * w;
            if (v < RVH) sv[t * RVH + v] = vr[u][w];
          }
          if (lane == 0) sb[t] = bv[u];
        }
      }
      t0 += NW * TB;
      if (t0 >= n) break;
      RING_LOAD(t0)
    }
    __syncthreads();
#undef RING_LOAD

    // extra_buffer snapshot target: the same head and V half of the track slot (used only when tstep >= 0)
    float* tout = tstep >= 0 ? pool + ((layer * S + trow) * HV + i_hv) * VK : out;
    for (int t = 0; t < n; ++t) {
      float4 kk[NJ], ee[NJ];
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        kk[j] = reinterpret_cast<const float4*>(sk + t * KP)[j * 4 + c];
        ee[j] = reinterpret_cast<const float4*>(se + t * KP)[j * 4 + c];
      }
      const float be = sb[t];
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        float4 a = z4;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          h[i][j].x *= ee[j].x; h[i][j].y *= ee[j].y; h[i][j].z *= ee[j].z; h[i][j].w *= ee[j].w;
          a.x = fmaf(h[i][j].x, kk[j].x, a.x); a.y = fmaf(h[i][j].y, kk[j].y, a.y);
          a.z = fmaf(h[i][j].z, kk[j].z, a.z); a.w = fmaf(h[i][j].w, kk[j].w, a.w);
        }
        float d = (a.x + a.y) + (a.z + a.w);
        d += __shfl_xor_sync(0xffffffffu, d, 1);
        d += __shfl_xor_sync(0xffffffffu, d, 2);
        const float vv = (sv[t * RVH + rg + RG * i] - d) * be;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          h[i][j].x = fmaf(vv, kk[j].x, h[i][j].x); h[i][j].y = fmaf(vv, kk[j].y, h[i][j].y);
          h[i][j].z = fmaf(vv, kk[j].z, h[i][j].z); h[i][j].w = fmaf(vv, kk[j].w, h[i][j].w);
        }
      }
      if (t == tstep) {
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
          const int r = v0 + rg + RG * i;
#pragma unroll
          for (int j = 0; j < NJ; ++j) {
            const int g = j * 4 + c;
            if (r < V && g < K4) reinterpret_cast<float4*>(tout + r * K)[g] = h[i][j];
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
      const int r = v0 + rg + RG * i;
#pragma unroll
      for (int j = 0; j < NJ; ++j) {
        const int g = j * 4 + c;
        if (r < V && g < K4) reinterpret_cast<float4*>(out + r * K)[g] = h[i][j];
      }
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
}
"""

CFG = dict(RG=32, RPT=2, MINB=4, TB=3, EARLY=1)
_SLAB = 16 * CFG["RG"] * 4 * CFG["RPT"] * 8  # 32 KB: the thread-private state slab
MAX_RING = 64


def _check(err, what):
    if int(err):
        raise RuntimeError(f"{what}: {err}")


class _Kernel:
    def __init__(self):
        from cuda.bindings import driver, nvrtc

        self.driver = driver
        err, prog = nvrtc.nvrtcCreateProgram(_SRC.encode(), b"kda_fold.cu", 0, [], [])
        _check(err, "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        opts = [f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode(), b"-std=c++17"]
        opts += [f"-D{k}={v}".encode() for k, v in CFG.items()]
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        _, n = nvrtc.nvrtcGetProgramLogSize(prog)
        log = b" " * n
        nvrtc.nvrtcGetProgramLog(prog, log)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        _, n = nvrtc.nvrtcGetCUBINSize(prog)
        image = b" " * n
        nvrtc.nvrtcGetCUBIN(prog, image)
        self.device = torch.device("cuda", torch.cuda.current_device())
        err, dev = driver.cuDeviceGet(self.device.index)
        _check(err, "cuDeviceGet")
        err, self.ctx = driver.cuDevicePrimaryCtxRetain(dev)
        _check(err, "cuDevicePrimaryCtxRetain")
        self._enter()
        err, self.mod = driver.cuModuleLoadData(image)
        _check(err, "cuModuleLoadData")
        err, self.fn = driver.cuModuleGetFunction(self.mod, b"foldh")
        _check(err, "cuModuleGetFunction")
        self.threads = CFG["RG"] * 4
        self.rvh = CFG["RG"] * CFG["RPT"]
        self.sms = torch.cuda.get_device_properties(self.device.index).multi_processor_count
        self.occ = {}
        self.smem_ok = 0  # largest dynamic shared-memory size the function has been allowed
        self.smem_bad = None  # smallest size the GPU refused
        (err,) = driver.cuFuncSetAttribute(
            self.fn, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100
        )
        _check(err, "cuFuncSetAttribute carveout")

    def _enter(self):
        err, cur = self.driver.cuCtxGetCurrent()
        if int(cur) != int(self.ctx):
            (err,) = self.driver.cuCtxSetCurrent(self.ctx)
            _check(err, "cuCtxSetCurrent")

    def smem(self, ring):
        return 4 * ring * (2 * 128 + self.rvh + 1) + _SLAB

    def reserve(self, smem):
        """Allow `smem` bytes of dynamic shared memory; False when this GPU has less per block."""
        if smem <= self.smem_ok:
            return True
        if self.smem_bad is not None and smem >= self.smem_bad:
            return False
        self._enter()
        (err,) = self.driver.cuFuncSetAttribute(
            self.fn, self.driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem
        )
        if int(err):
            self.smem_bad = smem
            return False
        self.smem_ok = smem
        return True

    def resident(self, smem):
        occ = self.occ.get(smem)
        if occ is None:
            err, occ = self.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.fn, self.threads, smem)
            _check(err, "cuOccupancyMaxActiveBlocksPerMultiprocessor")
            occ = max(1, int(occ))
            self.occ[smem] = occ
        return occ * self.sms

    def launch(self, blocks, params, smem):
        self._enter()
        buf = ctypes.create_string_buffer(params, len(params))
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(buf))
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        (err,) = self.driver.cuLaunchKernel(
            self.fn, blocks, 1, 1, self.threads, 1, 1, smem, stream, ctypes.addressof(argv), 0
        )
        _check(err, "cuLaunchKernel")


_LOCK = threading.Lock()
_KH = None
_BROKEN = None  # the reason, once the kernel failed to build


def _kernel():
    global _KH, _BROKEN
    if _KH is None and _BROKEN is None:
        with _LOCK:
            if _KH is None and _BROKEN is None:
                try:
                    _KH = _Kernel()
                    logger.info("[kda-kar] fold: NVRTC kernel built for %s", torch.cuda.get_device_name())
                except Exception as exc:  # no NVRTC, unsupported GPU, compile error: the Triton kernel serves
                    _BROKEN = f"build failed: {exc}"
                    logger.warning("[kda-kar] fold: %s; using the Triton kernel", _BROKEN)
    return _KH


def _no(reason):
    if reason not in STATS:
        logger.warning("[kda-kar] fold: Triton kernel used (%s)", reason)
    STATS[reason] = STATS.get(reason, 0) + 1
    return False


def fold_all_layers(
    checkpoint_state: torch.Tensor,  # [NL, S, HV, V, K] fp32, folded in place
    rawv_cache: torch.Tensor,  # [NL, S, HV, L, V] bf16
    rawk_cache: torch.Tensor,  # [NL, S, H,  L, K] bf16
    gk_cache: torch.Tensor,  # [NL, S, HV, L, K] fp32
    beta_cache: torch.Tensor,  # [NL, S, HV, L]    fp32
    ssm_state_indices: torch.Tensor,  # [B] int
    accept_lens: torch.Tensor,  # [B] int
    max_cache_len: int,
    num_k_heads: int,
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    null_block_id: int = 0,
) -> bool:
    """Fold every layer's accepted window in place. False: not done, the caller runs the Triton kernel.

    An unexpected error while preparing the launch also returns False (nothing has been written yet). An error from
    the launch itself is raised: the state may be partly folded, and folding it again would be wrong."""
    if not ENABLED:
        return False
    try:
        plan = _plan(
            checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache, ssm_state_indices, accept_lens,
            max_cache_len, num_k_heads, mamba_track_indices, mamba_steps_to_track, use_qk_l2norm_in_kernel,
            null_block_id,
        )
    except Exception as exc:
        return _no(f"error: {type(exc).__name__}: {exc}")
    if plan is False:
        return False
    if plan is not True:
        kh, blocks, params, smem, keep, what = plan
        kh.launch(blocks, params, smem)
        del keep
        if "nvrtc" not in STATS:
            logger.info("[kda-kar] fold: NVRTC kernel in use (%s)", what)
    STATS["nvrtc"] = STATS.get("nvrtc", 0) + 1
    return True


def _plan(checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache, ssm_state_indices, accept_lens,
          max_cache_len, num_k_heads, mamba_track_indices, mamba_steps_to_track, use_qk_l2norm_in_kernel,
          null_block_id):
    """False: not for this kernel (reason logged). True: nothing to fold. Otherwise the launch arguments."""
    h0, rawv, rawk, gk, beta = checkpoint_state, rawv_cache, rawk_cache, gk_cache, beta_cache
    if h0.dim() != 5 or not h0.is_cuda:
        return _no("state is not a [layers, slots, HV, V, K] CUDA tensor")
    nl, s_dim, hv, v, k = h0.shape
    if rawv.dim() != 5 or rawk.dim() != 5:
        return _no("ring rank")
    h_k, ring = rawk.shape[2], rawv.shape[3]
    if (
        tuple(rawv.shape) != (nl, s_dim, hv, ring, v)
        or tuple(rawk.shape) != (nl, s_dim, h_k, ring, k)
        or tuple(gk.shape) != (nl, s_dim, hv, ring, k)
        or tuple(beta.shape) != (nl, s_dim, hv, ring)
    ):
        return _no("ring shapes")
    if int(max_cache_len) != ring or int(num_k_heads) != h_k or not use_qk_l2norm_in_kernel:
        return _no("ring length, key heads or key norm differ from the kernel's")
    if not (k % 4 == 0 and 0 < k <= 128 and v > 0 and 0 < ring <= MAX_RING and h_k > 0 and hv % h_k == 0):
        return _no("sizes outside the kernel's range")
    if not (
        h0.dtype == torch.float32
        and gk.dtype == torch.float32
        and beta.dtype == torch.float32
        and rawv.dtype == torch.bfloat16
        and rawk.dtype == torch.bfloat16
    ):
        return _no("dtypes")
    if not all(x.is_contiguous() and x.device == h0.device for x in (h0, rawv, rawk, gk, beta)):
        return _no("a pool is not contiguous or on another device")
    # the kernel copies and stores the state in 16-byte pieces: a misaligned base is a sticky CUDA error
    if h0.data_ptr() % 16 or rawv.data_ptr() % 2 or rawk.data_ptr() % 2 or gk.data_ptr() % 4 or beta.data_ptr() % 4:
        return _no("a pool is not aligned")
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    index = [ssm_state_indices, accept_lens] + ([mamba_track_indices, mamba_steps_to_track] if has_track else [])
    b = ssm_state_indices.shape[0] if ssm_state_indices.dim() == 1 else -1
    if b < 0 or any(x.dim() != 1 or x.shape[0] < b or x.device != h0.device for x in index):
        return _no("index tensors")
    kh = _kernel()
    if kh is None:
        return _no(_BROKEN)
    if h0.device != kh.device or torch.cuda.current_device() != kh.device.index:
        return _no("state on another device than the kernel")
    smem = kh.smem(ring)
    if not kh.reserve(smem):
        return _no(f"ring {ring} needs more shared memory per block than this GPU has")
    if b == 0 or nl == 0 or hv == 0:
        return True
    slots = ssm_state_indices.to(torch.int64).contiguous()
    accept = accept_lens.to(torch.int32).contiguous()
    if has_track:
        trows = mamba_track_indices.to(torch.int64).contiguous()
        tsteps = mamba_steps_to_track.to(torch.int32).contiguous()
    else:
        trows, tsteps = slots, accept  # never read (TRACK = 0)
    vh = (v + kh.rvh - 1) // kh.rvh
    params = struct.pack(
        "9Q11q",
        h0.data_ptr(),
        rawv.data_ptr(),
        rawk.data_ptr(),
        gk.data_ptr(),
        beta.data_ptr(),
        slots.data_ptr(),
        accept.data_ptr(),
        trows.data_ptr(),
        tsteps.data_ptr(),
        s_dim,
        hv,
        h_k,
        ring,
        k,
        v,
        b,
        nl,
        vh,
        int(null_block_id),
        1 if has_track else 0,
    )
    total = nl * b * hv * vh
    # the index copies must outlive the launch call; later work on this stream runs after the kernel
    keep = (slots, accept, trows, tsteps)
    return kh, min(total, kh.resident(smem)), params, smem, keep, f"{nl} layers, {b} requests, ring {ring}"
