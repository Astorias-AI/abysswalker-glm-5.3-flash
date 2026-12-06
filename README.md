# GLM-5.3-Flash Turbo V15.1 — SM103 Kernels & SGLang Setup

Custom NVIDIA Blackwell Ultra (**B300 / `sm_103`**) Triton + NVRTC CUDA kernels, FlashInfer NVFP4 MoE autotune tactics, and drop-in SGLang patches for serving **GLM-5.3-Flash NVFP4** with **DFlash2 speculative decoding (`k=10`)**, FP8 KV cache, and HiCache.

Designed to install cleanly over stock upstream [SGLang](https://github.com/sgl-project/sglang) with a single command (`python3 install.py --apply`), with full idempotency, clean uninstall (`--revert`), and a one-flag **100% Exact Lossless Mode**.

---

## Performance Summary (1× NVIDIA B300 SXM6 AC, 900s AgentX `c=32`)

Measured with `agentx-harness==1.0.14` (`c=32`, `warmup=10/lane`, `duration=900s`, `max_ctx=262144`) on 1× NVIDIA B300 SXM6 AC serving GLM-5.3-Flash NVFP4 + DFlash2:

| Stack | Interactivity p50 / avg / p99 (`u/s`) | Active Decode p50 / p99 (`u/s`) | Output Tput (`tok/s`) | Active Decode (`tok/s`) | ITL p50 (`ms`) | TTFT p50 (`ms`) | Prefix Cache Hit | Accept Len `τ` (p50 / avg) | QA / Anti-Loop / Multimodal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Lossless Baseline (`k=8` + KDA NVRTC)** | `80.10` / `89.79` / `231.14` | `114.63` / `350.30` | `982.40` | `1,020.80` | `12.48` | `281.80` | `94.56%` | `— / 3.85` | Lossless reference |
| **Turbo V15.1 (`k=10`, MM-safe `PROMPT_COPY=1`)** | **`137.62` / `159.49` / `503.53`** *(max `888.73`)* | **`197.31` / `690.58`** | **`1,114.59`** (`+13.5%`) | **`1,234.89`** (`+21.0%`) | **`7.26`** (`1.72×`) | **`282.54`** | **`94.50%`** | **`5.87 / 5.96`** (`p90 7.23`) | **PASS** (`0` real loops across 84×6K + 48×1.6K + 581K `<think>` tokens; `8/8` edge cases; `7/7` unit + `8/8` MM HTTP) |

- **1.72× p50 / 1.78× avg per-user interactivity** (`80.10 -> 137.62 u/s` p50, `89.79 -> 159.49 u/s` avg)
- **18.0× faster verify control plane** (`8.78 ms -> 0.488 ms/step`, `-8.3 ms/step`) via 6 fused Triton control-plane kernels eliminating ~110 eager PyTorch launches per verify step
- **1.50× KDA ReplaySSM state fold** and **1.31× KDA speculative verify** via custom NVRTC CUDA kernels (`MAXTL=16`, zero-spill column-split 2-pass FFMA2, `BPS=2` up to `TL=12`)
- **2.6× larger target GPU KV pool** (`1.82M -> 4.77M` tokens at `c=32`) via the per-request DFlash2 draft KV ring (`GLM53U_DRAFT_RING=1`)

---

## Quick Start Over SGLang

### Requirements

- **GPU:** NVIDIA B300 (`sm_103`; SXM6 AC or PC). KDA fold & Triton kernels also run on `sm_80+`; NVRTC `kda_verify` requires `sm_100+` (automatically falls back to SGLang's stock kernel on older GPUs).
- **Software:** CUDA 13.x, PyTorch 2.x, FlashInfer 0.7.2, Triton, and upstream SGLang (validated on commit [`5007cbd6`](https://github.com/sgl-project/sglang/commit/5007cbd6a57515bf5e008ff2fd2bdb834356b53c)).
- **Checkpoints:** Any GLM-5.3-Flash NVFP4 checkpoint (both **ModelOpt NVFP4** and **compressed-tensors dynamic NVFP4** are supported) + a matching **GLM-5.3-Flash DFlash2** draft model.

### Option 1: Install Directly Over an Existing SGLang Environment

```bash
# 1. Verify anchors in memory without touching disk (optional)
python3 install.py --dry-run

# 2. Install all 5 V15.1 kernels + SGLang patches (auto-detects installed `sglang`,
#    or pass `--sglang-root /path/to/sglang`)
python3 install.py --apply
python3 install.py --check

# 3. Launch with one command (auto-seeds B300 FlashInfer autotune tactics)
MODEL_PATH=/path/to/GLM-5.3-Flash-NVFP4 \
DRAFT_PATH=/path/to/GLM-5.3-Flash-DFlash2 \
bash scripts/serve.sh
```

> **Host RAM note:** `configs/sglang_config.yaml` sets `hicache-size: 280` (tuned for ~340 GiB B300 hosts). Override with `HICACHE_SIZE=120` (or `--hicache-size 120`) on hosts with less RAM.

### Option 2: Launch Directly With `python3 -m sglang.launch_server`

```bash
# Optional: seed pre-tuned B300 SM103 FlashInfer NVFP4 MoE tactics for fast startup
python3 scripts/seed_autotune.py --model-path /path/to/GLM-5.3-Flash-NVFP4

# Load Turbo V15.1 environment preset and launch stock SGLang
set -a && source configs/turbo_v15.1.env && set +a
python3 -m sglang.launch_server \
  --config configs/sglang_config.yaml \
  --model-path /path/to/GLM-5.3-Flash-NVFP4 \
  --speculative-draft-model-path /path/to/GLM-5.3-Flash-DFlash2
```

### Option 3: Docker

```bash
# Build cleanly atop official SGLang CUDA 13 (pins SGLang 5007cbd6 and applies V15.1)
docker build -t glm53-flash-turbo:v15.1 .

# Run in Turbo V15.1 mode
docker run --gpus all --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
  -v /path/to/models:/models:ro \
  -v /path/to/cache:/root/.cache \
  -e MODEL_PATH=/models/GLM-5.3-Flash-NVFP4 \
  -e DRAFT_PATH=/models/GLM-5.3-Flash-DFlash2 \
  glm53-flash-turbo:v15.1
```

### 100% Exact Lossless Mode (Kill-Switch)

Every speculative relaxation and Warp knob is runtime-configurable and defaults safely to OFF unless set. To keep **all SM103 target, NVRTC KDA, FP8 draft `lm_head`, router GEMM, and draft-ring kernel speedups ON** while running **100% stock lossless SGLang speculative verification (`TVD=0`)**:

```bash
# With scripts/serve.sh:
MODE=lossless MODEL_PATH=/path/to/model DRAFT_PATH=/path/to/dflash2 bash scripts/serve.sh

# Or directly with Docker:
docker run --gpus all --ipc=host --network=host \
  -e MODE=lossless \
  -e MODEL_PATH=/models/GLM-5.3-Flash-NVFP4 \
  -e DRAFT_PATH=/models/GLM-5.3-Flash-DFlash2 \
  glm53-flash-turbo:v15.1

# Or manually:
set -a && source configs/lossless.env && set +a
```

### Uninstall / Revert

`install.py --apply` automatically saves `.bak-glm53-v15` backups before modifying any SGLang file. To restore pristine SGLang:

```bash
python3 install.py --revert
```

---

## Custom V15.1 Kernels & Architecture

### 5 Custom Kernel Modules (`kernels/`)

| Kernel Module | Installed SGLang Path | What It Does | Toggle Env |
| --- | --- | --- | --- |
| [`kernels/fused_verify_stats.py`](kernels/fused_verify_stats.py) | `kernels/ops/speculative/glm53_verify_stats.py` | 6 fused Triton control-plane kernels (`18.0×`, `8.78 -> 0.488 ms/step`), Split-V verify stats, fused bonus prepare, 4-window GPU anti-repetition ring guard, 4-layer multimodal-safe GPU prompt-only Copy-Draft hybrid, and CUDA-graph-safe draft sampling prep | `GLM53_OPT_DFLASH_*` |
| [`kernels/fp8_lm_head.py`](kernels/fp8_lm_head.py) | `kernels/ops/speculative/glm53_fp8_lm_head.py` | Drafter-only per-channel FP8 (`float8_e4m3fn`) shadow `lm_head` (`cos=0.99932` vs BF16, `605.6 MiB` vs `1.27 GB`), fused Triton per-token FP8 quant kernel, and optional drafter FP8 backbone. Strictly read-only on target weights; target verification stays BF16 | `GLM53_OPT_DFLASH_FP8_LM_HEAD=1` |
| [`kernels/router_gemm_sm103.py`](kernels/router_gemm_sm103.py) | `kernels/ops/speculative/glm53_router_gemm.py` | Deterministic zero-atomic Split-K SM103 Triton MoE router GEMM (`bf16x2_tc` Tensor-Core exact mantissa split + `fp32_ieee` mode). Eliminates 42× `.float()` copies + cuBLAS SGEMMs per forward pass | `GLM53_OPT_ROUTER_BF16_TC=1` |
| [`kernels/kda_verify_nvrtc.py`](kernels/kda_verify_nvrtc.py) | `kernels/ops/attention/kda_verify_nvrtc.py` | Two-stage PDL-chained NVRTC CUDA kernel (`kda_prep` + persistent `kda_ring`, `1.31×` vs CuTe DSL) with V15.1 upgrades: `MAXTL=16`, zero-spill column-split 2-pass FFMA2, `BPS=2` up to `TL=12`, packed strictly-upper A + lower B, in-place `RW=132` SMEM aliasing, and strided fused `X0`/`B0` inputs | `GLM53_KDA_VERIFY=1` |
| [`kernels/kda_fold_nvrtc.py`](kernels/kda_fold_nvrtc.py) | `kernels/ops/attention/linear/kda_fold_nvrtc.py` | Persistent NVRTC CUDA kernel (`1.50×` vs Triton `kda_replayssm_exact_fold_kernel`) performing in-place ReplaySSM state folding and extra-buffer snapshot tracking | `GLM53_KDA_FOLD=1` |

### SM103 Engine Optimizations & Safety Fixes (`patches/`)

- **Target & Drafter Overlap:** Dual-stream DSA verify overlap (`forward_mla.py`), deferred finalize + cached NVFP4 global scale + overlapped per-token FP4 quant (`flashinfer_trtllm.py`, `deepseek_v2.py`), packed `[wk; index_kpool_compress_gate]` fusion (`dsa_indexer_kpool.py`), zero-D2H DFlash plan + single SWA wrapper (`flashinfer_backend.py`, `trtllm_mla_backend.py`), and async pinned-host Mamba HiCache DMA + async Mamba fold overlap (`memory_pool.py`, `dflash_worker_v2.py`).
- **Pre-tuned B300 NVFP4 MoE Tactics (`autotune/`):** 150 real harvested `NVIDIA B300 SXM6 AC` tactics (`do_finalize=False` and `do_finalize=True`, exact `k=8/10/12` shapes) + 45 `B300 SXM6 PC` tactics, plus runtime `_file_configs` mirroring for any unharvested `M`.
- **Zero-Loop Lossless-in-Think + Structured-Think Confirmed Warp:** Holds creative `<think>` reasoning at exact lossless `TVD=0` (`GLM53_OPT_DFLASH_LOSSLESS_IN_THINK=1`), unlocks Confirmed Warp strictly for high-confidence structured `<think>` (`GLM53_OPT_DFLASH_THINK_STRUCT_WARP=1`) with an instant circuit breaker and post-`</think>` creative latch, and preserves grammar isolation, `reasoning_effort`, bit-exact greedy (`T=0 == min_p=1.0 == top_k=1`), and strict `top_k`/`top_p`/`min_p`.
- **4-Layer Multimodal Prompt-Copy Safety (`PROMPT_COPY=1`):** Vectorized 64-bit vocab sanitization in `_Glm53PromptCopyIndex`, in-kernel bounds guards in `_prompt_copy_build_kernel` and `_prompt_copy_apply_kernel` (`stop_copy` latch on 62-bit multimodal image pad sentinels), and negative/OOB token guards in `spec_utils.py:traverse_tree()`.
- **Production Stability Base Patches (`patches/sglang_base_patches.py` & `patches/sglang_cache_backport.patch`):**
  - Per-request DFlash2 draft KV ring (`GLM53U_DRAFT_RING=1`)
  - Compressed-tensors NVFP4 dynamic per-token activation scaling, gate/up global scale folding, and routed-expert SwiGLU clamp limit
  - KDA input projection fusion for compressed-tensors checkpoints (`kda-proj-fuse`)
  - Zero-RoPE MLA reserved slot-0 write skip (backport of SGLang #47013, eliminates concurrent FP8 KV NaN corruption)
  - Speculative grammar tree branch pruning on matcher reject (backport of SGLang #48117)
  - DFlash bonus token repair (`VOCAB_SIZE - 1` padding protection) & clean NaN-row abort (`dflash-bonus` + `nan-abort`)
  - `tp_size=1` sampler NCCL sync guard (avoids 512 MiB lazy NCCL communicator OOM on first grammar/tool request)
  - CPU multimodal image decoding (`glm4v.py`), HRRN prefill reserve, reasoning token clamp, retracted stream protection, and SGLang #49430/#49886 hybrid cache backport (auto-skipped if already present upstream).

---

## Verification & Testing

### Offline CPU Self-Test (No GPU Required)

```bash
# Validates kernel AST/syntax, configs, autotune seeder, and sanitization
python3 tests/test_install.py

# Also runs full apply -> check -> idempotency -> revert lifecycle on a temp copy of SGLang
python3 tests/test_install.py --sglang-root /path/to/sglang
```

### Live GPU Verification Suite (`verify/`)

Run against a running server (`http://127.0.0.1:30000`, default `--model glm-5.3-flash`):

```bash
# Direct GPU kernel parity: NVRTC kda_fold & kda_verify (k=8, 10, 12) vs SGLang & float64
python3 verify/test_kda_parity.py

# Direct GPU/Triton + traverse_tree unit tests for 4-layer multimodal Prompt-Copy safety (7/7)
python3 verify/verify_multimodal_prompt_copy.py --unit-test

# Gate 1: T=0 greedy parity, T=0.7, 43.3K NIAH + prefix cache, odd-batch tools
python3 verify/verify_lossless.py --base http://127.0.0.1:30000 --model glm-5.3-flash

# Gate 2: T=1.0 math, Python AST, NIAH, tools, c=13 coding probe
python3 verify/verify_almost_lossless.py --base http://127.0.0.1:30000 --model glm-5.3-flash --tokenizer /path/to/GLM-5.3-Flash-NVFP4

# Gate 3: 8/8 edge cases (sampling matrix, T=0==min_p==top_k, strict JSON/tools, aborts, OOM stress, multimodal+grammar)
python3 verify/verify_edge_cases.py --base http://127.0.0.1:30000 --model glm-5.3-flash --tokenizer /path/to/GLM-5.3-Flash-NVFP4

# Gate MM: 4/4 freeform + 4/4 strict json_schema multimodal HTTP boundary tests
python3 verify/verify_multimodal_prompt_copy.py --base http://127.0.0.1:30000 --model glm-5.3-flash

# Gate 4: 48-draw creativity & anti-loop evaluation
python3 verify/eval_creativity.py --base http://127.0.0.1:30000 --model glm-5.3-flash --draws 4 --max-tokens 1600 --enable-thinking

# Gate 5a: 84-prompt adversarial anti-loop & clause-spiral suite (6K max tokens)
python3 verify/verify_anti_loop_omega.py --base http://127.0.0.1:30000 --model glm-5.3-flash --suites A,B,C,D,E --max-tokens 6144

# Gate 5b: 16K/32K <think> -> </think> transition audit
python3 verify/repro_think_transition.py --base http://127.0.0.1:30000 --model glm-5.3-flash --max-tokens 16384
```

---

## Repository Layout

```text
.
├── install.py                  # Pure-Python idempotent installer (--dry-run / --apply / --check / --revert)
├── Dockerfile                  # Standalone public Docker build atop official SGLang CUDA 13
├── kernels/                    # All 5 V15.1 SM103 Triton + NVRTC CUDA kernel modules
│   ├── fused_verify_stats.py
│   ├── fp8_lm_head.py
│   ├── router_gemm_sm103.py
│   ├── kda_verify_nvrtc.py
│   └── kda_fold_nvrtc.py
├── patches/                    # Modular SGLang surgical patch definitions + hybrid cache backport
│   ├── sglang_base_patches.py
│   ├── sglang_turbo_patches.py
│   └── sglang_cache_backport.patch
├── configs/                    # Drop-in SGLang config + Turbo V15.1 & Exact Lossless env presets
│   ├── sglang_config.yaml
│   ├── turbo_v15.1.env
│   └── lossless.env
├── autotune/                   # Harvested B300 SXM6 AC (150 tactics) & PC (45 tactics) FlashInfer caches
├── scripts/
│   ├── serve.sh                # Single-command launcher over stock sglang.launch_server
│   └── seed_autotune.py        # Automatic FlashInfer cache-key seeder for any --model-path
├── verify/                     # Full QA suite (Gates 1-5b, Multimodal Prompt-Copy, KDA GPU parity)
└── tests/
    └── test_install.py         # Offline CPU test suite
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
