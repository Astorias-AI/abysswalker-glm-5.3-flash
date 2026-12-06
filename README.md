# Abysswalker — GLM-5.3-Flash Turbo V15.1

**Custom NVIDIA Blackwell Ultra (`B300 / sm_103`) Triton + NVRTC CUDA kernels, pre-tuned FlashInfer NVFP4 MoE tactics, and drop-in SGLang patches for serving GLM-5.3-Flash NVFP4 with DFlash2 speculative decoding (`k=10`).**

Installs cleanly over stock upstream [SGLang](https://github.com/sgl-project/sglang) in one command (`python3 install.py --apply`), supports byte-exact rollback (`--revert`), and ships with a one-flag **100% Exact Lossless Mode (`TVD=0`)** that keeps every SM103 kernel active.

| Active Decode / User | Per-User Interactivity | Aggregate Active Decode | Verify Control Plane | Target GPU KV Pool |
| :---: | :---: | :---: | :---: | :---: |
| **`1.90×` p50 · `2.05×` p99**<br>`104 → 197` / `337 → 691 u/s` | **`1.74×` p50 · `1.99×` p75 · `2.14×` max**<br>`79 → 138` / `104 → 207` / `415 → 889 u/s` | **`+37.5%` throughput**<br>`898 → 1,235 tok/s` (`c=32`) | **`18.0×` faster**<br>`8.78 → 0.488 ms/step` | **`2.62×` capacity**<br>`1.82M → 4.77M tokens` |

---

## Performance vs Tuned Upstream SGLang (1× NVIDIA B300 SXM6 AC, 900s AgentX `c=32`)

> **Strong apples-to-apples baseline:** Speedups below are measured against an **already-tuned** upstream `lmsysorg/sglang:dev-cu13` (`DRAFT_KV_RING=1`, `fa4` draft attention, `nv_cutedsl` KDA verify, `RustUnifiedTreeCore`, FP8 KV, `HiCache 280`, `k=8`) — not un-tuned defaults.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/agentx_perf_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/agentx_perf_light.png">
  <img alt="Abysswalker V15.1 vs Tuned Upstream SGLang AgentX c=32 Benchmark" src="assets/agentx_perf_light.png" width="100%">
</picture>

| Metric | Tuned Upstream SGLang (`dev-cu13`) | **Abysswalker V15.1** | **vs Tuned Upstream** |
| --- | ---: | ---: | ---: |
| **Active Decode / User (`p50`)** | `104.09 u/s` | **`197.31 u/s`** | **`1.90×`** |
| **Active Decode / User (`avg`)** | `109.65 u/s` | **`197.07 u/s`** | **`1.80×`** |
| **Active Decode / User (`p99`)** | `337.38 u/s` | **`690.58 u/s`** | **`2.05×`** |
| **Interactivity (`p50` / `avg`)** | `78.97 / 93.95 u/s` | **`137.62 / 159.49 u/s`** | **`1.74×` / `1.70×`** |
| **Interactivity (`p75` / `p90`)** | `103.89 / 153.30 u/s` | **`206.68 / 279.88 u/s`** | **`1.99×` / `1.83×`** |
| **Interactivity (`p99` / `max`)** | `295.11 / 415.47 u/s` | **`503.53 / 888.73 u/s`** | **`1.71×` / `2.14×`** |
| **Aggregate Active Decode** | `898.07 tok/s` | **`1,234.89 tok/s`** | **`+37.5%`** |
| **Aggregate Output Throughput** | `870.15 tok/s` | **`1,114.59 tok/s`** | **`+28.1%`** |
| **Median ITL (`p50` / `p25`)** | `12.66 / 9.63 ms` | **`7.26 / 4.84 ms`** | **`1.74×` / `1.99×` lower** |
| **Median TTFT (`p50`)** | `286.50 ms` | **`282.54 ms`** | `-4.0 ms` |
| **Speculative Accept Len (`τ`)** | `3.61` | **`6.01`** | **`+66.5%`** |
| **Prefix Cache Hit** | `94.76%` | **`94.50%`** | `-0.26 pp` |
| **Completed Requests (900s)** | `1,048` (`0.00%` err) | **`1,154`** (`0.26%` err) | **`+10.1%`** |

<details>
<summary><b>Benchmark methodology, tuned baseline details &amp; run-to-run variance</b></summary>

- **Harness:** `agentx-harness==1.0.14` (`c=32`, `warmup=10/lane`, `duration=900s`, `seed=42`, `max_ctx=262144`), single **NVIDIA B300 SXM6 AC** (`275 GiB` VRAM), FP8 KV cache + HiCache (`hicache-size: 280`).
- **Tuned Upstream SGLang (`dev-cu13`):** Official `lmsysorg/sglang:dev-cu13` (commit `291fbfcc`, FlashInfer `0.7.5.post1`) running our production config with native `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`, `fa4` draft attention, `nv_cutedsl` KDA verify, `RustUnifiedTreeCore`, FP8 KV cache, `hicache-size: 280`, `k=8`, and only the 2-file `compressed-tensors` dynamic per-token NVFP4 weight-loader fix needed to load the checkpoint with valid scales.
- **Abysswalker V15.1:** Full 5-kernel SM103 stack + B300 FlashInfer NVFP4 MoE tactics + Lossless-in-Think / Structured-Think Confirmed Warp + 4-layer multimodal-safe GPU Prompt-Copy (`k=10`). Across the 900s run, V15.1 processed `103.63M` prompt tokens at `326.6K tok/s` active prefill (`635.0K tok/s` p90) and reached `1,735.5 tok/s` (`133.5 u/s`, `25.50 ms/step`, `0` eager steps) on the `c=13` coding burst probe.
- **Run-to-run stochastic variance (`T=1.0`):** Across two full 900s AgentX runs with identical decode kernels (`v15` pre-multimodal-fix & `v15.1`, verify steps within `0.35%`: `183,729` vs `183,075`), observed bands vs Tuned Upstream were: Active Decode / User `p50` **`197.3–206.1 u/s` (`1.90×–1.98×`)**, `p99` **`607.7–690.6 u/s` (`1.80×–2.05×`)**, Interactivity `p50` **`137.6–148.5 u/s` (`1.74×–1.88×`)**, `avg` **`159.5–164.8 u/s` (`1.70×–1.75×`)**, `p50` ITL **`6.72–7.26 ms` (`1.74×–1.88×` lower)**, Aggregate Active Decode **`1,235–1,259 tok/s` (`+37.5%–40.2%`)**, and `τ = 6.01–6.16`. Table rows and figures report the exact single-run `V15.1` receipts.

</details>

---

## Latency & Custom SM103 Kernel Stack

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/itl_and_kernels_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/itl_and_kernels_light.png">
  <img alt="Inter-Token Latency vs Tuned Upstream SGLang and Custom SM103 Kernel Stack" src="assets/itl_and_kernels_light.png" width="100%">
</picture>

### 5 Custom Kernel Modules (`kernels/`)

| Kernel Module | Measured Impact | Toggle |
| --- | --- | --- |
| [`fused_verify_stats.py`](kernels/fused_verify_stats.py) | **`18.0×`** faster verify control plane (`8.78 → 0.488 ms/step`) | `GLM53_OPT_DFLASH_*` |
| [`fp8_lm_head.py`](kernels/fp8_lm_head.py) | **`2.15×`** smaller draft `lm_head` (`1.27 GB → 605.6 MiB`, `cos=0.99932`) | `GLM53_OPT_DFLASH_FP8_LM_HEAD=1` |
| [`kda_fold_nvrtc.py`](kernels/kda_fold_nvrtc.py) | **`1.50×`** faster KDA ReplaySSM fold vs Triton `exact_fold` | `GLM53_KDA_FOLD=1` |
| [`kda_verify_nvrtc.py`](kernels/kda_verify_nvrtc.py) | **`1.31×`** faster KDA speculative verify vs CuTe DSL (`MAXTL=16`) | `GLM53_KDA_VERIFY=1` |
| [`router_gemm_sm103.py`](kernels/router_gemm_sm103.py) | Eliminates **42×** `.float()` + cuBLAS SGEMMs per forward pass | `GLM53_OPT_ROUTER_BF16_TC=1` |

### Key Architecture Highlights

- **Verify Control-Plane Fusion (`fused_verify_stats.py`):** Replaces ~110 eager PyTorch launches per verify step with 6 fused Triton kernels — Split-V stats, fused bonus prep, 4-window GPU anti-repetition ring guard, 4-layer multimodal-safe GPU Prompt-Copy, and CUDA-graph-safe draft sampling prep (`-8.3 ms/step`).
- **SM103 NVRTC KDA Kernels (`kda_verify_nvrtc.py`, `kda_fold_nvrtc.py`):** PDL-chained 2-stage persistent NVRTC CUDA verify kernel with zero-spill column-split 2-pass FFMA2, `BPS=2` up to `TL=12`, packed A+B, in-place `RW=132` SMEM aliasing, and strided fused `X0`/`B0`, paired with a persistent NVRTC ReplaySSM state-fold kernel.
- **Drafter-Only FP8 Shadow `lm_head` + Zero-Atomic Router (`fp8_lm_head.py`, `router_gemm_sm103.py`):** Per-channel `float8_e4m3fn` shadow `lm_head` + Triton per-token quant strictly on the drafter (target weights remain read-only BF16), plus deterministic Split-K `bf16x2_tc` / `fp32_ieee` MoE router GEMM.
- **Target & Drafter Overlap + Pre-Tuned B300 Tactics (`patches/`, `autotune/`):** Dual-stream DSA verify overlap, deferred MoE finalize with cached NVFP4 global scale, packed `[wk; index_kpool_compress_gate]` fusion, zero-D2H DFlash plan, async pinned-host Mamba HiCache DMA, and **150 harvested B300 SXM6 AC** + **45 B300 SXM6 PC** FlashInfer NVFP4 MoE tactics.
- **Zero-Loop Lossless-in-Think & 4-Layer Multimodal Safety:** Creative `<think>` reasoning stays at exact lossless `TVD=0` (`GLM53_OPT_DFLASH_LOSSLESS_IN_THINK=1`); high-confidence structured `<think>` uses Confirmed Warp with an instant circuit breaker. Prompt-Copy enforces vectorized 64-bit vocab sanitization, in-kernel `stop_copy` latches on 62-bit image pad sentinels, and `traverse_tree()` bounds guards.
- **Production Stability Base Patches (`patches/sglang_base_patches.py`):** Per-request DFlash2 draft KV ring (`1.82M → 4.77M` GPU KV pool), `compressed-tensors` dynamic NVFP4 loading + SwiGLU clamp + KDA projection fusion, MLA slot-0 write skip (#47013), speculative grammar pruning (#48117), DFlash bonus repair + NaN-row abort, `tp_size=1` sampler NCCL guard, and SGLang #49430/#49886 hybrid cache backport (auto-skipped when already upstream).

---

## Quick Start Over SGLang

### Requirements

- **GPU:** NVIDIA B300 (`sm_103`, SXM6 AC or PC). Triton & KDA fold kernels run on `sm_80+`; NVRTC `kda_verify` requires `sm_100+` and falls back automatically on older architectures.
- **Software:** CUDA 13.x, PyTorch 2.x, FlashInfer 0.7.2, Triton, and upstream SGLang (validated against [`5007cbd6`](https://github.com/sgl-project/sglang/commit/5007cbd6a57515bf5e008ff2fd2bdb834356b53c)).
- **Checkpoints:** GLM-5.3-Flash NVFP4 (**ModelOpt NVFP4** or **compressed-tensors dynamic NVFP4**) + matching **GLM-5.3-Flash DFlash2** draft checkpoint.

### Option 1: Install Over an Existing SGLang Environment

```bash
git clone https://github.com/Astorias-AI/abysswalker-glm-5.3-flash.git
cd abysswalker-glm-5.3-flash

# Optional: verify patch anchors in memory with zero disk writes
python3 install.py --dry-run

# Install all 5 SM103 kernels + SGLang patches (or pass --sglang-root /path/to/sglang)
python3 install.py --apply
python3 install.py --check

# Launch with one command (auto-seeds B300 FlashInfer NVFP4 MoE tactics)
MODEL_PATH=/path/to/GLM-5.3-Flash-NVFP4 \
DRAFT_PATH=/path/to/GLM-5.3-Flash-DFlash2 \
bash scripts/serve.sh
```

> **Host RAM note:** `configs/sglang_config.yaml` defaults to `hicache-size: 280` (for ~340 GiB B300 hosts). Pass `HICACHE_SIZE=120` (or `--hicache-size 120`) on smaller hosts.

### Option 2: Direct `sglang.launch_server`

```bash
python3 scripts/seed_autotune.py --model-path /path/to/GLM-5.3-Flash-NVFP4

set -a && source configs/turbo_v15.1.env && set +a
python3 -m sglang.launch_server \
  --config configs/sglang_config.yaml \
  --model-path /path/to/GLM-5.3-Flash-NVFP4 \
  --speculative-draft-model-path /path/to/GLM-5.3-Flash-DFlash2
```

### Option 3: Docker

```bash
docker build -t abysswalker-glm53:v15.1 .

docker run --gpus all --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 --ulimit nofile=1048576:1048576 \
  -v /path/to/models:/models:ro \
  -v /path/to/cache:/root/.cache \
  -e MODEL_PATH=/models/GLM-5.3-Flash-NVFP4 \
  -e DRAFT_PATH=/models/GLM-5.3-Flash-DFlash2 \
  abysswalker-glm53:v15.1
```

### 100% Exact Lossless Kill-Switch (`TVD=0`)

Every speculative relaxation and Warp knob defaults to OFF unless configured. Run with **100% stock lossless SGLang speculative verification** while keeping all SM103 target, NVRTC KDA, FP8 draft `lm_head`, router GEMM, and draft-ring kernel speedups enabled:

```bash
MODE=lossless MODEL_PATH=/path/to/model DRAFT_PATH=/path/to/dflash2 bash scripts/serve.sh
# or in Docker: -e MODE=lossless
# or manually:   set -a && source configs/lossless.env && set +a
```

### Revert / Uninstall

`install.py --apply` saves `.bak-glm53-v15` backups automatically. Restore pristine upstream SGLang with:

```bash
python3 install.py --revert
```

---

## Production Verification & QA Gates

| Gate | Coverage | Verified Result |
| --- | --- | --- |
| **Gate 1–2** | `T=0` greedy parity, `T=0.7/1.0`, `43.3K` NIAH + cache, math, Python AST, odd-batch tools | **PASS** (`12/12` greedy, `8/8` math, `4/4` AST, `24/24` tools) |
| **Gate 3** | Sampling matrix, `T=0 == min_p=1 == top_k=1`, strict tools, aborts, OOM stress, MM+grammar | **8 / 8 PASS** (`0` failures) |
| **Gate MM** | Direct GPU/Triton + `traverse_tree` unit tests + freeform & strict `json_schema` multimodal HTTP | **PASS** (`7/7` unit + `8/8` MM HTTP) |
| **Gate 4–5a** | 48-draw creativity (`1.6K` tok) + 84 adversarial anti-loop prompts (`6K` max tok) | **PASS** (`0/48` & `0/84` real loops) |
| **Gate 5b** | `16K` / `32K` `<think> → </think>` transition audit (`581K` tokens generated) | **PASS** (`0/36` hesitation or story loops) |
| **Gate 6–7** | 900s AgentX `c=32` stress + emergency `MODE=lossless` kill-switch boot | **PASS** (`0` Xids/errors across >183K verify steps) |

<details>
<summary><b>Run offline self-tests &amp; live GPU QA scripts</b></summary>

```bash
# Offline CPU test (AST/syntax, presets, autotune seeder, sanitization, full sandbox lifecycle)
python3 tests/test_install.py --sglang-root /path/to/sglang

# Direct GPU kernel parity: NVRTC kda_fold & kda_verify (k=8, 10, 12) vs SGLang & float64
python3 verify/test_kda_parity.py

# Direct GPU/Triton + traverse_tree unit tests for 4-layer multimodal Prompt-Copy safety
python3 verify/verify_multimodal_prompt_copy.py --unit-test

# Live HTTP QA suite (against http://127.0.0.1:30000)
python3 verify/verify_lossless.py --base http://127.0.0.1:30000 --model glm-5.3-flash
python3 verify/verify_almost_lossless.py --base http://127.0.0.1:30000 --model glm-5.3-flash --tokenizer /path/to/GLM-5.3-Flash-NVFP4
python3 verify/verify_edge_cases.py --base http://127.0.0.1:30000 --model glm-5.3-flash --tokenizer /path/to/GLM-5.3-Flash-NVFP4
python3 verify/verify_multimodal_prompt_copy.py --base http://127.0.0.1:30000 --model glm-5.3-flash
python3 verify/eval_creativity.py --base http://127.0.0.1:30000 --model glm-5.3-flash --draws 4 --max-tokens 1600 --enable-thinking
python3 verify/verify_anti_loop_omega.py --base http://127.0.0.1:30000 --model glm-5.3-flash --suites A,B,C,D,E --max-tokens 6144
python3 verify/repro_think_transition.py --base http://127.0.0.1:30000 --model glm-5.3-flash --max-tokens 16384
```

</details>

---

## Repository Layout

```text
.
├── install.py                  # Pure-Python idempotent installer (--dry-run / --apply / --check / --revert)
├── Dockerfile                  # Standalone public Docker build atop official SGLang CUDA 13
├── assets/                     # Plotly benchmark & kernel figures (GitHub light/dark theme-adaptive)
├── kernels/                    # All 5 V15.1 SM103 Triton + NVRTC CUDA kernel modules
│   ├── fused_verify_stats.py
│   ├── fp8_lm_head.py
│   ├── router_gemm_sm103.py
│   ├── kda_verify_nvrtc.py
│   └── kda_fold_nvrtc.py
├── patches/                    # Modular SGLang surgical patches + hybrid cache backport
│   ├── sglang_base_patches.py
│   ├── sglang_turbo_patches.py
│   └── sglang_cache_backport.patch
├── configs/                    # Drop-in SGLang config + Turbo V15.1 & Exact Lossless env presets
├── autotune/                   # Harvested B300 SXM6 AC (150 tactics) & PC (45 tactics) FlashInfer caches
├── scripts/
│   ├── serve.sh                # Single-command launcher over stock sglang.launch_server
│   └── seed_autotune.py        # Automatic FlashInfer cache-key seeder for any --model-path
├── verify/                     # Live GPU QA suite (Gates 1–5b, Multimodal Prompt-Copy, KDA parity)
└── tests/
    └── test_install.py         # Offline CPU test suite
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
