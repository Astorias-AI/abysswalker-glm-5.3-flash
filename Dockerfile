# SPDX-License-Identifier: Apache-2.0
# Public Docker image layering GLM-5.3-Flash Turbo V15.1 ("Omega Hyperion") kernels & patches
# onto an official SGLang CUDA 13 image for 1x NVIDIA B300 (SM103).
#
# Build (default: pins upstream SGLang to validated commit 5007cbd6 before applying V15.1):
#   docker build -t glm53-flash-turbo:v15.1 .
#
# Build directly onto an existing SGLang 5007cbd6 image (no git checkout):
#   docker build --build-arg BASE_IMAGE=<your-sglang-5007cbd6-image> --build-arg PIN_SGLANG_COMMIT=0 -t glm53-flash-turbo:v15.1 .
#
# Run (Turbo V15.1):
#   docker run --gpus all --ipc=host --network=host \
#     -v /path/to/models:/models:ro \
#     -v /path/to/cache:/root/.cache \
#     -e MODEL_PATH=/models/GLM-5.3-Flash-NVFP4 \
#     -e DRAFT_PATH=/models/GLM-5.3-Flash-DFlash2 \
#     glm53-flash-turbo:v15.1
#
# Run (100% Exact Lossless Kill-Switch — keeps all SM103/KDA/FP8-lm_head kernels ON):
#   docker run --gpus all --ipc=host --network=host \
#     --env-file configs/lossless.env \
#     -v /path/to/models:/models:ro \
#     -e MODEL_PATH=/models/GLM-5.3-Flash-NVFP4 \
#     -e DRAFT_PATH=/models/GLM-5.3-Flash-DFlash2 \
#     -e MODE=lossless \
#     glm53-flash-turbo:v15.1

ARG BASE_IMAGE=lmsysorg/sglang:v0.5.23-cu130
FROM ${BASE_IMAGE}

ARG PIN_SGLANG_COMMIT=1
ARG SGLANG_COMMIT=5007cbd6a57515bf5e008ff2fd2bdb834356b53c

WORKDIR /opt/glm53-v15
COPY . /opt/glm53-v15/

# Optional: pin upstream sgl-project/sglang to the exact validated commit (5007cbd6)
RUN if [ "${PIN_SGLANG_COMMIT}" = "1" ]; then \
      git clone --filter=blob:none --no-checkout https://github.com/sgl-project/sglang.git /opt/sglang && \
      git -C /opt/sglang checkout "${SGLANG_COMMIT}" && \
      pip install --no-cache-dir --no-deps --no-build-isolation -e /opt/sglang/python; \
    fi && \
    python3 /opt/glm53-v15/install.py --apply --no-backup && \
    python3 /opt/glm53-v15/install.py --check && \
    chmod +x /opt/glm53-v15/scripts/serve.sh

# Canonical verified Turbo V15.1 ("Omega Hyperion") defaults (1-to-1 with configs/turbo_v15.1.env;
# every toggle can be overridden at `docker run` via `-e` or `--env-file configs/lossless.env`).
ENV GLM53U_DRAFT_RING=1 \
    GLM53_KDA_FOLD=1 \
    GLM53_KDA_VERIFY=1 \
    GLM53_OPT_DSA_VERIFY_OVERLAP=1 \
    GLM53_OPT_DEFERRED_FINALIZE=1 \
    GLM53_OPT_DEFERRED_FINALIZE_MAX_TOKENS=512 \
    GLM53_OPT_EXACT_MOE_TUNE_M=exact \
    GLM53_OPT_EXACT_MOE_TUNE_M_MAX=512 \
    GLM53_OPT_ROUTER_BF16_TC=1 \
    GLM53_OPT_DFLASH_ZERO_D2H_PLAN=1 \
    GLM53_OPT_SKIP_SANITY_CHECK_CACHE=1 \
    GLM53_OPT_CACHE_FP4_SCALE=1 \
    GLM53_OPT_OVERLAP_FP4_QUANT=1 \
    GLM53_OPT_BCG_MOE_DUAL_STREAM=1 \
    GLM53_OPT_ASYNC_MAMBA_HICACHE=1 \
    GLM53_OPT_ASYNC_MAMBA_FOLD=1 \
    GLM53_OPT_PACK_INDEXER_WK_GATE=1 \
    GLM53_OPT_DFLASH_FP8_LM_HEAD=1 \
    GLM53_OPT_DFLASH_FP8_BACKBONE=0 \
    GLM53_OPT_DFLASH_PROMPT_COPY=1 \
    GLM53_OPT_DFLASH_RELAX_RHO=0.025 \
    GLM53_OPT_DFLASH_RELAX_FAST=1 \
    GLM53_OPT_DFLASH_BETA=64.0 \
    GLM53_OPT_DFLASH_BETA_LO=1.0 \
    GLM53_OPT_DFLASH_BETA_HI=64.0 \
    GLM53_OPT_DFLASH_P_LO=0.58 \
    GLM53_OPT_DFLASH_P_HI=0.76 \
    GLM53_OPT_DFLASH_PROSE_P_MAX=0.88 \
    GLM53_OPT_DFLASH_WATCH_BETA=2.0 \
    GLM53_OPT_DFLASH_WATCH_LOSSLESS_P=0.35 \
    GLM53_OPT_DFLASH_TAIL_LOSSLESS_P=0.008 \
    GLM53_OPT_DFLASH_RESIDUAL=1 \
    GLM53_OPT_DFLASH_ABS_P_ACCEPT=0.0 \
    GLM53_OPT_DFLASH_DRAFT_TEMP_SCALE=1.0 \
    GLM53_OPT_DFLASH_DRAFT_TEMP_LO=1.0 \
    GLM53_OPT_DFLASH_DRAFT_TEMP_HI=0.05 \
    GLM53_OPT_DFLASH_DRAFT_P_LO=0.58 \
    GLM53_OPT_DFLASH_DRAFT_P_HI=0.76 \
    GLM53_OPT_DFLASH_DRAFT_MIN_P=0.0 \
    GLM53_OPT_DFLASH_DRAFT_MIN_P_LO=0.0 \
    GLM53_OPT_DFLASH_DRAFT_MIN_P_HI=0.12 \
    GLM53_OPT_DFLASH_RELAX_TOP_P_ENFORCE=0.90 \
    GLM53_OPT_DFLASH_GRAMMAR_RHO=0.50 \
    GLM53_OPT_DFLASH_REPEAT_RHO=0.0 \
    GLM53_OPT_DFLASH_REPEAT_GUARD=auto \
    GLM53_OPT_DFLASH_REPEAT_NGRAM=4 \
    GLM53_OPT_DFLASH_REPEAT_TOK_WIN=64 \
    GLM53_OPT_DFLASH_REPEAT_BI_WIN=64 \
    GLM53_OPT_DFLASH_REPEAT_LOCAL_BI_WIN=32 \
    GLM53_OPT_DFLASH_REPEAT_LOCAL_BI_MIN_COUNT=1 \
    GLM53_OPT_DFLASH_REPEAT_TRI_WIN=256 \
    GLM53_OPT_DFLASH_REPEAT_LOCAL_TRI_WIN=48 \
    GLM53_OPT_DFLASH_REPEAT_BG_WIN=2048 \
    GLM53_OPT_DFLASH_REPEAT_LOCAL_NG_WIN=96 \
    GLM53_OPT_DFLASH_REPEAT_LOCAL_NG_MIN_COUNT=2 \
    GLM53_OPT_DFLASH_REPEAT_BI_MIN_COUNT=3 \
    GLM53_OPT_DFLASH_REPEAT_TRI_MIN_COUNT=2 \
    GLM53_OPT_DFLASH_REPEAT_BG_MIN_COUNT=1 \
    GLM53_OPT_DFLASH_REPEAT_HARD_BG_COUNT=0 \
    GLM53_OPT_DFLASH_REPEAT_CONSEC_NG_SEVERE=4 \
    GLM53_OPT_DFLASH_REPEAT_CONSEC_NG_HARD=0 \
    GLM53_OPT_DFLASH_REPEAT_COOLDOWN=3 \
    GLM53_OPT_DFLASH_REPEAT_ANAD_WIN=6 \
    GLM53_OPT_DFLASH_REPEAT_SEVERE_COUNT=2 \
    GLM53_OPT_DFLASH_REPEAT_ECHO_DIST=1 \
    GLM53_OPT_DFLASH_REPEAT_MIN_COUNT=6 \
    GLM53_OPT_DFLASH_PROTECT_TOKENS=auto \
    GLM53_OPT_DFLASH_PROTECT_P=0.015 \
    GLM53_OPT_DFLASH_WARP_EMA_THRESH=0.10 \
    GLM53_OPT_DFLASH_WARP_EXIT_THRESH=0.02 \
    GLM53_OPT_DFLASH_WARP_MIN_OBS=8 \
    GLM53_OPT_DFLASH_WARP_P_THRESH=0.85 \
    GLM53_OPT_DFLASH_WARP_LO_WEIGHT=0.80 \
    GLM53_OPT_DFLASH_WARP_CONSEC_NG=256 \
    GLM53_OPT_DFLASH_WARP_START_ON=0 \
    GLM53_OPT_DFLASH_WARP_IN_THINK_MAX_OBS=0 \
    GLM53_OPT_DFLASH_LOSSLESS_IN_THINK=1 \
    GLM53_OPT_DFLASH_THINK_STRUCT_WARP=1 \
    GLM53_OPT_DFLASH_WARP_POST_THINK_START_ON=1 \
    GLM53_OPT_DFLASH_WARP_POS_P_MIN=0.25 \
    GLM53_OPT_DFLASH_WARP_EMA_ALPHA=0.05 \
    GLM53_OPT_DFLASH_WARP_EMA_DECAY=0.25 \
    GLM53_OPT_DFLASH_WARP_CUM_MIN=0.00 \
    GLM53_OPT_DFLASH_WARP_RHO=0.005 \
    GLM53_OPT_DFLASH_WARP_RHO_FLAT=0.004 \
    GLM53_OPT_DFLASH_WARP_RHO_SHARP=0.006 \
    GLM53_OPT_DFLASH_WARP_CTRL_GATE=1 \
    GLM53_OPT_DFLASH_WARP_DRAFT_TEMP_LO=1.0 \
    GLM53_OPT_DFLASH_WARP_DRAFT_TEMP_SCALE=0.01 \
    GLM53_OPT_DFLASH_WARP_DRAFT_MIN_P=0.15 \
    GLM53_OPT_DFLASH_GUARDED_REGIME_B=0 \
    GLM53_TURBO_DYN_CP_SIZE=0 \
    GLM53_TURBO_DYN_CP_MIN_BS=4 \
    GLM53_TURBO_QUEUE_BURST_WAIT_S=0.5 \
    GLM53_OPT_DFLASH_PASS_SPLITS="" \
    GLM53_OPT_DFLASH_POS_HIST=0 \
    SGLANG_OPT_USE_TOPK_V2=1 \
    SGLANG_ENABLE_PCG_DSV2_DUAL_STREAM=1 \
    SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

EXPOSE 30000
CMD ["bash", "/opt/glm53-v15/scripts/serve.sh"]
