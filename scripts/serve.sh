#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-command launcher for GLM-5.3-Flash NVFP4 + DFlash2 Turbo V15.1 over stock SGLang.
#
# Usage:
#   MODEL_PATH=/path/to/GLM-5.3-Flash-NVFP4 \
#   DRAFT_PATH=/path/to/GLM-5.3-Flash-DFlash2 \
#   bash scripts/serve.sh
#
# Modes:
#   MODE=turbo     (default) Canonical verified Turbo V15.1 ("Omega Hyperion") preset
#   MODE=lossless  100% stock lossless verification with all SM103/KDA/FP8-lm_head kernels ON
#
# Optional overrides:
#   HOST=0.0.0.0 PORT=30000 SERVED_MODEL_NAME=glm-5.3-flash HICACHE_SIZE=280
#   PYTHON=python3 SEED_AUTOTUNE=1 SKIP_INSTALL_CHECK=0 EXTRA_SGLANG_ARGS="..."
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python3}
MODE=${MODE:-turbo}
MODEL_PATH=${MODEL_PATH:-}
DRAFT_PATH=${DRAFT_PATH:-}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-30000}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm-5.3-flash}
CONFIG_PATH=${CONFIG_PATH:-${REPO_ROOT}/configs/sglang_config.yaml}
SEED_AUTOTUNE=${SEED_AUTOTUNE:-1}
SKIP_INSTALL_CHECK=${SKIP_INSTALL_CHECK:-0}

if [ -z "$MODEL_PATH" ] || [ -z "$DRAFT_PATH" ]; then
  echo "Usage: MODEL_PATH=<path-or-hf-id> DRAFT_PATH=<dflash2-path-or-hf-id> bash scripts/serve.sh [extra sglang args...]" >&2
  exit 1
fi

case "$MODE" in
  turbo)    ENV_FILE="${REPO_ROOT}/configs/turbo_v15.1.env" ;;
  lossless) ENV_FILE="${REPO_ROOT}/configs/lossless.env" ;;
  *)
    echo "FATAL: unsupported MODE='${MODE}' (expected 'turbo' or 'lossless')" >&2
    exit 1
    ;;
esac

if [ "$SKIP_INSTALL_CHECK" != "1" ]; then
  if ! "$PYTHON" "${REPO_ROOT}/install.py" --check --quiet; then
    echo "FATAL: GLM-5.3-Flash V15.1 kernels/patches are not installed into SGLang yet." >&2
    echo "Run: ${PYTHON} ${REPO_ROOT}/install.py --apply" >&2
    exit 1
  fi
fi

# Load preset environment:
#   - MODE=turbo:    fill unset variables so explicit caller `-e` overrides win.
#   - MODE=lossless: enforce every lossless override even inside a Turbo-baked container image.
while IFS= read -r line || [ -n "$line" ]; do
  case "$line" in
    ''|\#*) continue ;;
  esac
  key="${line%%=*}"
  val="${line#*=}"
  if [ "$MODE" = "lossless" ] || [ -z "${!key+x}" ]; then
    export "${key}=${val}"
  fi
done < "$ENV_FILE"

if [ "$SEED_AUTOTUNE" = "1" ]; then
  "$PYTHON" "${REPO_ROOT}/scripts/seed_autotune.py" --model-path "$MODEL_PATH" || true
fi

CMD=(
  "$PYTHON" -m sglang.launch_server
  --config "$CONFIG_PATH"
  --model-path "$MODEL_PATH"
  --speculative-draft-model-path "$DRAFT_PATH"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
)

if [ -n "${HICACHE_SIZE:-}" ]; then
  CMD+=(--hicache-size "$HICACHE_SIZE")
fi

if [ -n "${EXTRA_SGLANG_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  CMD+=(${EXTRA_SGLANG_ARGS})
fi

if [ "$#" -gt 0 ]; then
  CMD+=("$@")
fi

echo "[glm53-v15.1] Launching SGLang (mode=${MODE}, model=${MODEL_PATH}, draft=${DRAFT_PATH}, ${HOST}:${PORT})..."
exec "${CMD[@]}"
