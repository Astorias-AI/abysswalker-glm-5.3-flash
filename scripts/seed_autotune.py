#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Seed pre-tuned B300 SM103 FlashInfer 0.7.2 NVFP4 MoE autotune caches for any model path.

SGLang keys its FlashInfer autotune JSON directory by a 16-char SHA-256 hash of
`(model_path, dtype, quantization, moe_runner_backend, tp, pp, dp, ep, hf_config_class, ...)`.
The tactics inside the JSON depend only on MoE tensor shapes and GPU variant (`B300 SXM6 AC` vs `PC`).
This helper computes the matching cache key(s) for your `--model-path` and atomically merges the
bundled B300 tactics into `$SGLANG_CACHE_DIR/flashinfer/autotune/0.7.2/sm103/<key>/rank_tp0_pp0_dp0.json`,
eliminating cold-start autotune overhead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
AUTOTUNE_DIR = REPO_ROOT / "autotune"

VARIANT_FILES = {
    "ac": AUTOTUNE_DIR / "b300_sxm6_ac_flashinfer_0.7.2_sm103.json",
    "pc": AUTOTUNE_DIR / "b300_sxm6_pc_flashinfer_0.7.2_sm103.json",
}


def detect_b300_variant() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        first = out.strip().splitlines()[0] if out.strip() else ""
    except Exception:
        return None
    if "B300 SXM6 AC" in first:
        return "ac"
    if "B300 SXM6 PC" in first:
        return "pc"
    return None


def detect_quantization_candidates(model_path: str, explicit: str) -> List[str]:
    if explicit and explicit != "auto":
        return [explicit]
    cands = ["None", "compressed-tensors", "modelopt_fp4"]
    cfg_path = Path(model_path) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            q = cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config") or {}
            qm = q.get("quant_method")
            if isinstance(qm, str) and qm and qm not in cands:
                cands.append(qm)
        except Exception:
            pass
    return cands


def compute_sglang_cache_key(
    *,
    model_path: str,
    dtype: str,
    quantization: str,
    moe_runner_backend: str,
    tp_size: int,
    pp_size: int,
    attn_dp_size: int,
    moe_ep_size: int,
    hf_config_class: str,
    skip_ops: Iterable[str] = (),
) -> str:
    parts = [
        str(model_path),
        str(dtype),
        str(quantization),
        str(moe_runner_backend),
        str(tp_size),
        str(pp_size),
        str(attn_dp_size),
        str(moe_ep_size),
        str(hf_config_class),
        "candidate_selection=v2_default",
        "skip_ops=" + ",".join(sorted(skip_ops)),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def merge_json_atomic(src_data: dict, dst_path: Path) -> int:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    cur: dict = {}
    if dst_path.is_file():
        try:
            loaded = json.loads(dst_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cur = loaded
        except Exception:
            cur = {}
    before = len(cur)
    # Harvested entries take priority for matching tactic keys while preserving any extra local tactics.
    cur.update(src_data)
    tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
    tmp.write_text(json.dumps(cur, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, dst_path)
    return len(cur) - before


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Seed B300 SM103 FlashInfer autotune tactics for SGLang.")
    ap.add_argument("--model-path", required=True, help="Exact --model-path string passed to sglang.launch_server.")
    ap.add_argument("--variant", choices=("auto", "ac", "pc"), default="auto", help="B300 variant (default: auto via nvidia-smi).")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("SGLANG_CACHE_DIR", str(Path.home() / ".cache" / "sglang"))),
        help="SGLang cache dir (default: $SGLANG_CACHE_DIR or ~/.cache/sglang).",
    )
    ap.add_argument("--flashinfer-version", default="0.7.2", help="FlashInfer version dir (default: 0.7.2).")
    ap.add_argument("--dtype", default="torch.bfloat16")
    ap.add_argument("--quantization", default="auto", help="Quantization string or 'auto' to seed standard GLM-5.3 NVFP4 keys.")
    ap.add_argument("--moe-runner-backend", default="flashinfer_trtllm")
    ap.add_argument("--hf-config-class", default="Glm5NextConfig")
    ap.add_argument("--tp-size", type=int, default=1)
    ap.add_argument("--pp-size", type=int, default=1)
    ap.add_argument("--attn-dp-size", type=int, default=1)
    ap.add_argument("--moe-ep-size", type=int, default=1)
    args = ap.parse_args(argv)

    variant = detect_b300_variant() if args.variant == "auto" else args.variant
    if variant not in VARIANT_FILES:
        print(
            "[seed-autotune] Skipping: GPU is not an NVIDIA B300 SXM6 AC/PC (pass --variant ac|pc to force).",
            file=sys.stderr,
        )
        return 0

    src_file = VARIANT_FILES[variant]
    if not src_file.is_file():
        print(f"[seed-autotune] ERROR: missing tactic file {src_file}", file=sys.stderr)
        return 1

    src_data = json.loads(src_file.read_text(encoding="utf-8"))
    quants = detect_quantization_candidates(args.model_path, args.quantization)

    for q in quants:
        key = compute_sglang_cache_key(
            model_path=args.model_path,
            dtype=args.dtype,
            quantization=q,
            moe_runner_backend=args.moe_runner_backend,
            tp_size=args.tp_size,
            pp_size=args.pp_size,
            attn_dp_size=args.attn_dp_size,
            moe_ep_size=args.moe_ep_size,
            hf_config_class=args.hf_config_class,
        )
        dst = args.cache_dir / "flashinfer" / "autotune" / args.flashinfer_version / "sm103" / key / "rank_tp0_pp0_dp0.json"
        added = merge_json_atomic(src_data, dst)
        print(f"[seed-autotune] B300 {variant.upper()} ({len(src_data)} entries, +{added} new) -> {dst}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
