#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU test suite for the GLM-5.3-Flash Turbo V15.1 public repository.

Runs without a GPU or SGLang runtime dependencies:
  1. Compiles every Python source file in the repository.
  2. Validates B300 AC/PC FlashInfer autotune JSON files and tests `seed_autotune.py`.
  3. Validates `configs/turbo_v15.1.env` and `configs/lossless.env` syntax & kill-switch invariants.
  4. Audits the entire repository for leaked private/internal registry URLs, VM IDs, or host paths.
  5. When `--sglang-root` is provided, copies every touched file from a pristine SGLang checkout
     into a temporary sandbox and verifies the complete lifecycle:
       check(fail) -> dry-run(ok, zero writes) -> apply(ok) -> check(ok) -> apply(idempotent) -> revert(pristine) -> check(fail).

Usage:
  python3 tests/test_install.py
  python3 tests/test_install.py --sglang-root /path/to/sglang
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import install as installer  # noqa: E402
import seed_autotune  # noqa: E402


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert "=" in line, f"{path.name}:{lineno}: missing '=' in {raw!r}"
        k, v = line.split("=", 1)
        assert k and re.match(r"^[A-Z0-9_]+$", k), f"{path.name}:{lineno}: invalid env key {k!r}"
        assert not (v.startswith('"') or v.startswith("'")), (
            f"{path.name}:{lineno}: avoid quotes in .env values for docker --env-file compatibility: {raw!r}"
        )
        out[k] = v
    return out


def test_python_syntax() -> None:
    py_files = sorted(p for p in REPO_ROOT.rglob("*.py") if ".git" not in p.parts)
    assert len(py_files) >= 15, f"Expected >= 15 Python files, found {len(py_files)}"
    for p in py_files:
        src = p.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        compile(src, str(p.relative_to(REPO_ROOT)), "exec")
    print(f"[PASS] Python syntax & AST compilation ({len(py_files)} files)")


def test_env_presets() -> None:
    turbo = _parse_env_file(REPO_ROOT / "configs/turbo_v15.1.env")
    lossless = _parse_env_file(REPO_ROOT / "configs/lossless.env")

    # Turbo preset must enable core V15.1 features
    assert turbo["GLM53U_DRAFT_RING"] == "1"
    assert turbo["GLM53_KDA_FOLD"] == "1"
    assert turbo["GLM53_KDA_VERIFY"] == "1"
    assert turbo["GLM53_OPT_DFLASH_FP8_LM_HEAD"] == "1"
    assert turbo["GLM53_OPT_ROUTER_BF16_TC"] == "1"
    assert turbo["GLM53_OPT_DFLASH_LOSSLESS_IN_THINK"] == "1"
    assert turbo["GLM53_OPT_DFLASH_THINK_STRUCT_WARP"] == "1"
    assert turbo["GLM53_OPT_DFLASH_PROMPT_COPY"] == "1"

    # Lossless preset must keep SM103/KDA kernels ON while disabling every relaxation/warp/prompt-copy knob
    assert lossless["GLM53U_DRAFT_RING"] == "1"
    assert lossless["GLM53_KDA_FOLD"] == "1"
    assert lossless["GLM53_KDA_VERIFY"] == "1"
    assert lossless["GLM53_OPT_DFLASH_FP8_LM_HEAD"] == "1"
    assert lossless["GLM53_OPT_ROUTER_BF16_TC"] == "1"
    for zero_key in (
        "GLM53_OPT_DFLASH_GUARDED_REGIME_B",
        "GLM53_OPT_DFLASH_WARP_EMA_THRESH",
        "GLM53_OPT_DFLASH_WARP_POST_THINK_START_ON",
        "GLM53_OPT_DFLASH_THINK_STRUCT_WARP",
        "GLM53_OPT_DFLASH_WARP_CTRL_GATE",
        "GLM53_OPT_DFLASH_BETA",
        "GLM53_OPT_DFLASH_BETA_LO",
        "GLM53_OPT_DFLASH_BETA_HI",
        "GLM53_OPT_DFLASH_RELAX_RHO",
        "GLM53_OPT_DFLASH_RELAX_FAST",
        "GLM53_OPT_DFLASH_PROMPT_COPY",
        "GLM53_OPT_DFLASH_REPEAT_GUARD",
        "GLM53_OPT_DFLASH_PROTECT_TOKENS",
    ):
        assert float(lossless[zero_key]) == 0.0, f"lossless.env {zero_key}={lossless[zero_key]!r} must be 0"
    assert lossless["GLM53_OPT_DFLASH_DRAFT_TEMP_SCALE"] == "1.0"
    print(f"[PASS] Env presets validated (turbo={len(turbo)} vars, lossless={len(lossless)} vars)")


def test_autotune_and_seeder() -> None:
    ac = json.loads((REPO_ROOT / "autotune/b300_sxm6_ac_flashinfer_0.7.2_sm103.json").read_text(encoding="utf-8"))
    pc = json.loads((REPO_ROOT / "autotune/b300_sxm6_pc_flashinfer_0.7.2_sm103.json").read_text(encoding="utf-8"))
    assert len(ac) == 150 and ac["_metadata"]["gpu"] == "NVIDIA B300 SXM6 AC"
    assert len(pc) == 45 and pc["_metadata"]["gpu"] == "NVIDIA B300 SXM6 PC"

    # Verify exact SGLang cache_key formula against known reference
    ref_key = seed_autotune.compute_sglang_cache_key(
        model_path="/root/ckpt-u",
        dtype="torch.bfloat16",
        quantization="compressed-tensors",
        moe_runner_backend="flashinfer_trtllm",
        tp_size=1,
        pp_size=1,
        attn_dp_size=1,
        moe_ep_size=1,
        hf_config_class="Glm5NextConfig",
    )
    assert ref_key == "94a4f801e79e4635", f"Unexpected cache key: {ref_key}"

    with tempfile.TemporaryDirectory(prefix="glm53-seed-test-") as td:
        rc = seed_autotune.main(
            [
                "--model-path",
                "/models/GLM-5.3-Flash-NVFP4",
                "--variant",
                "ac",
                "--cache-dir",
                td,
            ]
        )
        assert rc == 0
        seeded = list(Path(td).rglob("rank_tp0_pp0_dp0.json"))
        assert len(seeded) == 3, f"Expected 3 seeded quantization keys, got {len(seeded)}"
        for fp in seeded:
            loaded = json.loads(fp.read_text(encoding="utf-8"))
            assert len(loaded) == 150
    print("[PASS] B300 AC/PC autotune JSONs and seed_autotune.py verified")


def test_public_sanitization() -> None:
    forbidden = re.compile(
        r"(cr\.[a-z0-9-]+\.nebius\.cloud|e03nzvex3tqz7tbtrx|u02ggnzp62t5jnf372|e04cd6k3q44ma3knpg|"
        r"computeinstance-|aiendpoint-|nebius-node-manager|astorias\.ai|87\.58\.149\.117|"
        r"orcarouter/|incoai/|/etc/glm53|/main/orcarouter|/data/tokenizer-glm53fu|/root/glm53/env)",
        re.I,
    )
    hits: list[str] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or ".git" in p.parts or p.name == "test_install.py":
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(txt.splitlines(), 1):
            m = forbidden.search(line)
            if m:
                hits.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {m.group(0)!r}")
    assert not hits, "Private/internal strings found in public repo:\n  " + "\n  ".join(hits)
    print("[PASS] Public sanitization audit (0 leaked registry URLs, VM IDs, or private paths)")


def test_full_install_lifecycle(sglang_root: Path) -> None:
    src_pkg = installer._resolve_sglang_pkg_root(sglang_root)
    # Collect the exact set of files touched by cache backport + base patches + turbo patches
    rel_files: set[str] = set()
    for rel, _ in installer._parse_unified_diff(installer._read_lf(installer.CACHE_BACKPORT_PATCH)):
        rel_files.add(rel)
    for entries in installer.BASE_PATCH_GROUPS.values():
        for rel, _ in entries:
            rel_files.add(rel)
    for rel, _ in installer.TURBO_SURGICAL_PATCHES:
        rel_files.add(rel)

    with tempfile.TemporaryDirectory(prefix="glm53-sglang-sandbox-") as td:
        sandbox = Path(td) / "sglang"
        (sandbox / "srt").mkdir(parents=True, exist_ok=True)
        orig_hashes: dict[str, str] = {}
        for rel in sorted(rel_files):
            src_f = src_pkg / rel
            assert src_f.is_file(), f"Missing source file in SGLang checkout: {src_f}"
            dst_f = sandbox / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            data = src_f.read_bytes().replace(b"\r\n", b"\n")
            dst_f.write_bytes(data)
            orig_hashes[rel] = hashlib.sha256(data).hexdigest()

        # 1) --check must fail before install
        assert installer.run_installer(sandbox, "check", verbose=False) == 1

        # 2) --dry-run must succeed and leave every file untouched
        assert installer.run_installer(sandbox, "dry-run", verbose=False) == 0
        for rel, h in orig_hashes.items():
            assert hashlib.sha256((sandbox / rel).read_bytes()).hexdigest() == h, f"dry-run modified {rel}"
        for _, krel in installer.KERNEL_OVERLAYS:
            assert not (sandbox / krel).exists(), f"dry-run created {krel}"

        # 3) --apply must succeed and pass py_compile
        assert installer.run_installer(sandbox, "apply", verbose=False) == 0
        for _, krel in installer.KERNEL_OVERLAYS:
            assert (sandbox / krel).is_file(), f"missing installed kernel {krel}"

        # 4) --check must succeed after apply
        assert installer.run_installer(sandbox, "check", verbose=False) == 0

        # Snapshot post-apply hashes
        patched_hashes = {
            rel: hashlib.sha256((sandbox / rel).read_bytes()).hexdigest() for rel in orig_hashes
        }

        # 5) Second --apply must be strictly idempotent (zero byte changes)
        assert installer.run_installer(sandbox, "apply", verbose=False) == 0
        for rel, h in patched_hashes.items():
            assert hashlib.sha256((sandbox / rel).read_bytes()).hexdigest() == h, f"non-idempotent apply on {rel}"
        assert installer.run_installer(sandbox, "check", verbose=False) == 0

        # 6) --revert must restore every file byte-for-byte identical to pristine and remove all 5 kernels
        assert installer.run_installer(sandbox, "revert", verbose=False) == 0
        for rel, h in orig_hashes.items():
            assert hashlib.sha256((sandbox / rel).read_bytes()).hexdigest() == h, f"revert mismatch on {rel}"
            assert not (sandbox / rel).with_name((sandbox / rel).name + installer.BACKUP_SUFFIX).exists()
        for _, krel in installer.KERNEL_OVERLAYS:
            assert not (sandbox / krel).exists(), f"revert left kernel {krel}"

        # 7) --check must fail again after revert
        assert installer.run_installer(sandbox, "check", verbose=False) == 1

    print(
        f"[PASS] Full install lifecycle verified on SGLang sandbox "
        f"({len(rel_files)} patched files + {len(installer.KERNEL_OVERLAYS)} kernels: "
        f"dry-run -> apply -> check -> idempotent apply -> revert -> pristine)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline CPU tests for glm5.3-flash-public.")
    ap.add_argument(
        "--sglang-root",
        type=Path,
        default=None,
        help="Path to pristine SGLang checkout (`5007cbd6`) to run the full sandbox install/revert lifecycle test.",
    )
    args = ap.parse_args()

    test_python_syntax()
    test_env_presets()
    test_autotune_and_seeder()
    test_public_sanitization()
    if args.sglang_root is not None:
        test_full_install_lifecycle(args.sglang_root)
    else:
        print("[SKIP] Full SGLang sandbox lifecycle test (pass --sglang-root /path/to/sglang to run)")
    print("\nALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
