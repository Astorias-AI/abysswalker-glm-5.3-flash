#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One-command idempotent installer for GLM-5.3-Flash Turbo V15.1 ("Omega Hyperion") over SGLang.

Installs all 5 custom SM103 Triton/NVRTC kernel modules plus the required SGLang surgical hooks
and stability patches directly into an existing SGLang checkout or pip-installed `sglang` package
(validated against upstream `sgl-project/sglang` commit `5007cbd6`).

Usage:
  python3 install.py --apply                       # auto-detect installed sglang package
  python3 install.py --sglang-root /path/to/sglang --dry-run
  python3 install.py --sglang-root /path/to/sglang --apply
  python3 install.py --sglang-root /path/to/sglang --check
  python3 install.py --sglang-root /path/to/sglang --revert
"""

from __future__ import annotations

import argparse
import py_compile
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patches.sglang_base_patches import BASE_PATCH_GROUPS, TextReplacement  # noqa: E402
from patches.sglang_turbo_patches import TURBO_SURGICAL_PATCHES  # noqa: E402

BACKUP_SUFFIX = ".bak-glm53-v15"
CACHE_BACKPORT_PATCH = REPO_ROOT / "patches" / "sglang_cache_backport.patch"

KERNEL_OVERLAYS: Tuple[Tuple[Path, str], ...] = (
    (
        REPO_ROOT / "kernels" / "fused_verify_stats.py",
        "kernels/ops/speculative/glm53_verify_stats.py",
    ),
    (
        REPO_ROOT / "kernels" / "fp8_lm_head.py",
        "kernels/ops/speculative/glm53_fp8_lm_head.py",
    ),
    (
        REPO_ROOT / "kernels" / "router_gemm_sm103.py",
        "kernels/ops/speculative/glm53_router_gemm.py",
    ),
    (
        REPO_ROOT / "kernels" / "kda_verify_nvrtc.py",
        "kernels/ops/attention/kda_verify_nvrtc.py",
    ),
    (
        REPO_ROOT / "kernels" / "kda_fold_nvrtc.py",
        "kernels/ops/attention/linear/kda_fold_nvrtc.py",
    ),
)


def _auto_detect_sglang_root() -> Path:
    """Locate the installed `sglang` package root via Python import."""
    try:
        import sglang  # type: ignore[import-not-found]
    except Exception as exc:
        raise FileNotFoundError(
            "Could not import `sglang` automatically. Pass `--sglang-root /path/to/sglang` "
            "(either the repo root containing `python/sglang` or the `sglang/` package dir)."
        ) from exc
    pkg_file = getattr(sglang, "__file__", None)
    if not pkg_file:
        paths = list(getattr(sglang, "__path__", ()))
        if not paths:
            raise FileNotFoundError("Imported `sglang` has no __file__ or __path__.")
        return _resolve_sglang_pkg_root(Path(paths[0]))
    return _resolve_sglang_pkg_root(Path(pkg_file).resolve().parent)


def _resolve_sglang_pkg_root(raw_root: Path) -> Path:
    """Accept either `.../python/sglang` (or `site-packages/sglang`) or `.../sglang` repo root."""
    if (raw_root / "srt").is_dir():
        return raw_root
    if (raw_root / "python" / "sglang" / "srt").is_dir():
        return raw_root / "python" / "sglang"
    raise FileNotFoundError(
        f"Could not find SGLang package `srt/` under {raw_root} or {raw_root / 'python/sglang'}."
    )


def _read_lf(path: Path) -> str:
    return path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def _backup_once(path: Path, *, enabled: bool) -> None:
    if not enabled or not path.is_file():
        return
    bak = path.with_name(path.name + BACKUP_SUFFIX)
    if not bak.exists():
        shutil.copy2(path, bak)


def _marker_present(text: str, marker: str | Tuple[str, ...]) -> bool:
    if isinstance(marker, tuple):
        return any(m in text for m in marker)
    return marker in text


# ---------------------------------------------------------------------------
# Pure-Python unified diff applier for SGLang hybrid cache backport
# (PR #49430 GDS eviction + PR #49886 --hybrid-cache-checkpoints-level)
# ---------------------------------------------------------------------------

_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _parse_unified_diff(patch_text: str) -> List[Tuple[str, List[Tuple[int, List[str], List[str]]]]]:
    """Parse a multi-file unified diff into [(rel_under_sglang, [(orig_start_1based, old_lines, new_lines)])]."""
    files: List[Tuple[str, List[Tuple[int, List[str], List[str]]]]] = []
    sections = re.split(r"(?=^diff --git )", patch_text, flags=re.M)
    for sec in sections:
        if not sec.strip():
            continue
        sec_lines = sec.splitlines(keepends=True)
        m = re.match(r"^diff --git a/(.+?) b/(.+?)\s*$", sec_lines[0])
        if not m:
            continue
        rel = m.group(2)
        if rel.startswith("python/sglang/"):
            rel = rel[len("python/sglang/") :]
        hunks: List[Tuple[int, List[str], List[str]]] = []
        i = 1
        while i < len(sec_lines):
            hm = _HUNK_HDR_RE.match(sec_lines[i])
            if not hm:
                i += 1
                continue
            orig_start = int(hm.group(1))
            i += 1
            old_block: List[str] = []
            new_block: List[str] = []
            while i < len(sec_lines):
                ln = sec_lines[i]
                if ln.startswith("@@ ") or ln.startswith("diff --git "):
                    break
                if ln.startswith("\\ No newline at end of file"):
                    if old_block and not new_block:
                        old_block[-1] = old_block[-1].rstrip("\n")
                    elif new_block:
                        new_block[-1] = new_block[-1].rstrip("\n")
                    i += 1
                    continue
                prefix = ln[:1]
                body = ln[1:]
                if prefix == " ":
                    old_block.append(body)
                    new_block.append(body)
                elif prefix == "-":
                    old_block.append(body)
                elif prefix == "+":
                    new_block.append(body)
                else:
                    raise ValueError(f"Unexpected diff line in {rel}: {ln!r}")
                i += 1
            hunks.append((orig_start, old_block, new_block))
        files.append((rel, hunks))
    return files


def _apply_hunks_to_text(
    text: str, rel: str, hunks: Sequence[Tuple[int, List[str], List[str]]]
) -> Tuple[str, bool, Optional[str]]:
    """Apply parsed hunks to file text. Returns (new_text, changed, error)."""
    lines = text.splitlines(keepends=True)
    # Check if every hunk's new_block is already present and none of the changed old_blocks match.
    # For strict safety, locate each hunk near its line offset (with +/- 80-line search window).
    offset = 0
    changed = False
    for orig_start, old_block, new_block in hunks:
        if old_block == new_block:
            continue
        expected_idx = max(0, orig_start - 1 + offset)
        old_len = len(old_block)
        new_len = len(new_block)

        def _find_at(block: List[str], center: int) -> Optional[int]:
            blen = len(block)
            if blen == 0:
                return min(center, len(lines))
            # Check exact position first, then expand outward
            max_delta = max(120, len(lines))
            for delta in range(0, max_delta + 1):
                for cand in ((center,) if delta == 0 else (center - delta, center + delta)):
                    if 0 <= cand <= len(lines) - blen and lines[cand : cand + blen] == block:
                        return cand
            return None

        pos = _find_at(old_block, expected_idx)
        if pos is not None:
            lines[pos : pos + old_len] = new_block
            offset += new_len - old_len
            changed = True
            continue

        # Already applied?
        already_pos = _find_at(new_block, expected_idx)
        if already_pos is not None:
            offset += new_len - old_len
            continue

        return text, False, f"{rel}: cache backport hunk at line {orig_start} did not match."

    return "".join(lines), changed, None


def _cache_backport_already_upstream(pkg_root: Path) -> bool:
    """True when the target SGLang tree already includes GDS eviction + hybrid_cache_checkpoints_level."""
    exec_py = pkg_root / "srt/arg_groups/fields/exec_.py"
    choices_py = pkg_root / "srt/arg_groups/choices.py"
    if not exec_py.is_file() or not choices_py.is_file():
        return False
    exec_txt = _read_lf(exec_py)
    choices_txt = _read_lf(choices_py)
    return "hybrid_cache_checkpoints_level" in exec_txt and '"gds"' in choices_txt


def _apply_cache_backport(
    pkg_root: Path,
    mode: str,
    virtual_files: Dict[Path, str],
    touched_files: List[Path],
    *,
    backup: bool,
    verbose: bool = True,
) -> Tuple[bool, List[str]]:
    if not CACHE_BACKPORT_PATCH.is_file():
        return False, [f"Missing cache backport patch file: {CACHE_BACKPORT_PATCH}"]

    if _cache_backport_already_upstream(pkg_root):
        if verbose:
            print("[ok] cache-backport (GDS eviction + hybrid_cache_checkpoints_level): already present")
        return False, []

    parsed = _parse_unified_diff(_read_lf(CACHE_BACKPORT_PATCH))
    needs_changes = False
    errors: List[str] = []

    for rel, hunks in parsed:
        target = pkg_root / rel
        if not target.is_file():
            errors.append(f"Required target file missing for cache backport: {target}")
            continue
        cur = virtual_files.get(target)
        if cur is None:
            cur = _read_lf(target)
        new_text, changed, err = _apply_hunks_to_text(cur, rel, hunks)
        if err is not None:
            errors.append(err)
            continue
        if changed:
            needs_changes = True
            virtual_files[target] = new_text
            if mode == "apply":
                _backup_once(target, enabled=backup)
                target.write_bytes(new_text.encode("utf-8"))
                touched_files.append(target)
                if verbose:
                    print(f"[patched] {rel}: hybrid cache backport (GDS + checkpoint levels)")
            elif verbose:
                print(f"[pending] {rel}: hybrid cache backport (GDS + checkpoint levels)")
        else:
            if verbose:
                print(f"[ok] {rel}: hybrid cache backport already applied")

    return needs_changes, errors


def _apply_replacements_to_file(
    target_path: Path,
    label: str,
    replacements: Sequence[TextReplacement],
    mode: str,
    virtual_files: Dict[Path, str],
    *,
    backup: bool,
    verbose: bool = True,
) -> Tuple[bool, List[str]]:
    """Apply replacements to one file (updating virtual_files so dry-run chains cleanly)."""
    errors: List[str] = []
    if not target_path.is_file():
        return False, [f"Required target file missing: {target_path}"]

    cur_text = virtual_files.get(target_path)
    if cur_text is None:
        cur_text = _read_lf(target_path)

    file_changed = False
    needs_changes = False

    for rep in replacements:
        if _marker_present(cur_text, rep.marker):
            if verbose:
                print(f"[ok] {label}: {rep.description} (already applied)")
            continue
        count = cur_text.count(rep.old)
        if count != 1:
            errors.append(
                f"{label}: anchor mismatch for '{rep.description}' (found {count} occurrences)."
            )
            continue
        cur_text = cur_text.replace(rep.old, rep.new, 1)
        file_changed = True
        needs_changes = True
        if verbose:
            action = "patched" if mode == "apply" else "pending"
            print(f"[{action}] {label}: {rep.description}")

    if file_changed:
        virtual_files[target_path] = cur_text
        if mode == "apply":
            _backup_once(target_path, enabled=backup)
            target_path.write_bytes(cur_text.encode("utf-8"))
    return needs_changes, errors


def run_revert(pkg_root: Path, *, verbose: bool = True) -> int:
    """Restore all `.bak-glm53-v15` backups and remove installed V15.1 kernel overlay files."""
    restored = 0
    for bak in sorted(pkg_root.rglob(f"*{BACKUP_SUFFIX}")):
        orig = bak.with_name(bak.name[: -len(BACKUP_SUFFIX)])
        shutil.move(str(bak), str(orig))
        py_compile.compile(str(orig), doraise=True)
        restored += 1
        if verbose:
            print(f"[restored] {orig.relative_to(pkg_root)}")

    removed = 0
    for _, rel in KERNEL_OVERLAYS:
        dst = pkg_root / rel
        if dst.is_file():
            dst.unlink()
            removed += 1
            if verbose:
                print(f"[removed] {rel}")
        # Clean matching pycache entries if present
        pycache = dst.parent / "__pycache__"
        if pycache.is_dir():
            for pyc in pycache.glob(f"{dst.stem}.*.pyc"):
                pyc.unlink()

    if verbose:
        print(f"[revert] Restored {restored} patched file(s) and removed {removed} kernel overlay(s).")
    return 0


def run_installer(
    sglang_root: Optional[Path],
    mode: str,
    *,
    skip_cache_backport: bool = False,
    backup: bool = True,
    verbose: bool = True,
) -> int:
    pkg_root = _resolve_sglang_pkg_root(sglang_root) if sglang_root is not None else _auto_detect_sglang_root()
    if verbose:
        print(f"[glm53-v15.1] Target SGLang package root: {pkg_root}")

    if mode == "revert":
        return run_revert(pkg_root, verbose=verbose)

    virtual_files: Dict[Path, str] = {}
    touched_files: List[Path] = []
    needs_changes = False
    errors: List[str] = []

    # 1) Copy all 5 self-contained V15.1 custom kernel overlays
    for src, rel in KERNEL_OVERLAYS:
        dst = pkg_root / rel
        if not src.is_file():
            errors.append(f"Missing kernel source: {src}")
            continue
        src_bytes = src.read_bytes().replace(b"\r\n", b"\n")
        dst_matches = dst.is_file() and dst.read_bytes().replace(b"\r\n", b"\n") == src_bytes
        if dst_matches:
            if verbose:
                print(f"[ok] kernel {rel} is up-to-date")
            touched_files.append(dst)
        else:
            needs_changes = True
            if mode == "apply":
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(src_bytes)
                touched_files.append(dst)
                if verbose:
                    print(f"[installed] kernel {rel}")
            elif verbose:
                print(f"[pending] kernel {rel}")

    # 2) Hybrid cache backport (GDS eviction + --hybrid-cache-checkpoints-level, auto-skipped if already upstream)
    if not skip_cache_backport:
        changed, cb_errors = _apply_cache_backport(
            pkg_root,
            mode,
            virtual_files,
            touched_files,
            backup=backup,
            verbose=verbose,
        )
        needs_changes |= changed
        errors.extend(cb_errors)

    # 3) Prerequisite GLM-5.3-Flash + DFlash2 + NVFP4 stability & memory base patches
    #    Group replacements by file while preserving group order
    for group_name, entries in BASE_PATCH_GROUPS.items():
        for rel, rep in entries:
            target = pkg_root / rel
            changed, file_errors = _apply_replacements_to_file(
                target,
                rel,
                (rep,),
                mode,
                virtual_files,
                backup=backup,
                verbose=verbose,
            )
            needs_changes |= changed
            errors.extend(file_errors)
            if target.is_file() and target not in touched_files:
                touched_files.append(target)

    # 4) Turbo V15.1 ("Omega Hyperion") surgical SM103 + DFlash2 patches
    for rel, replacements in TURBO_SURGICAL_PATCHES:
        target = pkg_root / rel
        changed, file_errors = _apply_replacements_to_file(
            target,
            rel,
            replacements,
            mode,
            virtual_files,
            backup=backup,
            verbose=verbose,
        )
        needs_changes |= changed
        errors.extend(file_errors)
        if target.is_file() and target not in touched_files:
            touched_files.append(target)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    # 5) Byte-compile every created/modified file after --apply (or syntax-check in-memory on --dry-run)
    if mode == "apply":
        for path in touched_files:
            if path.is_file():
                py_compile.compile(str(path), doraise=True)
        if verbose:
            print(f"[verified] py_compile passed for all {len(touched_files)} files.")
        return 0

    if mode == "check":
        if needs_changes:
            if verbose:
                print("[check] GLM-5.3-Flash V15.1 stack is NOT fully installed.")
            return 1
        if verbose:
            print("[check] GLM-5.3-Flash V15.1 stack is cleanly installed.")
        return 0

    # dry-run: syntax-check every virtually patched file in memory without touching disk
    for path, content in virtual_files.items():
        compile(content, str(path), "exec")
    if verbose:
        print(
            f"[dry-run] All anchors and Python syntax verified cleanly across {len(virtual_files)} files."
            + (" Changes would be applied." if needs_changes else " Already up-to-date.")
        )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install GLM-5.3-Flash Turbo V15.1 SM103 kernels and patches onto SGLang."
    )
    parser.add_argument(
        "--sglang-root",
        type=Path,
        default=None,
        help="Path to SGLang root (`.../python/sglang`, `site-packages/sglang`, or repo root). "
        "Auto-detected via `import sglang` if omitted.",
    )
    parser.add_argument(
        "--skip-cache-backport",
        action="store_true",
        help="Skip the SGLang #49430/#49886 hybrid cache backport (auto-skipped if already upstream).",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Do not write `.bak-glm53-v15` backup files before patching (useful for lean Docker layers).",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Only print errors.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--apply", action="store_true", help="Install kernels and apply patches idempotently.")
    group.add_argument("--check", action="store_true", help="Exit 0 iff all kernels and patches are installed.")
    group.add_argument("--dry-run", action="store_true", help="Validate all anchors in memory without modifying disk.")
    group.add_argument("--revert", action="store_true", help="Restore `.bak-glm53-v15` backups and remove kernel overlays.")
    args = parser.parse_args(argv)

    mode = (
        "apply"
        if args.apply
        else "check"
        if args.check
        else "dry-run"
        if args.dry_run
        else "revert"
    )
    return run_installer(
        args.sglang_root,
        mode,
        skip_cache_backport=args.skip_cache_backport,
        backup=not args.no_backup,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    raise SystemExit(main())
