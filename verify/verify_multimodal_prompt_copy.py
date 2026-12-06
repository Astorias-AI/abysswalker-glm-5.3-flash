#!/usr/bin/env python3
"""Mandatory Multimodal Prompt-Copy QA Gate & GPU Unit Test for `_Glm53PromptCopyIndex`.

Covers all 4 failure modes of the 62-bit multimodal image pad token ID bug:
  1. HTTP E2E: Long multimodal prompt (>= 512 tokens) with a real `image_url` (`data:image/png;base64,...`)
     and a repeated 10-word text span immediately preceding the image (forcing Anchor A / Anchor B to match
     right up to the image boundary).
  2. HTTP E2E + Grammar: Same multimodal prompt WITH `response_format: {"type": "json_schema", ...}`
     exercising `GrammarTree.from_linear_chain()` (`batch.has_grammar == True`).
  3. Direct GPU/Triton Unit Test (`--unit-test`): Runs inside the container venv to exercise
     `_Glm53PromptCopyIndex.apply()`, `_prompt_copy_build_kernel`, `_prompt_copy_apply_kernel`, and
     `GrammarTree.from_linear_chain()` directly on adversarial 62-bit/64-bit/negative/OOB inputs.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import struct
import sys
import zlib
from array import array
from pathlib import Path
from types import SimpleNamespace


def make_test_png_data_url(width: int = 64, height: int = 64, rgb: tuple[int, int, int] = (30, 120, 220)) -> str:
    """Create a valid minimal RGB PNG data URL with zero third-party deps."""
    r, g, b = rgb
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        for x in range(width):
            raw.extend(((r + x) & 255, (g + y) & 255, b))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + _chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


REPEAT_SPAN = "quantum obsidian lantern drifts quietly across the silver northern harbor"


def build_multimodal_messages(idx: int, *, json_mode: bool) -> list[dict]:
    filler_block = (
        f"[Record {idx}] Technical telemetry log from relay station {idx}: "
        "pressure nominal, thermal gradient balanced across sectors alpha, beta, gamma, and delta; "
        "checksum verified against primary ledger without drift or packet loss. "
    )
    # >= 512 tokens before the image so `_Glm53PromptCopyIndex` (`MIN_PROMPT_LEN=256`) definitely indexes it.
    # Alternate trailing space vs zero-space right before the image block to hit both immediate & offset-1 boundaries.
    tail_sep = "" if (idx % 2 == 0) else " "
    long_prefix = (filler_block * 18) + f"\nExact boundary marker phrase right before the image: {REPEAT_SPAN}{tail_sep}"
    img_url = make_test_png_data_url(64, 64, (20 + (idx * 37) % 180, 90, 210))
    if json_mode:
        instruction = (
            f" First copy the exact 10-word boundary marker phrase verbatim (`{REPEAT_SPAN}`), "
            "and also name the dominant color family of the attached image. "
            "Keep reasoning very brief (1 sentence) and respond strictly as JSON matching the schema."
        )
    else:
        instruction = (
            f" Repeat the exact 10-word boundary marker phrase verbatim (`{REPEAT_SPAN}`) three times in a row, "
            "then describe the dominant color of the attached image in one short sentence."
        )
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": long_prefix},
                {"type": "image_url", "image_url": {"url": img_url}},
                {"type": "text", "text": instruction},
            ],
        }
    ]


JSON_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "multimodal_boundary_check",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "repeated_phrase": {"type": "string"},
                "dominant_color": {"type": "string"},
            },
            "required": ["repeated_phrase", "dominant_color"],
            "additionalProperties": False,
        },
    },
}


async def run_http_gate(base: str, model: str, save: str) -> int:
    import aiohttp

    failures: list[str] = []
    results: dict = {}

    async def post_chat(session: aiohttp.ClientSession, payload: dict) -> dict:
        try:
            async with session.post(f"{base}/v1/chat/completions", json=payload, timeout=aiohttp.ClientTimeout(total=180)) as resp:
                txt = await resp.text()
                if resp.status != 200:
                    return {"ok": False, "status": resp.status, "error": txt[:300]}
                data = json.loads(txt)
                msg = (data.get("choices") or [{}])[0].get("message") or {}
                return {
                    "ok": True,
                    "status": 200,
                    "content": msg.get("content") or "",
                    "reasoning": msg.get("reasoning_content") or "",
                    "usage": data.get("usage") or {},
                }
        except Exception as exc:
            return {"ok": False, "status": -1, "error": repr(exc)}

    async with aiohttp.ClientSession() as session:
        # 1) Long multimodal prompt (>= 512 tokens) + boundary repeat span (T=0 and T=1.0)
        free_payloads = [
            {
                "model": model,
                "messages": build_multimodal_messages(i, json_mode=False),
                "max_tokens": 256,
                "temperature": 0.0 if i % 2 == 0 else 1.0,
                **({"top_p": 0.95} if i % 2 == 1 else {}),
            }
            for i in range(4)
        ]
        free_res = await asyncio.gather(*[post_chat(session, p) for p in free_payloads])
        free_errs = []
        min_ptoks = 1 << 30
        for i, r in enumerate(free_res):
            if not r["ok"]:
                free_errs.append((i, f"http_{r['status']}:{r.get('error', '')}"))
                continue
            ptoks = int((r.get("usage") or {}).get("prompt_tokens") or 0)
            min_ptoks = min(min_ptoks, ptoks)
            if ptoks < 512:
                free_errs.append((i, f"prompt_tokens_too_short:{ptoks}"))
            full_text = (r["reasoning"] + "\n" + r["content"]).strip()
            if not full_text:
                free_errs.append((i, "empty_output"))
        results["1_multimodal_freeform"] = {
            "passed": len(free_res) - len(free_errs),
            "total": len(free_res),
            "min_prompt_tokens": min_ptoks if min_ptoks < (1 << 29) else 0,
            "errors": free_errs,
        }
        if free_errs:
            failures.append("1_multimodal_freeform")

        # 2) Same multimodal prompt WITH strict JSON schema (`GrammarTree` + `batch.has_grammar == True`)
        gram_payloads = [
            {
                "model": model,
                "messages": build_multimodal_messages(10 + i, json_mode=True),
                "max_tokens": 1024,
                "temperature": 0.0 if i % 2 == 0 else 1.0,
                **({"top_p": 0.95} if i % 2 == 1 else {}),
                "response_format": JSON_SCHEMA_FORMAT,
            }
            for i in range(4)
        ]
        gram_res = await asyncio.gather(*[post_chat(session, p) for p in gram_payloads])
        gram_errs = []
        min_gptoks = 1 << 30
        for i, r in enumerate(gram_res):
            if not r["ok"]:
                gram_errs.append((i, f"http_{r['status']}:{r.get('error', '')}"))
                continue
            ptoks = int((r.get("usage") or {}).get("prompt_tokens") or 0)
            min_gptoks = min(min_gptoks, ptoks)
            if ptoks < 512:
                gram_errs.append((i, f"prompt_tokens_too_short:{ptoks}"))
            try:
                parsed = json.loads(r["content"])
                if not isinstance(parsed, dict) or "repeated_phrase" not in parsed or "dominant_color" not in parsed:
                    gram_errs.append((i, f"bad_schema_keys:{list(parsed.keys()) if isinstance(parsed, dict) else type(parsed).__name__}"))
            except Exception as exc:
                gram_errs.append((i, f"invalid_json:{exc}:{r['content'][:120]}"))
        results["2_multimodal_json_schema_grammar"] = {
            "passed": len(gram_res) - len(gram_errs),
            "total": len(gram_res),
            "min_prompt_tokens": min_gptoks if min_gptoks < (1 << 29) else 0,
            "errors": gram_errs,
        }
        if gram_errs:
            failures.append("2_multimodal_json_schema_grammar")

        # 3) Post-multimodal health check (ensure scheduler did not crash / SIGQUIT)
        health_ok = False
        try:
            async with session.get(f"{base}/health", timeout=aiohttp.ClientTimeout(total=90)) as hr:
                health_ok = hr.status == 200
        except Exception:
            health_ok = False
        results["3_post_multimodal_health"] = {"health_200": health_ok}
        if not health_ok:
            failures.append("3_post_multimodal_health")

    out = {"base": base, "model": model, "passed_all": len(failures) == 0, "failures": failures, "tests": results}
    print(json.dumps(out, indent=2))
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_text(json.dumps(out, indent=2) + "\n")
    return 0 if not failures else 1


def run_unit_tests(save: str) -> int:
    """Direct GPU/Triton + CPU unit tests for all 4 layers (run inside container venv)."""
    import torch
    from sglang.kernels.ops.speculative.glm53_verify_stats import (
        fused_prompt_copy_apply,
        fused_prompt_copy_build,
    )
    from sglang.srt.speculative.dflash_worker_v2 import _Glm53PromptCopyIndex
    from sglang.srt.speculative.spec_utils import GrammarTree, traverse_tree

    assert torch.cuda.is_available(), "CUDA GPU required for Triton prompt-copy unit tests"
    device = torch.device("cuda")
    vocab_size = 154880
    gamma = 9
    top_k = 16

    checks: dict[str, str] = {}

    def _make_selector(bs: int, base_tok: int = 42):
        cids = torch.full((bs, gamma, top_k), base_tok, dtype=torch.int64, device=device)
        for k in range(top_k):
            cids[:, :, k] = base_tok + k
        q = torch.full((bs, gamma, top_k), 1.0 / top_k, dtype=torch.float32, device=device)
        return cids, q

    def _assert_in_vocab(draft_next: torch.Tensor, cids: torch.Tensor, label: str):
        dn_min, dn_max = int(draft_next.min().item()), int(draft_next.max().item())
        ci_min, ci_max = int(cids.min().item()), int(cids.max().item())
        assert 0 <= dn_min and dn_max < vocab_size, f"{label}: draft_next OOB [{dn_min}, {dn_max}]"
        assert 0 <= ci_min and ci_max < vocab_size, f"{label}: cand_ids OOB [{ci_min}, {ci_max}]"

    # Test A: array('q') with 62-bit multimodal sentinels, INT64_MAX, negative, exact vocab_size, and OOB ints
    # Layout:
    #   [0..99]: normal text
    #   [100..104]: 5-gram A1 = [501, 502, 503, 504, 505], immediately followed at [105] by 62-bit hash 3612549212767538112!
    #   [150..154]: 5-gram A2 = [601, 602, 603, 604, 605], followed by 3 valid tokens [606, 607, 608], then 62-bit hash 1834082019928692623!
    #   [200..204]: 5-gram B1 = [701, 702, 703, 704, 705], followed by 2 valid tokens [706, 707], then -5, vocab_size, (1<<63)-1!
    #   [250..319]: normal tail ending with [501, 502, 503, 504] so step 1 with anchor=505 triggers Anchor A on A1!
    seq = [1000 + (i % 500) for i in range(320)]
    seq[100:106] = [501, 502, 503, 504, 505, 3612549212767538112]
    seq[106:110] = [1834082019928692623, (1 << 63) - 1, -5, vocab_size]
    seq[150:160] = [601, 602, 603, 604, 605, 606, 607, 608, 1834082019928692623, 610]
    seq[200:210] = [701, 702, 703, 704, 705, 706, 707, -5, vocab_size, vocab_size + 999]
    seq[-4:] = [501, 502, 503, 504]
    orig_q = array("q", seq)
    orig_snapshot = list(orig_q)

    idx = _Glm53PromptCopyIndex(vocab_size=vocab_size)
    # 1) Anchor A hits A1 right before 62-bit sentinel -> must NOT copy sentinel, must leave draft_next untouched
    req1 = SimpleNamespace(rid="mm-req-a1", req_pool_idx=0, origin_input_ids=orig_q)
    batch1 = SimpleNamespace(reqs=[req1], req_pool_indices=torch.tensor([0], dtype=torch.int64, device=device))
    dn = torch.full((1, gamma), 77, dtype=torch.int64, device=device)
    cids, q = _make_selector(1, 77)
    idx.apply(
        batch=batch1,
        anchor_toks=torch.tensor([505], dtype=torch.int64, device=device),
        draft_next=dn,
        selector_sample=(cids, q),
        repeat_guard=None,
    )
    torch.cuda.synchronize()
    _assert_in_vocab(dn, cids, "anchor_a_immediate_sentinel")
    assert torch.all(dn == 77).item(), f"Expected draft_next untouched before sentinel, got {dn.tolist()}"
    assert idx.last_copy_mask is not None and not bool(idx.last_copy_mask.any().item())
    assert list(orig_q) == orig_snapshot, "req.origin_input_ids was mutated!"
    checks["A1_immediate_62bit_sentinel_blocked"] = "PASS"

    # 2) Anchor A hits A2 followed by 3 valid tokens [606, 607, 608] then 62-bit sentinel -> copies ONLY j=0,1,2 and stops!
    seq2 = list(seq)
    seq2[-4:] = [601, 602, 603, 604]
    req2 = SimpleNamespace(rid="mm-req-a2", req_pool_idx=1, origin_input_ids=array("q", seq2))
    batch2 = SimpleNamespace(reqs=[req2], req_pool_indices=torch.tensor([1], dtype=torch.int64, device=device))
    dn2 = torch.full((1, gamma), 88, dtype=torch.int64, device=device)
    cids2, q2 = _make_selector(1, 88)
    idx.apply(
        batch=batch2,
        anchor_toks=torch.tensor([605], dtype=torch.int64, device=device),
        draft_next=dn2,
        selector_sample=(cids2, q2),
        repeat_guard=None,
    )
    torch.cuda.synchronize()
    _assert_in_vocab(dn2, cids2, "anchor_a_partial_before_sentinel")
    assert dn2[0, :3].tolist() == [606, 607, 608], f"Expected [606,607,608], got {dn2[0].tolist()}"
    assert dn2[0, 3:].tolist() == [88] * (gamma - 3), f"Expected tail untouched [88..], got {dn2[0].tolist()}"
    assert idx.last_copy_mask[0].tolist() == [True, True, True] + [False] * (gamma - 3)
    checks["A2_stop_copy_at_62bit_sentinel"] = "PASS"

    # 3) Anchor B (s=5) matches B1=[701..705] inside draft_next[0:5] -> copies ONLY [706, 707] at j=5,6 and stops at -5!
    seq3 = list(seq)
    seq3[-4:] = [901, 902, 903, 904]
    req3 = SimpleNamespace(rid="mm-req-b1", req_pool_idx=2, origin_input_ids=array("q", seq3))
    batch3 = SimpleNamespace(reqs=[req3], req_pool_indices=torch.tensor([2], dtype=torch.int64, device=device))
    dn3 = torch.tensor([[701, 702, 703, 704, 705, 99, 99, 99, 99]], dtype=torch.int64, device=device)
    cids3, q3 = _make_selector(1, 99)
    idx.apply(
        batch=batch3,
        anchor_toks=torch.tensor([905], dtype=torch.int64, device=device),
        draft_next=dn3,
        selector_sample=(cids3, q3),
        repeat_guard=None,
    )
    torch.cuda.synchronize()
    _assert_in_vocab(dn3, cids3, "anchor_b_stop_copy_at_negative_oob")
    assert dn3[0].tolist() == [701, 702, 703, 704, 705, 706, 707, 99, 99], f"Unexpected Anchor B result: {dn3[0].tolist()}"
    assert idx.last_copy_mask[0].tolist() == [False] * 5 + [True, True, False, False]
    checks["B1_anchor_b_stop_copy_at_neg_and_oob"] = "PASS"

    # 4) Python list containing unsigned >63-bit ints (triggers OverflowError fallback cleanly)
    seq4 = list(seq2)
    seq4[12] = (1 << 63) + 12345
    seq4[13] = (1 << 64) + 777
    req4 = SimpleNamespace(rid="mm-req-u64", req_pool_idx=3, origin_input_ids=seq4)
    batch4 = SimpleNamespace(reqs=[req4], req_pool_indices=torch.tensor([3], dtype=torch.int64, device=device))
    dn4 = torch.full((1, gamma), 66, dtype=torch.int64, device=device)
    cids4, q4 = _make_selector(1, 66)
    idx.apply(
        batch=batch4,
        anchor_toks=torch.tensor([605], dtype=torch.int64, device=device),
        draft_next=dn4,
        selector_sample=(cids4, q4),
        repeat_guard=None,
    )
    torch.cuda.synchronize()
    _assert_in_vocab(dn4, cids4, "uint64_overflow_fallback")
    assert dn4[0, :3].tolist() == [606, 607, 608]
    assert dn4[0, 3:].tolist() == [66] * (gamma - 3)
    checks["U64_overflow_fallback"] = "PASS"

    # 5) Direct Triton kernel defense-in-depth (bypassing CPU staging): inject negative & >= vocab_size directly in GPU prompt_toks
    pt = torch.full((1, 1024), -1, dtype=torch.int32, device=device)
    raw_gpu = [100 + (i % 50) for i in range(64)]
    raw_gpu[20:29] = [801, 802, 803, 804, 805, 806, -54467743, 1295374814, 809]
    raw_gpu[60:64] = [801, 802, 803, 804]
    pt[0, :64] = torch.tensor(raw_gpu, dtype=torch.int32, device=device)
    hp0 = torch.full((1, 1024), -1, dtype=torch.int32, device=device)
    hp1 = torch.full((1, 1024), -1, dtype=torch.int32, device=device)
    pl = torch.tensor([64], dtype=torch.int32, device=device)
    assert fused_prompt_copy_build(pt[0], hp0[0], hp1[0], 64, vocab_size=vocab_size)
    dn5 = torch.full((1, gamma), 55, dtype=torch.int64, device=device)
    cids5, q5 = _make_selector(1, 55)
    cm5 = fused_prompt_copy_apply(
        slot_ids=torch.tensor([0], dtype=torch.int32, device=device),
        is_fresh=torch.tensor([1], dtype=torch.int8, device=device),
        req_rows=torch.tensor([-1], dtype=torch.int64, device=device),
        anchor_toks=torch.tensor([805], dtype=torch.int64, device=device),
        prompt_toks=pt,
        prompt_lens=pl,
        hash_pos0=hp0,
        hash_pos1=hp1,
        tok_ring=torch.full((1, 64), -1, dtype=torch.int32, device=device),
        tok_pos=torch.zeros((1,), dtype=torch.int64, device=device),
        last_tok=torch.full((1,), -1, dtype=torch.int32, device=device),
        draft_next=dn5,
        candidate_ids=cids5,
        q_rows=q5,
        vocab_size=vocab_size,
    )
    torch.cuda.synchronize()
    _assert_in_vocab(dn5, cids5, "kernel_defense_in_depth")
    assert dn5[0, 0].item() == 806 and dn5[0, 1:].tolist() == [55] * (gamma - 1)
    assert cm5[0].tolist() == [True] + [False] * (gamma - 1)
    checks["K1_kernel_in_kernel_bounds_defense"] = "PASS"

    # 6) vocab_size=0 refuses to copy cleanly
    idx0 = _Glm53PromptCopyIndex(vocab_size=0)
    dn0 = torch.full((1, gamma), 44, dtype=torch.int64, device=device)
    idx0.apply(
        batch=batch2,
        anchor_toks=torch.tensor([605], dtype=torch.int64, device=device),
        draft_next=dn0,
        selector_sample=None,
        repeat_guard=None,
    )
    assert torch.all(dn0 == 44).item() and idx0.last_copy_mask is None
    checks["V0_refuse_without_vocab_size"] = "PASS"

    # 7) Layer 4: traverse_tree / GrammarTree.from_linear_chain negative & OOB token guard
    class _DummyGrammar:
        def __init__(self, vs: int):
            self.vocab_size = vs
            self.accepted: list[int] = []

        def fill_vocab_mask(self, bitmask, idx_row: int):
            bitmask[idx_row].fill_(-1)

        def accept_token(self, tok: int):
            if tok < 0 or tok >= self.vocab_size:
                raise ValueError(f"OOB token {tok}")
            self.accepted.append(tok)

        def rollback(self, k: int):
            for _ in range(k):
                if self.accepted:
                    self.accepted.pop()

        def is_terminated(self):
            return False

    g_dummy = _DummyGrammar(vocab_size)
    # Chain: 0 (anchor=10) -> 1 (tok=-54467743, negative!) -> 2 (tok=vocab_size+7) -> 3 (tok=1295374814)
    # Must prune immediately at curr=1 with ZERO IndexError (both with vocab_size set and vocab_size=None).
    gt = GrammarTree.from_linear_chain(torch.tensor([[10, -54467743, vocab_size + 7, 1295374814]], dtype=torch.int64))
    next_tok, next_sib, draft_tok = gt.resolve()
    bm = torch.zeros((4, (vocab_size + 31) // 32), dtype=torch.int32)
    traverse_tree(
        next_tok[0],
        next_sib[0],
        draft_tok[0],
        g_dummy,
        bm,
        vocab_size=vocab_size,
    )
    traverse_tree(
        next_tok[0],
        next_sib[0],
        draft_tok[0],
        g_dummy,
        bm,
        vocab_size=None,
    )
    assert g_dummy.accepted == []
    checks["G1_traverse_tree_negative_and_oob_guard"] = "PASS"

    out = {"passed_all": True, "vocab_size": vocab_size, "checks": checks}
    print(json.dumps(out, indent=2))
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        Path(save).write_text(json.dumps(out, indent=2) + "\n")
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:30000")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--unit-test", action="store_true", help="Run direct GPU/Triton & GrammarTree unit tests inside container.")
    p.add_argument("--save", default="")
    args = p.parse_args()
    if args.unit_test:
        return run_unit_tests(args.save)
    return asyncio.run(run_http_gate(args.base, args.model, args.save))


if __name__ == "__main__":
    raise SystemExit(main())
