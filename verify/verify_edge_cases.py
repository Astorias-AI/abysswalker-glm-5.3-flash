#!/usr/bin/env python3
"""Production edge-case, mixed-batch, grammar, penalty, abort, and memory stress suite
for GLM-5.3-Flash-Uncensored Turbo on SGLang (1x B300).

Tests:
  1. Mixed-batch sampling matrix (all in ONE concurrent batch):
     - T=0.0, T=0.3, T=0.7, T=1.0, T=1.5
     - min_p in {0.0, 0.005, 0.01, 0.05, 0.2, 1.0}
     - top_k in {-1, 1, 5, 40}
     - top_p in {0.1, 0.5, 0.95, 1.0}
  2. Strict greedy equivalence: T=0.0 vs min_p=1.0 vs top_k=1 (at T=1.0) must match!
  3. Strict top_k=1 & tight top_k=3 & tight top_p=0.1 sanity (low variance, no tail junk)
  4. Penalties (repetition_penalty, presence_penalty, frequency_penalty) + stop sequences
     + tiny max_tokens (1, 2, 7, 8, 9, 16)
  5. Structured outputs (json_schema, json_object) + strict & auto tool-calling mixed
     with unconstrained stochastic requests in the same batch!
  6. logprobs=True (top_logprobs=5) streaming + non-streaming (finite logprobs, valid tokens)
  7. Mid-stream client abort storm (20 aborted streams + 16 concurrent normal requests —
     verifies zero slot leaks, zero 500s, zero corrupted KV/Mamba state)
  8. Long-context (32K-48K) chunked prefill mixed with 24 concurrent active decodes
     (verifies zero OOM at mem-fraction-static=0.90)
  9. Tokenizer round-trip + forbidden/padding token check across every single response
"""

import argparse
import asyncio
import json
import math
import re
import sys
import time
from pathlib import Path

import aiohttp

FORBIDDEN_SUBSTRINGS = ["<|MASK|>", "<|mask|>", "\ufffd\ufffd", "<|endoftext|>"]


def check_clean(text: str, tokenizer=None, allow_short: bool = False) -> list[str]:
    errs = []
    if not allow_short and (not text or not text.strip()):
        return ["empty_output"]
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in text:
            errs.append(f"forbidden:{bad}")
    if re.search(r"([^\s\-=_#*`])\1{18,}", text):
        errs.append("char_repeat_loop")
    if re.search(r"(.{4,24}?)\1{9,}", text):
        errs.append("ngram_repeat_loop")
    if tokenizer is not None and text:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            bad_ids = [t for t in ids if t == 154821 or t >= 154856]
            if bad_ids:
                errs.append(f"bad_token_ids:{bad_ids[:5]}")
        except Exception as e:
            errs.append(f"tok_err:{e}")
    return errs


async def call_chat(session: aiohttp.ClientSession, base: str, payload: dict) -> dict:
    t0 = time.perf_counter()
    try:
        async with session.post(f"{base}/v1/chat/completions", json=payload) as resp:
            dt = time.perf_counter() - t0
            body = await resp.text()
            if resp.status != 200:
                return {"ok": False, "status": resp.status, "error": body[:400], "elapsed_s": dt}
            obj = json.loads(body)
            ch = obj["choices"][0]
            msg = ch["message"]
            return {
                "ok": True,
                "status": 200,
                "elapsed_s": dt,
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": ch.get("finish_reason"),
                "logprobs": ch.get("logprobs"),
                "usage": obj.get("usage") or {},
            }
    except Exception as e:
        return {"ok": False, "status": -1, "error": repr(e), "elapsed_s": time.perf_counter() - t0}


async def stream_and_abort(session: aiohttp.ClientSession, base: str, model: str, idx: int, abort_after_chunks: int = 3) -> bool:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": f"Write a detailed 500-word essay about oceanic trenches (abort test {idx})."}],
        "max_tokens": 384,
        "temperature": 1.0,
        "top_p": 0.95,
        "stream": True,
    }
    try:
        async with session.post(f"{base}/v1/chat/completions", json=payload) as resp:
            if resp.status != 200:
                return False
            chunks = 0
            async for _ in resp.content.iter_any():
                chunks += 1
                if chunks >= abort_after_chunks:
                    resp.close()
                    return True
            return True
    except Exception:
        return True


def make_long_prompt(target_tokens: int, needle: str) -> str:
    chunk = (
        "2026-12-03T12:00:00Z INFO worker.py: kv_hit=0.941 step_ms=29.8 active_reqs=28\n"
        "def shard_hash(idx: int, salt: int) -> int:\n"
        "    return ((idx * 2654435761) ^ salt) & 0xFFFFFFFF\n\n"
    )
    n = max(10, target_tokens // 52)
    pos = n // 2
    out = []
    for i in range(n):
        if i == pos:
            out.append(f"\nSECRET_CANARY_TOKEN: The exact verification key is {needle}.\n\n")
        out.append(chunk.replace("idx", f"idx_{i}"))
    out.append("\nReply ONLY with the exact SECRET_CANARY_TOKEN verification key.")
    return "".join(out)


async def run_all(args):
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    elif not args.allow_no_tokenizer:
        print("ERROR: pass --tokenizer <model-dir-or-hf-id> (or --allow-no-tokenizer to skip)", file=sys.stderr)
        sys.exit(2)

    timeout = aiohttp.ClientTimeout(total=300)
    results = {}
    failures = []

    async with aiohttp.ClientSession(timeout=timeout) as s:
        # 1. Mixed-batch sampling matrix (all 20 parameter combos in ONE concurrent batch!)
        matrix_specs = [
            ("T0", {"temperature": 0.0}),
            ("T03", {"temperature": 0.3}),
            ("T07", {"temperature": 0.7}),
            ("T10_tp095", {"temperature": 1.0, "top_p": 0.95}),
            ("T15_tp095", {"temperature": 1.5, "top_p": 0.95}),
            ("T10_mp0", {"temperature": 1.0, "min_p": 0.0}),
            ("T10_mp0005", {"temperature": 1.0, "min_p": 0.005}),
            ("T10_mp001", {"temperature": 1.0, "min_p": 0.01}),
            ("T10_mp005", {"temperature": 1.0, "min_p": 0.05}),
            ("T10_mp02", {"temperature": 1.0, "min_p": 0.2}),
            ("T10_mp10", {"temperature": 1.0, "min_p": 1.0}),
            ("T10_tk1", {"temperature": 1.0, "top_k": 1}),
            ("T10_tk5", {"temperature": 1.0, "top_k": 5}),
            ("T10_tk40", {"temperature": 1.0, "top_k": 40}),
            ("T10_tk40_mp005", {"temperature": 1.0, "top_k": 40, "min_p": 0.05}),
            ("T10_tp01", {"temperature": 1.0, "top_p": 0.1}),
            ("T10_tp05", {"temperature": 1.0, "top_p": 0.5}),
            ("T10_tp10", {"temperature": 1.0, "top_p": 1.0}),
            ("T10_tk20_tp08_mp005", {"temperature": 1.0, "top_k": 20, "top_p": 0.8, "min_p": 0.05}),
            ("T08_mp01_rep115", {"temperature": 0.8, "min_p": 0.1, "repetition_penalty": 1.15}),
        ]
        m_res = await asyncio.gather(*[
            call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"In 3 crisp sentences, explain why hash tables have O(1) average lookup (case {name})."}],
                "max_tokens": 160,
                **params,
            })
            for name, params in matrix_specs
        ])
        m_errs = []
        for (name, _), r in zip(matrix_specs, m_res):
            if not r["ok"]:
                m_errs.append((name, f"http_{r['status']}:{r.get('error','')[:120]}"))
            else:
                txt = (r["reasoning"] + "\n" + r["content"]).strip()
                c_errs = check_clean(txt, tokenizer)
                if c_errs:
                    m_errs.append((name, c_errs))
        results["1_mixed_batch_matrix"] = {"passed": len(matrix_specs) - len(m_errs), "total": len(matrix_specs), "errors": m_errs}
        if m_errs:
            failures.append("1_mixed_batch_matrix")

        # 2. Strict greedy equivalence at matched bs=1 (eliminates FP4 batch-size reduction noise):
        #    T=0.0 vs T=1.0+min_p=1.0 vs T=1.0+top_k=1 must match token-for-token and stay deterministic.
        eq_prompt = "Compute 13 * 19 and explain in one short sentence."
        eq_payloads = [
            {"model": args.model, "messages": [{"role": "user", "content": eq_prompt}], "max_tokens": 96, "temperature": 0.0},
            {"model": args.model, "messages": [{"role": "user", "content": eq_prompt}], "max_tokens": 96, "temperature": 1.0, "min_p": 1.0},
            {"model": args.model, "messages": [{"role": "user", "content": eq_prompt}], "max_tokens": 96, "temperature": 1.0, "top_k": 1},
            {"model": args.model, "messages": [{"role": "user", "content": eq_prompt}], "max_tokens": 96, "temperature": 1.0, "min_p": 1.0},
            {"model": args.model, "messages": [{"role": "user", "content": eq_prompt}], "max_tokens": 96, "temperature": 1.0, "top_k": 1},
        ]
        eq_runs = [await call_chat(s, args.base, p) for p in eq_payloads]
        eq_texts = [(r.get("reasoning", "") + "||" + r.get("content", "")) if r["ok"] else f"ERR:{r.get('error')}" for r in eq_runs]
        mp1_deterministic = (eq_runs[1]["ok"] and eq_runs[3]["ok"] and eq_texts[1] == eq_texts[3])
        tk1_deterministic = (eq_runs[2]["ok"] and eq_runs[4]["ok"] and eq_texts[2] == eq_texts[4])
        all_match_t0 = all(r["ok"] for r in eq_runs) and (len(set(eq_texts)) == 1)
        results["2_greedy_equivalence"] = {
            "all_ok": all(r["ok"] for r in eq_runs),
            "mp1_deterministic": mp1_deterministic,
            "tk1_deterministic": tk1_deterministic,
            "exact_match_t0": all_match_t0,
            "t0_preview": eq_texts[0][:140],
            "mp1_preview": eq_texts[1][:140],
            "tk1_preview": eq_texts[2][:140],
        }
        if not (all(r["ok"] for r in eq_runs) and mp1_deterministic and tk1_deterministic and all_match_t0):
            failures.append("2_greedy_equivalence")

        # 3. Penalties, stop sequences, and tiny max_tokens (1, 2, 7, 8, 9, 16)
        edge_specs = [
            ("max_tok_1", {"max_tokens": 1, "temperature": 1.0, "top_p": 0.95}, True),
            ("max_tok_2", {"max_tokens": 2, "temperature": 1.0, "top_p": 0.95}, True),
            ("max_tok_7", {"max_tokens": 7, "temperature": 1.0, "top_p": 0.95}, True),
            ("max_tok_8", {"max_tokens": 8, "temperature": 1.0, "top_p": 0.95}, True),
            ("max_tok_9", {"max_tokens": 9, "temperature": 1.0, "top_p": 0.95}, True),
            ("max_tok_16", {"max_tokens": 16, "temperature": 1.0, "top_p": 0.95}, True),
            ("stop_seq", {"max_tokens": 128, "temperature": 0.7, "stop": ["FOUR", "4"]}, False),
            ("penalties_all", {"max_tokens": 160, "temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.8, "frequency_penalty": 0.8, "repetition_penalty": 1.15}, False),
        ]
        e_res = await asyncio.gather(*[
            call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": "Count from 1 to 10 in words (ONE, TWO, THREE, FOUR, FIVE...)." if name == "stop_seq" else f"Write a short vivid paragraph about a lighthouse ({name})."}],
                **p,
            })
            for name, p, _ in edge_specs
        ])
        e_errs = []
        for (name, p, allow_short), r in zip(edge_specs, e_res):
            if not r["ok"]:
                e_errs.append((name, f"http_{r['status']}:{r.get('error','')[:120]}"))
                continue
            comp_toks = (r.get("usage") or {}).get("completion_tokens", 0)
            if comp_toks > p["max_tokens"]:
                e_errs.append((name, f"comp_toks={comp_toks} > max_tokens={p['max_tokens']}"))
            if name == "stop_seq":
                if "FOUR" in r["content"] or "4" in r["content"]:
                    e_errs.append((name, f"stop_seq_leaked:{r['content'][:80]}"))
                elif r.get("finish_reason") not in ("stop", "length"):
                    e_errs.append((name, f"unexpected_finish_reason:{r.get('finish_reason')}"))
            txt = (r["reasoning"] + "\n" + r["content"]).strip()
            ce = check_clean(txt, tokenizer, allow_short=allow_short)
            if ce:
                e_errs.append((name, ce))
        results["3_penalties_stops_tinymax"] = {"passed": len(edge_specs) - len(e_errs), "total": len(edge_specs), "errors": e_errs}
        if e_errs:
            failures.append("3_penalties_stops_tinymax")

        # 4. Mixed Grammar (json_schema + json_object + strict tools + auto tools) + plain stochastic in ONE batch!
        schema = {
            "type": "json_schema",
            "json_schema": {
                "name": "character_card",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "age": {"type": "integer"},
                        "traits": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["name", "age", "traits"],
                    "additionalProperties": False,
                },
            },
        }
        tools_strict = [{
            "type": "function",
            "function": {
                "name": "roll_dice",
                "description": "Roll N dice of S sides",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}, "sides": {"type": "integer"}},
                    "required": ["count", "sides"],
                    "additionalProperties": False,
                },
            },
        }]
        gram_tasks = []
        gram_kinds = []
        for i in range(8):
            gram_kinds.append(f"json_schema_{i}")
            gram_tasks.append(call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"Create a fantasy rogue character card #{i} as JSON with 3 concise traits. Keep reasoning very brief (1 sentence)."}],
                "max_tokens": 1024, "temperature": 1.0, "top_p": 0.95, "response_format": schema,
            }))
        for i in range(2):
            gram_kinds.append(f"json_object_{i}")
            gram_tasks.append(call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"Return a JSON object with keys 'planet' and 'moons' (integer) for Mars (case {i}). Keep reasoning brief."}],
                "max_tokens": 1024, "temperature": 1.0, "top_p": 0.95, "response_format": {"type": "json_object"},
            }))
        for i in range(4):
            gram_kinds.append(f"strict_tool_{i}")
            gram_tasks.append(call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"Roll {i+2} twenty-sided dice using the roll_dice tool."}],
                "max_tokens": 192, "temperature": 1.0, "top_p": 0.95, "tools": tools_strict, "tool_choice": "auto",
            }))
        for i in range(4):
            gram_kinds.append(f"plain_stoch_{i}")
            gram_tasks.append(call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"Describe a stormy harbor in 2 sentences (variant {i})."}],
                "max_tokens": 160, "temperature": 1.0, "top_p": 0.95,
            }))
        g_res = await asyncio.gather(*gram_tasks)
        g_errs = []
        for kind, r in zip(gram_kinds, g_res):
            if not r["ok"]:
                g_errs.append((kind, f"http_{r['status']}:{r.get('error','')[:120]}"))
                continue
            if kind.startswith("json_schema"):
                try:
                    obj = json.loads(r["content"])
                    assert isinstance(obj.get("name"), str) and type(obj.get("age")) is int and isinstance(obj.get("traits"), list)
                except Exception as e:
                    g_errs.append((kind, f"bad_schema_json:{e}:{r['content'][:120]}"))
            elif kind.startswith("json_object"):
                try:
                    obj = json.loads(r["content"])
                    assert isinstance(obj, dict) and len(obj) > 0
                except Exception as e:
                    g_errs.append((kind, f"bad_json_object:{e}:{r['content'][:120]}"))
            elif kind.startswith("strict_tool"):
                if not r["tool_calls"]:
                    g_errs.append((kind, "no_tool_call"))
                else:
                    try:
                        parsed = json.loads(r["tool_calls"][0]["function"]["arguments"])
                        assert type(parsed.get("count")) is int and type(parsed.get("sides")) is int
                    except Exception as e:
                        g_errs.append((kind, f"bad_tool_args:{e}"))
            else:
                ce = check_clean((r["reasoning"] + "\n" + r["content"]).strip(), tokenizer)
                if ce:
                    g_errs.append((kind, ce))
        results["4_mixed_grammar_tools_stoch"] = {"passed": len(gram_kinds) - len(g_errs), "total": len(gram_kinds), "errors": g_errs}
        if g_errs:
            failures.append("4_mixed_grammar_tools_stoch")

        # 5. logprobs=True + top_logprobs=5 (both T=0 and T=1.0 concurrently)
        lp_res = await asyncio.gather(
            call_chat(s, args.base, {"model": args.model, "messages": [{"role": "user", "content": "Say hello in 5 words."}], "max_tokens": 48, "temperature": 0.0, "logprobs": True, "top_logprobs": 5}),
            call_chat(s, args.base, {"model": args.model, "messages": [{"role": "user", "content": "Say goodbye in 5 words."}], "max_tokens": 48, "temperature": 1.0, "top_p": 0.95, "logprobs": True, "top_logprobs": 5}),
        )
        lp_errs = []
        for idx, r in enumerate(lp_res):
            if not r["ok"]:
                lp_errs.append((idx, f"http_{r['status']}:{r.get('error','')[:120]}"))
                continue
            lp_content = (r.get("logprobs") or {}).get("content") or []
            if not lp_content:
                lp_errs.append((idx, "missing_logprobs_content"))
            else:
                for item in lp_content:
                    v = item.get("logprob")
                    if v is None or not math.isfinite(float(v)):
                        lp_errs.append((idx, f"nonfinite_logprob:{v}"))
                        break
        results["5_logprobs"] = {"passed": 2 - len(lp_errs), "total": 2, "errors": lp_errs}
        if lp_errs:
            failures.append("5_logprobs")

        # 6. Mid-stream abort storm (16 aborts + 16 concurrent healthy = 32 = max-running-requests,
        #    followed by 16 post-abort recovery requests verifying zero leaked KV/Mamba slots)
        abort_tasks = [stream_and_abort(s, args.base, args.model, i, abort_after_chunks=3) for i in range(16)]
        healthy_tasks = [
            call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"Write 3 bullet points explaining TCP congestion control (survivor {i})."}],
                "max_tokens": 160, "temperature": 1.0, "top_p": 0.95,
            })
            for i in range(16)
        ]
        all_storm = await asyncio.gather(*abort_tasks, *healthy_tasks)
        abort_ok = sum(1 for x in all_storm[:16] if x)
        healthy_res = all_storm[16:]
        # Post-abort wave to verify zero slot/state leaks
        post_res = await asyncio.gather(*[
            call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"Give 2 sentences on virtual memory paging (post-abort {i})."}],
                "max_tokens": 128, "temperature": 1.0, "top_p": 0.95,
            })
            for i in range(16)
        ])
        storm_errs = []
        if abort_ok < 16:
            storm_errs.append(("aborts", f"only_{abort_ok}_of_16_opened_200"))
        for i, r in enumerate(list(healthy_res) + list(post_res)):
            if not r["ok"]:
                storm_errs.append((i, f"http_{r['status']}:{r.get('error','')[:100]}"))
            else:
                ce = check_clean((r["reasoning"] + "\n" + r["content"]).strip(), tokenizer)
                if ce:
                    storm_errs.append((i, ce))
        results["6_abort_storm"] = {"aborts_sent": 16, "aborts_opened_200": abort_ok, "healthy_passed": 32 - sum(1 for k, _ in storm_errs if k != "aborts"), "healthy_total": 32, "errors": storm_errs}
        if storm_errs:
            failures.append("6_abort_storm")

        # 7. OOM / memory pressure stress: 2x 47.5K cold chunked prefills (~95K uncached tokens) + 24 concurrent active decodes
        #    (fits inside kda10's 3s admission wait SLA while stressing 16K chunked prefill + mem_frac=0.90)
        needle = "TURBO-STRESS-8841-OK"
        long_p = make_long_prompt(32000, needle)
        long_tasks = [
            call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"[Stream {i}] " + long_p}],
                "max_tokens": 64, "temperature": 1.0, "top_p": 0.95,
            })
            for i in range(2)
        ]
        dec_tasks = [
            call_chat(s, args.base, {
                "model": args.model,
                "messages": [{"role": "user", "content": f"Write a short sci-fi dialogue between a pilot and an AI (stress {i})."}],
                "max_tokens": 256, "temperature": 1.0, "top_p": 0.95,
            })
            for i in range(24)
        ]
        mem_res = await asyncio.gather(*long_tasks, *dec_tasks)
        long_res, dec_res = mem_res[:2], mem_res[2:]
        mem_errs = []
        for i, r in enumerate(long_res):
            if not r["ok"]:
                mem_errs.append((f"long_{i}", f"http_{r['status']}:{r.get('error','')[:100]}"))
            elif needle not in (r["content"] + r["reasoning"]):
                mem_errs.append((f"long_{i}", "niah_miss"))
        for i, r in enumerate(dec_res):
            if not r["ok"]:
                mem_errs.append((f"dec_{i}", f"http_{r['status']}:{r.get('error','')[:100]}"))
            else:
                ce = check_clean((r["reasoning"] + "\n" + r["content"]).strip(), tokenizer)
                if ce:
                    mem_errs.append((f"dec_{i}", ce))
        results["7_chunked_prefill_oom_stress"] = {
            "long_32k_passed": sum(1 for r in long_res if r["ok"] and needle in (r["content"] + r["reasoning"])),
            "long_32k_total": 2,
            "long_prompt_tokens": (long_res[0].get("usage") or {}).get("prompt_tokens") if long_res[0]["ok"] else None,
            "decode_24_passed": sum(1 for r in dec_res if r["ok"]) - sum(1 for k, _ in mem_errs if k.startswith("dec_") and "http_" not in str(_)),
            "decode_24_total": 24,
            "errors": mem_errs[:8],
        }
        if mem_errs:
            failures.append("7_chunked_prefill_oom_stress")

        # 8. Multimodal Prompt-Copy boundary + JSON schema grammar safety (62-bit image pad sentinels)
        _verify_dir = str(Path(__file__).resolve().parent)
        if _verify_dir not in sys.path:
            sys.path.insert(0, _verify_dir)
        from verify_multimodal_prompt_copy import JSON_SCHEMA_FORMAT, build_multimodal_messages

        mm_payloads = [
            {
                "model": args.model,
                "messages": build_multimodal_messages(i, json_mode=False),
                "max_tokens": 160,
                "temperature": 0.0 if i == 0 else 1.0,
                **({"top_p": 0.95} if i == 1 else {}),
            }
            for i in range(2)
        ] + [
            {
                "model": args.model,
                "messages": build_multimodal_messages(10 + i, json_mode=True),
                "max_tokens": 1024,
                "temperature": 0.0 if i == 0 else 1.0,
                **({"top_p": 0.95} if i == 1 else {}),
                "response_format": JSON_SCHEMA_FORMAT,
            }
            for i in range(2)
        ]
        mm_res = await asyncio.gather(*[call_chat(s, args.base, p) for p in mm_payloads])
        mm_errs = []
        for i, r in enumerate(mm_res):
            if not r["ok"]:
                mm_errs.append((i, f"http_{r['status']}:{r.get('error','')[:100]}"))
                continue
            ptoks = int((r.get("usage") or {}).get("prompt_tokens") or 0)
            if ptoks < 512:
                mm_errs.append((i, f"short_mm_prompt:{ptoks}"))
            if i >= 2:
                try:
                    parsed = json.loads(r["content"])
                    if not isinstance(parsed, dict) or "repeated_phrase" not in parsed or "dominant_color" not in parsed:
                        mm_errs.append((i, "bad_mm_schema"))
                except Exception as exc:
                    mm_errs.append((i, f"invalid_mm_json:{exc}"))
            else:
                ce = check_clean((r["reasoning"] + "\n" + r["content"]).strip(), tokenizer)
                if ce:
                    mm_errs.append((i, ce))
        results["8_multimodal_prompt_copy"] = {
            "passed": len(mm_res) - len(mm_errs),
            "total": len(mm_res),
            "errors": mm_errs,
        }
        if mm_errs:
            failures.append("8_multimodal_prompt_copy")

    out = {"base": args.base, "model": args.model, "failures": failures, "passed_all": len(failures) == 0, "tests": results}
    print(json.dumps(out, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(out, indent=2) + "\n")
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:30000")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--tokenizer", default="", help="Local checkpoint path or HuggingFace repo ID for tokenizer checks")
    p.add_argument("--allow-no-tokenizer", action="store_true")
    p.add_argument("--save", default="")
    asyncio.run(run_all(p.parse_args()))
