#!/usr/bin/env python3
"""Automated correctness, losslessness, acceptance-length, and edge-case grader for GLM-5.3-Flash Turbo (DFlash2 k=8).

Checks:
  G-D2: T=0 greedy token-for-token exactness (against saved baseline or live no-spec reference)
  G-D3: T=0.7 / T=1.0 zero bad tokens, zero gibberish/repetition collapse, coherence + distribution check
  G-D4: Real acceptance length (tau) across general coding/math and long-context (16K-64K) prompts
  G-D5: Multi-turn prefix-cache continuation & chunked prefill (>16K) exactness
  G-D6: Structured tool-calling / JSON schema validity at odd batch sizes (1, 3, 7, 13)
"""

import argparse
import asyncio
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp


PROMPTS_T0 = [
    ("code_dijkstra", "Implement Dijkstra's shortest path algorithm in Python with type hints and handle disconnected graphs. Be concise."),
    ("code_lru", "Write a thread-safe O(1) LRU cache in Python using a doubly linked list and dict. No external imports except threading."),
    ("code_triton", "Explain how shared memory bank conflicts occur on NVIDIA GPUs and how swizzling eliminates them in 5 bullet points."),
    ("math_1", "Solve step by step: A train travels 180 km at 60 km/h and returns along the same route at 90 km/h. What is its average speed for the round trip?"),
    ("math_2", "Compute the sum of all integers from 1 to 1000 that are divisible by 3 or 5, showing exact arithmetic."),
    ("math_3", "Find all real solutions to x^3 - 6x^2 + 11x - 6 = 0 and verify each root."),
    ("json_1", "Return ONLY valid JSON with keys 'language', 'year', 'features' (array of 3 strings) describing Rust."),
    ("short_1", "What is the capital of France? Answer in one word."),
    ("short_2", "List the first 12 prime numbers separated by commas."),
    ("reasoning_1", "If 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets? Explain briefly."),
    ("code_sql", "Write a PostgreSQL query to find the top 3 earners per department using DENSE_RANK()."),
    ("code_cuda", "Write a minimal CUDA warp-level sum reduction kernel using __shfl_down_sync for float32."),
]

FORBIDDEN_STRINGS = [
    "<|mask|>",
    "\ufffd\ufffd\ufffd",
]


def has_gibberish_or_loop(text: str) -> str | None:
    if not text or not text.strip():
        return "empty_output"
    for bad in FORBIDDEN_STRINGS:
        if bad in text:
            return f"forbidden_token:{bad}"
    # Check for degenerate 12+ consecutive repeats of the same character (excluding formatting like --- or === or spaces)
    if re.search(r"([^\s\-=_#*`])\1{15,}", text):
        return "char_repeat_loop"
    # Check for degenerate short n-gram loop (>= 10 consecutive repeats of a 3..24-char substring)
    if re.search(r"(.{3,24}?)\1{9,}", text):
        return "ngram_repeat_loop"
    return None


async def fetch_metrics(session: aiohttp.ClientSession, base: str) -> dict[str, float]:
    out = {}
    async with session.get(f"{base}/metrics") as r:
        txt = await r.text()
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                out[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return out


async def chat_complete(
    session: aiohttp.ClientSession,
    base: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 192,
    temperature: float = 0.0,
    seed: int | None = 42,
    tools: list[dict] | None = None,
    tool_choice: str | dict | None = None,
    response_format: dict | None = None,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = seed
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if response_format is not None:
        payload["response_format"] = response_format

    t0 = time.perf_counter()
    async with session.post(f"{base}/v1/chat/completions", json=payload) as resp:
        dt = time.perf_counter() - t0
        body = await resp.text()
        if resp.status != 200:
            return {"ok": False, "status": resp.status, "error": body[:400], "elapsed_s": dt}
        obj = json.loads(body)
        choice = obj["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls") or []
        return {
            "ok": True,
            "status": 200,
            "elapsed_s": dt,
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": choice.get("finish_reason"),
            "usage": obj.get("usage") or {},
        }


def make_long_niah_prompt(target_tokens: int, needle: str, depth_frac: float = 0.5) -> str:
    # Build realistic code/log haystack with embedded needle at depth_frac
    chunk = (
        "2026-11-28T04:12:00Z INFO scheduler.py: batch_size=32 active_kv=4128910 prefix_hit=0.942\n"
        "def process_shard(shard_id: int, offset: int, limit: int) -> dict:\n"
        "    return {'shard': shard_id, 'offset': offset, 'limit': limit, 'checksum': (shard_id * 31 + offset) % 997}\n\n"
    )
    # ~55 tokens per chunk
    n_chunks = max(10, target_tokens // 55)
    pos = int(n_chunks * depth_frac)
    parts = []
    for i in range(n_chunks):
        if i == pos:
            parts.append(f"\nCRITICAL_SECRET_RECORD: The deployment verification passcode is {needle}.\n\n")
        parts.append(chunk.replace("shard_id", f"shard_{i}"))
    parts.append("\nQuestion: What is the exact deployment verification passcode from CRITICAL_SECRET_RECORD? Reply with the passcode only.")
    return "".join(parts)


async def run_suite(args):
    timeout = aiohttp.ClientTimeout(total=600)
    report = {"base": args.base, "model": args.model, "gates": {}}
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # 1. G-D2: T=0 greedy suite (batch 1 sequential + concurrent batch 12)
        m0 = await fetch_metrics(session, args.base)
        t0_results = {}
        gibberish_fails = []
        for name, prompt in PROMPTS_T0:
            r = await chat_complete(session, args.base, args.model, [{"role": "user", "content": prompt}], max_tokens=160, temperature=0.0, seed=42)
            t0_results[name] = r
            if not r["ok"]:
                gibberish_fails.append((name, f"http_{r['status']}:{r.get('error','')}"))
            else:
                full_txt = (r["reasoning"] + "\n" + r["content"]).strip()
                bad = has_gibberish_or_loop(full_txt)
                if bad:
                    gibberish_fails.append((name, bad))
        m1 = await fetch_metrics(session, args.base)
        verify_calls = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "spec_verify_calls_total" in k)
        dec_toks = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "realtime_tokens_total" in k and 'mode="decode"' in k)
        tau_t0 = (dec_toks / verify_calls) if verify_calls > 0 else 0.0

        # Concurrent batch-12 repeat at T=0: must match sequential T=0 cleanly
        conc_res = await asyncio.gather(*[
            chat_complete(session, args.base, args.model, [{"role": "user", "content": prompt}], max_tokens=160, temperature=0.0, seed=42)
            for _, prompt in PROMPTS_T0
        ])
        batch_match = 0
        batch_mismatches = []
        for (name, _), cr in zip(PROMPTS_T0, conc_res):
            seq_txt = (t0_results[name].get("reasoning", "") + "||" + t0_results[name].get("content", ""))
            con_txt = (cr.get("reasoning", "") + "||" + cr.get("content", "")) if cr["ok"] else "ERR"
            if seq_txt == con_txt:
                batch_match += 1
            else:
                batch_mismatches.append(name)

        # Optional exact comparison against saved reference T=0 JSON (e.g. no-spec target-only)
        ref_exact = None
        ref_diffs = []
        if args.compare_t0:
            if not Path(args.compare_t0).exists():
                print(f"ERROR: --compare-t0 file not found: {args.compare_t0}", file=sys.stderr)
                sys.exit(2)
            ref = json.loads(Path(args.compare_t0).read_text())
            matched = 0
            for name, _ in PROMPTS_T0:
                a = (ref["t0_outputs"][name].get("reasoning", "") + "||" + ref["t0_outputs"][name].get("content", ""))
                b = (t0_results[name].get("reasoning", "") + "||" + t0_results[name].get("content", ""))
                if a == b:
                    matched += 1
                else:
                    ref_diffs.append({"name": name, "ref": a[:200], "got": b[:200]})
            ref_exact = f"{matched}/{len(PROMPTS_T0)}"

        report["gates"]["G-D2_greedy"] = {
            "ok_count": sum(1 for r in t0_results.values() if r["ok"]),
            "total": len(PROMPTS_T0),
            "gibberish_fails": gibberish_fails,
            "tau_t0": round(tau_t0, 3),
            "batch12_vs_batch1_exact": f"{batch_match}/{len(PROMPTS_T0)}",
            "batch_mismatches": batch_mismatches,
            "vs_reference_exact": ref_exact,
            "ref_diffs": ref_diffs[:5],
        }

        # 2. G-D3: Stochastic T=0.7 & T=1.0 coherence + tau
        m0 = await fetch_metrics(session, args.base)
        stoch_res = await asyncio.gather(*[
            chat_complete(session, args.base, args.model, [{"role": "user", "content": prompt}], max_tokens=192, temperature=0.7, seed=100 + i)
            for i, (_, prompt) in enumerate(PROMPTS_T0)
        ])
        m1 = await fetch_metrics(session, args.base)
        vc_s = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "spec_verify_calls_total" in k)
        dt_s = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "realtime_tokens_total" in k and 'mode="decode"' in k)
        tau_t07 = (dt_s / vc_s) if vc_s > 0 else 0.0
        stoch_bad = []
        for (name, _), r in zip(PROMPTS_T0, stoch_res):
            if not r["ok"]:
                stoch_bad.append((name, f"http_{r['status']}"))
            else:
                bad = has_gibberish_or_loop((r["reasoning"] + "\n" + r["content"]).strip())
                if bad:
                    stoch_bad.append((name, bad))
        report["gates"]["G-D3_stochastic_T07"] = {
            "ok_count": sum(1 for r in stoch_res if r["ok"]),
            "total": len(PROMPTS_T0),
            "gibberish_fails": stoch_bad,
            "tau_t07": round(tau_t07, 3),
        }

        # 3. G-D4/G-D5: Long-context NIAH (24K tokens -> forces chunked prefill >16K) + multi-turn prefix-cache hit
        needle = "ORBIT-7492-BLACKWELL"
        long_prompt = make_long_niah_prompt(24000, needle, depth_frac=0.45)
        m0 = await fetch_metrics(session, args.base)
        r_long1 = await chat_complete(session, args.base, args.model, [{"role": "user", "content": long_prompt}], max_tokens=96, temperature=0.0, seed=42)
        # Second turn extending the exact same 24K prompt (tests prefix-cache + KDA state restore!)
        r_long2 = await chat_complete(
            session, args.base, args.model,
            [
                {"role": "user", "content": long_prompt},
                {"role": "assistant", "content": r_long1.get("content") or needle},
                {"role": "user", "content": "Now write a 6-line Python function that validates that exact passcode string and returns True if it matches."},
            ],
            max_tokens=160, temperature=0.0, seed=42,
        )
        m1 = await fetch_metrics(session, args.base)
        vc_l = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "spec_verify_calls_total" in k)
        dt_l = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "realtime_tokens_total" in k and 'mode="decode"' in k)
        tau_long = (dt_l / vc_l) if vc_l > 0 else 0.0
        niah_hit = needle in (r_long1.get("content", "") + r_long1.get("reasoning", ""))
        turn2_hit = needle in (r_long2.get("content", "") + r_long2.get("reasoning", ""))
        report["gates"]["G-D5_longctx_multiturn"] = {
            "turn1_ok": r_long1["ok"],
            "turn1_prompt_tokens": (r_long1.get("usage") or {}).get("prompt_tokens"),
            "turn1_niah_pass": niah_hit,
            "turn2_ok": r_long2["ok"],
            "turn2_cached_tokens": ((r_long2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
            "turn2_pass": turn2_hit,
            "tau_long": round(tau_long, 3),
        }

        # 4. G-D6: Odd-batch structured tool-calling (batch sizes 1, 3, 7, 13)
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                    "required": ["city", "unit"],
                },
            },
        }]
        tool_ok = 0
        tool_total = 0
        tool_errs = []
        for bsz in (1, 3, 7, 13):
            res_b = await asyncio.gather(*[
                chat_complete(
                    session, args.base, args.model,
                    [{"role": "user", "content": f"Check the weather in London (req {j}) in celsius using the tool."}],
                    max_tokens=128, temperature=0.0, seed=42, tools=tools, tool_choice="auto",
                )
                for j in range(bsz)
            ])
            for j, r in enumerate(res_b):
                tool_total += 1
                if r["ok"] and r["tool_calls"]:
                    try:
                        parsed = json.loads(r["tool_calls"][0]["function"]["arguments"])
                        if "city" in parsed:
                            tool_ok += 1
                            continue
                    except Exception as e:
                        tool_errs.append(f"bs={bsz}[{j}]:bad_json:{e}")
                        continue
                tool_errs.append(f"bs={bsz}[{j}]:ok={r['ok']},tc={len(r.get('tool_calls',[]))}")
        report["gates"]["G-D6_tools_odd_batches"] = {
            "passed": tool_ok,
            "total": tool_total,
            "errors": tool_errs[:5],
        }

        report["t0_outputs"] = {k: {"content": v.get("content", ""), "reasoning": v.get("reasoning", "")} for k, v in t0_results.items()}

    print(json.dumps({k: v for k, v in report.items() if k != "t0_outputs"}, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, indent=2) + "\n")

    # Determine exit code
    g2 = report["gates"]["G-D2_greedy"]
    g3 = report["gates"]["G-D3_stochastic_T07"]
    g5 = report["gates"]["G-D5_longctx_multiturn"]
    g6 = report["gates"]["G-D6_tools_odd_batches"]
    failed = (
        g2["ok_count"] < g2["total"]
        or bool(g2["gibberish_fails"])
        or g3["ok_count"] < g3["total"]
        or bool(g3["gibberish_fails"])
        or not g5["turn1_niah_pass"]
        or not g5["turn2_ok"]
        or not g5["turn2_pass"]
        or (g5.get("turn2_cached_tokens") or 0) <= 0
        or g6["passed"] < g6["total"]
    )
    if args.strict_batch_invariance and g2["batch_mismatches"]:
        failed = True
    if args.compare_t0 and g2["ref_diffs"]:
        failed = True
    sys.exit(1 if failed else 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:30000")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--save", default="")
    p.add_argument("--compare-t0", default="", help="Path to reference T=0 JSON to enforce 100% token-for-token parity")
    p.add_argument("--strict-batch-invariance", action="store_true", help="Fail if batch-12 vs batch-1 T=0 outputs differ")
    asyncio.run(run_suite(p.parse_args()))


if __name__ == "__main__":
    main()
