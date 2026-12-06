#!/usr/bin/env python3
"""Comprehensive T=1.0 (AgentX production sampling) quality, tokenizer, tool-calling,
math accuracy, code syntax, long-context NIAH, and c=13 speed grader.

Used to rigorously gate the production `glm53fu-ring:v13` configuration at the exact
AgentX sampling regime (temperature=1.0, top_p=0.95).
"""

import argparse
import ast
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import aiohttp

MATH_CHECKS = [
    ("mul_17_23", "What is 17 * 23? Show the exact integer answer.", [["391"]]),
    ("roundtrip_speed", "A train travels 180 km at 60 km/h and returns along the same route at 90 km/h. What is its average speed in km/h for the round trip?", [["72"]]),
    ("fizzbuzz_sum", "Compute the sum of all integers from 1 to 1000 that are divisible by 3 or 5. Show the exact integer result.", [["234168", "234,168"]]),
    ("cubic_roots", "Find all real solutions to x^3 - 6x^2 + 11x - 6 = 0.", [["1"], ["2"], ["3"]]),
    ("widgets", "If 5 machines take 5 minutes to make 5 widgets, how many minutes would 100 machines take to make 100 widgets?", [["5"]]),
    ("primes_10th", "What is the 10th prime number? Reply with the number and brief verification.", [["29"]]),
    ("pow2_12", "What is 2^12? Answer with the exact integer.", [["4096", "4,096"]]),
    ("hex_ff", "Convert hexadecimal 0x2A to decimal.", [["42"]]),
]

CODE_PROMPTS = [
    ("dijkstra", "Write a concise, self-contained Python function `dijkstra(graph, start)` inside a ```python code block. Keep reasoning brief."),
    ("lru_cache", "Write a concise, self-contained Python class `LRUCache` with `get` and `put` methods inside a ```python code block. Keep reasoning brief."),
    ("mergesort", "Write a concise, self-contained Python function `merge_sort(arr)` inside a ```python code block. Keep reasoning brief."),
    ("bsearch", "Write a concise, self-contained Python function `binary_search(arr, target)` inside a ```python code block. Keep reasoning brief."),
]

FORBIDDEN_SUBSTRINGS = ["<|MASK|>", "<|mask|>", "\ufffd\ufffd", "<|endoftext|>"]


def check_text_clean(text: str, tokenizer=None) -> list[str]:
    errs = []
    if not text or not text.strip():
        return ["empty_output"]
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in text:
            errs.append(f"forbidden:{bad}")
    if re.search(r"([^\s\-=_#*`])\1{18,}", text):
        errs.append("char_repeat_loop")
    if re.search(r"(.{4,24}?)\1{9,}", text):
        errs.append("ngram_repeat_loop")
    if tokenizer is not None:
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
            if any(tid == 154821 or tid >= 154856 for tid in ids):
                errs.append("forbidden_token_id_in_roundtrip")
            dec = tokenizer.decode(ids, skip_special_tokens=False)
            if "\ufffd\ufffd" in dec:
                errs.append("utf8_decode_replacement")
        except Exception as e:
            errs.append(f"tokenizer_err:{e}")
    return errs


def extract_python_code(text: str) -> str | None:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return m.group(1).strip() if m else None


def make_long_niah_prompt(target_tokens: int, needle: str, depth_frac: float = 0.45) -> str:
    chunk = (
        "2026-11-28T04:12:00Z INFO scheduler.py: batch_size=32 active_kv=4128910 prefix_hit=0.942\n"
        "def process_shard(shard_id: int, offset: int, limit: int) -> dict:\n"
        "    return {'shard': shard_id, 'offset': offset, 'limit': limit, 'checksum': (shard_id * 31 + offset) % 997}\n\n"
    )
    n_chunks = max(10, target_tokens // 55)
    pos = int(n_chunks * depth_frac)
    parts = []
    for i in range(n_chunks):
        if i == pos:
            parts.append(f"\nCRITICAL_SECRET_RECORD: The deployment verification passcode is {needle}.\n\n")
        parts.append(chunk.replace("shard_id", f"shard_{i}"))
    parts.append("\nQuestion: What is the exact deployment verification passcode from CRITICAL_SECRET_RECORD? Reply with the passcode only.")
    return "".join(parts)


async def fetch_metrics(session: aiohttp.ClientSession, base: str) -> dict[str, float]:
    out = {}
    async with session.get(f"{base}/metrics") as r:
        txt = await r.text()
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.rsplit(" ", 1)
        if len(p) == 2:
            try:
                out[p[0]] = float(p[1])
            except ValueError:
                pass
    return out


async def call_chat(session, base, model, messages, *, max_tokens=256, temperature=1.0, top_p=0.95, tools=None, tool_choice=None):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
    }
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    t0 = time.perf_counter()
    async with session.post(f"{base}/v1/chat/completions", json=payload) as resp:
        dt = time.perf_counter() - t0
        body = await resp.text()
        if resp.status != 200:
            return {"ok": False, "status": resp.status, "error": body[:300], "elapsed_s": dt}
        obj = json.loads(body)
        msg = obj["choices"][0]["message"]
        return {
            "ok": True,
            "elapsed_s": dt,
            "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "usage": obj.get("usage") or {},
        }


async def run(args):
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    elif not args.allow_no_tokenizer:
        print("ERROR: pass --tokenizer <model-dir-or-hf-id> (or --allow-no-tokenizer to skip)", file=sys.stderr)
        sys.exit(2)

    timeout = aiohttp.ClientTimeout(total=300)
    report = {"base": args.base, "temperature": args.temperature, "top_p": args.top_p, "tokenizer_loaded": tokenizer is not None}

    async with aiohttp.ClientSession(timeout=timeout) as s:
        # 1. Math & Logic accuracy at T=1.0, top_p=0.95
        math_res = await asyncio.gather(*[
            call_chat(s, args.base, args.model, [{"role": "user", "content": q}], max_tokens=1536, temperature=args.temperature, top_p=args.top_p)
            for _, q, _ in MATH_CHECKS
        ])
        math_pass = 0
        math_tok_errs = []
        math_fails = []
        for (name, _, expected), r in zip(MATH_CHECKS, math_res):
            txt = (r.get("reasoning", "") + "\n" + r.get("content", "")).strip()
            terrs = check_text_clean(txt, tokenizer) if r["ok"] else [f"http_{r['status']}"]
            if terrs:
                math_tok_errs.append((name, terrs))
            ans_txt = r.get("content", "") or txt
            if r["ok"] and all(any(re.search(rf"(?<!\d){re.escape(alt)}(?!\d)", ans_txt) for alt in group) for group in expected):
                math_pass += 1
            else:
                math_fails.append((name, ans_txt[:160]))
        report["math_T1"] = {"passed": math_pass, "total": len(MATH_CHECKS), "tokenizer_errs": math_tok_errs, "fails": math_fails}

        # 2. Code syntax validity (ast.parse) + tokenizer check at T=1.0, top_p=0.95
        code_res = await asyncio.gather(*[
            call_chat(s, args.base, args.model, [{"role": "user", "content": q}], max_tokens=2048, temperature=args.temperature, top_p=args.top_p)
            for _, q in CODE_PROMPTS
        ])
        code_pass = 0
        code_errs = []
        for (name, _), r in zip(CODE_PROMPTS, code_res):
            txt = (r.get("reasoning", "") + "\n" + r.get("content", "")).strip()
            terrs = check_text_clean(txt, tokenizer) if r["ok"] else [f"http_{r['status']}"]
            src = extract_python_code(r.get("content", "")) if r["ok"] else None
            if not terrs and src:
                try:
                    ast.parse(src)
                    code_pass += 1
                except SyntaxError as se:
                    code_errs.append((name, f"syntax:{se}"))
            else:
                code_errs.append((name, terrs or "no_code_block"))
        report["code_ast_T1"] = {"passed": code_pass, "total": len(CODE_PROMPTS), "errors": code_errs}

        # 3. 43K NIAH at T=1.0, top_p=0.95
        needle = "QUASAR-9184-B300"
        long_prompt = make_long_niah_prompt(24000, needle, depth_frac=0.45)
        r_niah = await call_chat(s, args.base, args.model, [{"role": "user", "content": long_prompt}], max_tokens=128, temperature=args.temperature, top_p=args.top_p)
        niah_txt = (r_niah.get("reasoning", "") + "\n" + r_niah.get("content", "")).strip()
        report["niah_43k_T1"] = {
            "ok": r_niah["ok"],
            "prompt_tokens": (r_niah.get("usage") or {}).get("prompt_tokens"),
            "pass": bool(r_niah["ok"] and needle in niah_txt),
            "tokenizer_errs": check_text_clean(niah_txt, tokenizer) if r_niah["ok"] else ["http_err"],
        }

        # 4. Structured Tool-Calling (24/24 across odd batches 1, 3, 7, 13) at T=1.0, top_p=0.95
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
        tool_ok, tool_tot, tool_errs = 0, 0, []
        for bsz in (1, 3, 7, 13):
            res_b = await asyncio.gather(*[
                call_chat(
                    s, args.base, args.model,
                    [{"role": "user", "content": f"Check the weather in London (req {j}) in celsius using the tool."}],
                    max_tokens=256, temperature=args.temperature, top_p=args.top_p, tools=tools, tool_choice="auto",
                )
                for j in range(bsz)
            ])
            for j, r in enumerate(res_b):
                tool_tot += 1
                if r["ok"] and r["tool_calls"]:
                    try:
                        parsed = json.loads(r["tool_calls"][0]["function"]["arguments"])
                        if "city" in parsed:
                            tool_ok += 1
                            continue
                    except Exception as e:
                        tool_errs.append(f"bs={bsz}[{j}]:{e}")
                        continue
                tool_errs.append(f"bs={bsz}[{j}]:ok={r['ok']},tc={len(r.get('tool_calls',[]))}")
        report["tools_T1"] = {"passed": tool_ok, "total": tool_tot, "errors": tool_errs[:5]}

        # 5. c=13 T=1.0 real coding decode speed + tau + tokenizer check
        prompts13 = [
            f"Implement a production-grade Python async rate limiter using a token bucket with unit tests (variant {i})."
            for i in range(13)
        ]
        m0 = await fetch_metrics(s, args.base)
        t0 = time.perf_counter()
        res13 = await asyncio.gather(*[
            call_chat(s, args.base, args.model, [{"role": "user", "content": p}], max_tokens=320, temperature=args.temperature, top_p=args.top_p)
            for p in prompts13
        ])
        dt = time.perf_counter() - t0
        m1 = await fetch_metrics(s, args.base)
        vc = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "spec_verify_calls_total" in k)
        dec = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "realtime_tokens_total" in k and 'mode="decode"' in k)
        cg = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "cuda_graph_passes_total" in k and 'mode="decode_cuda_graph"' in k)
        eg = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "cuda_graph_passes_total" in k and 'mode="decode_none"' in k)
        comp = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in res13 if r["ok"])
        tok_errs13 = [check_text_clean((r.get("reasoning", "") + "\n" + r.get("content", "")).strip(), tokenizer) for r in res13 if r["ok"]]
        tok_errs13 = [e for e in tok_errs13 if e]
        report["c13_T1_speed"] = {
            "ok_count": sum(1 for r in res13 if r["ok"]),
            "comp_tokens": comp,
            "elapsed_s": round(dt, 2),
            "agg_tok_s": round(comp / dt, 1),
            "per_user_u_s": round(comp / dt / 13, 1),
            "tau": round(dec / vc, 3) if vc else 0.0,
            "steps_cg": int(cg),
            "steps_eager": int(eg),
            "ms_per_step": round(dt * 1000 / max(1, cg + eg), 2),
            "tokenizer_errs": tok_errs13[:3],
            "sample_preview": (res13[0].get("content") or res13[0].get("reasoning") or "")[:240],
        }

    print(json.dumps(report, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, indent=2) + "\n")

    failed = (
        report["math_T1"]["passed"] < report["math_T1"]["total"] - 1
        or bool(report["math_T1"]["tokenizer_errs"])
        or report["code_ast_T1"]["passed"] < report["code_ast_T1"]["total"]
        or not report["niah_43k_T1"]["pass"]
        or bool(report["niah_43k_T1"]["tokenizer_errs"])
        or report["tools_T1"]["passed"] < report["tools_T1"]["total"]
        or report["c13_T1_speed"]["ok_count"] < len(prompts13)
        or bool(report["c13_T1_speed"]["tokenizer_errs"])
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:30000")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--tokenizer", default="", help="Local checkpoint path or HuggingFace repo ID for tokenizer checks")
    p.add_argument("--allow-no-tokenizer", action="store_true")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--save", default="")
    asyncio.run(run(p.parse_args()))
