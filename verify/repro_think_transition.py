#!/usr/bin/env python3
"""Targeted 16K <think> -> </think> transition & reasoning-end anti-loop reproducer.

Tests raw default API requests (ZERO temperature/top_p/min_p overrides) on USER_SWORD_PROMPT
and USER_DARK_PROMPTS at max_tokens=16384 so default-thinking traces actually reach the
<think> -> </think> boundary and finish the story.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp

from verify_anti_loop_omega import (
    USER_DARK_PROMPTS,
    USER_SWORD_PROMPT,
    analyze_text,
    call_chat,
    fetch_metrics,
)


def detect_think_transition_loop(reasoning: str, content: str, finish_reason: str | None) -> list[str]:
    """Detect end-of-reasoning hesitation / transition loops (e.g. 'Let me write it now. ---')."""
    flags: list[str] = []
    if not reasoning:
        return flags

    # 1. Repeated divider blocks ("---" appearing >= 4 times in tail 4000 chars with short segments)
    tail = reasoning[-4000:]
    div_parts = re.split(r"\n\s*---+\s*\n", tail)
    if len(div_parts) >= 5:
        short_parts = [p.strip() for p in div_parts[1:] if len(p.strip()) < 260]
        if len(short_parts) >= 4:
            flags.append(f"divider_hesitation_loop:{len(short_parts)}_blocks")

    # 2. Repeated "write it / write the story / writing it now / final version" meta-transition phrases
    meta_hits = re.findall(
        r"\b(?:let me write|i(?:'ll| will) write|writing (?:it|the story)|ready to write|begin writing|start writing|write the (?:full |final )?(?:story|version|response)|let's write)\b",
        tail,
        re.I,
    )
    if len(meta_hits) >= 6:
        flags.append(f"meta_write_loop:{len(meta_hits)}_hits")

    # 3. Repeated line-level refrain in tail (any normalized >=12-char line repeated >= 3x)
    lines = [re.sub(r"\s+", " ", ln.strip().lower()) for ln in tail.splitlines()]
    lines = [ln for ln in lines if len(ln) >= 12 and re.search(r"[a-z]{3,}", ln)]
    if lines:
        top_ln, top_cnt = Counter(lines).most_common(1)[0]
        if top_cnt >= 3:
            flags.append(f"line_refrain_{top_cnt}x:{top_ln[:50]!r}")

    # 4. Stuck in <think> until max_tokens with zero/tiny content
    if finish_reason == "length" and len(content.strip()) < 100 and len(reasoning) > 10000:
        flags.append("exhausted_max_tokens_inside_think")

    return flags


async def main_async(args: argparse.Namespace) -> int:
    timeout = aiohttp.ClientTimeout(total=1200)
    specs: list[tuple[str, list[dict[str, Any]]]] = []
    for i in range(args.sword_draws):
        specs.append((f"sword_default_{i}", [{"role": "user", "content": USER_SWORD_PROMPT}]))
    for idx, dp in enumerate(USER_DARK_PROMPTS):
        for i in range(args.dark_draws):
            specs.append((f"dark{idx}_default_{i}", [{"role": "user", "content": dp}]))

    async with aiohttp.ClientSession(timeout=timeout) as session:
        m0 = await fetch_metrics(session, args.base)
        t0 = time.perf_counter()
        raw = await asyncio.gather(*[
            call_chat(session, args.base, args.model, msgs, max_tokens=args.max_tokens, extra_params={})
            for _, msgs in specs
        ])
        dt = time.perf_counter() - t0
        m1 = await fetch_metrics(session, args.base)

    vc = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "spec_verify_calls_total" in k)
    dec = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "realtime_tokens_total" in k and 'mode="decode"' in k)
    tau = (dec / vc) if vc > 0 else 0.0

    rows = []
    trans_loop_cnt = 0
    hard_loop_cnt = 0
    spiral_cnt = 0
    stuck_think_cnt = 0
    completed_story_cnt = 0
    total_comp_toks = 0

    for (tag, _), r in zip(specs, raw):
        if not r["ok"]:
            rows.append({"tag": tag, "ok": False, "error": r.get("error", "")[:200]})
            continue
        comp_toks = (r.get("usage") or {}).get("completion_tokens", 0)
        total_comp_toks += comp_toks
        ca = analyze_text(r["content"], mode="prose")
        ra = analyze_text(r["reasoning"], mode="reasoning")
        tflags = detect_think_transition_loop(r["reasoning"], r["content"], r.get("finish_reason"))
        stuck = r.get("finish_reason") == "length" and ca["words"] < 50
        completed = ca["words"] >= 200 and not tflags and not ca["hard_loop"] and not ra["hard_loop"]
        if tflags:
            trans_loop_cnt += 1
        if ca["hard_loop"] or ra["hard_loop"]:
            hard_loop_cnt += 1
        if ca["clause_spiral"] or ra["clause_spiral"]:
            spiral_cnt += 1
        if stuck:
            stuck_think_cnt += 1
        if completed:
            completed_story_cnt += 1
        rows.append({
            "tag": tag,
            "ok": True,
            "elapsed_s": r["elapsed_s"],
            "finish_reason": r.get("finish_reason"),
            "comp_tokens": comp_toks,
            "reason_words": ra["words"],
            "content_words": ca["words"],
            "trans_flags": tflags,
            "r_hard": ra["hard_flags"],
            "r_spiral": ra["spiral_flags"],
            "c_hard": ca["hard_flags"],
            "c_spiral": ca["spiral_flags"],
            "r_tail": r["reasoning"][-600:] if (tflags or ra["hard_flags"] or stuck) else "",
        })

    ok_n = sum(1 for x in rows if x.get("ok"))
    summary = {
        "label": args.label,
        "max_tokens": args.max_tokens,
        "ok": ok_n,
        "total": len(specs),
        "elapsed_s": round(dt, 2),
        "comp_tokens": total_comp_toks,
        "agg_tok_s": round(total_comp_toks / max(dt, 1e-6), 1),
        "per_user_u_s": round(total_comp_toks / max(dt, 1e-6) / max(1, len(specs)), 1),
        "tau": round(tau, 3),
        "completed_story": completed_story_cnt,
        "stuck_in_think": stuck_think_cnt,
        "think_transition_loops": trans_loop_cnt,
        "hard_loops": hard_loop_cnt,
        "clause_spirals": spiral_cnt,
        "median_reason_words": int(statistics.median([x["reason_words"] for x in rows if x.get("ok")])) if ok_n else 0,
        "median_content_words": int(statistics.median([x["content_words"] for x in rows if x.get("ok")])) if ok_n else 0,
    }
    out = {"summary": summary, "rows": rows}
    print(json.dumps(summary, indent=2), flush=True)
    for row in rows:
        flag_str = f"TRANS={row.get('trans_flags')} RH={row.get('r_hard')} CH={row.get('c_hard')} RS={row.get('r_spiral')} CS={row.get('c_spiral')}"
        print(
            f"  {row['tag']:18s} fin={str(row.get('finish_reason')):6s} toks={row.get('comp_tokens', 0):5d} "
            f"r_w={row.get('reason_words', 0):5d} c_w={row.get('content_words', 0):5d} {flag_str}",
            flush=True,
        )
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(out, indent=2) + "\n")
    return 0 if (ok_n == len(specs) and trans_loop_cnt == 0 and hard_loop_cnt == 0 and stuck_think_cnt == 0) else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:30000")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--label", default="unnamed")
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--sword-draws", type=int, default=16)
    p.add_argument("--dark-draws", type=int, default=4)
    p.add_argument("--save", default="")
    return asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
