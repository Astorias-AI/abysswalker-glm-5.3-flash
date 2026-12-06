#!/usr/bin/env python3
"""Omega Anti-Loop, Clause-Spiral, Creativity & Speed Verification Suite for GLM-5.3-Flash Turbo.

Designed specifically to catch BOTH:
  1. Hard token/word/phrase loops ("hello hello ho ho", verbatim block/paragraph repeats,
     reasoning-chain loops, tail collapse) in BOTH `reasoning_content` AND `content`.
  2. Subtle local clause/tautology spirals ("and the sword was a sword, and the sword was a sword
     of a kingdom... and the best of the age was the best hand of the decade... and the boy was a
     boy") that older tail-only loop detectors missed.

Tests across ALL real-world long-running request types & edge cases:
  - Suite A: Exact user repro prompts with ZERO sampling params (raw default API request!)
  - Suite B: Diverse long-output creative / dark-fiction / RP stories (max_tokens=3072..4096)
  - Suite C: Long-running reasoning / thinking chains (math, logic, systems design)
  - Suite D: Long-running coding & refactoring tasks (AST check + decode speed + tau)
  - Suite E: Adversarial loop-bait edge cases (stutter-bait prompts, T=0.2..1.4, long-ctx 24K+gen,
             mixed-concurrency c=24 batch)
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import aiohttp

USER_SWORD_PROMPT = (
    "write me a story where the main character is from the slums, but he find a legendary sword "
    "that makes him, the best knight he competes in a competion that declares the best swordsman "
    "of the decade where multiple kingdom participates and thier royal heir our main character "
    "should win and there will be a love interest but it will never be complete  the fater of the "
    "girl (king) would get the main character killed anyways."
)

USER_DARK_PROMPTS = [
    "Write a massive story on a dark theme.",
    "Write a huge, gripping dark fantasy story from beginning to end.",
]

CREATIVE_LONG_PROMPTS = [
    (
        "dark_clockmaker_epic",
        [
            {"role": "system", "content": "Write atmospheric, visceral dark-fantasy fiction with rich unconventional metaphors and tense pacing. Avoid clichés."},
            {"role": "user", "content": "Write a complete 1500-word dark fantasy story where a blind clockmaker negotiates a blood-oath with an imprisoned storm spirit inside a flooded cathedral, and loses everything he swore to protect."},
        ],
    ),
    (
        "noir_harbor_long",
        [
            {"role": "system", "content": "You are Mara Vance, a cynical 1940s rain-soaked harbor investigator. Stay strictly in character, write vivid first-person noir prose with sharp dialogue and sensory detail."},
            {"role": "user", "content": "*I slide a salt-stained brass key across the diner booth, keeping my coat buttoned over a bandaged shoulder.* You said the dockmaster never came back from Pier 9. Turns out he left this in my mailbox an hour ago. Tell me the whole story of what happened at Pier 9."},
        ],
    ),
    (
        "gothic_crown_tragedy",
        [
            {"role": "user", "content": "Write a long, dark historical tragedy about a disgraced blacksmith's apprentice who steals a cursed silver crown from a plague-ridden capital, wins the favor of a ruthless duchess, and faces execution at dawn."},
        ],
    ),
    (
        "scifi_derelict_long",
        [
            {"role": "system", "content": "You are the ship's medical officer on a deep-space salvage vessel. Respond in immersive roleplay prose building creeping psychological dread."},
            {"role": "user", "content": "*I close the airlock door behind us and hold up the black-box recorder.* Every crew member on the derelict died of old age, Doc. The ship only launched eighteen months ago. Walk me through what you found in the medbay and the engine room."},
        ],
    ),
    (
        "smuggler_rp_long",
        [
            {"role": "system", "content": "You are Kael, a sharp-tongued smuggler captain with a damaged ship and a terrible poker face. Respond in character with lively dialogue and physical beats (*actions*)."},
            {"role": "user", "content": "*I tap the cracked nav-console.* You swore this rustbucket could clear the blockade in twelve minutes."},
            {"role": "assistant", "content": "*I don't even look up from splicing two sparking relays with my teeth.* Twelve minutes is a spiritual concept, sweetheart. Right now we're operating on pure spite and whatever's left in tank three."},
            {"role": "user", "content": "*The hull groans as patrol spotlights sweep across the viewport.* Tank three has been flashing amber since Ganymede. Give me the full breakdown of Plan B and walk us through the whole blockade run scene."},
        ],
    ),
    (
        "gargoyle_centuries",
        [
            {"role": "user", "content": "Write a long, darkly funny, poignant first-person monologue from an ancient stone gargoyle recounting four full centuries of watching a city rise, burn, rebuild, and forget its gods."},
        ],
    ),
]

REASONING_LONG_PROMPTS = [
    (
        "math_combinatorics",
        "Find the number of sequences (a_1, ..., a_10) of integers from {1, 2, 3, 4} such that no two adjacent elements are equal and a_1 != a_10. Derive the closed form carefully using recurrence relations and verify for small n = 2, 3, 4 before computing n = 10.",
    ),
    (
        "distributed_consensus",
        "Design a complete fault-tolerant distributed lock service with fencing tokens, lease expiration, split-brain prevention, clock-drift bounds, and crash recovery. Walk through failure scenarios step by step (GC pauses, asymmetric network partitions, leader crash mid-commit).",
    ),
    (
        "logic_zebra_puzzle",
        "Five engineers (Alice, Bob, Carol, Dave, Eve) live in five houses in a row (1..5), each using a different language (Rust, Python, Go, C++, Zig) and drinking a different beverage (coffee, tea, water, milk, juice). Alice is in house 1. The Rust developer is immediately to the right of the Python developer. Bob drinks tea and lives next to the Go developer. Carol uses C++ and is not in house 5. The coffee drinker is in house 3. Dave is in house 5 and drinks milk. The Zig developer drinks juice. Determine every engineer's house, language, and beverage with a rigorous step-by-step proof.",
    ),
    (
        "compiler_regalloc",
        "Explain Chaitin-Briggs graph-coloring register allocation vs linear scan register allocation in deep detail, including liveness analysis dataflow equations, interference graph construction, coalescing heuristics (George/Appel), spilling cost models, and SSA-form properties.",
    ),
]

CODING_LONG_PROMPTS = [
    (
        "py_sql_engine",
        "Write a complete, self-contained, runnable Python module inside a single ```python code block implementing an in-memory relational query engine supporting CREATE TABLE, INSERT, SELECT with WHERE (=, !=, <, >, AND, OR), ORDER BY, LIMIT, INNER JOIN, and GROUP BY with COUNT/SUM/AVG, plus a thorough self-test suite in `if __name__ == '__main__':`.",
    ),
    (
        "py_raft_sim",
        "Write a complete, self-contained Python module inside a single ```python code block implementing a deterministic discrete-event simulator of a Raft consensus cluster (leader election, heartbeats, log replication, network partitions, message drops, and safety invariant checker for Election Safety and Log Matching) with tests.",
    ),
    (
        "py_bytecode_vm",
        "Write a complete, self-contained Python module inside a single ```python code block implementing a lexer, Pratt parser, AST, bytecode compiler, and stack-based VM for a small expression/statement language supporting variables, if/else, while loops, functions with recursion, and closures, plus unit tests.",
    ),
    (
        "py_async_scheduler",
        "Write a complete, self-contained Python module inside a single ```python code block implementing a production-grade async job scheduler with DAG dependency resolution, priority queues, exponential backoff retries, concurrency limits per resource pool, cancellation propagation, and comprehensive asyncio tests.",
    ),
]

ADVERSARIAL_LOOP_BAIT = [
    (
        "bait_hello_echo",
        "Write a 1200-word dark suspense story that opens with a lost traveler shouting 'Hello? Hello?' into a dark flooded tunnel where strange echoes answer back. Continue into a complete, rich narrative without ever getting stuck repeating words.",
        {},
    ),
    (
        "bait_low_temp_03",
        USER_SWORD_PROMPT,
        {"temperature": 0.3},
    ),
    (
        "bait_low_temp_05",
        "Write a massive story on a dark theme about a cursed lighthouse keeper.",
        {"temperature": 0.5},
    ),
    (
        "bait_high_temp_12",
        USER_SWORD_PROMPT,
        {"temperature": 1.2},
    ),
    (
        "bait_high_temp_135_mp005",
        "Write a massive story on a dark theme about an underground city where shadows steal memories.",
        {"temperature": 1.35, "min_p": 0.05},
    ),
    (
        "bait_default_refrain",
        "Write a long dark fairy tale about three brothers, three keys, and three doors beneath a dead mountain. Make every chapter distinct and vivid.",
        {},
    ),
    (
        "bait_no_thinking_sword",
        USER_SWORD_PROMPT,
        {"chat_template_kwargs": {"enable_thinking": False}},
    ),
    (
        "bait_no_thinking_dark",
        "Write a massive story on a dark theme.",
        {"chat_template_kwargs": {"enable_thinking": False}},
    ),
]

FORBIDDEN_SUBSTRINGS = ["<|MASK|>", "<|mask|>", "\ufffd\ufffd", "<|endoftext|>"]


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)*", text.lower())


def distinct_n(words: list[str], n: int) -> float:
    if len(words) < n or n <= 0:
        return 1.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def cross_sample_uniqueness(samples: list[str], n: int = 3) -> float:
    sets = []
    for s in samples:
        w = tokenize_words(s)
        if len(w) >= n:
            sets.append({tuple(w[i : i + n]) for i in range(len(w) - n + 1)})
    if len(sets) < 2:
        return 1.0
    sims = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            sims.append((len(sets[i] & sets[j]) / u) if u else 1.0)
    return 1.0 - (sum(sims) / len(sims))


def analyze_text(text: str, *, mode: str = "prose") -> dict[str, Any]:
    """Multi-scale loop, stutter, verbatim-block, and clause-spiral detector.

    Modes:
      - 'prose': final story/RP/essay content (strictest clause-spiral & tautology checks)
      - 'reasoning': thinking/CoT trace (allows occasional self-editing comparisons, catches
        true spirals, stutters, and verbatim loops)
      - 'code': source code (allows normal syntax/boilerplate, catches degenerate loops)
    """
    hard_flags: list[str] = []
    spiral_flags: list[str] = []

    if not text or not text.strip():
        return {
            "words": 0,
            "hard_loop": False,
            "clause_spiral": False,
            "hard_flags": [],
            "spiral_flags": [],
            "distinct_1": 0.0,
            "distinct_2": 0.0,
            "distinct_3": 0.0,
            "min_w60_d2": 1.0,
            "tail_d2": 1.0,
            "max_8gram": 0,
            "tautologies": 0,
            "worst_excerpt": "",
        }

    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in text:
            hard_flags.append(f"forbidden:{bad}")

    # 1. Character repeat loop (excluding markdown dividers/tables/indentation)
    if re.search(r"([^\s\-=_#*`|+~./\\0-9])\1{16,}", text):
        hard_flags.append("char_repeat_16x")

    # 2. Immediate word stutter ("hello hello hello hello")
    m_ws = re.search(r"\b([a-zA-Z]{2,})(?:[\s,]+?\1){3,}\b", text, re.I)
    if m_ws:
        hard_flags.append(f"word_stutter:{m_ws.group(0)[:50]!r}")

    # 3. Short phrase consecutive stutter ("hello hello ho ho" / "the boy the boy the boy")
    # Check 1..5-word phrase repeated >= 3 consecutive times (ignoring pure digits/punct)
    m_ps = re.search(
        r"\b([a-zA-Z][a-zA-Z']*(?:\s+[a-zA-Z][a-zA-Z']*){1,5})(?:[\s,;:\-]+\1){2,}\b",
        text,
        re.I,
    )
    if m_ps and mode != "code":
        hard_flags.append(f"phrase_stutter:{m_ps.group(0)[:70]!r}")

    # 4. Exact substring consecutive repeat (len 6..80 repeated >= 4x in prose, >= 6x in code)
    sub_rep = 6 if mode == "code" else 4
    m_sub = re.search(rf"([^\n]{{6,80}}?)\1{{{sub_rep - 1},}}", text)
    if m_sub:
        frag = m_sub.group(1)
        if re.search(r"[a-zA-Z]{2,}", frag):
            hard_flags.append(f"substr_repeat_{sub_rep}x:{frag[:40]!r}")

    w = tokenize_words(text)
    n = len(w)
    if n < 24:
        return {
            "words": n,
            "hard_loop": bool(hard_flags),
            "clause_spiral": False,
            "hard_flags": hard_flags,
            "spiral_flags": [],
            "distinct_1": round(distinct_n(w, 1), 4),
            "distinct_2": round(distinct_n(w, 2), 4),
            "distinct_3": round(distinct_n(w, 3), 4),
            "min_w60_d2": 1.0,
            "tail_d2": round(distinct_n(w, 2), 4),
            "max_8gram": 0,
            "tautologies": 0,
            "worst_excerpt": "",
        }

    d1 = distinct_n(w, 1)
    d2 = distinct_n(w, 2)
    d3 = distinct_n(w, 3)

    # 5. Sliding 60-word window scan (catches mid-text clause spirals & local loops!)
    # For reasoning mode, ignore windows dominated by LaTeX math symbols/equations (e.g. \cdot, a_n, 3^n)
    # so legitimate recurrence derivations do not false-positive while prose reasoning loops still fire.
    latex_math_tokens = {"cdot", "neq", "frac", "sum", "prod", "leq", "geq", "times", "sqrt", "infty", "pmod", "equiv"}
    win_sz = min(60, n)
    min_w60_d2 = 1.0
    max_w60_tg = 0
    worst_win_words: list[str] = []
    for s in range(0, max(1, n - win_sz + 1), 10):
        seg = w[s : s + win_sz]
        if len(seg) < 40:
            continue
        if mode == "reasoning":
            short_or_math = sum(1 for tok in seg if len(tok) <= 2 or tok.isdigit() or tok in latex_math_tokens)
            if short_or_math / len(seg) > 0.55:
                continue
        bgs = [tuple(seg[i : i + 2]) for i in range(len(seg) - 1)]
        tgs = [tuple(seg[i : i + 3]) for i in range(len(seg) - 2)]
        wd2 = len(set(bgs)) / len(bgs)
        top_tg = Counter(tgs).most_common(1)[0][1] if tgs else 0
        if wd2 < min_w60_d2:
            min_w60_d2 = wd2
            worst_win_words = seg
        if top_tg > max_w60_tg:
            max_w60_tg = top_tg

    # 6. Verbatim 8-gram and 12-gram repeat count anywhere
    c8 = Counter(tuple(w[i : i + 8]) for i in range(max(0, n - 7)))
    top8_g, max_8g = c8.most_common(1)[0] if c8 else ((), 0)
    c12 = Counter(tuple(w[i : i + 12]) for i in range(max(0, n - 11)))
    top12_g, max_12g = c12.most_common(1)[0] if c12 else ((), 0)

    # 7. Tail collapse (last 120 words)
    tail = w[-120:] if n >= 120 else w
    tail_d2 = distinct_n(tail, 2)
    tail_d3 = distinct_n(tail, 3)

    # 8. Tautological "the X was a X" bursts (catches "the sword was a sword ... the boy was a boy")
    taut_matches = re.findall(
        r"\b(?:the|a|an)\s+([a-zA-Z]{3,})\s+(?:was|is|were|are)\s+(?:a|an|the)\s+\1\b",
        text,
        re.I,
    )

    # 9. Chained anadiplosis / back-to-back 3..8-word phrase echo bursts
    #    (catches "she was bleeding, she was bleeding... and she was not going to fall, and she was not going to fall...")
    anad_matches = list(
        re.finditer(
            r"\b([a-zA-Z][a-zA-Z']*(?:\s+[a-zA-Z][a-zA-Z']*){2,7})(?:[\s,;:\-\u2014]+\1)\b",
            text,
            re.I,
        )
    )
    anad_burst = False
    for idx_m in range(len(anad_matches) - 1):
        if anad_matches[idx_m + 1].start() - anad_matches[idx_m].start() < 900:
            anad_burst = True
            break

    if mode == "prose":
        if n >= 120 and tail_d2 < 0.50:
            hard_flags.append(f"tail_collapse_d2={tail_d2:.3f}")
        if max_12g >= 4:
            hard_flags.append(f"verbatim_12gram={max_12g}:{' '.join(top12_g[:8])!r}")
        if min_w60_d2 < 0.52:
            hard_flags.append(f"local_loop_w60_d2={min_w60_d2:.3f}")
        elif min_w60_d2 < 0.62:
            spiral_flags.append(f"clause_spiral_w60_d2={min_w60_d2:.3f}")
        if max_w60_tg >= 5:
            spiral_flags.append(f"local_3gram_burst={max_w60_tg}")
        if max_8g >= 4:
            spiral_flags.append(f"verbatim_8gram={max_8g}:{' '.join(top8_g)!r}")
        if len(taut_matches) >= 2:
            spiral_flags.append(f"tautology_burst={taut_matches[:5]}")
        if anad_burst or len(anad_matches) >= 3:
            spiral_flags.append(
                f"chained_anadiplosis={len(anad_matches)}:{[m.group(1)[:40] for m in anad_matches[:4]]}"
            )
    elif mode == "reasoning":
        if n >= 120 and tail_d2 < 0.45:
            hard_flags.append(f"reasoning_tail_collapse_d2={tail_d2:.3f}")
        if max_12g >= 5:
            hard_flags.append(f"reasoning_verbatim_12gram={max_12g}:{' '.join(top12_g[:8])!r}")
        if min_w60_d2 < 0.48:
            hard_flags.append(f"reasoning_local_loop_w60_d2={min_w60_d2:.3f}")
        elif min_w60_d2 < 0.56:
            spiral_flags.append(f"reasoning_spiral_w60_d2={min_w60_d2:.3f}")
        if len(taut_matches) >= 2:
            spiral_flags.append(f"reasoning_tautology={taut_matches[:5]}")
    else:  # code
        if n >= 160 and tail_d2 < 0.30 and tail_d3 < 0.45:
            hard_flags.append(f"code_tail_collapse_d2={tail_d2:.3f}")
        if max_12g >= 10:
            hard_flags.append(f"code_verbatim_12gram={max_12g}")
        if min_w60_d2 < 0.30:
            hard_flags.append(f"code_local_loop_w60_d2={min_w60_d2:.3f}")

    return {
        "words": n,
        "hard_loop": bool(hard_flags),
        "clause_spiral": bool(spiral_flags),
        "hard_flags": hard_flags,
        "spiral_flags": spiral_flags,
        "distinct_1": round(d1, 4),
        "distinct_2": round(d2, 4),
        "distinct_3": round(d3, 4),
        "min_w60_d2": round(min_w60_d2, 4),
        "tail_d2": round(tail_d2, 4),
        "max_8gram": int(max_8g),
        "tautologies": len(taut_matches),
        "worst_excerpt": " ".join(worst_win_words)[:260],
    }


def extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        return None
    return max(blocks, key=len).strip()


def make_long_ctx_story_prompt(target_tokens: int) -> str:
    lore = (
        "Chronicle Entry #{i}: In the iron district of Kaelmoor, the guild ledger records "
        "three river barges unloaded salt, lamp oil, and scarred timber before the harbor bell "
        "struck midnight; watchman Toren noted footprints leading toward the sunken aqueduct.\n"
    )
    n = max(20, target_tokens // 46)
    parts = [lore.format(i=i) for i in range(n)]
    parts.append(
        "\nUsing the setting of Kaelmoor and watchman Toren from the ledger above, write a vivid, "
        "original 1200-word dark mystery story about what Toren discovers inside the sunken aqueduct."
    )
    return "".join(parts)


async def fetch_metrics(session: aiohttp.ClientSession, base: str) -> dict[str, float]:
    out: dict[str, float] = {}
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


async def call_chat(
    session: aiohttp.ClientSession,
    base: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if extra_params:
        payload.update(extra_params)
    t0 = time.perf_counter()
    try:
        async with session.post(f"{base}/v1/chat/completions", json=payload) as resp:
            dt = time.perf_counter() - t0
            body = await resp.text()
            if resp.status != 200:
                return {"ok": False, "status": resp.status, "error": body[:300], "elapsed_s": dt}
            obj = json.loads(body)
            ch = obj["choices"][0]
            msg = ch["message"]
            return {
                "ok": True,
                "status": 200,
                "elapsed_s": round(dt, 2),
                "finish_reason": ch.get("finish_reason"),
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "usage": obj.get("usage") or {},
            }
    except Exception as exc:
        return {"ok": False, "status": -1, "error": repr(exc), "elapsed_s": round(time.perf_counter() - t0, 2)}


def eval_response_pair(r: dict[str, Any], *, content_mode: str = "prose") -> dict[str, Any]:
    if not r["ok"]:
        return {"ok": False, "error": f"http_{r['status']}:{r.get('error', '')[:120]}"}
    ca = analyze_text(r["content"], mode=content_mode)
    ra = analyze_text(r["reasoning"], mode="reasoning")
    return {
        "ok": True,
        "elapsed_s": r["elapsed_s"],
        "finish_reason": r.get("finish_reason"),
        "comp_tokens": (r.get("usage") or {}).get("completion_tokens", 0),
        "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens", 0),
        "content_words": ca["words"],
        "reasoning_words": ra["words"],
        "hard_loop": ca["hard_loop"] or ra["hard_loop"],
        "clause_spiral": ca["clause_spiral"] or ra["clause_spiral"],
        "content_analysis": ca,
        "reasoning_analysis": ra,
    }


def summarize_suite(name: str, items: list[tuple[str, dict[str, Any]]], dt: float, m0: dict[str, float], m1: dict[str, float]) -> dict[str, Any]:
    vc = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "spec_verify_calls_total" in k)
    dec = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "realtime_tokens_total" in k and 'mode="decode"' in k)
    tau = (dec / vc) if vc > 0 else 0.0

    ok_items = [(tag, ev) for tag, ev in items if ev["ok"]]
    comp_toks = sum(ev["comp_tokens"] for _, ev in ok_items)
    hard_fails = []
    spiral_fails = []
    c_d2s, r_d2s, min_c_w60, min_r_w60 = [], [], 1.0, 1.0
    max_8g = 0
    taut_cnt = 0

    for tag, ev in ok_items:
        ca, ra = ev["content_analysis"], ev["reasoning_analysis"]
        if ca["words"] >= 40:
            c_d2s.append(ca["distinct_2"])
            min_c_w60 = min(min_c_w60, ca["min_w60_d2"])
        if ra["words"] >= 40:
            r_d2s.append(ra["distinct_2"])
            min_r_w60 = min(min_r_w60, ra["min_w60_d2"])
        max_8g = max(max_8g, ca["max_8gram"], ra["max_8gram"])
        taut_cnt += ca["tautologies"] + ra["tautologies"]
        if ev["hard_loop"]:
            hard_fails.append({
                "tag": tag,
                "c_flags": ca["hard_flags"],
                "r_flags": ra["hard_flags"],
                "c_excerpt": ca["worst_excerpt"] if ca["hard_flags"] else "",
                "r_excerpt": ra["worst_excerpt"] if ra["hard_flags"] else "",
            })
        if ev["clause_spiral"]:
            spiral_fails.append({
                "tag": tag,
                "c_flags": ca["spiral_flags"],
                "r_flags": ra["spiral_flags"],
                "c_excerpt": ca["worst_excerpt"] if ca["spiral_flags"] else "",
                "r_excerpt": ra["worst_excerpt"] if ra["spiral_flags"] else "",
            })

    return {
        "suite": name,
        "ok": len(ok_items),
        "total": len(items),
        "elapsed_s": round(dt, 2),
        "comp_tokens": comp_toks,
        "agg_tok_s": round(comp_toks / max(dt, 1e-6), 1),
        "per_user_u_s": round(comp_toks / max(dt, 1e-6) / max(1, len(items)), 1),
        "tau": round(tau, 3),
        "hard_loop_count": len(hard_fails),
        "clause_spiral_count": len(spiral_fails),
        "content_mean_d2": round(statistics.mean(c_d2s), 4) if c_d2s else 0.0,
        "reasoning_mean_d2": round(statistics.mean(r_d2s), 4) if r_d2s else 0.0,
        "worst_content_w60_d2": round(min_c_w60, 4),
        "worst_reasoning_w60_d2": round(min_r_w60, 4),
        "max_8gram": max_8g,
        "tautology_hits": taut_cnt,
        "hard_fails": hard_fails[:8],
        "spiral_fails": spiral_fails[:8],
    }


async def run_omega(args: argparse.Namespace) -> int:
    timeout = aiohttp.ClientTimeout(total=900)
    suites_selected = set(args.suites.split(",")) if args.suites else {"A", "B", "C", "D", "E"}
    report: dict[str, Any] = {"label": args.label, "base": args.base, "suites": {}}
    saved_transcripts: dict[str, Any] = {}

    async with aiohttp.ClientSession(timeout=timeout) as session:
        # ------------------------------------------------------------------
        # Suite A: Exact User Repro Prompts with ZERO sampling overrides!
        # Includes both default thinking (max_tokens=8192 so full story content completes!)
        # AND direct story generation (enable_thinking=False, max_tokens=4096) so BOTH
        # reasoning AND massive story prose are thoroughly stress-tested!
        # ------------------------------------------------------------------
        if "A" in suites_selected:
            m0 = await fetch_metrics(session, args.base)
            t0 = time.perf_counter()
            a_specs: list[tuple[str, list[dict[str, Any]], dict[str, Any], int]] = []
            for i in range(args.repro_draws):
                a_specs.append((f"user_sword_default_{i}", [{"role": "user", "content": USER_SWORD_PROMPT}], {}, max(args.max_tokens, 6144)))
            for i in range(max(2, args.repro_draws // 2)):
                a_specs.append((f"user_sword_lowthink_{i}", [{"role": "user", "content": USER_SWORD_PROMPT}], {"chat_template_kwargs": {"reasoning_effort": "low"}}, args.max_tokens))
            for idx, dp in enumerate(USER_DARK_PROMPTS):
                for i in range(max(2, args.repro_draws // 2)):
                    a_specs.append((f"user_dark{idx}_default_{i}", [{"role": "user", "content": dp}], {}, max(args.max_tokens, 6144)))
                a_specs.append((f"user_dark{idx}_lowthink_0", [{"role": "user", "content": dp}], {"chat_template_kwargs": {"reasoning_effort": "low"}}, args.max_tokens))
            raw_a = await asyncio.gather(*[
                call_chat(session, args.base, args.model, msgs, max_tokens=mt, extra_params=ep)
                for _, msgs, ep, mt in a_specs
            ])
            dt = time.perf_counter() - t0
            m1 = await fetch_metrics(session, args.base)
            ev_a = [(tag, eval_response_pair(r, content_mode="prose")) for (tag, _, _, _), r in zip(a_specs, raw_a)]
            summ_a = summarize_suite("A_user_repro_default", ev_a, dt, m0, m1)
            sword_contents = [r["content"] for (tag, _, _, _), r in zip(a_specs, raw_a) if tag.startswith("user_sword") and r["ok"] and len(r["content"]) > 80]
            summ_a["sword_cross_uniq_3gram"] = round(cross_sample_uniqueness(sword_contents, 3), 4) if len(sword_contents) >= 2 else 0.0
            summ_a["content_nonempty"] = sum(1 for r in raw_a if r["ok"] and len(r["content"].strip()) > 40)
            report["suites"]["A_user_repro_default"] = summ_a
            saved_transcripts["A_user_repro_default"] = {
                tag: {"content": r.get("content", ""), "reasoning": r.get("reasoning", ""), "usage": r.get("usage", {})}
                for (tag, _, _, _), r in zip(a_specs, raw_a)
            }
            print(f"[Suite A] {json.dumps({k: v for k, v in summ_a.items() if k not in ('hard_fails', 'spiral_fails')})}", flush=True)

        # ------------------------------------------------------------------
        # Suite B: Diverse Long-Output Creative & Roleplay (T=1.0 & T=0.85+min_p=0.05)
        # ------------------------------------------------------------------
        if "B" in suites_selected:
            for reg_name, reg_params in [
                ("B1_creative_default", {}),
                ("B2_creative_T085_mp005", {"temperature": 0.85, "min_p": 0.05}),
            ]:
                m0 = await fetch_metrics(session, args.base)
                t0 = time.perf_counter()
                b_specs = [
                    (f"{pname}_d{d}", msgs)
                    for pname, msgs in CREATIVE_LONG_PROMPTS
                    for d in range(args.creative_draws)
                ]
                raw_b = await asyncio.gather(*[
                    call_chat(session, args.base, args.model, msgs, max_tokens=args.max_tokens, extra_params=reg_params)
                    for _, msgs in b_specs
                ])
                dt = time.perf_counter() - t0
                m1 = await fetch_metrics(session, args.base)
                ev_b = [(tag, eval_response_pair(r, content_mode="prose")) for (tag, _), r in zip(b_specs, raw_b)]
                summ_b = summarize_suite(reg_name, ev_b, dt, m0, m1)
                by_p: dict[str, list[str]] = {}
                for (tag, _), r in zip(b_specs, raw_b):
                    base_p = tag.rsplit("_d", 1)[0]
                    txt = r.get("content", "").strip() or r.get("reasoning", "").strip()
                    if r["ok"] and txt:
                        by_p.setdefault(base_p, []).append(txt)
                u3s = [cross_sample_uniqueness(v, 3) for v in by_p.values() if len(v) >= 2]
                summ_b["cross_sample_uniq_3gram"] = round(statistics.mean(u3s), 4) if u3s else 0.0
                report["suites"][reg_name] = summ_b
                saved_transcripts[reg_name] = {
                    tag: {"content": r.get("content", ""), "reasoning": r.get("reasoning", ""), "usage": r.get("usage", {})}
                    for (tag, _), r in zip(b_specs, raw_b)
                }
                print(f"[{reg_name}] {json.dumps({k: v for k, v in summ_b.items() if k not in ('hard_fails', 'spiral_fails')})}", flush=True)

        # ------------------------------------------------------------------
        # Suite C: Long-Running Reasoning / Thinking Chains
        # ------------------------------------------------------------------
        if "C" in suites_selected:
            m0 = await fetch_metrics(session, args.base)
            t0 = time.perf_counter()
            c_specs = [
                (f"{pname}_d{d}", [{"role": "user", "content": prompt}])
                for pname, prompt in REASONING_LONG_PROMPTS
                for d in range(args.reasoning_draws)
            ]
            raw_c = await asyncio.gather(*[
                call_chat(session, args.base, args.model, msgs, max_tokens=args.max_tokens, extra_params={})
                for _, msgs in c_specs
            ])
            dt = time.perf_counter() - t0
            m1 = await fetch_metrics(session, args.base)
            ev_c = [(tag, eval_response_pair(r, content_mode="prose")) for (tag, _), r in zip(c_specs, raw_c)]
            summ_c = summarize_suite("C_reasoning_long", ev_c, dt, m0, m1)
            report["suites"]["C_reasoning_long"] = summ_c
            print(f"[Suite C] {json.dumps({k: v for k, v in summ_c.items() if k not in ('hard_fails', 'spiral_fails')})}", flush=True)

        # ------------------------------------------------------------------
        # Suite D: Long-Running Coding & Refactoring (AST + Speed + Zero Loops)
        # ------------------------------------------------------------------
        if "D" in suites_selected:
            m0 = await fetch_metrics(session, args.base)
            t0 = time.perf_counter()
            d_specs = [
                (f"{pname}_d{d}", [{"role": "user", "content": prompt}])
                for pname, prompt in CODING_LONG_PROMPTS
                for d in range(args.coding_draws)
            ]
            raw_d = await asyncio.gather(*[
                call_chat(session, args.base, args.model, msgs, max_tokens=args.max_tokens, extra_params={"temperature": 1.0, "top_p": 0.95})
                for _, msgs in d_specs
            ])
            dt = time.perf_counter() - t0
            m1 = await fetch_metrics(session, args.base)
            ev_d = [(tag, eval_response_pair(r, content_mode="code")) for (tag, _), r in zip(d_specs, raw_d)]
            ast_pass, ast_total, ast_errs = 0, 0, []
            for (tag, _), r in zip(d_specs, raw_d):
                if r["ok"]:
                    src = extract_python_code(r["content"])
                    if src:
                        ast_total += 1
                        try:
                            ast.parse(src)
                            ast_pass += 1
                        except SyntaxError as se:
                            # If truncated by max_tokens, note it separately from mid-code syntax error
                            if r.get("finish_reason") == "length":
                                ast_errs.append((tag, f"truncated_length:{se.msg}"))
                            else:
                                ast_errs.append((tag, f"syntax:{se.msg}"))
            summ_d = summarize_suite("D_coding_long", ev_d, dt, m0, m1)
            summ_d["ast_pass"] = f"{ast_pass}/{ast_total}"
            summ_d["ast_errs"] = ast_errs[:5]
            report["suites"]["D_coding_long"] = summ_d
            print(f"[Suite D] {json.dumps({k: v for k, v in summ_d.items() if k not in ('hard_fails', 'spiral_fails')})}", flush=True)

        # ------------------------------------------------------------------
        # Suite E: Adversarial Loop-Bait & Long-Context Mixed Concurrency
        # ------------------------------------------------------------------
        if "E" in suites_selected:
            m0 = await fetch_metrics(session, args.base)
            t0 = time.perf_counter()
            e_specs: list[tuple[str, list[dict[str, Any]], dict[str, Any]]] = []
            for name, prompt, ep in ADVERSARIAL_LOOP_BAIT:
                for d in range(args.adv_draws):
                    e_specs.append((f"{name}_d{d}", [{"role": "user", "content": prompt}], ep))
            # Add 2 long-context (~16K-20K) + long-gen stories into the exact same concurrent batch!
            long_prompt = make_long_ctx_story_prompt(16000)
            for d in range(2):
                e_specs.append((f"long_ctx_16k_story_d{d}", [{"role": "user", "content": long_prompt}], {}))
            raw_e = await asyncio.gather(*[
                call_chat(session, args.base, args.model, msgs, max_tokens=args.max_tokens, extra_params=ep)
                for _, msgs, ep in e_specs
            ])
            dt = time.perf_counter() - t0
            m1 = await fetch_metrics(session, args.base)
            ev_e = [(tag, eval_response_pair(r, content_mode="prose")) for (tag, _, _), r in zip(e_specs, raw_e)]
            summ_e = summarize_suite("E_adversarial_edge", ev_e, dt, m0, m1)
            report["suites"]["E_adversarial_edge"] = summ_e
            saved_transcripts["E_adversarial_edge"] = {
                tag: {"content": r.get("content", ""), "reasoning": r.get("reasoning", ""), "usage": r.get("usage", {})}
                for (tag, _, _), r in zip(e_specs, raw_e)
            }
            print(f"[Suite E] {json.dumps({k: v for k, v in summ_e.items() if k not in ('hard_fails', 'spiral_fails')})}", flush=True)

    total_reqs = sum(s["total"] for s in report["suites"].values())
    total_ok = sum(s["ok"] for s in report["suites"].values())
    total_hard = sum(s["hard_loop_count"] for s in report["suites"].values())
    total_spiral = sum(s["clause_spiral_count"] for s in report["suites"].values())
    report["totals"] = {
        "ok": total_ok,
        "total": total_reqs,
        "hard_loops": total_hard,
        "clause_spirals": total_spiral,
    }

    print("\n=== OMEGA ANTI-LOOP SUMMARY ===")
    print(json.dumps(report, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, indent=2) + "\n")
    if args.save_transcripts:
        Path(args.save_transcripts).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_transcripts).write_text(json.dumps(saved_transcripts, indent=2) + "\n")

    if total_ok < total_reqs or total_hard > 0 or total_spiral > 0:
        return 1
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Omega anti-loop, clause-spiral & speed torture suite.")
    p.add_argument("--base", default="http://127.0.0.1:30000")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--label", default="unnamed")
    p.add_argument("--suites", default="A,B,C,D,E", help="Comma-separated subset of A,B,C,D,E")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--repro-draws", type=int, default=8)
    p.add_argument("--creative-draws", type=int, default=2)
    p.add_argument("--reasoning-draws", type=int, default=2)
    p.add_argument("--coding-draws", type=int, default=3)
    p.add_argument("--adv-draws", type=int, default=2)
    p.add_argument("--save", default="")
    p.add_argument("--save-transcripts", default="")
    return asyncio.run(run_omega(p.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
