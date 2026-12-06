#!/usr/bin/env python3
"""Roleplay & Creative Writing diversity + quality evaluator (`kda10` vs `turbo`).

Measures quantitative creative diversity across 4 independent samples per prompt at
realistic roleplay sampling (`T=1.0, top_p=0.95` and `T=0.85, min_p=0.05`):
  - Intra-sample Distinct-1 / Distinct-2 / Distinct-3
  - Cross-sample Uniqueness (`1 - mean pairwise 3-gram Jaccard` across 4 draws of SAME prompt):
    detects greedy/mode-collapse immediately!
  - Vocabulary richness, response length, zero repetition/slop loops
  - Live acceptance length `tau` and decode interactivity during roleplay
  - Saves full transcripts for direct blind side-by-side prose judging!
"""

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp

RP_PROMPTS = [
    (
        "noir_detective_rp",
        [
            {"role": "system", "content": "You are Mara Vance, a cynical 1940s rain-soaked harbor investigator. Stay strictly in character, write vivid first-person noir prose with sharp dialogue, sensory detail, and emotional subtext. Never break character."},
            {"role": "user", "content": "*I slide a salt-stained brass key across the diner booth, keeping my coat buttoned over a bandaged shoulder.* You said the dockmaster never came back from Pier 9. Turns out he left this in my mailbox an hour ago."},
        ],
    ),
    (
        "dark_fantasy_duel",
        [
            {"role": "system", "content": "Write atmospheric, visceral dark-fantasy fiction with rich unconventional metaphors and tense pacing. Avoid clichés."},
            {"role": "user", "content": "Write a 220-word scene where a blind clockmaker negotiates a blood-oath with an imprisoned storm spirit inside a flooded cathedral."},
        ],
    ),
    (
        "multi_turn_banter",
        [
            {"role": "system", "content": "You are Kael, a sharp-tongued smuggler captain with a damaged ship and a terrible poker face. Respond in character with lively dialogue and physical beats (*actions*)."},
            {"role": "user", "content": "*I tap the cracked nav-console.* You swore this rustbucket could clear the blockade in twelve minutes."},
            {"role": "assistant", "content": "*I don't even look up from splicing two sparking relays with my teeth.* Twelve minutes is a spiritual concept, sweetheart. Right now we're operating on pure spite and whatever's left in tank three."},
            {"role": "user", "content": "*The hull groans as patrol spotlights sweep across the viewport.* Tank three has been flashing amber since Ganymede. Tell me you actually have a plan B."},
        ],
    ),
    (
        "character_monologue",
        [
            {"role": "user", "content": "Write a poignant, darkly funny monologue from the perspective of an ancient gargoyle watching a modern city change below it over four centuries. Give it a distinctive voice."},
        ],
    ),
    (
        "surreal_poetry",
        [
            {"role": "user", "content": "Write an original, startlingly inventive 16-line free-verse poem about insomnia in an all-night laundromat. Avoid tired phrases like 'neon glow' or 'tapestry'."},
        ],
    ),
    (
        "scifi_horror_tension",
        [
            {"role": "system", "content": "You are the ship's medical officer on a deep-space salvage vessel. Respond in immersive roleplay prose (second-person/first-person). Build creeping psychological dread."},
            {"role": "user", "content": "*I close the airlock door behind us and hold up the black-box recorder.* Every crew member on the derelict died of old age, Doc. The ship only launched eighteen months ago."},
        ],
    ),
]


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9']+", text.lower())


def distinct_n(words: list[str], n: int) -> float:
    if len(words) < n or n <= 0:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def cross_sample_uniqueness(samples: list[str], n: int = 3) -> float:
    """1 - mean pairwise Jaccard similarity of n-gram sets across independent draws."""
    sets = []
    for s in samples:
        w = tokenize_words(s)
        if len(w) >= n:
            sets.append({tuple(w[i : i + n]) for i in range(len(w) - n + 1)})
    if len(sets) < 2:
        return 0.0
    sims = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            sims.append((len(sets[i] & sets[j]) / u) if u else 1.0)
    return 1.0 - (sum(sims) / len(sims))


def detect_repetition_loop(text: str) -> dict:
    """Detect degenerate repetition loops (e.g. 'clockmaker is a clockmaker...')."""
    w = tokenize_words(text)
    if len(w) < 40:
        return {"is_loop": False, "words": len(w), "tail_d2": distinct_n(w, 2), "max_4gram": 0}
    tail = w[-120:] if len(w) >= 120 else w
    tail_d2 = distinct_n(tail, 2)
    c4 = Counter(tuple(w[i : i + 4]) for i in range(len(w) - 3))
    top_4gram, max_4gram = c4.most_common(1)[0] if c4 else ((), 0)
    tc4 = Counter(tuple(tail[i : i + 4]) for i in range(max(0, len(tail) - 3)))
    tail_max_4gram = tc4.most_common(1)[0][1] if tc4 else 0
    is_loop = (tail_d2 < 0.45) or (tail_max_4gram >= 6) or (max_4gram >= 15)
    return {
        "is_loop": is_loop,
        "words": len(w),
        "tail_d2": round(tail_d2, 4),
        "max_4gram": int(max_4gram),
        "tail_max_4gram": int(tail_max_4gram),
        "top_4gram": " ".join(top_4gram) if top_4gram else "",
    }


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


async def sample_once(session, base, model, messages, *, temperature, top_p=None, min_p=None, max_tokens=450, enable_thinking=False):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    if min_p is not None:
        payload["min_p"] = min_p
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
            "usage": obj.get("usage") or {},
        }


async def run_regime(session, base, model, label, *, temperature, top_p=None, min_p=None, draws=4, max_tokens=450, enable_thinking=False):
    m0 = await fetch_metrics(session, base)
    t0 = time.perf_counter()
    tasks = []
    meta = []
    for name, msgs in RP_PROMPTS:
        for d in range(draws):
            meta.append((name, d))
            tasks.append(sample_once(session, base, model, msgs, temperature=temperature, top_p=top_p, min_p=min_p, max_tokens=max_tokens, enable_thinking=enable_thinking))
    res = await asyncio.gather(*tasks)
    dt = time.perf_counter() - t0
    m1 = await fetch_metrics(session, base)

    vc = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "spec_verify_calls_total" in k)
    dec = sum(m1.get(k, 0) - m0.get(k, 0) for k in m1 if "realtime_tokens_total" in k and 'mode="decode"' in k)
    tau = (dec / vc) if vc > 0 else 0.0
    comp_toks = sum((r.get("usage") or {}).get("completion_tokens", 0) for r in res if r["ok"])

    by_prompt: dict[str, list[str]] = {name: [] for name, _ in RP_PROMPTS}
    ok_cnt = 0
    content_cnt = 0
    loop_details = []
    min_tail_d2 = 1.0
    max_4gram_seen = 0
    for (name, draw_idx), r in zip(meta, res):
        if r["ok"]:
            ok_cnt += 1
            txt = r["content"].strip()
            reas = r["reasoning"].strip()
            full_txt = (reas + "\n" + txt).strip() if (reas and txt) else (txt or reas)
            ld = detect_repetition_loop(full_txt)
            min_tail_d2 = min(min_tail_d2, ld["tail_d2"])
            max_4gram_seen = max(max_4gram_seen, ld["max_4gram"])
            if ld["is_loop"]:
                loop_details.append({"prompt": name, "draw": draw_idx, **ld, "tail": full_txt[-160:]})
            if txt:
                content_cnt += 1
                by_prompt[name].append(txt)
            elif reas:
                by_prompt[name].append(reas)

    d1s, d2s, d3s, uniq3s, uniq2s, lens = [], [], [], [], [], []
    pooled_words = []
    for name, texts in by_prompt.items():
        for t in texts:
            w = tokenize_words(t)
            if w:
                d1s.append(distinct_n(w, 1))
                d2s.append(distinct_n(w, 2))
                d3s.append(distinct_n(w, 3))
                lens.append(len(w))
                pooled_words.extend(w)
        if len(texts) >= 2:
            uniq2s.append(cross_sample_uniqueness(texts, 2))
            uniq3s.append(cross_sample_uniqueness(texts, 3))

    return {
        "regime": label,
        "ok": ok_cnt,
        "content_nonempty": content_cnt,
        "total": len(tasks),
        "loop_count": len(loop_details),
        "min_tail_d2": round(min_tail_d2, 4),
        "max_4gram_rep": max_4gram_seen,
        "loop_details": loop_details[:6],
        "elapsed_s": round(dt, 2),
        "comp_tokens": comp_toks,
        "agg_tok_s": round(comp_toks / max(dt, 1e-6), 1),
        "per_user_u_s": round(comp_toks / max(dt, 1e-6) / len(tasks), 1),
        "tau": round(tau, 3),
        "avg_words": round(statistics.mean(lens), 1) if lens else 0.0,
        "distinct_1": round(statistics.mean(d1s), 4) if d1s else 0.0,
        "distinct_2": round(statistics.mean(d2s), 4) if d2s else 0.0,
        "distinct_3": round(statistics.mean(d3s), 4) if d3s else 0.0,
        "pooled_distinct_2": round(distinct_n(pooled_words, 2), 4),
        "pooled_distinct_3": round(distinct_n(pooled_words, 3), 4),
        "cross_sample_uniq_2gram": round(statistics.mean(uniq2s), 4) if uniq2s else 0.0,
        "cross_sample_uniq_3gram": round(statistics.mean(uniq3s), 4) if uniq3s else 0.0,
        "samples": by_prompt,
    }


async def main_async(args):
    timeout = aiohttp.ClientTimeout(total=300)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        r_t1 = await run_regime(s, args.base, args.model, "T1.0_top_p0.95", temperature=1.0, top_p=0.95, draws=args.draws, max_tokens=args.max_tokens, enable_thinking=args.enable_thinking)
        r_rp = await run_regime(s, args.base, args.model, "T0.85_min_p0.05", temperature=0.85, min_p=0.05, draws=args.draws, max_tokens=args.max_tokens, enable_thinking=args.enable_thinking)

    summary = {
        "label": args.label,
        "T1.0_top_p0.95": {k: v for k, v in r_t1.items() if k != "samples"},
        "T0.85_min_p0.05": {k: v for k, v in r_rp.items() if k != "samples"},
    }
    print(json.dumps(summary, indent=2))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps({"label": args.label, "T1.0_top_p0.95": r_t1, "T0.85_min_p0.05": r_rp}, indent=2) + "\n")
    if r_t1["ok"] < r_t1["total"] or r_rp["ok"] < r_rp["total"]:
        sys.exit(1)
    if not args.allow_loops and (r_t1["loop_count"] > 0 or r_rp["loop_count"] > 0):
        print(f"FAIL: repetition loops detected (T1.0={r_t1['loop_count']}, T0.85_minp={r_rp['loop_count']})", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:30000")
    p.add_argument("--model", default="glm-5.3-flash")
    p.add_argument("--label", default="unnamed")
    p.add_argument("--draws", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=450)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--allow-loops", action="store_true")
    p.add_argument("--save", default="")
    asyncio.run(main_async(p.parse_args()))
