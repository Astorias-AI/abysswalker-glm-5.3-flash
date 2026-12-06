#!/usr/bin/env python3
"""GPU parity test of the two kar KDA kernels against the engine's own kernels and a float64 reference.

Both kernels are called through the hooked engine functions, with buffers laid out as the engine's (pools with spare
slots, 16-step rings, strided views), once with the NVRTC kernel off (the engine's kernel) and once on:

  fold    commit_kda_replayssm_spec_all_layers   Triton kernel vs NVRTC, in place     any GPU from sm_80
  verify  fused_kda_decode_mtp_dspark            CuTe kernel vs NVRTC                 sm_100+ (B200 / B300) only

Every output buffer starts as random data, and each case checks that nothing outside the rows / steps a call owns
changed, that the owned values are within tolerance of float64, and how the NVRTC error compares with the engine
kernel's. A case fails loudly when the NVRTC path was not taken although it should have been.

On a node, inside the image (uses the installed, hooked sglang):
    python test_kda_parity.py                       # both
    python test_kda_parity.py fold --layers 34 --requests 48
Anywhere else, against a pristine SGLang checkout (builds the image layer's four files into a stub package):
    python test_kda_parity.py fold --stub <sglang 5007cbd6>/python/sglang
"""
import argparse
import importlib
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
KD = 128
EPS = 1e-6
BF, F32, F64 = torch.bfloat16, torch.float32, torch.float64
FAILS = []


def say(ok, name, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def stub_tree(src: Path) -> str:
    """A temp dir holding a minimal `sglang` package with the V15.1 KDA NVRTC kernels and hooks."""
    repo_root = HERE.parent
    sys.path.insert(0, str(repo_root))
    from patches.sglang_base_patches import BASE_PATCH_GROUPS

    root = Path(tempfile.mkdtemp(prefix="kda-stub-"))
    pkg = root / "sglang"
    for rel, rep in BASE_PATCH_GROUPS["kda-nvrtc-hooks"]:
        data = (src / rel).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
        assert data.count(rep.old) == 1, f"anchor mismatch in {rel}"
        patched = data.replace(rep.old, rep.new, 1)
        out = pkg / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(patched.encode("utf-8"))
    for kname, rel in (
        ("kda_verify_nvrtc.py", "kernels/ops/attention/kda_verify_nvrtc.py"),
        ("kda_fold_nvrtc.py", "kernels/ops/attention/linear/kda_fold_nvrtc.py"),
    ):
        out = pkg / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes((repo_root / "kernels" / kname).read_bytes().replace(b"\r\n", b"\n"))
    for d in [pkg, *[p for p in pkg.rglob("*") if p.is_dir()]]:
        (d / "__init__.py").touch()
    return str(root)


def errs(got, exact):
    d = (got.to(F64) - exact).abs()
    return d.mean().item(), d.max().item()


def close(got, exact, rtol, atol):
    return bool(((got.to(F64) - exact).abs() <= atol + rtol * exact.abs()).all())


# ------------------------------------------------------------------------------------------------ fold
def fold_exact(h0, rawv, rawk, gk, beta, slots, accept, trows, tsteps, null):
    out = h0.to(F64)  # a copy: h0 is fp32
    hv, h_k = h0.shape[2], rawk.shape[2]
    for j, s in enumerate(slots.tolist()):
        n = int(accept[j])
        if s <= null or n <= 0:
            continue
        h = h0[:, s].to(F64)  # [NL, HV, V, K]
        for t in range(n):
            k = rawk[:, s, :, t].to(F64).repeat_interleave(hv // h_k, dim=1)
            k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + EPS)
            h = h * torch.exp(gk[:, s, :, t].to(F64)).unsqueeze(-2)
            v = (rawv[:, s, :, t].to(F64) - (h * k.unsqueeze(-2)).sum(-1)) * beta[:, s, :, t].to(F64).unsqueeze(-1)
            h = h + v.unsqueeze(-1) * k.unsqueeze(-2)
            if trows is not None and int(trows[j]) > null and int(tsteps[j]) == t:
                out[:, int(trows[j])] = h
        out[:, s] = h
    return out


def fold_case(name, mods, *, nl, b, spare, hv=64, h_k=None, v=KD, k=KD, ring=16, track=False, null=-1, idx=torch.int64,
              edge=None, expect_fast=True, seed=0):
    spec, fast = mods
    g = torch.Generator(device="cuda").manual_seed(seed)
    h_k = h_k or hv
    s_dim = b + spare + (b if track else 0)

    def rn(*shape):
        return torch.randn(*shape, generator=g, device="cuda")

    h0 = rn(nl, s_dim, hv, v, k)
    if edge == "misaligned":  # a contiguous view at a 4-byte offset: not 16-byte aligned
        flat = torch.empty(h0.numel() + 1, device="cuda")
        flat[1:].copy_(h0.reshape(-1))
        h0 = flat[1:].view(nl, s_dim, hv, v, k)
    rawv = rn(nl, s_dim, hv, ring, v).to(BF)
    rawk = rn(nl, s_dim, h_k, ring, k).to(BF)
    gk = -5.0 * torch.sigmoid(rn(nl, s_dim, hv, ring, k) * 2.0 - 3.0)
    beta = torch.sigmoid(rn(nl, s_dim, hv, ring))
    perm = torch.randperm(s_dim, generator=g, device="cuda")
    slots = perm[:b].clone()
    accept = torch.randint(1, 10, (b,), generator=g, device="cuda")
    if edge == "idle":  # rows with no slot and rows with nothing accepted
        slots[0] = null
        accept[1 % b] = 0
        if b > 4:
            slots[b - 1] = null
            accept[b - 2] = 0
    if edge == "full":  # the whole ring accepted
        accept.fill_(ring)
    trows = tsteps = None
    if track:
        trows = perm[b + spare:b + spare + b].clone()  # track slots: no request's state slot
        tsteps = torch.randint(-1, 10, (b,), generator=g, device="cuda")  # -1: no snapshot; some beyond accept
        trows[::3] = null
        if b > 1:
            tsteps[1] = accept[1] - 1 if accept[1] > 0 else -1  # a snapshot on the last accepted step
    slots, accept = slots.to(idx), accept.to(torch.int32 if idx == torch.int64 else torch.int64)
    if track:
        trows, tsteps = trows.to(idx), tsteps.to(torch.int32)

    exact = fold_exact(h0, rawv, rawk, gk, beta, slots, accept, trows, tsteps, null)

    def run(enabled):
        fast.ENABLED = enabled
        before = dict(fast.STATS)
        st = h0.clone() if edge != "misaligned" else h0  # a clone would be aligned again
        if edge == "misaligned":
            keep = h0.clone()
        spec.commit_kda_replayssm_spec_all_layers(
            st, rawv, rawk, gk, beta, slots, accept, ring, h_k, trows, tsteps, True, null
        )
        torch.cuda.synchronize()
        took = fast.STATS.get("nvrtc", 0) - before.get("nvrtc", 0)
        if edge == "misaligned":
            out = st.clone()
            st.copy_(keep)
            return out, took
        return st, took

    ref, took0 = run(False)
    got, took1 = run(True)
    touched = torch.zeros(s_dim, dtype=torch.bool, device="cuda")
    for j, s in enumerate(slots.tolist()):
        if s > null and int(accept[j]) > 0:
            touched[s] = True
            if track and int(trows[j]) > null and 0 <= int(tsteps[j]) < int(accept[j]):
                touched[int(trows[j])] = True
    untouched = torch.equal(got[:, ~touched], h0[:, ~touched]) and torch.equal(ref[:, ~touched], h0[:, ~touched])
    e_ref, e_got = errs(ref, exact), errs(got, exact)
    ok = (
        took0 == 0
        and took1 == (1 if expect_fast else 0)
        and untouched
        and close(got, exact, 1e-4, 1e-4)
        and close(ref, exact, 1e-4, 1e-4)
        and e_got[0] <= 4 * e_ref[0] + 1e-12
        and e_got[1] <= 16 * e_ref[1] + 1e-12
    )
    if not expect_fast:
        ok = ok and torch.equal(got, ref)
    say(ok, f"fold {name}",
        f"nvrtc={'yes' if took1 else 'no'} untouched={untouched} err mean {e_got[0]:.2e} ({e_got[0] / max(e_ref[0], 1e-30):.2f}x triton)"
        f" max {e_got[1]:.2e} ({e_got[1] / max(e_ref[1], 1e-30):.2f}x) written slots {int(touched.sum())}/{s_dim}")


def run_fold(args):
    spec = importlib.import_module("sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode")
    fast = importlib.import_module("sglang.kernels.ops.attention.linear.kda_fold_nvrtc")
    mods = (spec, fast)
    nl, b = args.layers, args.requests
    fold_case(f"served shape: {nl} layers x {b} requests, track", mods, nl=nl, b=b, spare=4, track=True)
    fold_case("no track tensors", mods, nl=2, b=7, spare=3)
    fold_case("no slot / nothing accepted rows", mods, nl=2, b=9, spare=2, track=True, edge="idle", seed=1)
    fold_case("int32 slots, int64 accept", mods, nl=2, b=5, spare=1, track=True, idx=torch.int32, seed=2)
    fold_case("one request", mods, nl=1, b=1, spare=0, track=True, seed=3)
    fold_case("whole ring accepted", mods, nl=1, b=3, spare=1, edge="full", seed=4)
    fold_case("null id 0 (slot 0 is no slot)", mods, nl=2, b=6, spare=0, track=True, null=0, seed=5)
    fold_case("K=64 V=40, 12 value heads on 4 key heads", mods, nl=2, b=5, spare=2, hv=12, h_k=4, v=40, k=64, track=True, seed=6)
    fold_case("ring 9", mods, nl=1, b=4, spare=1, ring=9, seed=7)
    fold_case("misaligned state view -> Triton", mods, nl=1, b=3, spare=1, edge="misaligned", expect_fast=False, seed=8)
    fast.ENABLED = True
    print("fold paths:", fast.STATS)


# ------------------------------------------------------------------------------------------------ verify
def verify_exact(mixed, a, b, cw, cs, a_log, dt_bias, st, slots, lb, tl):
    n, h = slots.numel(), st.shape[1]
    c3 = mixed.shape[1]
    c = c3 // 3
    s = slots.clamp_min(0).long()
    seq = torch.cat([cs[s], mixed.reshape(n, tl, c3)], dim=1)  # [N, 3 + TL, 3C] bf16
    win = torch.stack([seq[:, t + 1:t + 4] for t in range(tl)], dim=1)  # [N, TL, 3, 3C], exact copies
    seqf, w = seq.to(F64), cw.to(F64)
    y = sum(seqf[:, j:j + tl] * w[:, j] for j in range(4))
    act = y * torch.sigmoid(y)
    aq, ak, av = (z.reshape(n, tl, h, KD) for z in act.split(c, dim=-1))
    q = aq / torch.sqrt((aq * aq).sum(-1, keepdim=True) + EPS) * KD**-0.5
    k = ak / torch.sqrt((ak * ak).sum(-1, keepdim=True) + EPS)
    gk = lb * torch.sigmoid(torch.exp(a_log.to(F64)).view(1, 1, h, 1)
                            * (a.reshape(n, tl, h, KD).to(F64) + dt_bias.to(F64).view(1, 1, h, KD)))
    be = torch.sigmoid(b.reshape(n, tl, h).to(F64))
    hs = st[s].to(F64)
    outs = []
    for t in range(tl):
        kt = k[:, t].unsqueeze(-2)
        hs = hs * torch.exp(gk[:, t]).unsqueeze(-2)
        u = (av[:, t] - (hs * kt).sum(-1)) * be[:, t].unsqueeze(-1)
        hs = hs + u.unsqueeze(-1) * kt
        outs.append((hs * q[:, t].unsqueeze(-2)).sum(-1))
    o = torch.stack(outs, dim=1) * (slots >= 0).view(n, 1, 1, 1)
    # rings as [N, H, TL, ...]
    return o.reshape(1, n * tl, h, KD), win, av.transpose(1, 2), ak.transpose(1, 2), gk.transpose(1, 2), be.transpose(1, 2)


class VerifyInputs:
    """One layer's verify inputs and output buffers in the engine's layouts (see _run_dspark_cutedsl_mtp)."""

    def __init__(self, *, n, h, tl, spare=2, ring=16, cache_steps=None, pad=0, seed=0, edge=None):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.n, self.h, self.tl, self.ring = n, h, tl, ring
        c = h * KD
        t = n * tl
        s = n + spare
        rows = n + 2  # conv-window cache rows; the last one is the discard row of padding requests
        steps = cache_steps or tl

        def rn(*shape):
            return torch.randn(*shape, generator=g, device="cuda")

        self.g = g
        self.mixed = rn(t, 3 * c).to(BF)
        if edge == "misaligned":
            flat = torch.empty(self.mixed.numel() + 1, dtype=BF, device="cuda")
            flat[1:].copy_(self.mixed.reshape(-1))
            self.mixed = flat[1:].view(t, 3 * c)
        self.a = rn(t, c).to(BF)
        if edge == "strided_gate":  # the gate input as every other column of a wider buffer
            wide = rn(t, 2 * c).to(BF)
            self.a = wide[:, ::2]
        self.b = rn(1, t, h).to(BF)
        self.cw = rn(3 * c, 4) * 0.1
        self.cs = rn(s, 3, 3 * c).to(BF)
        self.a_log = rn(h)
        self.dt_bias = rn(c)
        self.st = rn(s, h, KD, KD)
        self.scratch = torch.randperm(rows - 1, generator=g, device="cuda")[:n].to(torch.int32)
        self.slots = torch.randperm(s, generator=g, device="cuda")[:n].to(torch.int32)
        for i in range(pad):  # CUDA-graph padding rows: no slot, conv windows go to the discard row
            self.slots[n - 1 - i] = -1
            self.scratch[n - 1 - i] = rows - 1
        self.cu = torch.arange(0, t + 1, tl, device="cuda", dtype=torch.int32)
        self.lb = -5.0
        # output buffers start as random data, so a stray or missing write shows
        self.cwin0 = rn(rows, steps, 3, 3 * c).to(BF)
        self.rawv0 = rn(s, h, ring, KD).to(BF)
        self.rawk0 = rn(s, h, ring, KD).to(BF)
        self.gk0 = rn(s, h, ring, KD)
        self.beta0 = rn(s, h, ring)

    def call(self, mtp, bufs=None):
        """The engine wrapper's splits and views, then the hooked kernel entry point (or `mtp` itself when it is
        a function taking the same arguments)."""
        h, c = self.h, self.h * KD
        t = self.n * self.tl
        cwin, rawv, rawk, gk, beta = bufs or (self.cwin0.clone(), self.rawv0.clone(), self.rawk0.clone(),
                                              self.gk0.clone(), self.beta0.clone())
        x_q, x_k, x_v = (z.reshape(1, t, h, KD) for z in self.mixed.split([c, c, c], dim=-1))
        w_q, w_k, w_v = self.cw.split([c, c, c], dim=0)
        cs_q, cs_k, cs_v = (z.transpose(-1, -2) for z in self.cs.split([c, c, c], dim=-1))
        ic_q, ic_k, ic_v = cwin.transpose(-1, -2).split([c, c, c], dim=-2)
        fn = mtp if callable(mtp) else mtp.fused_kda_decode_mtp_dspark
        o = fn(
            x_q=x_q, x_k=x_k, x_v=x_v, w_q=w_q, w_k=w_k, w_v=w_v, cs_q=cs_q, cs_k=cs_k, cs_v=cs_v,
            g=self.a.reshape(1, t, h, KD), beta=self.b, A_log=self.a_log.reshape(-1), dt_bias=self.dt_bias.reshape(-1),
            recurrent_state=self.st, intermediate_ssm=None, intermediate_state_indices=self.scratch,
            intermediate_conv_q=ic_q, intermediate_conv_k=ic_k, intermediate_conv_v=ic_v,
            ssm_state_indices=self.slots, cu_seqlens=self.cu, lower_bound=self.lb, scale=KD**-0.5,
            replayssm_rawv=rawv, replayssm_rawk=rawk, replayssm_g=gk, replayssm_beta=beta,
        )
        return o, cwin, rawv, rawk, gk, beta

    def judge(self, outs, with_o=True):
        """(ok, text, o error) for one kernel's outputs against float64 and the untouched-memory rule."""
        o, cwin, rawv, rawk, gk, beta = outs
        tl = self.tl
        eo, win, av, ak, egk, ebe = verify_exact(self.mixed, self.a, self.b, self.cw, self.cs, self.a_log,
                                                  self.dt_bias, self.st, self.slots, self.lb, tl)
        valid = self.slots >= 0
        rows, sl = self.scratch[valid].long(), self.slots[valid].long()
        own_c = torch.zeros_like(cwin, dtype=torch.bool)
        own_c[rows, :tl] = True
        own_r = torch.zeros(self.rawv0.shape[0], self.h, self.ring, dtype=torch.bool, device="cuda")
        own_r[sl, :, :tl] = True
        checks = {
            "o": close(o, eo, 0.01, 1e-4) if with_o else True,
            "conv windows exact": torch.equal(cwin[rows, :tl], win[valid]),
            "conv windows elsewhere untouched": torch.equal(cwin[~own_c], self.cwin0[~own_c]),
            "rawv": close(rawv[sl, :, :tl], av[valid], 0.01, 1e-4),
            "rawk": close(rawk[sl, :, :tl], ak[valid], 0.01, 1e-4),
            "gk": close(gk[sl, :, :tl], egk[valid], 0.01, 1e-4),
            "beta": close(beta[sl, :, :tl], ebe[valid], 0.01, 1e-4),
            "rings elsewhere untouched": all(
                torch.equal(r[~own_r], r0[~own_r])
                for r, r0 in ((rawv, self.rawv0), (rawk, self.rawk0), (gk, self.gk0), (beta, self.beta0))
            ),
        }
        bad = [k for k, v in checks.items() if not v]
        return not bad, ("bad: " + ", ".join(bad)) if bad else "", errs(o, eo) if with_o else (0.0, 0.0)


def verify_case(name, mods, expect_fast=True, **kw):
    mtp, fast = mods
    inp = VerifyInputs(**kw)
    if not expect_fast:
        # A layout the NVRTC kernels refuse. The engine's CuTe kernel has no say here (it raises on a misaligned
        # buffer itself), so only the refusal is checked: None returned, nothing written.
        fast.ENABLED = True
        outs = inp.call(lambda *, intermediate_ssm, **k: fast.try_verify(**k))
        torch.cuda.synchronize()
        same = all(torch.equal(a, b) for a, b in zip(outs[1:], (inp.cwin0, inp.rawv0, inp.rawk0, inp.gk0, inp.beta0)))
        say(outs[0] is None and same, f"verify {name}", f"returned None={outs[0] is None} buffers untouched={same}")
        return

    def run(enabled):
        fast.ENABLED = enabled
        before = fast.STATS.get("nvrtc", 0)
        outs = inp.call(mtp)
        torch.cuda.synchronize()
        return outs, fast.STATS.get("nvrtc", 0) - before

    ref, took0 = run(False)
    got, took1 = run(True)
    ok_ref, why_ref, e_ref = inp.judge(ref)
    ok_got, why_got, e_got = inp.judge(got)
    ok = ok_ref and ok_got and took0 == 0 and took1 == (1 if expect_fast else 0) and e_got[0] <= 3 * e_ref[0] + 1e-12
    say(ok, f"verify {name}",
        f"nvrtc={'yes' if took1 else 'no'} o err mean {e_got[0]:.2e} ({e_got[0] / max(e_ref[0], 1e-30):.2f}x cute)"
        f" max {e_got[1]:.2e} ({e_got[1] / max(e_ref[1], 1e-30):.2f}x)"
        + (f"  nvrtc {why_got}" if why_got else "") + (f"  cute {why_ref}" if why_ref else ""))


def verify_graph_case(mods, *, n, h, tl):
    """Capture the NVRTC call in a CUDA graph (as the engine's decode runs), change every input in place, replay."""
    mtp, fast = mods
    fast.ENABLED = True
    inp = VerifyInputs(n=n, h=h, tl=tl, spare=3, pad=1, seed=11)
    bufs = (inp.cwin0.clone(), inp.rawv0.clone(), inp.rawk0.clone(), inp.gk0.clone(), inp.beta0.clone())
    inp.call(mtp)  # build the kernels outside the capture
    torch.cuda.synchronize()
    before = fast.STATS.get("nvrtc", 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o = inp.call(mtp, bufs)[0]
    captured = fast.STATS.get("nvrtc", 0) - before
    g = inp.g
    for z in (inp.mixed, inp.a, inp.b, inp.cs):
        z.copy_(torch.randn(z.shape, generator=g, device="cuda").to(BF))
    inp.st.copy_(torch.randn(inp.st.shape, generator=g, device="cuda"))
    s = inp.st.shape[0]
    inp.slots.copy_(torch.randperm(s, generator=g, device="cuda")[:n].to(torch.int32))
    inp.slots[0] = -1  # the padding row moves
    rows = inp.cwin0.shape[0]
    inp.scratch.copy_(torch.randperm(rows - 1, generator=g, device="cuda")[:n].to(torch.int32))
    inp.scratch[0] = rows - 1
    for buf, init in zip(bufs, (inp.cwin0, inp.rawv0, inp.rawk0, inp.gk0, inp.beta0)):
        buf.copy_(init)
    graph.replay()
    torch.cuda.synchronize()
    ok, why, e = inp.judge((o, *bufs))
    say(ok and captured == 1, f"verify CUDA graph replay with new inputs ({n} requests x {tl})",
        f"captured nvrtc={'yes' if captured else 'no'} o err mean {e[0]:.2e} max {e[1]:.2e} {why}")


def run_prep(args):
    """Kernel 1 of the verify pair alone (any GPU from sm_80): the conv windows and the four rings, written into
    engine-layout buffers through the real `try_verify`; o is not computed. For machines without a B200 / B300."""
    fast = importlib.import_module("sglang.kernels.ops.attention.kda_verify_nvrtc")
    built = {}
    fast._module = lambda tl: built.get(tl) or built.setdefault(tl, fast._Module(tl, prep_only=True))
    fast.ENABLED = True

    def entry(*, intermediate_ssm, **kw):
        return fast.try_verify(**kw)

    cases = [
        ("16 requests x 8 tokens, 64 heads, ring 16", dict(n=16, h=64, tl=8, seed=16), True),
        ("1 request", dict(n=1, h=64, tl=8, spare=0, seed=1), True),
        ("9 requests, 2 padding rows", dict(n=9, h=64, tl=8, pad=2, seed=2), True),
        ("3 requests x 2 tokens, 2 heads", dict(n=3, h=2, tl=2, seed=3), True),
        ("7 requests x 5 tokens, 12 heads", dict(n=7, h=12, tl=5, pad=1, seed=4), True),
        ("conv-window cache with 12 steps per row, ring 9", dict(n=5, h=64, tl=8, cache_steps=12, ring=9, seed=5), True),
        ("gate input not contiguous (copied)", dict(n=4, h=64, tl=8, edge="strided_gate", seed=6), True),
        ("misaligned token buffer -> refused", dict(n=4, h=64, tl=8, edge="misaligned", seed=7), False),
    ]
    for name, kw, expect in cases:
        inp = VerifyInputs(**kw)
        outs = inp.call(entry)
        torch.cuda.synchronize()
        if not expect:
            same = all(torch.equal(a, b) for a, b in zip(outs[1:], (inp.cwin0, inp.rawv0, inp.rawk0, inp.gk0, inp.beta0)))
            say(outs[0] is None and same, f"prep {name}", f"returned None={outs[0] is None} buffers untouched={same}")
            continue
        if outs[0] is None:
            say(False, f"prep {name}", "try_verify refused the engine layout")
            continue
        ok, why, _ = inp.judge(outs, with_o=False)
        say(ok, f"prep {name}", why)
    print("verify paths:", fast.STATS)


def run_verify(args):
    major = torch.cuda.get_device_capability()[0]
    if major < 10:
        print(f"verify: the pair needs sm_100+ (this GPU is {torch.cuda.get_device_name()}); testing kernel 1 alone")
        return run_prep(args)
    mtp = importlib.import_module("sglang.kernels.ops.attention.kda_decode_mtp")
    fast = importlib.import_module("sglang.kernels.ops.attention.kda_verify_nvrtc")
    mods = (mtp, fast)
    for n in sorted({16, 32, 48, args.requests}):
        verify_case(f"served shape: {n} requests x 8 tokens, 64 heads, ring 16", mods, n=n, h=64, tl=8, seed=n)
    verify_case("v15.1 served shape: 32 requests x 10 tokens, 64 heads, ring 16", mods, n=32, h=64, tl=10, seed=110)
    verify_case("v15.1 column-split FFMA2: 16 requests x 12 tokens, 64 heads, ring 16", mods, n=16, h=64, tl=12, seed=112)
    verify_case("1 request", mods, n=1, h=64, tl=8, spare=0, seed=1)
    verify_case("49 requests, 2 padding rows", mods, n=49, h=64, tl=8, pad=2, seed=2)
    verify_case("3 requests x 2 tokens, 2 heads", mods, n=3, h=2, tl=2, seed=3)
    verify_case("7 requests x 5 tokens, 12 heads", mods, n=7, h=12, tl=5, pad=1, seed=4)
    verify_case("conv-window cache with 12 steps per row, ring 9", mods, n=5, h=64, tl=8, cache_steps=12, ring=9, seed=5)
    verify_case("gate input not contiguous (copied)", mods, n=4, h=64, tl=8, edge="strided_gate", seed=6)
    verify_case("misaligned token buffer -> refused", mods, n=4, h=64, tl=8, edge="misaligned", expect_fast=False, seed=7)
    verify_graph_case(mods, n=17, h=64, tl=8)
    fast.ENABLED = True
    print("verify paths:", fast.STATS)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("which", nargs="?", default="all", choices=("all", "fold", "verify"))
    ap.add_argument("--stub", type=Path, help="pristine sglang package dir; test the layer's files as a stub package")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--requests", type=int, default=16)
    args = ap.parse_args()
    if args.stub:
        sys.path.insert(0, stub_tree(args.stub))
    print(f"GPU: {torch.cuda.get_device_name()} sm_{''.join(map(str, torch.cuda.get_device_capability()))}, torch {torch.__version__}")
    if args.which in ("all", "fold"):
        run_fold(args)
    if args.which in ("all", "verify"):
        run_verify(args)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: ' + '; '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
