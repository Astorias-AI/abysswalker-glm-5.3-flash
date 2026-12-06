"""Fused Triton kernels for DFlash2 Turbo verify statistics, bonus preparation, and anti-repetition guard.

Contains four zero-sync CUDA kernels:
  1. `fused_verify_stats`:
     2-stage Split-V (`SPLIT_V=4`) + `exp2` kernel computing `(z_max, argmax_tok, lse, lse_raw, neginf_cnt)`
     over `step_logits[:, :, :org_vocab]` in ONE HBM pass (zero `[bs, gamma, V]` FP32 temp allocation,
     zero mutation of `next_token_logits`, zero GPU-CPU syncs; `lse_raw` provides exact pre-`min_p`
     `p_max_raw = exp(-lse_raw)` for Entropy-Aware Dual-Regime Acceptance at zero extra HBM cost).
  2. `fused_bonus_prepare`:
     2-stage Split-V (`SPLIT_V=4`) kernel reading strided `logits_3d[row, accept_len[row], :org_vocab]`
     directly (zero `index_select` copy!) to produce normalized/min_p-filtered `probs [bs, vocab]`,
     `argmax_tok [bs]`, and `has_nan [bs]` in a single fused launch (~35-50 us vs ~350 us eager PyTorch).
  3. `fused_repeat_guard_check`:
     Single-launch multi-scale ring-buffer repeat/anadiplosis/streak check across all 4 windows
     (`tok_ring[64]`, `bi_ring[64]` with tight `LOCAL_BI_WIN=32` age check, `tri_ring[256]` with
     `LOCAL_TRI_WIN=48` age check, `bg_ring[2048]` 63-bit 4-gram hash) + `consec_ng` streak +
     `intra_tri_hit` + `abab_stutter` + sticky severe + cooldown (~18 us).
     Outputs split masks: `prose_repeat` (entropy-gated for `p_max_raw < P_HI`), `severe_repeat`
     (unconditional exact lossless), `watch_repeat` (first 4-gram echo), and `hard_repeat`
     (unconditional pure target bonus sample).
  4. `fused_repeat_guard_commit`:
     Single-launch in-place ring update writing ONLY the `<= block_size` committed slots and advancing
     `pos`, `last_seq_len`, `last_tok`, `prev2_tok`, `prev3_tok`, `anad_recent`, `cooldown`, and
     exact `ng_streak` (~10 us).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False


_LOG2E = 1.4426950408889634


def _next_pow2(n: int) -> int:
    n = max(1, int(n))
    return 1 << (n - 1).bit_length()


if _HAS_TRITON:

    @triton.jit
    def _fused_verify_stats_stage1_kernel(
        logits_ptr,
        temps_ptr,
        part_m_ptr,
        part_arg_ptr,
        part_s_ptr,
        part_flags_ptr,
        part_ninf_ptr,
        stride_b,
        stride_g,
        stride_v,
        gamma,
        org_vocab,
        chunk_size,
        SPLIT_V: tl.constexpr,
        COUNT_NINF: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        split_id = tl.program_id(1)
        b = row_id // gamma
        g = row_id % gamma

        v_start = split_id * chunk_size
        v_end = tl.minimum(v_start + chunk_size, org_vocab)

        row_base = logits_ptr + b.to(tl.int64) * stride_b + g.to(tl.int64) * stride_g
        temp = tl.load(temps_ptr + b).to(tl.float32)
        inv_t_log2 = 1.4426950408889634 / tl.maximum(temp, 1e-5)

        neg_inf = float("-inf")
        pos_inf = float("inf")
        m = tl.full((), neg_inf, dtype=tl.float32)
        m_idx = tl.full((), 0, dtype=tl.int64)
        s = tl.full((), 0.0, dtype=tl.float32)
        has_nan_vec = tl.zeros((BLOCK_V,), dtype=tl.int32)
        has_pinf_vec = tl.zeros((BLOCK_V,), dtype=tl.int32)
        ninf_vec = tl.zeros((BLOCK_V,), dtype=tl.int32)

        offs_base = tl.arange(0, BLOCK_V)
        num_blocks = tl.cdiv(tl.maximum(v_end - v_start, 0), BLOCK_V)

        for blk in range(0, num_blocks):
            offs = v_start + blk * BLOCK_V + offs_base
            in_bounds = offs < v_end
            x = tl.load(
                row_base + offs.to(tl.int64) * stride_v, mask=in_bounds, other=neg_inf
            ).to(tl.float32)

            is_nan = (x != x) & in_bounds
            is_pinf = (x == pos_inf) & in_bounds
            is_ninf = (x == neg_inf) & in_bounds
            has_nan_vec = has_nan_vec | is_nan.to(tl.int32)
            has_pinf_vec = has_pinf_vec | is_pinf.to(tl.int32)
            if COUNT_NINF:
                ninf_vec += is_ninf.to(tl.int32)

            x_clean = tl.where(in_bounds & (~is_nan) & (~is_pinf), x, neg_inf)
            b_max, b_arg = tl.max(x_clean, axis=0, return_indices=True)
            better = b_max > m
            old_m = m
            m = tl.where(better, b_max, m)
            m_idx = tl.where(better, (v_start + blk * BLOCK_V + b_arg).to(tl.int64), m_idx)

            safe_diff = tl.where(
                better & (old_m > neg_inf),
                tl.maximum((old_m - m) * inv_t_log2, -115.0),
                0.0,
            )
            scale_old = tl.where(
                better & (old_m > neg_inf),
                tl.math.exp2(safe_diff),
                tl.where(better, 0.0, 1.0),
            )
            s = s * scale_old
            is_fin = in_bounds & (~is_nan) & (~is_pinf) & (~is_ninf) & (m > neg_inf)
            rel = tl.where(is_fin, (x_clean - m) * inv_t_log2, -115.0)
            terms = tl.where(is_fin, tl.math.exp2(tl.maximum(rel, -115.0)), 0.0)
            s += tl.sum(terms, axis=0)

        has_nan = tl.sum(has_nan_vec, axis=0)
        has_pinf = tl.sum(has_pinf_vec, axis=0)
        out_idx = row_id * SPLIT_V + split_id
        flags = (has_nan != 0).to(tl.int32) | ((has_pinf != 0).to(tl.int32) << 1)
        tl.store(part_m_ptr + out_idx, m)
        tl.store(part_arg_ptr + out_idx, m_idx)
        tl.store(part_s_ptr + out_idx, s)
        tl.store(part_flags_ptr + out_idx, flags)
        if COUNT_NINF:
            ninf_cnt = tl.sum(ninf_vec, axis=0)
            tl.store(part_ninf_ptr + out_idx, ninf_cnt)

    @triton.jit
    def _fused_verify_stats_stage2_kernel(
        part_m_ptr,
        part_arg_ptr,
        part_s_ptr,
        part_flags_ptr,
        part_ninf_ptr,
        temps_ptr,
        z_max_ptr,
        argmax_ptr,
        lse_ptr,
        lse_raw_ptr,
        ninf_ptr,
        gamma,
        SPLIT_V: tl.constexpr,
        COUNT_NINF: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        b = row_id // gamma
        temp = tl.load(temps_ptr + b).to(tl.float32)
        inv_t_log2 = 1.4426950408889634 / tl.maximum(temp, 1e-5)

        base = row_id * SPLIT_V
        neg_inf = float("-inf")
        m = tl.full((), neg_inf, dtype=tl.float32)
        m_idx = tl.full((), 0, dtype=tl.int64)
        flags = tl.full((), 0, dtype=tl.int32)
        ninf_cnt = tl.full((), 0, dtype=tl.int32)

        for sp in tl.static_range(0, SPLIT_V):
            pm = tl.load(part_m_ptr + base + sp)
            parg = tl.load(part_arg_ptr + base + sp)
            pf = tl.load(part_flags_ptr + base + sp)
            flags = flags | pf
            if COUNT_NINF:
                ninf_cnt += tl.load(part_ninf_ptr + base + sp)
            better = pm > m
            m = tl.where(better, pm, m)
            m_idx = tl.where(better, parg, m_idx)

        s = tl.full((), 0.0, dtype=tl.float32)
        for sp in tl.static_range(0, SPLIT_V):
            pm = tl.load(part_m_ptr + base + sp)
            ps = tl.load(part_s_ptr + base + sp)
            valid = (pm > neg_inf) & (m > neg_inf)
            diff = tl.where(valid, tl.maximum((pm - m) * inv_t_log2, -115.0), -115.0)
            s += tl.where(valid, ps * tl.math.exp2(diff), 0.0)

        nan_t = tl.full((), float("nan"), dtype=tl.float32)
        pinf_t = tl.full((), float("inf"), dtype=tl.float32)
        ninf_t = tl.full((), float("-inf"), dtype=tl.float32)
        zero_i64 = tl.full((), 0, dtype=tl.int64)

        is_nan_row = (flags & 1) != 0
        is_pinf_row = (~is_nan_row) & ((flags & 2) != 0)
        is_empty_row = (~is_nan_row) & (~is_pinf_row) & ((m == neg_inf) | (s <= 0.0))

        log_s = tl.log(tl.maximum(s, 1e-30))
        out_zmax = tl.where(
            is_nan_row, nan_t, tl.where(is_pinf_row, pinf_t, tl.where(is_empty_row, ninf_t, m))
        )
        out_lse = tl.where(
            is_nan_row | is_pinf_row, nan_t, tl.where(is_empty_row, ninf_t, log_s)
        )
        out_arg = tl.where(is_nan_row | is_empty_row, zero_i64, m_idx)

        tl.store(z_max_ptr + row_id, out_zmax)
        tl.store(argmax_ptr + row_id, out_arg)
        tl.store(lse_raw_ptr + row_id, out_lse)
        tl.store(lse_ptr + row_id, out_lse)
        tl.store(ninf_ptr + row_id, ninf_cnt)

    @triton.jit
    def _fused_verify_stats_minp_pass2_kernel(
        logits_ptr,
        temps_ptr,
        min_ps_ptr,
        z_max_ptr,
        lse_ptr,
        stride_b,
        stride_g,
        stride_v,
        gamma,
        org_vocab,
        BLOCK_V: tl.constexpr,
    ):
        row_id = tl.program_id(0)
        b = row_id // gamma
        g = row_id % gamma
        mp = tl.load(min_ps_ptr + b).to(tl.float32)
        mp = tl.minimum(tl.maximum(mp, 0.0), 1.0)
        if mp <= 0.0:
            return
        m = tl.load(z_max_ptr + row_id).to(tl.float32)
        # Skip NaN, +inf, or -inf rows (already finalized in stage2)
        if (m != m) | (m == float("inf")) | (m == float("-inf")):
            return
        temp = tl.load(temps_ptr + b).to(tl.float32)
        t_safe = tl.maximum(temp, 1e-5)
        inv_t = 1.0 / t_safe
        inv_t_log2 = 1.4426950408889634 / t_safe
        log_mp = tl.log(tl.maximum(mp, 1e-12))

        row_base = logits_ptr + b.to(tl.int64) * stride_b + g.to(tl.int64) * stride_g
        offs_base = tl.arange(0, BLOCK_V)
        num_blocks = tl.cdiv(org_vocab, BLOCK_V)
        neg_inf = float("-inf")
        s = tl.full((), 0.0, dtype=tl.float32)
        for blk in range(0, num_blocks):
            offs = blk * BLOCK_V + offs_base
            in_bounds = offs < org_vocab
            x = tl.load(
                row_base + offs.to(tl.int64) * stride_v, mask=in_bounds, other=neg_inf
            ).to(tl.float32)
            dx = x - m
            keep = in_bounds & (x > neg_inf) & ((dx * inv_t) >= log_mp)
            terms = tl.where(
                keep, tl.math.exp2(tl.maximum(dx * inv_t_log2, -115.0)), 0.0
            )
            s += tl.sum(terms, axis=0)
        out_lse = tl.where(s <= 0.0, neg_inf, tl.log(tl.maximum(s, 1e-30)))
        tl.store(lse_ptr + row_id, out_lse)

    @triton.jit
    def _fused_bonus_stage1_kernel(
        logits_ptr,
        accept_len_ptr,
        temps_ptr,
        part_m_ptr,
        part_arg_ptr,
        part_s_ptr,
        part_flags_ptr,
        stride_b,
        stride_k,
        stride_v,
        block_size,
        org_vocab,
        chunk_size,
        SPLIT_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        b = tl.program_id(0)
        split_id = tl.program_id(1)
        acc = tl.load(accept_len_ptr + b).to(tl.int64)
        acc = tl.minimum(tl.maximum(acc, 0), block_size - 1)

        v_start = split_id * chunk_size
        v_end = tl.minimum(v_start + chunk_size, org_vocab)

        row_base = logits_ptr + b.to(tl.int64) * stride_b + acc * stride_k
        temp = tl.load(temps_ptr + b).to(tl.float32)
        inv_t_log2 = 1.4426950408889634 / tl.maximum(temp, 1e-5)

        neg_inf = float("-inf")
        pos_inf = float("inf")
        m = tl.full((), neg_inf, dtype=tl.float32)
        m_idx = tl.full((), 0, dtype=tl.int64)
        s = tl.full((), 0.0, dtype=tl.float32)
        has_nan_vec = tl.zeros((BLOCK_V,), dtype=tl.int32)
        has_pinf_vec = tl.zeros((BLOCK_V,), dtype=tl.int32)

        offs_base = tl.arange(0, BLOCK_V)
        num_blocks = tl.cdiv(tl.maximum(v_end - v_start, 0), BLOCK_V)

        for blk in range(0, num_blocks):
            offs = v_start + blk * BLOCK_V + offs_base
            in_bounds = offs < v_end
            x = tl.load(
                row_base + offs.to(tl.int64) * stride_v, mask=in_bounds, other=neg_inf
            ).to(tl.float32)

            is_nan = (x != x) & in_bounds
            is_pinf = (x == pos_inf) & in_bounds
            is_ninf = (x == neg_inf) & in_bounds
            has_nan_vec = has_nan_vec | is_nan.to(tl.int32)
            has_pinf_vec = has_pinf_vec | is_pinf.to(tl.int32)

            x_clean = tl.where(in_bounds & (~is_nan) & (~is_pinf), x, neg_inf)
            b_max, b_arg = tl.max(x_clean, axis=0, return_indices=True)
            better = b_max > m
            old_m = m
            m = tl.where(better, b_max, m)
            m_idx = tl.where(better, (v_start + blk * BLOCK_V + b_arg).to(tl.int64), m_idx)

            safe_diff = tl.where(
                better & (old_m > neg_inf),
                tl.maximum((old_m - m) * inv_t_log2, -115.0),
                0.0,
            )
            scale_old = tl.where(
                better & (old_m > neg_inf),
                tl.math.exp2(safe_diff),
                tl.where(better, 0.0, 1.0),
            )
            s = s * scale_old
            is_fin = in_bounds & (~is_nan) & (~is_pinf) & (~is_ninf) & (m > neg_inf)
            rel = tl.where(is_fin, (x_clean - m) * inv_t_log2, -115.0)
            terms = tl.where(is_fin, tl.math.exp2(tl.maximum(rel, -115.0)), 0.0)
            s += tl.sum(terms, axis=0)

        has_nan = tl.sum(has_nan_vec, axis=0)
        has_pinf = tl.sum(has_pinf_vec, axis=0)
        out_idx = b * SPLIT_V + split_id
        flags = (has_nan != 0).to(tl.int32) | ((has_pinf != 0).to(tl.int32) << 1)
        tl.store(part_m_ptr + out_idx, m)
        tl.store(part_arg_ptr + out_idx, m_idx)
        tl.store(part_s_ptr + out_idx, s)
        tl.store(part_flags_ptr + out_idx, flags)

    @triton.jit
    def _fused_bonus_stage2_kernel(
        part_m_ptr,
        part_arg_ptr,
        part_s_ptr,
        part_flags_ptr,
        temps_ptr,
        row_m_ptr,
        row_inv_s_ptr,
        argmax_ptr,
        has_nan_ptr,
        bad_row_ptr,
        SPLIT_V: tl.constexpr,
    ):
        b = tl.program_id(0)
        temp = tl.load(temps_ptr + b).to(tl.float32)
        inv_t_log2 = 1.4426950408889634 / tl.maximum(temp, 1e-5)

        base = b * SPLIT_V
        neg_inf = float("-inf")
        m = tl.full((), neg_inf, dtype=tl.float32)
        m_idx = tl.full((), 0, dtype=tl.int64)
        flags = tl.full((), 0, dtype=tl.int32)
        for sp in tl.static_range(0, SPLIT_V):
            pm = tl.load(part_m_ptr + base + sp)
            parg = tl.load(part_arg_ptr + base + sp)
            flags = flags | tl.load(part_flags_ptr + base + sp)
            better = pm > m
            m = tl.where(better, pm, m)
            m_idx = tl.where(better, parg, m_idx)

        s = tl.full((), 0.0, dtype=tl.float32)
        for sp in tl.static_range(0, SPLIT_V):
            pm = tl.load(part_m_ptr + base + sp)
            ps = tl.load(part_s_ptr + base + sp)
            valid = (pm > neg_inf) & (m > neg_inf)
            diff = tl.where(valid, tl.maximum((pm - m) * inv_t_log2, -115.0), -115.0)
            s += tl.where(valid, ps * tl.math.exp2(diff), 0.0)

        is_nan = (flags & 1) != 0
        is_pinf = (flags & 2) != 0
        bad = is_nan | is_pinf | (m == neg_inf) | (s <= 0.0)
        out_arg = tl.where(bad, tl.full((), 0, dtype=tl.int64), m_idx)
        inv_s = tl.where(bad, 0.0, 1.0 / tl.maximum(s, 1e-30))
        tl.store(row_m_ptr + b, tl.where(bad, 0.0, m))
        tl.store(row_inv_s_ptr + b, inv_s)
        tl.store(argmax_ptr + b, out_arg)
        tl.store(has_nan_ptr + b, is_nan)
        tl.store(bad_row_ptr + b, bad)

    @triton.jit
    def _fused_bonus_write_probs_kernel(
        logits_ptr,
        accept_len_ptr,
        temps_ptr,
        min_ps_ptr,
        row_m_ptr,
        row_inv_s_ptr,
        argmax_ptr,
        bad_row_ptr,
        probs_ptr,
        part_mp_sum_ptr,
        stride_b,
        stride_k,
        stride_v,
        probs_stride_b,
        block_size,
        vocab,
        org_vocab,
        chunk_size,
        HAS_MIN_P: tl.constexpr,
        SPLIT_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        b = tl.program_id(0)
        split_id = tl.program_id(1)
        acc = tl.load(accept_len_ptr + b).to(tl.int64)
        acc = tl.minimum(tl.maximum(acc, 0), block_size - 1)
        bad = tl.load(bad_row_ptr + b) != 0
        m = tl.load(row_m_ptr + b).to(tl.float32)
        inv_s = tl.load(row_inv_s_ptr + b).to(tl.float32)
        arg_tok = tl.load(argmax_ptr + b).to(tl.int64)
        temp = tl.load(temps_ptr + b).to(tl.float32)
        t_safe = tl.maximum(temp, 1e-5)
        inv_t = 1.0 / t_safe
        inv_t_log2 = 1.4426950408889634 / t_safe

        mp = 0.0
        log_mp = -1e9
        if HAS_MIN_P:
            mp = tl.load(min_ps_ptr + b).to(tl.float32)
            mp = tl.minimum(tl.maximum(mp, 0.0), 1.0)
            if mp > 0.0:
                log_mp = tl.log(tl.maximum(mp, 1e-12))

        v_start = split_id * chunk_size
        v_end = tl.minimum(v_start + chunk_size, vocab)
        row_base = logits_ptr + b.to(tl.int64) * stride_b + acc * stride_k
        out_base = probs_ptr + b.to(tl.int64) * probs_stride_b

        offs_base = tl.arange(0, BLOCK_V)
        num_blocks = tl.cdiv(tl.maximum(v_end - v_start, 0), BLOCK_V)
        neg_inf = float("-inf")
        mp_sum = tl.full((), 0.0, dtype=tl.float32)

        for blk in range(0, num_blocks):
            offs = v_start + blk * BLOCK_V + offs_base
            in_vocab = offs < v_end
            in_org = offs < org_vocab
            if bad:
                p = tl.where(offs.to(tl.int64) == arg_tok, 1.0, 0.0).to(tl.float32)
            else:
                x = tl.load(
                    row_base + offs.to(tl.int64) * stride_v, mask=in_org, other=neg_inf
                ).to(tl.float32)
                dx = x - m
                valid = in_org & (x > neg_inf)
                if HAS_MIN_P:
                    if mp > 0.0:
                        valid = valid & ((dx * inv_t) >= log_mp)
                p = tl.where(
                    valid,
                    tl.math.exp2(tl.maximum(dx * inv_t_log2, -115.0)) * inv_s,
                    0.0,
                )
            if HAS_MIN_P:
                mp_sum += tl.sum(tl.where(in_vocab, p, 0.0), axis=0)
            tl.store(out_base + offs.to(tl.int64), p, mask=in_vocab)

        if HAS_MIN_P:
            tl.store(part_mp_sum_ptr + b * SPLIT_V + split_id, mp_sum)

    @triton.jit
    def _fused_bonus_renorm_minp_kernel(
        probs_ptr,
        part_mp_sum_ptr,
        min_ps_ptr,
        bad_row_ptr,
        probs_stride_b,
        vocab,
        chunk_size,
        SPLIT_V: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        b = tl.program_id(0)
        split_id = tl.program_id(1)
        mp = tl.load(min_ps_ptr + b).to(tl.float32)
        if (mp <= 0.0) | (tl.load(bad_row_ptr + b) != 0):
            return
        base = b * SPLIT_V
        tot = tl.full((), 0.0, dtype=tl.float32)
        for sp in tl.static_range(0, SPLIT_V):
            tot += tl.load(part_mp_sum_ptr + base + sp)
        if tot <= 0.0:
            return
        inv_tot = 1.0 / tl.maximum(tot, 1e-30)
        v_start = split_id * chunk_size
        v_end = tl.minimum(v_start + chunk_size, vocab)
        out_base = probs_ptr + b.to(tl.int64) * probs_stride_b
        offs_base = tl.arange(0, BLOCK_V)
        num_blocks = tl.cdiv(tl.maximum(v_end - v_start, 0), BLOCK_V)
        for blk in range(0, num_blocks):
            offs = v_start + blk * BLOCK_V + offs_base
            in_vocab = offs < v_end
            p = tl.load(out_base + offs.to(tl.int64), mask=in_vocab, other=0.0)
            tl.store(out_base + offs.to(tl.int64), p * inv_tot, mask=in_vocab)

    @triton.jit
    def _repeat_guard_check_kernel(
        rows_ptr,
        pref_ptr,
        cand_ptr,
        rid_reset_ptr,
        tok_ring_ptr,
        bi_ring_ptr,
        tri_ring_ptr,
        bg_ring_ptr,
        tok_pos_ptr,
        bi_pos_ptr,
        tri_pos_ptr,
        bg_pos_ptr,
        last_seq_len_ptr,
        last_tok_ptr,
        prev2_ptr,
        prev3_ptr,
        cooldown_ptr,
        anad_recent_ptr,
        ng_streak_ptr,
        out_prose_repeat_ptr,
        out_severe_repeat_ptr,
        out_watch_repeat_ptr,
        out_hard_repeat_ptr,
        out_severe_pos_ptr,
        out_anad_pos_ptr,
        out_consec_ng_ptr,
        out_tri_repeat_ptr,
        out_self_loop_ptr,
        out_tri_burst_ptr,
        cand_stride_b,
        cand_stride_k,
        gamma,
        W_TOK: tl.constexpr,
        W_BI: tl.constexpr,
        W_TRI: tl.constexpr,
        W_BG: tl.constexpr,
        LOCAL_BI_WIN: tl.constexpr,
        LOCAL_BI_MIN_CNT: tl.constexpr,
        LOCAL_TRI_WIN: tl.constexpr,
        LOCAL_NG_WIN: tl.constexpr,
        LOCAL_NG_MIN_CNT: tl.constexpr,
        NGRAM: tl.constexpr,
        TOK_MIN_CNT: tl.constexpr,
        BI_MIN_CNT: tl.constexpr,
        TRI_MIN_CNT: tl.constexpr,
        BG_MIN_CNT: tl.constexpr,
        SEVERE_CNT: tl.constexpr,
        CONSEC_NG_SEVERE: tl.constexpr,
        HARD_BG_CNT: tl.constexpr,
        CONSEC_NG_HARD: tl.constexpr,
        ECHO_DIST: tl.constexpr,
        HAS_RID_RESET: tl.constexpr,
        GAMMA_P2: tl.constexpr,
        LOCAL_NG_P2: tl.constexpr,
        RING_BLK: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.load(rows_ptr + b).to(tl.int64)
        pref = tl.load(pref_ptr + b).to(tl.int64)
        cand_row = cand_ptr + b.to(tl.int64) * cand_stride_b
        anchor = tl.load(cand_row).to(tl.int32)

        l_seq = tl.load(last_seq_len_ptr + r).to(tl.int64)
        l_tok = tl.load(last_tok_ptr + r).to(tl.int32)
        rid_rst = tl.full((), False, dtype=tl.int1)
        if HAS_RID_RESET:
            rid_rst = tl.load(rid_reset_ptr + b) != 0
        reset = (pref != l_seq) | (anchor != l_tok) | rid_rst

        tok_base = tok_ring_ptr + r * W_TOK
        bi_base = bi_ring_ptr + r * W_BI
        tri_base = tri_ring_ptr + r * W_TRI
        bg_base = bg_ring_ptr + r * W_BG

        if reset:
            # Bounded ring scans use valid_* = min(cur_*_pos, W_*), eliminating 64KB zero-fill on reset!
            tl.store(tok_base, anchor)
            tl.store(tok_pos_ptr + r, tl.full((), 1, dtype=tl.int64))
            tl.store(bi_pos_ptr + r, tl.full((), 0, dtype=tl.int64))
            tl.store(tri_pos_ptr + r, tl.full((), 0, dtype=tl.int64))
            tl.store(bg_pos_ptr + r, tl.full((), 0, dtype=tl.int64))
            tl.store(prev2_ptr + r, tl.full((), -1, dtype=tl.int32))
            tl.store(prev3_ptr + r, tl.full((), -1, dtype=tl.int32))
            tl.store(cooldown_ptr + r, tl.full((), 0, dtype=tl.int32))
            tl.store(anad_recent_ptr + r, tl.full((), 0, dtype=tl.int32))
            tl.store(ng_streak_ptr + r, tl.full((), 0, dtype=tl.int32))
            prev2 = tl.full((), -1, dtype=tl.int64)
            prev3 = tl.full((), -1, dtype=tl.int64)
            cur_tok_pos = tl.full((), 1, dtype=tl.int64)
            cur_bi_pos = tl.full((), 0, dtype=tl.int64)
            cur_tri_pos = tl.full((), 0, dtype=tl.int64)
            cur_bg_pos = tl.full((), 0, dtype=tl.int64)
            cur_cd = tl.full((), 0, dtype=tl.int32)
            cur_ng_streak = tl.full((), 0, dtype=tl.int32)
        else:
            prev2 = tl.load(prev2_ptr + r).to(tl.int64)
            prev3 = tl.load(prev3_ptr + r).to(tl.int64)
            cur_tok_pos = tl.load(tok_pos_ptr + r).to(tl.int64)
            cur_bi_pos = tl.load(bi_pos_ptr + r).to(tl.int64)
            cur_tri_pos = tl.load(tri_pos_ptr + r).to(tl.int64)
            cur_bg_pos = tl.load(bg_pos_ptr + r).to(tl.int64)
            cur_cd = tl.load(cooldown_ptr + r).to(tl.int32)
            cur_ng_streak = tl.load(ng_streak_ptr + r).to(tl.int32)

        j = tl.arange(0, GAMMA_P2)
        j_valid = j < gamma

        d_t0 = tl.load(
            cand_row + (j + 1).to(tl.int64) * cand_stride_k, mask=j_valid, other=-1
        ).to(tl.int64)
        d_t1 = tl.load(
            cand_row + j.to(tl.int64) * cand_stride_k, mask=j_valid, other=-1
        ).to(tl.int64)
        t2_ld = tl.load(
            cand_row + tl.maximum(j - 1, 0).to(tl.int64) * cand_stride_k,
            mask=j_valid & (j > 0),
            other=-1,
        ).to(tl.int64)
        d_t2 = tl.where(j == 0, prev2, t2_ld)
        d_t2 = tl.where(j_valid, d_t2, -1)

        t3_ld = tl.load(
            cand_row + tl.maximum(j - 2, 0).to(tl.int64) * cand_stride_k,
            mask=j_valid & (j > 1),
            other=-1,
        ).to(tl.int64)
        d_t3 = tl.where(j == 0, prev3, tl.where(j == 1, prev2, t3_ld))
        d_t3 = tl.where(j_valid, d_t3, -1)

        # Pack 2-grams, 3-grams, and 4-grams (invalid sentinel = -2; ring empty sentinel = -1).
        bi_raw = ((d_t1 & 0xFFFFFF) << 24) | (d_t0 & 0xFFFFFF)
        d_bi = tl.where((d_t1 < 0) | (d_t0 < 0), -2, bi_raw)

        tri_raw = ((d_t2 & 0xFFFFF) << 40) | ((d_t1 & 0xFFFFF) << 20) | (d_t0 & 0xFFFFF)
        d_tri = tl.where((d_t2 < 0) | (d_t1 < 0) | (d_t0 < 0), -2, tri_raw)

        if NGRAM >= 4:
            h1 = tl.full((), 0x2545F4914F6CDD1D, dtype=tl.int64)
            h2 = tl.full((), 0x4CF5AD432745937F, dtype=tl.int64)
            h3 = tl.full((), 0x5851F42D4C957F2D, dtype=tl.int64)
            hmask = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
            ng_raw = ((d_t3 * h1) ^ (d_t2 * h2) ^ (d_t1 * h3) ^ d_t0) & hmask
            d_ng = tl.where((d_t3 < 0) | (d_t2 < 0) | (d_t1 < 0) | (d_t0 < 0), -2, ng_raw)
        elif NGRAM == 3:
            d_ng = d_tri
        else:
            d_ng = d_bi

        d_tok = d_t0.to(tl.int32)
        tri_lt = j[:, None] < j[None, :]  # k < j
        tri_le = j[:, None] <= j[None, :]  # k <= j

        intra_tok_cnt = tl.sum(
            ((d_tok[:, None] == d_tok[None, :]) & (d_tok[None, :] >= 0) & tri_lt).to(tl.int32),
            axis=0,
        )
        intra_bi_cnt = tl.sum(
            ((d_bi[:, None] == d_bi[None, :]) & (d_bi[None, :] >= 0) & tri_lt).to(tl.int32),
            axis=0,
        )
        intra_tri_cnt = tl.sum(
            ((d_tri[:, None] == d_tri[None, :]) & (d_tri[None, :] >= 0) & tri_lt).to(tl.int32),
            axis=0,
        )
        intra_ng_cnt = tl.sum(
            ((d_ng[:, None] == d_ng[None, :]) & (d_ng[None, :] >= 0) & tri_lt).to(tl.int32),
            axis=0,
        )

        tok_cnt = intra_tok_cnt
        bi_cnt = intra_bi_cnt
        local_bi_cnt = intra_bi_cnt
        tri_cnt = intra_tri_cnt
        local_tri_cnt = intra_tri_cnt
        ng_cnt = intra_ng_cnt
        local_ng_cnt = intra_ng_cnt

        if reset:
            tok_cnt = tok_cnt + ((d_tok == anchor) & (anchor >= 0) & j_valid).to(tl.int32)
        else:
            offs_blk = tl.arange(0, RING_BLK)
            valid_tok = tl.minimum(cur_tok_pos, W_TOK)
            num_tok_blks = tl.cdiv(valid_tok, RING_BLK)
            for blk in range(0, num_tok_blks):
                idx = blk * RING_BLK + offs_blk
                in_b = idx < valid_tok
                vals = tl.load(tok_base + idx, mask=in_b, other=-1)
                tok_cnt += tl.sum(
                    ((vals[:, None] == d_tok[None, :]) & (d_tok[None, :] >= 0) & in_b[:, None]).to(
                        tl.int32
                    ),
                    axis=0,
                )

            valid_bi = tl.minimum(cur_bi_pos, W_BI)
            num_bi_blks = tl.cdiv(valid_bi, RING_BLK)
            for blk in range(0, num_bi_blks):
                idx = blk * RING_BLK + offs_blk
                in_b = idx < valid_bi
                vals = tl.load(bi_base + idx, mask=in_b, other=-1)
                eq = (vals[:, None] == d_bi[None, :]) & in_b[:, None]
                bi_cnt += tl.sum(eq.to(tl.int32), axis=0)
                if LOCAL_BI_WIN > 0:
                    age = (cur_bi_pos - 1 - idx.to(tl.int64)) & (W_BI - 1)
                    is_loc = (age < LOCAL_BI_WIN) & (cur_bi_pos > 0) & in_b
                    local_bi_cnt += tl.sum((eq & is_loc[:, None]).to(tl.int32), axis=0)

            valid_tri = tl.minimum(cur_tri_pos, W_TRI)
            num_tri_blks = tl.cdiv(valid_tri, RING_BLK)
            for blk in range(0, num_tri_blks):
                idx = blk * RING_BLK + offs_blk
                in_b = idx < valid_tri
                vals = tl.load(tri_base + idx, mask=in_b, other=-1)
                eq = (vals[:, None] == d_tri[None, :]) & in_b[:, None]
                tri_cnt += tl.sum(eq.to(tl.int32), axis=0)
                if LOCAL_TRI_WIN > 0:
                    age = (cur_tri_pos - 1 - idx.to(tl.int64)) & (W_TRI - 1)
                    is_loc = (age < LOCAL_TRI_WIN) & (cur_tri_pos > 0) & in_b
                    local_tri_cnt += tl.sum((eq & is_loc[:, None]).to(tl.int32), axis=0)

            # Bounded bg_ring scan (p50 AgentX 265 tok = 1 iter vs 32) + hoisted LOCAL_NG_WIN scan!
            valid_bg = tl.minimum(cur_bg_pos, W_BG)
            num_bg_blks = tl.cdiv(valid_bg, RING_BLK)
            for blk in range(0, num_bg_blks):
                idx = blk * RING_BLK + offs_blk
                in_b = idx < valid_bg
                vals = tl.load(bg_base + idx, mask=in_b, other=-1)
                eq = (vals[:, None] == d_ng[None, :]) & in_b[:, None]
                ng_cnt += tl.sum(eq.to(tl.int32), axis=0)
            if LOCAL_NG_WIN > 0:
                loc_k = tl.arange(0, LOCAL_NG_P2)
                loc_valid = (loc_k < LOCAL_NG_WIN) & (loc_k.to(tl.int64) < cur_bg_pos)
                loc_idx = (cur_bg_pos - 1 - loc_k.to(tl.int64)) & (W_BG - 1)
                loc_vals = tl.load(bg_base + loc_idx, mask=loc_valid, other=-1)
                local_ng_cnt += tl.sum(
                    ((loc_vals[:, None] == d_ng[None, :]) & loc_valid[:, None]).to(tl.int32),
                    axis=0,
                )

        # Intra-block severe detection: 3-gram repeat or A-B-A-B oscillation (safe for k=8..16).
        intra_tri_hit = intra_tri_cnt > 0
        abab_stutter = (d_t0 >= 0) & (d_t1 >= 0) & (d_t0 == d_t2) & (d_t1 == d_t3)
        same_tok_run = (d_t0 >= 0) & (d_t0 == d_t1) & (d_t0 == d_t2)
        strict_abab = abab_stutter & (d_t0 != d_t1)

        short_echo = (d_t0 >= 0) & (d_t0 == d_t1)
        if ECHO_DIST >= 2:
            short_echo = short_echo | ((d_t2 >= 0) & (d_t0 == d_t2))
        if ECHO_DIST >= 3:
            short_echo = short_echo | ((d_t3 >= 0) & (d_t0 == d_t3))

        ng_hit = ng_cnt >= BG_MIN_CNT
        tri_hit = tri_cnt >= TRI_MIN_CNT
        if LOCAL_TRI_WIN > 0:
            local_tri_hit = local_tri_cnt >= 1
        else:
            local_tri_hit = tri_cnt < 0
        if LOCAL_BI_WIN > 0:
            local_bi_hit = local_bi_cnt >= LOCAL_BI_MIN_CNT
        else:
            local_bi_hit = bi_cnt < 0
        bi_hit = bi_cnt >= BI_MIN_CNT
        tok_hit = tok_cnt >= TOK_MIN_CNT

        # Vectorized exact consecutive 4-gram hit streak (carrying over cur_ng_streak across steps).
        ng_hit_1 = (ng_cnt >= 1) & j_valid
        z_reset = tl.where(ng_hit_1, 0, j + 1)
        last_z = tl.max(tl.where(tri_le, z_reset[:, None], 0), axis=0)
        consec_ng = tl.where(
            j_valid,
            tl.where(last_z == 0, cur_ng_streak + (j + 1), (j + 1) - last_z),
            0,
        )

        # Unconditional severe repeat (applies even at high target confidence p_max >= PROSE_P_MAX):
        # Catches verbatim streaks (consec_ng >= CONSEC_NG_SEVERE), tight local 4-gram spirals
        # (same 4-gram >= LOCAL_NG_MIN_CNT within LOCAL_NG_WIN=96), intra-block 3-gram stutters
        # (same 3-gram twice inside one block), and A-B-A-B stutter —
        # without false-firing on repeated 3-gram code/JSON idioms ('",\n  "', 'self.') across blocks!
        consec_sev = (consec_ng >= CONSEC_NG_SEVERE) if CONSEC_NG_SEVERE > 0 else (ng_cnt < 0)
        local_ng_sev = (local_ng_cnt >= LOCAL_NG_MIN_CNT) if LOCAL_NG_WIN > 0 else (ng_cnt < 0)
        severe_pos = (consec_sev | local_ng_sev | intra_tri_hit | abab_stutter) & j_valid
        sticky_sev = tl.cumsum(severe_pos.to(tl.int32), axis=0) > 0
        in_cooldown = cur_cd > 0
        severe_repeat = (severe_pos | sticky_sev | in_cooldown) & j_valid

        # Entropy-gated prose repeat (enforced when p_max_raw < P_HI; catches ALL creative-prose
        # clause spirals, local bigrams/trigrams, intra-block 3-grams, and 2x 4-gram echoes
        # at exact beta=1.0 lossless without touching confident code/JSON!).
        prose_repeat = (
            local_bi_hit
            | local_tri_hit
            | tri_hit
            | bi_hit
            | tok_hit
            | short_echo
            | (ng_cnt >= SEVERE_CNT)
            | intra_tri_hit
        ) & j_valid

        watch_repeat = ng_hit & (~severe_repeat) & j_valid

        out_base = b.to(tl.int64) * gamma + j
        tl.store(out_prose_repeat_ptr + out_base, prose_repeat, mask=j_valid)
        tl.store(out_severe_repeat_ptr + out_base, severe_repeat, mask=j_valid)
        tl.store(out_watch_repeat_ptr + out_base, watch_repeat, mask=j_valid)
        tl.store(out_consec_ng_ptr + out_base, consec_ng, mask=j_valid)

        # Decoupled trigram/4-gram repeat mask for Warp EMA (excludes noisy local_bi_hit bigrams).
        tri_repeat = (
            local_tri_hit | tri_hit | (ng_cnt >= SEVERE_CNT) | intra_tri_hit
        ) & j_valid
        tl.store(out_tri_repeat_ptr + out_base, tri_repeat, mask=j_valid)

        # Unconditional self-output loop detectors:
        #   - self_loop_core (Prose Regime): cadence_loop (3rd copy of >=6-tok phrase in 96 tok),
        #     strict A-B-A-B oscillation (A!=B), or non-identical intra-block 3-gram repeat
        #     (exempts ---- / spaces / ignore_eos runs during first-20-tok warmup; low-conf AAAA
        #     runs remain guarded by severe_pos and >=8-tok runs by _consec_only).
        #   - warp_stutter (Warp Regime, returned via out_tri_burst_ptr): strict A-B-A-B or non-identical
        #     intra-block 3-gram repeat (exempts ---- / spaces / ignore_eos runs & PROMPT_COPY, and avoids
        #     false-firing on repeated JSON/code blocks in AgentX; long refrains in Warp are caught by WARP_CONSEC_NG).
        cadence_loop = (
            ((local_ng_cnt >= 2) & (consec_ng >= 3)) if LOCAL_NG_WIN > 0 else (ng_cnt < 0)
        )
        warp_stutter = (strict_abab | (intra_tri_hit & (~same_tok_run))) & j_valid
        self_loop_core = (cadence_loop & j_valid) | warp_stutter
        tl.store(out_self_loop_ptr + out_base, self_loop_core, mask=j_valid)
        tl.store(out_tri_burst_ptr + out_base, warp_stutter, mask=j_valid)

        # Unconditional hard_repeat (forces pure target bonus sample): ONLY when explicit HARD_BG or
        # CONSEC_NG_HARD thresholds are enabled; normal repeats use exact lossless beta=1.0 + residual
        # so high-confidence formatting/tables/ignore_eos tokens never collapse to accept_len=0.
        hard_bg = (ng_cnt >= HARD_BG_CNT) if HARD_BG_CNT > 0 else (ng_cnt < 0)
        hard_consec = (consec_ng >= CONSEC_NG_HARD) if CONSEC_NG_HARD > 0 else (ng_cnt < 0)
        hard_rep = (hard_bg | hard_consec) & j_valid
        if (HARD_BG_CNT > 0) or (CONSEC_NG_HARD > 0):
            hard_rep = hard_rep | (intra_tri_hit & j_valid)
        tl.store(out_hard_repeat_ptr + out_base, hard_rep, mask=j_valid)

        # Chained anadiplosis cooldown requires >=2 prior hits in LOCAL_TRI_WIN (3rd occurrence)
        # so 2x normal code idioms never trigger cooldown while tight prose loops always do.
        anad_severe = ((local_tri_cnt >= 2) if LOCAL_TRI_WIN > 0 else (tri_cnt < 0)) & j_valid
        tl.store(out_severe_pos_ptr + out_base, severe_pos, mask=j_valid)
        tl.store(out_anad_pos_ptr + out_base, anad_severe, mask=j_valid)

    @triton.jit
    def _repeat_guard_commit_kernel(
        rows_ptr,
        pref_ptr,
        cand_ptr,
        out_toks_ptr,
        commit_lens_ptr,
        bonus_ptr,
        severe_pos_ptr,
        anad_pos_ptr,
        cand_consec_ng_ptr,
        tok_ring_ptr,
        bi_ring_ptr,
        tri_ring_ptr,
        bg_ring_ptr,
        tok_pos_ptr,
        bi_pos_ptr,
        tri_pos_ptr,
        bg_pos_ptr,
        last_seq_len_ptr,
        last_tok_ptr,
        prev2_ptr,
        prev3_ptr,
        cooldown_ptr,
        anad_recent_ptr,
        ng_streak_ptr,
        cand_stride_b,
        out_stride_b,
        out_stride_k,
        block_size,
        gamma,
        W_TOK: tl.constexpr,
        W_BI: tl.constexpr,
        W_TRI: tl.constexpr,
        W_BG: tl.constexpr,
        NGRAM: tl.constexpr,
        CONSEC_NG_SEVERE: tl.constexpr,
        COOLDOWN_STEPS: tl.constexpr,
        ANAD_WIN: tl.constexpr,
        BLOCK_P2: tl.constexpr,
        RING_BLK: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.load(rows_ptr + b).to(tl.int64)
        pref = tl.load(pref_ptr + b).to(tl.int64)
        c = tl.load(commit_lens_ptr + b).to(tl.int64)
        c = tl.minimum(tl.maximum(c, 0), block_size)

        cur_tok_pos = tl.load(tok_pos_ptr + r).to(tl.int64)
        cur_bi_pos = tl.load(bi_pos_ptr + r).to(tl.int64)
        cur_tri_pos = tl.load(tri_pos_ptr + r).to(tl.int64)
        cur_bg_pos = tl.load(bg_pos_ptr + r).to(tl.int64)
        prev2 = tl.load(prev2_ptr + r).to(tl.int64)
        prev3 = tl.load(prev3_ptr + r).to(tl.int64)
        cand0 = tl.load(cand_ptr + b.to(tl.int64) * cand_stride_b).to(tl.int64)
        cur_ng_streak = tl.load(ng_streak_ptr + r).to(tl.int32)

        out_row = out_toks_ptr + b.to(tl.int64) * out_stride_b
        k = tl.arange(0, BLOCK_P2)
        valid = k < c

        o_t0 = tl.load(out_row + k.to(tl.int64) * out_stride_k, mask=valid, other=-1).to(tl.int64)
        t1_ld = tl.load(
            out_row + tl.maximum(k - 1, 0).to(tl.int64) * out_stride_k,
            mask=valid & (k > 0),
            other=-1,
        ).to(tl.int64)
        o_t1 = tl.where(k == 0, cand0, t1_ld)

        t2_ld = tl.load(
            out_row + tl.maximum(k - 2, 0).to(tl.int64) * out_stride_k,
            mask=valid & (k > 1),
            other=-1,
        ).to(tl.int64)
        o_t2 = tl.where(k == 0, prev2, tl.where(k == 1, cand0, t2_ld))

        t3_ld = tl.load(
            out_row + tl.maximum(k - 3, 0).to(tl.int64) * out_stride_k,
            mask=valid & (k > 2),
            other=-1,
        ).to(tl.int64)
        o_t3 = tl.where(k == 0, prev3, tl.where(k == 1, prev2, tl.where(k == 2, cand0, t3_ld)))

        out_bi_raw = ((o_t1 & 0xFFFFFF) << 24) | (o_t0 & 0xFFFFFF)
        out_bis = tl.where((o_t1 < 0) | (o_t0 < 0), -1, out_bi_raw)

        out_tri_raw = ((o_t2 & 0xFFFFF) << 40) | ((o_t1 & 0xFFFFF) << 20) | (o_t0 & 0xFFFFF)
        out_tris = tl.where((o_t2 < 0) | (o_t1 < 0) | (o_t0 < 0), -1, out_tri_raw)

        if NGRAM >= 4:
            h1 = tl.full((), 0x2545F4914F6CDD1D, dtype=tl.int64)
            h2 = tl.full((), 0x4CF5AD432745937F, dtype=tl.int64)
            h3 = tl.full((), 0x5851F42D4C957F2D, dtype=tl.int64)
            hmask = tl.full((), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
            out_ng_raw = ((o_t3 * h1) ^ (o_t2 * h2) ^ (o_t1 * h3) ^ o_t0) & hmask
            out_ngs = tl.where((o_t3 < 0) | (o_t2 < 0) | (o_t1 < 0) | (o_t0 < 0), -1, out_ng_raw)
        elif NGRAM == 3:
            out_ngs = out_tris
        else:
            out_ngs = out_bis

        # Update exact ng_streak BEFORE writing out_ngs into bg_ring:
        # Tokens 0..c-2 came from accepted candidates (streak tracked in cand_consec_ng);
        # check the final bonus token (index c-1) against bg_ring and prior out_ngs[0..c-2].
        new_streak = cur_ng_streak
        if c > 0:
            bonus_idx = c - 1
            zero_i64 = tl.full((), 0, dtype=tl.int64)
            bonus_ng = tl.sum(tl.where(k.to(tl.int64) == bonus_idx, out_ngs, zero_i64), axis=0)
            bonus_hit = tl.sum(
                ((out_ngs == bonus_ng) & (bonus_ng >= 0) & (k.to(tl.int64) < bonus_idx)).to(tl.int32),
                axis=0,
            )
            if bonus_ng >= 0:
                bg_base = bg_ring_ptr + r * W_BG
                offs_blk = tl.arange(0, RING_BLK)
                valid_bg = tl.minimum(cur_bg_pos, W_BG)
                num_bg_blks = tl.cdiv(valid_bg, RING_BLK)
                bonus_acc = tl.zeros((RING_BLK,), dtype=tl.int32)
                for blk in range(0, num_bg_blks):
                    idx = blk * RING_BLK + offs_blk
                    in_b = idx < valid_bg
                    vals = tl.load(bg_base + idx, mask=in_b, other=-1)
                    bonus_acc += ((vals == bonus_ng) & in_b).to(tl.int32)
                bonus_hit += tl.sum(bonus_acc, axis=0)
            prev_s = cur_ng_streak
            if c >= 2:
                prev_j = tl.minimum(c - 2, gamma - 1).to(tl.int64)
                prev_s = tl.load(cand_consec_ng_ptr + b.to(tl.int64) * gamma + prev_j)
            new_streak = tl.where(bonus_hit > 0, prev_s + 1, 0).to(tl.int32)
            tl.store(ng_streak_ptr + r, new_streak)

        tok_slots = (cur_tok_pos + k.to(tl.int64)) & (W_TOK - 1)
        bi_slots = (cur_bi_pos + k.to(tl.int64)) & (W_BI - 1)
        tri_slots = (cur_tri_pos + k.to(tl.int64)) & (W_TRI - 1)
        bg_slots = (cur_bg_pos + k.to(tl.int64)) & (W_BG - 1)

        tl.store(tok_ring_ptr + r * W_TOK + tok_slots, o_t0.to(tl.int32), mask=valid)
        tl.store(bi_ring_ptr + r * W_BI + bi_slots, out_bis, mask=valid)
        tl.store(tri_ring_ptr + r * W_TRI + tri_slots, out_tris, mask=valid)
        tl.store(bg_ring_ptr + r * W_BG + bg_slots, out_ngs, mask=valid)

        tl.store(tok_pos_ptr + r, cur_tok_pos + c)
        tl.store(bi_pos_ptr + r, cur_bi_pos + c)
        tl.store(tri_pos_ptr + r, cur_tri_pos + c)
        tl.store(bg_pos_ptr + r, cur_bg_pos + c)
        tl.store(last_seq_len_ptr + r, pref + c)

        if c > 0:
            bonus_tok = tl.load(bonus_ptr + b).to(tl.int32)
            tl.store(last_tok_ptr + r, bonus_tok)
            p2_idx = tl.maximum(c - 2, 0)
            p2_ld = tl.load(out_row + p2_idx * out_stride_k, mask=c >= 2, other=-1).to(tl.int32)
            p2_new = tl.where(c == 1, cand0.to(tl.int32), p2_ld)
            p3_idx = tl.maximum(c - 3, 0)
            p3_ld = tl.load(out_row + p3_idx * out_stride_k, mask=c >= 3, other=-1).to(tl.int32)
            p3_new = tl.where(
                c == 1, prev2.to(tl.int32), tl.where(c == 2, cand0.to(tl.int32), p3_ld)
            )
            tl.store(prev2_ptr + r, p2_new)
            tl.store(prev3_ptr + r, p3_new)

        # Only trigger cooldown / anadiplosis tracking from ACTUALLY ACCEPTED draft tokens
        # (j < accept_len = c - 1) or when the committed bonus token itself reaches CONSEC_NG_SEVERE;
        # never penalize future steps for rejected tail draft candidates (j >= accept_len)!
        acc_draft = (k < gamma) & ((k.to(tl.int64) + 1) < c)
        pos_base = b.to(tl.int64) * gamma + k.to(tl.int64)
        sev_p = tl.load(severe_pos_ptr + pos_base, mask=acc_draft, other=False) != 0
        anad_p = tl.load(anad_pos_ptr + pos_base, mask=acc_draft, other=False) != 0
        bonus_sev = (c > 0) & (CONSEC_NG_SEVERE > 0) & (new_streak >= CONSEC_NG_SEVERE)
        sev = (tl.sum(sev_p.to(tl.int32), axis=0) > 0) | bonus_sev
        anad_hit = tl.sum(anad_p.to(tl.int32), axis=0) > 0
        cur_anad = tl.load(anad_recent_ptr + r).to(tl.int32)
        chained_anad = anad_hit & (cur_anad > 0) & (ANAD_WIN > 0)
        if c > 0:
            if ANAD_WIN > 0:
                dec_anad = tl.maximum(cur_anad - 1, 0)
                new_anad = tl.where(anad_hit, tl.full((), ANAD_WIN, dtype=tl.int32), dec_anad)
                tl.store(anad_recent_ptr + r, new_anad)
            if COOLDOWN_STEPS > 0:
                cur_cd = tl.load(cooldown_ptr + r).to(tl.int32)
                dec_cd = tl.maximum(cur_cd - 1, 0)
                new_cd = tl.where(sev | chained_anad, tl.full((), COOLDOWN_STEPS, dtype=tl.int32), dec_cd)
                tl.store(cooldown_ptr + r, new_cd)


def fused_verify_stats(
    step_valid: torch.Tensor,
    temps: torch.Tensor,
    org_vocab: int,
    user_min_ps: Optional[torch.Tensor] = None,
    count_neginf: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(z_max_f, argmax_tok, lse, lse_raw, neginf_cnt)` over `step_valid [bs, gamma, org_vocab]`."""
    bs, gamma, width = int(step_valid.shape[0]), int(step_valid.shape[1]), int(step_valid.shape[2])
    ov = min(int(org_vocab), width)
    device = step_valid.device

    if (
        _HAS_TRITON
        and step_valid.is_cuda
        and bs > 0
        and gamma > 0
        and ov > 0
        and step_valid.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        temps_1d = temps.reshape(-1)[:bs].to(device=device, dtype=torch.float32).contiguous()
        rows = bs * gamma
        split_v = 16 if rows <= 32 else (8 if rows <= 128 else 4)
        block_v = 4096
        chunk_size = ((ov + split_v - 1) // split_v + block_v - 1) // block_v * block_v

        part_m = torch.empty((rows, split_v), dtype=torch.float32, device=device)
        part_arg = torch.empty((rows, split_v), dtype=torch.int64, device=device)
        part_s = torch.empty((rows, split_v), dtype=torch.float32, device=device)
        part_flags = torch.empty((rows, split_v), dtype=torch.int32, device=device)
        part_ninf = (
            torch.empty((rows, split_v), dtype=torch.int32, device=device)
            if count_neginf
            else part_flags
        )

        z_max_out = torch.empty((bs, gamma), dtype=torch.float32, device=device)
        argmax_out = torch.empty((bs, gamma), dtype=torch.int64, device=device)
        lse_out = torch.empty((bs, gamma), dtype=torch.float32, device=device)
        lse_raw_out = torch.empty((bs, gamma), dtype=torch.float32, device=device)
        ninf_out = torch.empty((bs, gamma), dtype=torch.int32, device=device)

        _fused_verify_stats_stage1_kernel[(rows, split_v)](
            step_valid,
            temps_1d,
            part_m,
            part_arg,
            part_s,
            part_flags,
            part_ninf,
            step_valid.stride(0),
            step_valid.stride(1),
            step_valid.stride(2),
            gamma,
            ov,
            chunk_size,
            SPLIT_V=split_v,
            COUNT_NINF=bool(count_neginf),
            BLOCK_V=block_v,
            num_warps=8,
        )
        _fused_verify_stats_stage2_kernel[(rows,)](
            part_m,
            part_arg,
            part_s,
            part_flags,
            part_ninf,
            temps_1d,
            z_max_out,
            argmax_out,
            lse_out,
            lse_raw_out,
            ninf_out,
            gamma,
            SPLIT_V=split_v,
            COUNT_NINF=bool(count_neginf),
            num_warps=1,
        )
        if user_min_ps is not None:
            mp_1d = user_min_ps.reshape(-1)[:bs].to(device=device, dtype=torch.float32).contiguous()
            _fused_verify_stats_minp_pass2_kernel[(rows,)](
                step_valid,
                temps_1d,
                mp_1d,
                z_max_out,
                lse_out,
                step_valid.stride(0),
                step_valid.stride(1),
                step_valid.stride(2),
                gamma,
                ov,
                BLOCK_V=block_v,
                num_warps=8,
            )
        return z_max_out, argmax_out, lse_out, lse_raw_out, ninf_out

    # Pure PyTorch fallback (identical semantics, out-of-place, never mutates step_valid)
    sv = step_valid[:, :, :ov]
    z_max, argmax_tok = sv.max(dim=-1)
    z_max_f = z_max.float()
    temps_2d = temps.reshape(-1)[:bs].reshape(bs, 1).to(device=device, dtype=torch.float32).clamp_min(1e-5)
    scaled = sv.float() - z_max_f.unsqueeze(-1)
    scaled.div_(temps_2d.unsqueeze(-1))
    lse_raw = torch.logsumexp(scaled, dim=-1)
    if user_min_ps is not None:
        u_mp = user_min_ps.reshape(-1)[:bs].reshape(bs, 1).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        log_u_mp = torch.where(u_mp > 0.0, torch.log(u_mp.clamp_min(1e-12)), torch.full_like(u_mp, -1e9))
        scaled.masked_fill_((u_mp > 0.0).unsqueeze(-1) & (scaled < log_u_mp.unsqueeze(-1)), float("-inf"))
        lse = torch.logsumexp(scaled, dim=-1)
    else:
        lse = lse_raw
    neginf_cnt = (
        torch.isneginf(sv).sum(dim=-1, dtype=torch.int32)
        if count_neginf
        else torch.zeros((bs, gamma), dtype=torch.int32, device=device)
    )
    return z_max_f, argmax_tok.to(torch.int64), lse, lse_raw, neginf_cnt


def fused_bonus_prepare(
    logits_3d: torch.Tensor,
    accept_len: torch.Tensor,
    temps: torch.Tensor,
    org_vocab: int,
    user_min_ps: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Compute normalized `(probs [bs, vocab], argmax_tok [bs], has_nan [bs])` directly from strided logits_3d."""
    bs, block_size, vocab = int(logits_3d.shape[0]), int(logits_3d.shape[1]), int(logits_3d.shape[2])
    ov = min(int(org_vocab), vocab)
    device = logits_3d.device
    if not (
        _HAS_TRITON
        and logits_3d.is_cuda
        and bs > 0
        and block_size > 0
        and ov > 0
        and logits_3d.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return None

    acc_1d = accept_len.reshape(-1)[:bs].to(device=device, dtype=torch.int64).contiguous()
    temps_1d = temps.reshape(-1)[:bs].to(device=device, dtype=torch.float32).contiguous()
    has_mp = user_min_ps is not None
    mp_1d = (
        user_min_ps.reshape(-1)[:bs].to(device=device, dtype=torch.float32).contiguous()
        if has_mp
        else temps_1d
    )

    split_v = 16 if bs <= 16 else 8
    block_v = 4096
    chunk_org = ((ov + split_v - 1) // split_v + block_v - 1) // block_v * block_v
    chunk_voc = ((vocab + split_v - 1) // split_v + block_v - 1) // block_v * block_v

    part_m = torch.empty((bs, split_v), dtype=torch.float32, device=device)
    part_arg = torch.empty((bs, split_v), dtype=torch.int64, device=device)
    part_s = torch.empty((bs, split_v), dtype=torch.float32, device=device)
    part_flags = torch.empty((bs, split_v), dtype=torch.int32, device=device)

    row_m = torch.empty((bs,), dtype=torch.float32, device=device)
    row_inv_s = torch.empty((bs,), dtype=torch.float32, device=device)
    argmax_out = torch.empty((bs,), dtype=torch.int64, device=device)
    has_nan_out = torch.empty((bs,), dtype=torch.bool, device=device)
    bad_row = torch.empty((bs,), dtype=torch.bool, device=device)
    probs_out = torch.empty((bs, vocab), dtype=torch.float32, device=device)
    part_mp_sum = (
        torch.empty((bs, split_v), dtype=torch.float32, device=device) if has_mp else part_s
    )

    _fused_bonus_stage1_kernel[(bs, split_v)](
        logits_3d,
        acc_1d,
        temps_1d,
        part_m,
        part_arg,
        part_s,
        part_flags,
        logits_3d.stride(0),
        logits_3d.stride(1),
        logits_3d.stride(2),
        block_size,
        ov,
        chunk_org,
        SPLIT_V=split_v,
        BLOCK_V=block_v,
        num_warps=8,
    )
    _fused_bonus_stage2_kernel[(bs,)](
        part_m,
        part_arg,
        part_s,
        part_flags,
        temps_1d,
        row_m,
        row_inv_s,
        argmax_out,
        has_nan_out,
        bad_row,
        SPLIT_V=split_v,
        num_warps=1,
    )
    _fused_bonus_write_probs_kernel[(bs, split_v)](
        logits_3d,
        acc_1d,
        temps_1d,
        mp_1d,
        row_m,
        row_inv_s,
        argmax_out,
        bad_row,
        probs_out,
        part_mp_sum,
        logits_3d.stride(0),
        logits_3d.stride(1),
        logits_3d.stride(2),
        probs_out.stride(0),
        block_size,
        vocab,
        ov,
        chunk_voc,
        HAS_MIN_P=has_mp,
        SPLIT_V=split_v,
        BLOCK_V=block_v,
        num_warps=8,
    )
    if has_mp:
        _fused_bonus_renorm_minp_kernel[(bs, split_v)](
            probs_out,
            part_mp_sum,
            mp_1d,
            bad_row,
            probs_out.stride(0),
            vocab,
            chunk_voc,
            SPLIT_V=split_v,
            BLOCK_V=block_v,
            num_warps=8,
        )
    return probs_out, argmax_out, has_nan_out


def fused_repeat_guard_check(
    *,
    rows: torch.Tensor,
    pref_i64: torch.Tensor,
    candidates: torch.Tensor,
    rid_reset: Optional[torch.Tensor],
    tok_ring: torch.Tensor,
    bi_ring: torch.Tensor,
    tri_ring: torch.Tensor,
    bg_ring: torch.Tensor,
    tok_pos: torch.Tensor,
    bi_pos: torch.Tensor,
    tri_pos: torch.Tensor,
    bg_pos: torch.Tensor,
    last_seq_len: torch.Tensor,
    last_tok: torch.Tensor,
    prev2_tok: torch.Tensor,
    prev3_tok: torch.Tensor,
    cooldown: torch.Tensor,
    anad_recent: torch.Tensor,
    ng_streak: torch.Tensor,
    w_tok: int,
    w_bi: int,
    w_tri: int,
    w_bg: int,
    local_bi_win: int,
    local_bi_min_cnt: int = 2,
    local_tri_win: int,
    local_ng_win: int = 96,
    local_ng_min_cnt: int = 2,
    ngram: int,
    tok_min_cnt: int,
    bi_min_cnt: int,
    tri_min_cnt: int,
    bg_min_cnt: int,
    severe_cnt: int,
    consec_ng_severe: int,
    hard_bg_cnt: int,
    consec_ng_hard: int,
    echo_dist: int,
) -> Optional[
    Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
]:
    """Run fused Triton split repeat-guard check; returns None if Triton/CUDA unavailable."""
    bs, block = int(candidates.shape[0]), int(candidates.shape[1])
    gamma = block - 1
    if not (_HAS_TRITON and candidates.is_cuda and bs > 0 and gamma > 0 and block <= 32):
        return None
    for _w in (w_tok, w_bi, w_tri, w_bg):
        assert _w > 0 and (_w & (_w - 1)) == 0, f"ring width must be power of 2, got {_w}"
    device = candidates.device
    gamma_p2 = max(4, _next_pow2(gamma))
    local_ng_p2 = max(16, _next_pow2(max(1, int(local_ng_win))))
    prose_rep = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    severe_rep = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    watch_rep = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    hard_rep = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    sev_pos = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    anad_pos = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    consec_ng_out = torch.empty((bs, gamma), dtype=torch.int32, device=device)
    tri_rep_out = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    self_loop_out = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    tri_burst_out = torch.empty((bs, gamma), dtype=torch.bool, device=device)
    has_rid = rid_reset is not None
    rid_arg = rid_reset.contiguous() if has_rid else sev_pos
    _repeat_guard_check_kernel[(bs,)](
        rows.contiguous(),
        pref_i64.contiguous(),
        candidates,
        rid_arg,
        tok_ring,
        bi_ring,
        tri_ring,
        bg_ring,
        tok_pos,
        bi_pos,
        tri_pos,
        bg_pos,
        last_seq_len,
        last_tok,
        prev2_tok,
        prev3_tok,
        cooldown,
        anad_recent,
        ng_streak,
        prose_rep,
        severe_rep,
        watch_rep,
        hard_rep,
        sev_pos,
        anad_pos,
        consec_ng_out,
        tri_rep_out,
        self_loop_out,
        tri_burst_out,
        candidates.stride(0),
        candidates.stride(1),
        gamma,
        W_TOK=int(w_tok),
        W_BI=int(w_bi),
        W_TRI=int(w_tri),
        W_BG=int(w_bg),
        LOCAL_BI_WIN=int(local_bi_win),
        LOCAL_BI_MIN_CNT=int(local_bi_min_cnt),
        LOCAL_TRI_WIN=int(local_tri_win),
        LOCAL_NG_WIN=int(local_ng_win),
        LOCAL_NG_MIN_CNT=int(local_ng_min_cnt),
        NGRAM=int(ngram),
        TOK_MIN_CNT=int(tok_min_cnt),
        BI_MIN_CNT=int(bi_min_cnt),
        TRI_MIN_CNT=int(tri_min_cnt),
        BG_MIN_CNT=int(bg_min_cnt),
        SEVERE_CNT=int(severe_cnt),
        CONSEC_NG_SEVERE=int(consec_ng_severe),
        HARD_BG_CNT=int(hard_bg_cnt),
        CONSEC_NG_HARD=int(consec_ng_hard),
        ECHO_DIST=int(echo_dist),
        HAS_RID_RESET=has_rid,
        GAMMA_P2=gamma_p2,
        LOCAL_NG_P2=local_ng_p2,
        RING_BLK=512,
        num_warps=8,
    )
    return (
        prose_rep,
        severe_rep,
        watch_rep,
        hard_rep,
        sev_pos,
        anad_pos,
        consec_ng_out,
        tri_rep_out,
        self_loop_out,
        tri_burst_out,
    )


def fused_repeat_guard_commit(
    *,
    rows: torch.Tensor,
    pref_i64: torch.Tensor,
    candidates: torch.Tensor,
    out_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
    bonus: torch.Tensor,
    severe_pos: torch.Tensor,
    anad_pos: torch.Tensor,
    cand_consec_ng: torch.Tensor,
    tok_ring: torch.Tensor,
    bi_ring: torch.Tensor,
    tri_ring: torch.Tensor,
    bg_ring: torch.Tensor,
    tok_pos: torch.Tensor,
    bi_pos: torch.Tensor,
    tri_pos: torch.Tensor,
    bg_pos: torch.Tensor,
    last_seq_len: torch.Tensor,
    last_tok: torch.Tensor,
    prev2_tok: torch.Tensor,
    prev3_tok: torch.Tensor,
    cooldown: torch.Tensor,
    anad_recent: torch.Tensor,
    ng_streak: torch.Tensor,
    w_tok: int,
    w_bi: int,
    w_tri: int,
    w_bg: int,
    ngram: int,
    consec_ng_severe: int,
    cooldown_steps: int,
    anad_win: int,
) -> bool:
    """Run fused Triton repeat-guard in-place commit; returns False if Triton/CUDA unavailable."""
    bs, block = int(out_tokens.shape[0]), int(out_tokens.shape[1])
    gamma = max(1, block - 1)
    if not (_HAS_TRITON and out_tokens.is_cuda and bs > 0 and block > 0 and block <= 32):
        return False
    for _w in (w_tok, w_bi, w_tri, w_bg):
        assert _w > 0 and (_w & (_w - 1)) == 0, f"ring width must be power of 2, got {_w}"
    block_p2 = max(4, _next_pow2(block))
    _repeat_guard_commit_kernel[(bs,)](
        rows.contiguous(),
        pref_i64.contiguous(),
        candidates,
        out_tokens,
        commit_lens.reshape(-1)[:bs].contiguous(),
        bonus.reshape(-1)[:bs].contiguous(),
        severe_pos.contiguous(),
        anad_pos.contiguous(),
        cand_consec_ng.contiguous(),
        tok_ring,
        bi_ring,
        tri_ring,
        bg_ring,
        tok_pos,
        bi_pos,
        tri_pos,
        bg_pos,
        last_seq_len,
        last_tok,
        prev2_tok,
        prev3_tok,
        cooldown,
        anad_recent,
        ng_streak,
        candidates.stride(0),
        out_tokens.stride(0),
        out_tokens.stride(1),
        block,
        gamma,
        W_TOK=int(w_tok),
        W_BI=int(w_bi),
        W_TRI=int(w_tri),
        W_BG=int(w_bg),
        NGRAM=int(ngram),
        CONSEC_NG_SEVERE=int(consec_ng_severe),
        COOLDOWN_STEPS=int(cooldown_steps),
        ANAD_WIN=int(anad_win),
        BLOCK_P2=block_p2,
        RING_BLK=512,
        num_warps=8,
    )
    return True


if _HAS_TRITON:

    @triton.jit
    def _prompt_copy_build_kernel(
        toks_ptr,
        hash_pos0_ptr,
        hash_pos1_ptr,
        plen,
        vocab_size,
        H_MASK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK) + 3
        mask = offs < plen
        t3 = tl.load(toks_ptr + offs - 3, mask=mask, other=-1).to(tl.int64)
        t2 = tl.load(toks_ptr + offs - 2, mask=mask, other=-1).to(tl.int64)
        t1 = tl.load(toks_ptr + offs - 1, mask=mask, other=-1).to(tl.int64)
        t0 = tl.load(toks_ptr + offs, mask=mask, other=-1).to(tl.int64)
        valid = mask & (t0 >= 0) & (t1 >= 0) & (t2 >= 0) & (t3 >= 0)
        vs = tl.full((), 0, dtype=tl.int64) + vocab_size
        if vocab_size > 0:
            valid = valid & (t0 < vs) & (t1 < vs) & (t2 < vs) & (t3 < vs)
        h1a = tl.full((), 0x2545F4914F6CDD1D, dtype=tl.int64)
        h2a = tl.full((), 0x4CF5AD432745937F, dtype=tl.int64)
        h3a = tl.full((), 0x5851F42D4C957F2D, dtype=tl.int64)
        ha = ((t3 * h1a) ^ (t2 * h2a) ^ (t1 * h3a) ^ t0) & H_MASK
        h1b = tl.full((), 0x1E3779B97F4A7C15, dtype=tl.int64)
        h2b = tl.full((), 0x3F58476D1CE4E5B9, dtype=tl.int64)
        h3b = tl.full((), 0x64D049BB133111EB, dtype=tl.int64)
        h0b = tl.full((), 0x56E8FEB86659FD93, dtype=tl.int64)
        hb = ((t3 * h1b) ^ (t2 * h2b) ^ (t1 * h3b) ^ (t0 * h0b)) & H_MASK
        # Deterministic 2-table parallel build: cuts 156K-223K prompt collision clobbering from 26-57% -> <2%!
        tl.atomic_max(hash_pos0_ptr + ha, offs.to(tl.int32), mask=valid)
        tl.atomic_max(hash_pos1_ptr + hb, offs.to(tl.int32), mask=valid)

    @triton.jit
    def _prompt_copy_apply_kernel(
        slot_ids_ptr,       # [bs] int32 (< 0 means disabled / short prompt)
        is_fresh_ptr,       # [bs] int8 (1 = step 1 before repeat guard has committed)
        req_rows_ptr,       # [bs] int64 (row index in repeat guard)
        anchor_ptr,         # [bs] int64/int32 (block_ids[:, 0])
        prompt_toks_ptr,    # [num_slots, MAX_P] int32
        prompt_lens_ptr,    # [num_slots] int32
        hash_pos0_ptr,      # [num_slots, H_SIZE] int32
        hash_pos1_ptr,      # [num_slots, H_SIZE] int32
        tok_ring_ptr,       # [num_rows, W_TOK] int32
        tok_pos_ptr,        # [num_rows] int64
        last_tok_ptr,       # [num_rows] int32
        draft_next_ptr,     # [bs, gamma] int64 (in/out)
        cand_ids_ptr,       # [bs, gamma, K] int64 (in/out if HAS_SEL)
        q_rows_ptr,         # [bs, gamma, K] fp32 (in/out if HAS_SEL)
        copy_mask_ptr,      # [bs, gamma] bool (out, zeroed in-kernel!)
        dn_stride_b,
        dn_stride_g,
        cid_stride_b,
        cid_stride_g,
        cid_stride_k,
        q_stride_b,
        q_stride_g,
        q_stride_k,
        cm_stride_b,
        cm_stride_g,
        vocab_size,
        GAMMA: tl.constexpr,
        MAX_P: tl.constexpr,
        H_SIZE: tl.constexpr,
        W_TOK: tl.constexpr,
        TOP_K: tl.constexpr,
        HAS_SEL: tl.constexpr,
    ):
        b = tl.program_id(0)
        # Zero copy_mask in-kernel (eliminates separate copy_mask.zero_() launch every step)
        for jz in tl.static_range(0, GAMMA):
            tl.store(copy_mask_ptr + b.to(tl.int64) * cm_stride_b + jz * cm_stride_g, False)
        slot = tl.load(slot_ids_ptr + b).to(tl.int64)
        if slot < 0:
            return
        plen = tl.load(prompt_lens_ptr + slot).to(tl.int64)
        if plen < 8:
            return

        vs = tl.full((), 0, dtype=tl.int64) + vocab_size
        no_vs = vs <= 0

        pt_base = prompt_toks_ptr + slot * MAX_P
        hp0_base = hash_pos0_ptr + slot * H_SIZE
        hp1_base = hash_pos1_ptr + slot * H_SIZE
        hmask = tl.full((), H_SIZE - 1, dtype=tl.int64)
        h1a = tl.full((), 0x2545F4914F6CDD1D, dtype=tl.int64)
        h2a = tl.full((), 0x4CF5AD432745937F, dtype=tl.int64)
        h3a = tl.full((), 0x5851F42D4C957F2D, dtype=tl.int64)
        h1b = tl.full((), 0x1E3779B97F4A7C15, dtype=tl.int64)
        h2b = tl.full((), 0x3F58476D1CE4E5B9, dtype=tl.int64)
        h3b = tl.full((), 0x64D049BB133111EB, dtype=tl.int64)
        h0b = tl.full((), 0x56E8FEB86659FD93, dtype=tl.int64)

        anchor = tl.load(anchor_ptr + b).to(tl.int64)
        is_fresh = tl.load(is_fresh_ptr + b).to(tl.int32)
        row = tl.load(req_rows_ptr + b).to(tl.int64)

        tpos = tl.full((), 0, dtype=tl.int64)
        use_ring = tl.full((), 0, dtype=tl.int32)
        if is_fresh == 0:
            if row >= 0:
                lt = tl.load(last_tok_ptr + row).to(tl.int64)
                tp = tl.load(tok_pos_ptr + row).to(tl.int64)
                if (lt == anchor) & (tp >= 1):
                    tpos = tp
                    use_ring = tl.full((), 1, dtype=tl.int32)

        # Reconstruct live 5-token GPU suffix ending at anchor: (t_m4, t_m3, t_m2, t_m1, anchor).
        tr_base = tok_ring_ptr + row * W_TOK
        wmask = tl.full((), W_TOK - 1, dtype=tl.int64)
        ur_b = use_ring != 0
        eff_tp = tl.where(ur_b, tpos, tl.full((), 1, dtype=tl.int64))

        if ur_b & (tpos >= 2):
            t_m1 = tl.load(tr_base + ((tpos - 2) & wmask)).to(tl.int64)
        else:
            t_m1 = tl.load(pt_base + (plen - 1)).to(tl.int64)

        if ur_b & (tpos >= 3):
            t_m2 = tl.load(tr_base + ((tpos - 3) & wmask)).to(tl.int64)
        else:
            idx2 = tl.maximum(plen - (3 - eff_tp), 0)
            t_m2 = tl.load(pt_base + idx2).to(tl.int64)

        if ur_b & (tpos >= 4):
            t_m3 = tl.load(tr_base + ((tpos - 4) & wmask)).to(tl.int64)
        else:
            idx3 = tl.maximum(plen - (4 - eff_tp), 0)
            t_m3 = tl.load(pt_base + idx3).to(tl.int64)

        if ur_b & (tpos >= 5):
            t_m4 = tl.load(tr_base + ((tpos - 5) & wmask)).to(tl.int64)
        else:
            idx4 = tl.maximum(plen - (5 - eff_tp), 0)
            t_m4 = tl.load(pt_base + idx4).to(tl.int64)

        k_offs = tl.arange(0, TOP_K)
        matched = tl.full((), 0, dtype=tl.int32)
        copy_start = tl.full((), 0, dtype=tl.int32)
        copy_src_pos = tl.full((), -1, dtype=tl.int64)

        # --- Anchor A: Full-block prompt copy starting at slot 0 (2-table collision-immune lookup) ---
        a_ok = (t_m3 >= 0) & (t_m2 >= 0) & (t_m1 >= 0) & (anchor >= 0)
        if vocab_size > 0:
            a_ok = a_ok & (t_m3 < vs) & (t_m2 < vs) & (t_m1 < vs) & (anchor < vs)
        if a_ok:
            ha = ((t_m3 * h1a) ^ (t_m2 * h2a) ^ (t_m1 * h3a) ^ anchor) & hmask
            pos0 = tl.load(hp0_base + ha).to(tl.int64)
            pos = tl.full((), -1, dtype=tl.int64)
            if (pos0 >= 3) & (pos0 + 1 < plen):
                p0 = tl.load(pt_base + pos0).to(tl.int64)
                p1 = tl.load(pt_base + pos0 - 1).to(tl.int64)
                p2 = tl.load(pt_base + pos0 - 2).to(tl.int64)
                p3 = tl.load(pt_base + pos0 - 3).to(tl.int64)
                if (p0 == anchor) & (p1 == t_m1) & (p2 == t_m2) & (p3 == t_m3):
                    pos = pos0
            if pos < 0:
                hb = ((t_m3 * h1b) ^ (t_m2 * h2b) ^ (t_m1 * h3b) ^ (anchor * h0b)) & hmask
                pos1 = tl.load(hp1_base + hb).to(tl.int64)
                if (pos1 >= 3) & (pos1 + 1 < plen):
                    p0 = tl.load(pt_base + pos1).to(tl.int64)
                    p1 = tl.load(pt_base + pos1 - 1).to(tl.int64)
                    p2 = tl.load(pt_base + pos1 - 2).to(tl.int64)
                    p3 = tl.load(pt_base + pos1 - 3).to(tl.int64)
                    if (p0 == anchor) & (p1 == t_m1) & (p2 == t_m2) & (p3 == t_m3):
                        pos = pos1
            if pos >= 3:
                first_next = tl.load(pt_base + pos + 1).to(tl.int64)
                first_next_ok = (first_next >= 0) & (no_vs | (first_next < vs))
                if first_next_ok:
                    allow_copy = tl.full((), 0, dtype=tl.int32)
                    if (pos >= 4) & (t_m4 >= 0) & (no_vs | (t_m4 < vs)):
                        p4 = tl.load(pt_base + pos - 4).to(tl.int64)
                        allow_copy = tl.where(p4 == t_m4, 1, 0).to(tl.int32)
                    if allow_copy == 0:
                        if HAS_SEL:
                            c0 = tl.load(
                                cand_ids_ptr + b.to(tl.int64) * cid_stride_b + k_offs * cid_stride_k
                            ).to(tl.int64)
                            in_top = tl.sum((c0 == first_next).to(tl.int32), axis=0) > 0
                            allow_copy = tl.where(in_top, 1, 0).to(tl.int32)
                        else:
                            dn0 = tl.load(draft_next_ptr + b.to(tl.int64) * dn_stride_b).to(tl.int64)
                            allow_copy = tl.where(dn0 == first_next, 1, 0).to(tl.int32)
                    if allow_copy != 0:
                        matched = tl.full((), 1, dtype=tl.int32)
                        copy_start = tl.full((), 0, dtype=tl.int32)
                        copy_src_pos = pos

        # --- Anchor B (all offsets s = 1 .. min(GAMMA - 1, 15)): Exact 5-token mid-block tail copy ---
        dn_row = draft_next_ptr + b.to(tl.int64) * dn_stride_b
        for s in tl.static_range(1, 16):
            if s < GAMMA:
                if matched == 0:
                    c0 = tl.load(dn_row + (s - 1) * dn_stride_g).to(tl.int64)
                    if s >= 2:
                        c1 = tl.load(dn_row + (s - 2) * dn_stride_g).to(tl.int64)
                    else:
                        c1 = anchor
                    if s >= 3:
                        c2 = tl.load(dn_row + (s - 3) * dn_stride_g).to(tl.int64)
                    elif s == 2:
                        c2 = anchor
                    else:
                        c2 = t_m1
                    if s >= 4:
                        c3 = tl.load(dn_row + (s - 4) * dn_stride_g).to(tl.int64)
                    elif s == 3:
                        c3 = anchor
                    elif s == 2:
                        c3 = t_m1
                    else:
                        c3 = t_m2
                    if s >= 5:
                        c4 = tl.load(dn_row + (s - 5) * dn_stride_g).to(tl.int64)
                    elif s == 4:
                        c4 = anchor
                    elif s == 3:
                        c4 = t_m1
                    elif s == 2:
                        c4 = t_m2
                    else:
                        c4 = t_m3
                    b_ok = (c0 >= 0) & (c1 >= 0) & (c2 >= 0) & (c3 >= 0) & (c4 >= 0)
                    if vocab_size > 0:
                        b_ok = b_ok & (c0 < vs) & (c1 < vs) & (c2 < vs) & (c3 < vs) & (c4 < vs)
                    if b_ok:
                        ha = ((c3 * h1a) ^ (c2 * h2a) ^ (c1 * h3a) ^ c0) & hmask
                        p_cand = tl.load(hp0_base + ha).to(tl.int64)
                        pos_b = tl.full((), -1, dtype=tl.int64)
                        if (p_cand >= 4) & (p_cand + 1 < plen):
                            q0 = tl.load(pt_base + p_cand).to(tl.int64)
                            q1 = tl.load(pt_base + p_cand - 1).to(tl.int64)
                            q2 = tl.load(pt_base + p_cand - 2).to(tl.int64)
                            q3 = tl.load(pt_base + p_cand - 3).to(tl.int64)
                            q4 = tl.load(pt_base + p_cand - 4).to(tl.int64)
                            if (q0 == c0) & (q1 == c1) & (q2 == c2) & (q3 == c3) & (q4 == c4):
                                pos_b = p_cand
                        if pos_b < 0:
                            hb = ((c3 * h1b) ^ (c2 * h2b) ^ (c1 * h3b) ^ (c0 * h0b)) & hmask
                            p_cand1 = tl.load(hp1_base + hb).to(tl.int64)
                            if (p_cand1 >= 4) & (p_cand1 + 1 < plen):
                                q0 = tl.load(pt_base + p_cand1).to(tl.int64)
                                q1 = tl.load(pt_base + p_cand1 - 1).to(tl.int64)
                                q2 = tl.load(pt_base + p_cand1 - 2).to(tl.int64)
                                q3 = tl.load(pt_base + p_cand1 - 3).to(tl.int64)
                                q4 = tl.load(pt_base + p_cand1 - 4).to(tl.int64)
                                if (q0 == c0) & (q1 == c1) & (q2 == c2) & (q3 == c3) & (q4 == c4):
                                    pos_b = p_cand1
                        if pos_b >= 4:
                            first_next_b = tl.load(pt_base + pos_b + 1).to(tl.int64)
                            first_next_b_ok = (first_next_b >= 0) & (no_vs | (first_next_b < vs))
                            if first_next_b_ok:
                                matched = tl.full((), 1, dtype=tl.int32)
                                copy_start = tl.full((), s, dtype=tl.int32)
                                copy_src_pos = pos_b

        if matched != 0:
            stop_copy = tl.full((), 0, dtype=tl.int32)
            for j in tl.static_range(0, GAMMA):
                if (j >= copy_start) & (stop_copy == 0):
                    src = copy_src_pos + 1 + (j - copy_start)
                    if src < plen:
                        tok_c = tl.load(pt_base + src).to(tl.int64)
                        tok_ok = (tok_c >= 0) & (no_vs | (tok_c < vs))
                        if tok_ok:
                            tl.store(
                                dn_row + j * dn_stride_g,
                                tok_c.to(draft_next_ptr.dtype.element_ty),
                            )
                            tl.store(
                                copy_mask_ptr + b.to(tl.int64) * cm_stride_b + j * cm_stride_g,
                                True,
                            )
                            if HAS_SEL:
                                dummy_id = tl.where(tok_c != 0, 0, 1).to(tl.int64)
                                new_c = tl.where(k_offs == 0, tok_c, dummy_id).to(cand_ids_ptr.dtype.element_ty)
                                new_q = tl.where(k_offs == 0, 1.0, 0.0).to(q_rows_ptr.dtype.element_ty)
                                tl.store(
                                    cand_ids_ptr
                                    + b.to(tl.int64) * cid_stride_b
                                    + j * cid_stride_g
                                    + k_offs * cid_stride_k,
                                    new_c,
                                )
                                tl.store(
                                    q_rows_ptr
                                    + b.to(tl.int64) * q_stride_b
                                    + j * q_stride_g
                                    + k_offs * q_stride_k,
                                    new_q,
                                )
                        else:
                            stop_copy = tl.full((), 1, dtype=tl.int32)
                    else:
                        stop_copy = tl.full((), 1, dtype=tl.int32)


def fused_prompt_copy_build(
    toks_1d: torch.Tensor,
    hash_pos0_1d: torch.Tensor,
    hash_pos1_1d: torch.Tensor,
    plen: int,
    vocab_size: int = 0,
) -> bool:
    """Build 2-table 4-gram hash index for one prompt slot on GPU via deterministic atomic_max (~18 us)."""
    if not (_HAS_TRITON and toks_1d.is_cuda and plen >= 8):
        return False
    h_size = int(hash_pos0_1d.shape[0])
    assert h_size > 0 and (h_size & (h_size - 1)) == 0 and int(hash_pos1_1d.shape[0]) == h_size
    hash_pos0_1d.fill_(-1)
    hash_pos1_1d.fill_(-1)
    n_grams = plen - 3
    block = 256
    grid = ((n_grams + block - 1) // block,)
    _prompt_copy_build_kernel[grid](
        toks_1d,
        hash_pos0_1d,
        hash_pos1_1d,
        int(plen),
        int(vocab_size),
        H_MASK=h_size - 1,
        BLOCK=block,
        num_warps=4,
    )
    return True


def fused_prompt_copy_apply(
    slot_ids: torch.Tensor,
    is_fresh: torch.Tensor,
    req_rows: torch.Tensor,
    anchor_toks: torch.Tensor,
    prompt_toks: torch.Tensor,
    prompt_lens: torch.Tensor,
    hash_pos0: torch.Tensor,
    hash_pos1: torch.Tensor,
    tok_ring: torch.Tensor,
    tok_pos: torch.Tensor,
    last_tok: torch.Tensor,
    draft_next: torch.Tensor,
    candidate_ids: Optional[torch.Tensor],
    q_rows: Optional[torch.Tensor],
    copy_mask_out: Optional[torch.Tensor] = None,
    vocab_size: int = 0,
) -> Optional[torch.Tensor]:
    """Zero-sync GPU prompt-only copy-draft overlay (2-table Anchor A + all-offset Anchor B, <10 us).

    Returns `[bs, gamma]` bool `copy_mask` marking prompt-copied draft slots (or None if skipped).
    """
    bs, gamma = int(draft_next.shape[0]), int(draft_next.shape[1])
    if not (_HAS_TRITON and draft_next.is_cuda and bs > 0 and gamma > 0):
        return None
    has_sel = candidate_ids is not None and q_rows is not None
    top_k = int(candidate_ids.shape[2]) if has_sel else 16
    if has_sel and (top_k <= 0 or (top_k & (top_k - 1)) != 0):
        return None
    c_ptr = candidate_ids if has_sel else draft_next
    q_ptr = q_rows if has_sel else draft_next
    if copy_mask_out is not None and tuple(copy_mask_out.shape) == (bs, gamma) and copy_mask_out.device == draft_next.device:
        copy_mask = copy_mask_out
    else:
        copy_mask = torch.empty((bs, gamma), dtype=torch.bool, device=draft_next.device)
    _prompt_copy_apply_kernel[(bs,)](
        slot_ids,
        is_fresh,
        req_rows,
        anchor_toks,
        prompt_toks,
        prompt_lens,
        hash_pos0,
        hash_pos1,
        tok_ring,
        tok_pos,
        last_tok,
        draft_next,
        c_ptr,
        q_ptr,
        copy_mask,
        draft_next.stride(0),
        draft_next.stride(1),
        candidate_ids.stride(0) if has_sel else 0,
        candidate_ids.stride(1) if has_sel else 0,
        candidate_ids.stride(2) if has_sel else 0,
        q_rows.stride(0) if has_sel else 0,
        q_rows.stride(1) if has_sel else 0,
        q_rows.stride(2) if has_sel else 0,
        copy_mask.stride(0),
        copy_mask.stride(1),
        int(vocab_size),
        GAMMA=gamma,
        MAX_P=int(prompt_toks.shape[1]),
        H_SIZE=int(hash_pos0.shape[1]),
        W_TOK=int(tok_ring.shape[1]),
        TOP_K=top_k,
        HAS_SEL=has_sel,
        num_warps=1,
    )
    return copy_mask


if _HAS_TRITON:

    @triton.jit
    def _fused_draft_sample_prep_kernel(
        scores_ptr,
        out_ptr,
        temps_ptr,
        greedy_ptr,
        warp_ptr,
        min_ps_ptr,
        sb,
        ss,
        sk,
        st,
        sg,
        sw,
        sm,
        seg_len,
        K,
        dt_lo,
        dt_hi,
        dp_lo,
        dp_hi,
        mp_lo,
        mp_hi,
        s_lo,
        wt_hi,
        wmp_hi,
        HAS_WARP: tl.constexpr,
        HAS_USER_MP: tl.constexpr,
        NEED_ENT_T: tl.constexpr,
        NEED_ENT_MP: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // seg_len
        s = row - b * seg_len
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        base = b.to(tl.int64) * sb + s.to(tl.int64) * ss + offs.to(tl.int64) * sk
        s_orig = tl.load(scores_ptr + base, mask=mask, other=-float("inf"))
        s_f = s_orig.to(tl.float32)

        t_val = tl.maximum(tl.load(temps_ptr + b.to(tl.int64) * st).to(tl.float32), 1e-5)
        is_greedy = tl.load(greedy_ptr + b.to(tl.int64) * sg).to(tl.int32) != 0
        if HAS_WARP:
            w_val = tl.load(warp_ptr + b.to(tl.int64) * sw).to(tl.int32)
            w_cool = w_val < 0
            w_start = w_val == 1
            w_conf = w_val >= 2
            skip_ent = is_greedy | w_cool
        else:
            w_start = False
            w_conf = False
            skip_ent = is_greedy

        has_nan = tl.sum(tl.where(mask & (s_f != s_f), 1, 0), axis=0) > 0
        s_max = tl.max(tl.where(mask, s_f, -float("inf")), axis=0)
        fin_row = (~has_nan) & (s_max > -3.4e38) & (s_max < 3.4e38)

        s_cur = s_f
        eff_mp = tl.full((), 0.0, dtype=tl.float32)
        if NEED_ENT_T or NEED_ENT_MP:
            s_max_safe = tl.where(fin_row, s_max, 0.0)
            s_shift = s_f - s_max_safe
            rel = tl.where(mask & fin_row, s_shift / t_val, -float("inf"))
            is_pos_fin = mask & fin_row & (s_f > -3.4e38)
            sum_exp = tl.sum(tl.where(is_pos_fin, tl.exp(tl.maximum(rel, -80.0)), 0.0), axis=0)
            lse_fin = fin_row & (sum_exp > 0.0) & (sum_exp < 3.4e38)
            p_top1 = tl.where(lse_fin, 1.0 / tl.maximum(sum_exp, 1.0), 0.0)
            frac = tl.minimum(tl.maximum((p_top1 - dp_lo) / tl.maximum(dp_hi - dp_lo, 1e-6), 0.0), 1.0)
            frac_s = tl.minimum(tl.maximum((p_top1 - 0.45) / 0.20, 0.0), 1.0)
            if NEED_ENT_T:
                reg_scale = tl.maximum(dt_lo + frac * (dt_hi - dt_lo), 1e-3)
                if HAS_WARP:
                    start_scale = tl.maximum(s_lo + frac_s * (wt_hi - s_lo), 1e-3)
                    conf_scale = tl.maximum(wt_hi, 1e-3)
                    scale_raw = tl.where(
                        wt_hi > 0.0,
                        tl.where(w_conf, conf_scale, tl.where(w_start, start_scale, reg_scale)),
                        reg_scale,
                    )
                else:
                    scale_raw = reg_scale
                scale = tl.where(skip_ent | (~fin_row), 1.0, scale_raw)
                scaled_cast = (s_shift / scale).to(scores_ptr.dtype.element_ty).to(tl.float32)
                s_cur = tl.where(skip_ent | (~fin_row), s_f, scaled_cast)
            if NEED_ENT_MP:
                reg_mp = tl.minimum(tl.maximum(mp_lo + frac * (mp_hi - mp_lo), 0.0), 1.0)
                if HAS_WARP:
                    start_mp = tl.minimum(tl.maximum(mp_lo + frac_s * (wmp_hi - mp_lo), 0.0), 1.0)
                    conf_mp = tl.minimum(tl.maximum(wmp_hi, 0.0), 1.0)
                    mp_raw = tl.where(
                        wmp_hi > 0.0,
                        tl.where(w_conf, conf_mp, tl.where(w_start, start_mp, reg_mp)),
                        reg_mp,
                    )
                else:
                    mp_raw = reg_mp
                eff_mp = tl.where(skip_ent | (~fin_row), 0.0, mp_raw)

        if HAS_USER_MP or NEED_ENT_MP:
            if HAS_USER_MP:
                u_mp = tl.minimum(tl.maximum(tl.load(min_ps_ptr + b.to(tl.int64) * sm).to(tl.float32), 0.0), 1.0)
                mp = tl.maximum(u_mp, eff_mp)
            else:
                mp = eff_mp
            mp = tl.where(is_greedy, 0.0, mp)
            s_cur_max = tl.max(tl.where(mask, s_cur, -float("inf")), axis=0)
            fin_cur = (~has_nan) & (s_cur_max > -3.4e38) & (s_cur_max < 3.4e38)
            log_mp = tl.where(mp > 0.0, tl.log(tl.maximum(mp, 1e-12)), 0.0)
            thresh = s_cur_max + t_val * log_mp
            drop = fin_cur & (mp > 0.0) & (s_cur < thresh)
            s_cur = tl.where(drop, -float("inf"), s_cur)

        tl.store(
            out_ptr + row.to(tl.int64) * K + offs.to(tl.int64),
            s_cur.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def fused_draft_sample_prep(
    scores: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
    *,
    min_ps: Optional[torch.Tensor],
    warp_mask: Optional[torch.Tensor],
    dt_lo: float,
    dt_hi: float,
    dp_lo: float,
    dp_hi: float,
    mp_lo: float,
    mp_hi: float,
    wt_lo: float,
    wt_hi: float,
    wmp_hi: float,
) -> Optional[torch.Tensor]:
    """Single-kernel CUDA-graph-safe entropy/Warp draft temperature scaling + min_p filter.

    Replaces ~57 tiny PyTorch ops inside `CandidateSelector.sample_path` (~10 us vs ~180-220 us/pass).
    """
    if not (_HAS_TRITON and scores.is_cuda and scores.ndim in (2, 3, 4)):
        return None
    need_ent_t = dt_lo > 0.0 and dt_hi > 0.0
    need_ent_mp = mp_lo > 0.0 or mp_hi > 0.0
    has_user_mp = min_ps is not None
    if not (need_ent_t or need_ent_mp or has_user_mp):
        return scores
    bs = int(scores.shape[0])
    if bs <= 0:
        return scores
    sc_in = scores
    if scores.ndim == 2:
        seg_len = 1
        k_dim = int(scores.shape[1])
        sb, ss, sk = int(scores.stride(0)), 0, int(scores.stride(1))
    elif scores.ndim == 3:
        seg_len = int(scores.shape[1])
        k_dim = int(scores.shape[2])
        sb, ss, sk = int(scores.stride(0)), int(scores.stride(1)), int(scores.stride(2))
    else:
        e_dim, p_dim, k_dim = int(scores.shape[1]), int(scores.shape[2]), int(scores.shape[3])
        seg_len = e_dim * p_dim
        if int(scores.stride(1)) != p_dim * int(scores.stride(2)):
            sc_in = scores.contiguous()
        sb, ss, sk = int(sc_in.stride(0)), int(sc_in.stride(2)), int(sc_in.stride(3))
    if seg_len <= 0 or k_dim <= 0 or k_dim > 1024:
        return None
    t_1d = temperatures.reshape(-1)[:bs]
    g_1d = greedy_mask.reshape(-1)[:bs]
    has_warp = warp_mask is not None
    w_1d = warp_mask.reshape(-1)[:bs] if has_warp else g_1d
    m_1d = min_ps.reshape(-1)[:bs] if has_user_mp else t_1d
    if (
        t_1d.device != scores.device
        or g_1d.device != scores.device
        or w_1d.device != scores.device
        or m_1d.device != scores.device
    ):
        return None
    out = torch.empty((bs, seg_len, k_dim), dtype=scores.dtype, device=scores.device)
    s_lo = float(dt_lo if dt_lo > 0.0 else (wt_lo if wt_lo > 0.0 else 0.95))
    block_k = max(4, _next_pow2(k_dim))
    _fused_draft_sample_prep_kernel[(bs * seg_len,)](
        sc_in,
        out,
        t_1d,
        g_1d,
        w_1d,
        m_1d,
        sb,
        ss,
        sk,
        int(t_1d.stride(0)),
        int(g_1d.stride(0)),
        int(w_1d.stride(0)) if has_warp else 0,
        int(m_1d.stride(0)) if has_user_mp else 0,
        seg_len,
        k_dim,
        float(dt_lo),
        float(dt_hi),
        float(dp_lo),
        float(dp_hi),
        float(mp_lo),
        float(mp_hi),
        s_lo,
        float(wt_hi),
        float(wmp_hi),
        HAS_WARP=has_warp,
        HAS_USER_MP=has_user_mp,
        NEED_ENT_T=need_ent_t,
        NEED_ENT_MP=need_ent_mp,
        BLOCK_K=block_k,
        num_warps=1,
    )
    return out.reshape(scores.shape)


# ===========================================================================
# 5) Zero-Overhead Fused Triton Kernels for V15.16 Warp State Machine &
#    Selector Sampling Accept (~9.07 ms/step eager PyTorch -> ~0.15 ms/step!)
# ===========================================================================
if _HAS_TRITON:

    @triton.jit
    def _fused_warp_get_mask_kernel(
        rows_ptr,
        cooldown_ptr,
        seen_et_ptr,
        cl_ptr,
        tll_ptr,
        wa_ptr,
        wc_ptr,
        obs_ptr,
        stale_ptr,
        anchor_ptr,
        prompt_et_ptr,
        out_state_ptr,
        num_rows,
        te_id,
        HAS_TE: tl.constexpr,
        USE_WARP: tl.constexpr,
        THINK_STRUCT_WARP: tl.constexpr,
        IN_THINK_MAX_OBS: tl.constexpr,
        LOSSLESS_IN_THINK: tl.constexpr,
        POST_THINK_START_ON: tl.constexpr,
        WARP_START_ON: tl.constexpr,
        HAS_STALE: tl.constexpr,
        HAS_ANCHOR: tl.constexpr,
        HAS_PROMPT_ET: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.load(rows_ptr + b).to(tl.int64)
        r = tl.maximum(tl.minimum(r, num_rows - 1), 0)
        in_cd = tl.load(cooldown_ptr + r) > 0
        if USE_WARP:
            seen_et = tl.load(seen_et_ptr + r) != 0
            not_cl = tl.load(cl_ptr + r) == 0
            not_tll = tl.load(tll_ptr + r) == 0
            wa_cur = tl.load(wa_ptr + r) != 0
            wc_cur = tl.load(wc_ptr + r) != 0
            obs_cur = tl.load(obs_ptr + r)
            think_struct_ok = (THINK_STRUCT_WARP != 0) & (~seen_et) & not_cl & not_tll & wc_cur
            phase_ok = (seen_et & not_cl) | think_struct_ok
            if IN_THINK_MAX_OBS > 0:
                phase_ok = phase_ok | (not_cl & (obs_cur <= IN_THINK_MAX_OBS))
            if LOSSLESS_IN_THINK:
                ll_phase = (((~seen_et) & (~think_struct_ok) & (HAS_TE != 0)) | (~not_cl) | (~not_tll))
            else:
                ll_phase = (~not_cl) | (~not_tll)
            force_ll = in_cd | ll_phase
            active = wa_cur & (~force_ll) & phase_ok
            confirmed = active & wc_cur
            st = tl.where(
                force_ll,
                tl.full((), -1, dtype=tl.int8),
                tl.where(
                    active,
                    tl.where(confirmed, tl.full((), 2, dtype=tl.int8), tl.full((), 1, dtype=tl.int8)),
                    tl.full((), 0, dtype=tl.int8),
                ),
            )
        else:
            st = tl.where(in_cd, tl.full((), -1, dtype=tl.int8), tl.full((), 0, dtype=tl.int8))

        if HAS_STALE:
            is_stale = tl.load(stale_ptr + b) != 0
            if USE_WARP and (POST_THINK_START_ON or LOSSLESS_IN_THINK) and HAS_TE:
                init_et = tl.full((), False, dtype=tl.int1)
                if HAS_ANCHOR:
                    anc = tl.load(anchor_ptr + b).to(tl.int64)
                    init_et = init_et | (anc == te_id)
                if HAS_PROMPT_ET:
                    init_et = init_et | (tl.load(prompt_et_ptr + b) != 0)
                et_v = tl.full((), 1 if POST_THINK_START_ON else 0, dtype=tl.int8)
                th_v = tl.full((), -1 if LOSSLESS_IN_THINK else (1 if WARP_START_ON else 0), dtype=tl.int8)
                start_v = tl.where(init_et, et_v, th_v)
                st = tl.where(is_stale, start_v, st)
            elif WARP_START_ON and USE_WARP:
                st = tl.where(is_stale, tl.full((), 1, dtype=tl.int8), st)
            else:
                st = tl.where(is_stale, tl.full((), 0, dtype=tl.int8), st)
        tl.store(out_state_ptr + b, st)

    @triton.jit
    def _fused_warp_prepare_reset_kernel(
        rows_ptr,
        pref_ptr,
        cands_ptr,
        stride_cb,
        rid_reset_ptr,
        prompt_et_ptr,
        last_seq_len_ptr,
        last_tok_ptr,
        cooldown_ptr,
        seen_et_ptr,
        cl_ptr,
        raw_ent_sum_ptr,
        raw_ent_ema_ptr,
        tll_ptr,
        ema_hi90_ptr,
        cum_s_sum_ptr,
        obs_toks_ptr,
        wa_ptr,
        wc_ptr,
        strikes_ptr,
        phase_steps_ptr,
        phase_acc_ptr,
        tau_ema_ptr,
        out_warp_req_ptr,
        out_cur_cd_ptr,
        num_rows,
        warp_ema_init,
        te_id,
        HAS_TE: tl.constexpr,
        HAS_RID_RESET: tl.constexpr,
        HAS_PROMPT_ET: tl.constexpr,
        USE_WARP: tl.constexpr,
        POST_THINK_START_ON: tl.constexpr,
        WARP_START_ON: tl.constexpr,
        THINK_STRUCT_WARP: tl.constexpr,
        IN_THINK_MAX_OBS: tl.constexpr,
        LOSSLESS_IN_THINK: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.load(rows_ptr + b).to(tl.int64)
        r = tl.maximum(tl.minimum(r, num_rows - 1), 0)
        pref = tl.load(pref_ptr + b).to(tl.int64)
        anc64 = tl.load(cands_ptr + b.to(tl.int64) * stride_cb).to(tl.int64)
        anc32 = anc64.to(tl.int32)
        reset = (pref != tl.load(last_seq_len_ptr + r)) | (anc32 != tl.load(last_tok_ptr + r))
        if HAS_RID_RESET:
            reset = reset | (tl.load(rid_reset_ptr + b) != 0)
        init_et = tl.full((), False, dtype=tl.int1)
        if HAS_TE:
            init_et = anc64 == te_id
            if HAS_PROMPT_ET:
                init_et = init_et | (tl.load(prompt_et_ptr + b) != 0)

        seen_et = tl.where(reset, init_et, tl.load(seen_et_ptr + r) != 0)
        cl = tl.where(reset, tl.full((), False, dtype=tl.int1), tl.load(cl_ptr + r) != 0)
        tll = tl.where(reset, tl.full((), False, dtype=tl.int1), tl.load(tll_ptr + r) != 0)
        tl.store(seen_et_ptr + r, seen_et)
        tl.store(cl_ptr + r, cl)
        tl.store(tll_ptr + r, tll)
        tl.store(raw_ent_sum_ptr + r, tl.where(reset, 0.0, tl.load(raw_ent_sum_ptr + r)))
        tl.store(raw_ent_ema_ptr + r, tl.where(reset, 0.0, tl.load(raw_ent_ema_ptr + r)))

        cur_cd = tl.where(reset, tl.full((), 0, dtype=tl.int32), tl.load(cooldown_ptr + r))
        tl.store(out_cur_cd_ptr + b, cur_cd)

        if USE_WARP:
            init_start = (init_et & (POST_THINK_START_ON != 0)) | ((~init_et) & (WARP_START_ON != 0))
            init_ema = tl.where(init_start, 0.0, warp_ema_init)
            tl.store(ema_hi90_ptr + r, tl.where(reset, init_ema, tl.load(ema_hi90_ptr + r)))
            tl.store(cum_s_sum_ptr + r, tl.where(reset, 0.0, tl.load(cum_s_sum_ptr + r)))
            obs_v = tl.where(reset, tl.full((), 0, dtype=tl.int32), tl.load(obs_toks_ptr + r))
            wa_v = tl.where(reset, init_start, tl.load(wa_ptr + r) != 0)
            wc_v = tl.where(reset, tl.full((), False, dtype=tl.int1), tl.load(wc_ptr + r) != 0)
            tl.store(obs_toks_ptr + r, obs_v)
            tl.store(wa_ptr + r, wa_v)
            tl.store(wc_ptr + r, wc_v)
            tl.store(
                strikes_ptr + r,
                tl.where(reset, tl.full((), 0, dtype=tl.int32), tl.load(strikes_ptr + r).to(tl.int32)).to(tl.int8),
            )
            tl.store(phase_steps_ptr + r, tl.where(reset, tl.full((), 0, dtype=tl.int32), tl.load(phase_steps_ptr + r)))
            tl.store(phase_acc_ptr + r, tl.where(reset, tl.full((), 0, dtype=tl.int32), tl.load(phase_acc_ptr + r)))
            tl.store(tau_ema_ptr + r, tl.where(reset, 0.0, tl.load(tau_ema_ptr + r)))

            not_cl = ~cl
            not_tll = ~tll
            think_struct_ok = (THINK_STRUCT_WARP != 0) & (~seen_et) & not_cl & not_tll & wc_v
            phase_ok = (seen_et & not_cl) | think_struct_ok
            if IN_THINK_MAX_OBS > 0:
                phase_ok = phase_ok | (not_cl & (obs_v <= IN_THINK_MAX_OBS))
            if LOSSLESS_IN_THINK:
                ll_row = (((~seen_et) & (~think_struct_ok) & (HAS_TE != 0)) | (~not_cl) | (~not_tll) | (cur_cd > 0))
            else:
                ll_row = (~not_cl) | (~not_tll) | (cur_cd > 0)
            wa_eff = wa_v & (~ll_row) & phase_ok
            wc_eff = wa_eff & wc_v
            wrm = tl.where(
                ll_row,
                tl.full((), -1, dtype=tl.int8),
                tl.where(
                    wa_eff,
                    tl.where(wc_eff, tl.full((), 2, dtype=tl.int8), tl.full((), 1, dtype=tl.int8)),
                    tl.full((), 0, dtype=tl.int8),
                ),
            )
            tl.store(out_warp_req_ptr + b, wrm)

    @triton.jit
    def _fused_warp_post_check_kernel(
        self_loop_core_ptr,
        warp_stutter_ptr,
        consec_ng_ptr,
        copy_mask_ptr,
        cur_cd_ptr,
        out_cm_ok_ptr,
        out_self_loop_eff_ptr,
        out_ws_only_ptr,
        out_cw_ptr,
        out_cwh_ptr,
        out_cwu_ptr,
        out_w_sev_rep_ptr,
        gamma,
        warp_consec_ng,
        warp_consec_hi,
        warp_consec_uncond_sl,
        warp_consec_uncond_all,
        HAS_COPY_MASK: tl.constexpr,
        COMPUTE_WARP: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        b = tl.program_id(0)
        j = tl.arange(0, BLOCK_G)
        jv = j < gamma
        base = b.to(tl.int64) * gamma + j
        if HAS_COPY_MASK:
            cm_ok = (tl.load(copy_mask_ptr + base, mask=jv, other=0) == 0) & jv
        else:
            cm_ok = jv
        sl_core = (tl.load(self_loop_core_ptr + base, mask=jv, other=0) != 0) & jv
        sl_eff = sl_core & cm_ok
        tl.store(out_cm_ok_ptr + base, cm_ok, mask=jv)
        tl.store(out_self_loop_eff_ptr + base, sl_eff, mask=jv)
        if COMPUTE_WARP:
            ws = (tl.load(warp_stutter_ptr + base, mask=jv, other=0) != 0) & cm_ok
            cng = tl.load(consec_ng_ptr + base, mask=jv, other=0)
            has_wcn = warp_consec_ng > 0
            cw = has_wcn & (cng >= warp_consec_ng) & cm_ok
            cwh = has_wcn & (cng >= warp_consec_hi) & cm_ok
            cwu = has_wcn & (((cng >= warp_consec_uncond_sl) & sl_eff) | ((cng >= warp_consec_uncond_all) & cm_ok))
            in_cd = (tl.load(cur_cd_ptr + b) > 0) & jv
            tl.store(out_ws_only_ptr + base, ws, mask=jv)
            tl.store(out_cw_ptr + base, cw, mask=jv)
            tl.store(out_cwh_ptr + base, cwh, mask=jv)
            tl.store(out_cwu_ptr + base, cwu, mask=jv)
            tl.store(out_w_sev_rep_ptr + base, in_cd, mask=jv)

    @triton.jit
    def _fused_warp_pre_commit_kernel(
        rows_ptr,
        cooldown_ptr,
        anad_recent_ptr,
        seen_et_ptr,
        cl_ptr,
        obs_toks_ptr,
        wa_ptr,
        wc_ptr,
        strikes_ptr,
        ema_hi90_ptr,
        cum_s_sum_ptr,
        raw_ent_sum_ptr,
        raw_ent_ema_ptr,
        wrm_ptr,
        wtok_ptr,
        pmax_ptr,
        severe_pos_ptr,
        anad_pos_ptr,
        consec_ng_ptr,
        self_loop_eff_ptr,
        ws_raw_ptr,
        wc_raw_ptr,
        wch_raw_ptr,
        wcu_raw_ptr,
        out_prev_cd_ptr,
        out_prev_anad_ptr,
        out_is_code_trend_ptr,
        out_eff_was_warp_ptr,
        out_eff_was_conf_ptr,
        out_warp_sev_pos_ptr,
        out_prose_sev_commit_ptr,
        out_commit_sev_ptr,
        out_commit_anad_ptr,
        gamma,
        code_consec_thr,
        rep_consec_sev,
        code_trend_thr,
        warp_cum_min,
        warp_cum_exit,
        prose_p_max,
        DUAL_BETA: tl.constexpr,
        HAS_REP_CONSEC_SEV: tl.constexpr,
        HAS_WRM: tl.constexpr,
        HAS_WTOK: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.load(rows_ptr + b).to(tl.int64)
        tl.store(out_prev_cd_ptr + b, tl.load(cooldown_ptr + r))
        tl.store(out_prev_anad_ptr + b, tl.load(anad_recent_ptr + r))

        was_warp = tl.full((), False, dtype=tl.int1)
        was_conf = tl.full((), False, dtype=tl.int1)
        if HAS_WRM:
            wrm_v = tl.load(wrm_ptr + b).to(tl.int32)
            was_warp = wrm_v > 0
            was_conf = wrm_v >= 2
            if HAS_WTOK:
                wtok_v = tl.load(wtok_ptr + b) != 0
                was_warp = was_warp & wtok_v
                was_conf = was_conf & wtok_v
        tl.store(out_eff_was_warp_ptr + b, was_warp)
        tl.store(out_eff_was_conf_ptr + b, was_conf)

        seen_et = tl.load(seen_et_ptr + r) != 0
        not_cl = tl.load(cl_ptr + r) == 0
        post_nc = seen_et & not_cl
        obs_i = tl.load(obs_toks_ptr + r)
        obs_f = tl.maximum(obs_i, 1).to(tl.float32)
        wa_r = tl.load(wa_ptr + r) != 0
        wc_r = tl.load(wc_ptr + r) != 0
        strk_r = tl.load(strikes_ptr + r).to(tl.int32)
        ema_r = tl.load(ema_hi90_ptr + r)
        cum_m = tl.load(cum_s_sum_ptr + r) / obs_f
        raw_m = tl.load(raw_ent_sum_ptr + r) / obs_f
        raw_e = tl.load(raw_ent_ema_ptr + r)
        cum_ok = (warp_cum_min <= -0.999) | (cum_m >= warp_cum_exit)
        is_code = (
            post_nc
            & ((obs_i >= 6) | wc_r | wa_r)
            & (strk_r < 3)
            & (
                ((ema_r >= code_trend_thr) & cum_ok)
                | ((raw_e >= 0.08) & (raw_m >= 0.08) & cum_ok)
                | (wa_r & (obs_i < 8) & (strk_r == 0))
            )
        )
        tl.store(out_is_code_trend_ptr + b, is_code)

        j = tl.arange(0, BLOCK_G)
        jv = j < gamma
        base = b.to(tl.int64) * gamma + j
        pm = tl.load(pmax_ptr + base, mask=jv, other=0.0)
        sp = (tl.load(severe_pos_ptr + base, mask=jv, other=0) != 0) & jv
        ap = (tl.load(anad_pos_ptr + base, mask=jv, other=0) != 0) & jv
        cng = tl.load(consec_ng_ptr + base, mask=jv, other=0)
        sle = (tl.load(self_loop_eff_ptr + base, mask=jv, other=0) != 0) & jv
        ws = (tl.load(ws_raw_ptr + base, mask=jv, other=0) != 0) & jv
        wc = (tl.load(wc_raw_ptr + base, mask=jv, other=0) != 0) & jv
        wch = (tl.load(wch_raw_ptr + base, mask=jv, other=0) != 0) & jv
        wcu = (tl.load(wcu_raw_ptr + base, mask=jv, other=0) != 0) & jv

        if DUAL_BETA:
            ws_eff = ws & (pm < 0.45)
            wc_eff = (wc & (pm < 0.95)) | (wch & (pm < 0.985)) | wcu
        else:
            ws_eff = ws
            wc_eff = wc | wch | wcu
        wsp = ws_eff | wc_eff

        if DUAL_BETA:
            if HAS_REP_CONSEC_SEV:
                consec_only = tl.where(is_code | post_nc, cng >= code_consec_thr, cng >= rep_consec_sev)
            else:
                consec_only = j < 0
            hi_conf_loop = tl.where(post_nc, wsp, sle)
            prose_sev = tl.where(pm >= prose_p_max, consec_only | hi_conf_loop, sp)
            anad_prose = ap & (pm < prose_p_max)
            anad_w = ap & (pm < 0.40)
        else:
            prose_sev = sp
            anad_prose = ap
            anad_w = ap

        use_code_mode = was_conf | is_code
        commit_sev = tl.where(use_code_mode, wsp, prose_sev)
        commit_anad = tl.where(use_code_mode, anad_w, anad_prose)

        tl.store(out_warp_sev_pos_ptr + base, wsp, mask=jv)
        tl.store(out_prose_sev_commit_ptr + base, prose_sev, mask=jv)
        tl.store(out_commit_sev_ptr + base, commit_sev, mask=jv)
        tl.store(out_commit_anad_ptr + base, commit_anad, mask=jv)

    @triton.jit
    def _fused_warp_post_commit_kernel(
        rows_ptr,
        out_tokens_ptr,
        stride_ob,
        commit_lens_ptr,
        pmax_ptr,
        prose_rep_ptr,
        struct_gram_ptr,
        wtok_ptr,
        temps_ptr,
        severe_pos_ptr,
        anad_pos_ptr,
        consec_ng_ptr,
        self_loop_eff_ptr,
        cm_ok_ptr,
        hard_rep_ptr,
        req_gram_ptr,
        prev_cd_ptr,
        prev_anad_ptr,
        is_code_trend_ptr,
        eff_was_warp_ptr,
        eff_was_conf_ptr,
        warp_sev_pos_ptr,
        prose_sev_commit_ptr,
        cooldown_ptr,
        ng_streak_ptr,
        anad_recent_ptr,
        bi_pos_ptr,
        tri_pos_ptr,
        bg_pos_ptr,
        ema_hi90_ptr,
        cum_s_sum_ptr,
        obs_toks_ptr,
        wa_ptr,
        wc_ptr,
        strikes_ptr,
        seen_et_ptr,
        cl_ptr,
        raw_ent_sum_ptr,
        raw_ent_ema_ptr,
        tll_ptr,
        phase_steps_ptr,
        phase_acc_ptr,
        tau_ema_ptr,
        block_size,
        gamma,
        cooldown_steps,
        anad_win,
        code_consec_thr,
        rep_consec_sev,
        warp_consec_ng,
        warp_hi_thr,
        warp_uncond_thr,
        prose_p_max,
        warp_p_thresh,
        warp_lo_weight,
        warp_ema_alpha,
        warp_ema_decay,
        warp_ema_decay_cap,
        warp_code_decay_cap,
        warp_ema_thresh,
        warp_exit_thresh,
        warp_min_obs,
        warp_cum_min,
        warp_cum_exit,
        warp_in_think_max_obs,
        warp_ema_init,
        te_id,
        HAS_TE: tl.constexpr,
        HAS_COOLDOWN: tl.constexpr,
        HAS_WARP_CONSEC: tl.constexpr,
        DUAL_BETA: tl.constexpr,
        THINK_STRUCT_WARP: tl.constexpr,
        POST_THINK_START_ON: tl.constexpr,
        HAS_PROSE: tl.constexpr,
        HAS_STRUCT_GRAM: tl.constexpr,
        HAS_WTOK: tl.constexpr,
        HAS_TEMPS: tl.constexpr,
        HAS_HARD: tl.constexpr,
        HAS_REQ_GRAM: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.load(rows_ptr + b).to(tl.int64)
        c_i = tl.load(commit_lens_ptr + b).to(tl.int32)
        c_i = tl.maximum(tl.minimum(c_i, block_size), 0)
        j = tl.arange(0, BLOCK_G)
        jv = j < gamma
        base = b.to(tl.int64) * gamma + j

        acc_draft = ((j + 1) < c_i) & jv
        obs_mask = (j < tl.minimum(c_i, gamma)) & jv
        pm = tl.load(pmax_ptr + base, mask=jv, other=0.0)
        pm_fin = (pm == pm) & (pm < 3.4e38) & (pm > -3.4e38) & jv

        was_warp = tl.load(eff_was_warp_ptr + b) != 0
        was_conf = tl.load(eff_was_conf_ptr + b) != 0
        was_startup = was_warp & (~was_conf)
        is_code_trend = tl.load(is_code_trend_ptr + b) != 0
        seen_et = tl.load(seen_et_ptr + r) != 0
        cur_cl = tl.load(cl_ptr + r) != 0
        post_nc = seen_et & (~cur_cl)
        t_ok = (tl.load(wtok_ptr + b) != 0) if HAS_WTOK else tl.full((), True, dtype=tl.int1)
        non_gram = (tl.load(req_gram_ptr + b) == 0) if HAS_REQ_GRAM else tl.full((), True, dtype=tl.int1)
        prev_cd = tl.load(prev_cd_ptr + b)
        prev_anad = tl.load(prev_anad_ptr + b)
        cur_ng_streak = tl.load(ng_streak_ptr + r)

        sp = (tl.load(severe_pos_ptr + base, mask=jv, other=0) != 0) & jv
        ap = (tl.load(anad_pos_ptr + base, mask=jv, other=0) != 0) & jv
        cng = tl.load(consec_ng_ptr + base, mask=jv, other=0)
        sle = (tl.load(self_loop_eff_ptr + base, mask=jv, other=0) != 0) & jv
        cmo = (tl.load(cm_ok_ptr + base, mask=jv, other=0) != 0) & jv
        wsp = (tl.load(warp_sev_pos_ptr + base, mask=jv, other=0) != 0) & jv
        psc = (tl.load(prose_sev_commit_ptr + base, mask=jv, other=0) != 0) & jv

        if DUAL_BETA:
            anad_prose_pos = ap & (pm < prose_p_max)
            anad_conf_pos = ap & (pm < 0.40)
            anad_row_eff = tl.where(was_conf | is_code_trend, anad_conf_pos, anad_prose_pos)
        else:
            anad_row_eff = ap
        anad_hit_row = tl.sum((acc_draft & anad_row_eff).to(tl.int32), axis=0) > 0
        chained_anad_row = anad_hit_row & (prev_anad > 0) & (anad_win > 0)

        b_pos_nc = tl.maximum(tl.minimum(c_i - 1, gamma - 1), 0)
        pm_bonus = tl.sum(tl.where((j == b_pos_nc) & jv, pm, 0.0), axis=0)
        if DUAL_BETA:
            bonus_hi_conf = pm_bonus >= prose_p_max
            bonus_lt95 = pm_bonus < 0.95
            bonus_lt985 = pm_bonus < 0.985
        else:
            bonus_hi_conf = tl.full((), False, dtype=tl.int1)
            bonus_lt95 = tl.full((), True, dtype=tl.int1)
            bonus_lt985 = tl.full((), True, dtype=tl.int1)

        step_has_copy = tl.sum((acc_draft & (~cmo)).to(tl.int32), axis=0) > 0
        warp_consec_hit = tl.sum((acc_draft & wsp).to(tl.int32), axis=0) > 0
        if HAS_WARP_CONSEC:
            warp_consec_hit = warp_consec_hit | (
                (c_i > 0)
                & (~step_has_copy)
                & (
                    (bonus_lt95 & (cur_ng_streak >= warp_consec_ng))
                    | (bonus_lt985 & (cur_ng_streak >= warp_hi_thr))
                    | (cur_ng_streak >= warp_uncond_thr)
                )
            )
        warp_real_sev = warp_consec_hit | chained_anad_row
        prose_bonus_thr = tl.where(is_code_trend | (post_nc & bonus_hi_conf), code_consec_thr, rep_consec_sev)
        prose_bonus_sev = (c_i > 0) & (rep_consec_sev > 0) & (cur_ng_streak >= prose_bonus_thr)
        prose_sev_row = (tl.sum((acc_draft & psc).to(tl.int32), axis=0) > 0) | prose_bonus_sev

        cur_cd_val = tl.load(cooldown_ptr + r)
        if HAS_COOLDOWN:
            cd_dec = tl.maximum(prev_cd - 1, 0)
            warp_cd = tl.where(warp_real_sev, cooldown_steps, cd_dec)
            strict_prose_cd = tl.where(prose_sev_row | chained_anad_row, cooldown_steps, cd_dec)
            adj_cd = tl.where(was_conf | is_code_trend, warp_cd, strict_prose_cd)
            cur_cd_val = tl.where(c_i > 0, adj_cd, prev_cd)

        if HAS_TEMPS:
            t_v = tl.maximum(tl.minimum(tl.load(temps_ptr + b), 1.0), 0.1)
            odds = (1.0 - warp_p_thresh) / tl.maximum(warp_p_thresh, 1e-6)
            p_thr = 1.0 / (1.0 + tl.exp(tl.log(odds) / t_v))
            p_lo50 = tl.maximum(tl.minimum(tl.exp(tl.log(0.50) * t_v), 0.80), 0.50)
        else:
            p_thr = warp_p_thresh
            p_lo50 = 0.50

        is_hi90 = (pm >= p_thr).to(tl.float32)
        is_lo50 = (pm < p_lo50).to(tl.float32)
        base_rep_thr = tl.maximum(4, rep_consec_sev)
        code_rep_thr = tl.maximum(base_rep_thr, tl.where(warp_consec_ng > 0, warp_consec_ng, 48))
        if DUAL_BETA:
            hi_code_pos = post_nc & (pm >= prose_p_max)
        else:
            hi_code_pos = j < 0
        code_or_hi = (was_conf | is_code_trend) | hi_code_pos
        rep_thr_col = tl.where(code_or_hi, code_rep_thr, base_rep_thr)
        loop_zero = tl.where(code_or_hi, wsp, sle)
        if DUAL_BETA:
            anad_zero = tl.where(was_conf | is_code_trend, ap & (pm < 0.40), ap & (pm < prose_p_max))
        else:
            anad_zero = ap

        rep_zero = acc_draft & (
            (((cng >= rep_thr_col) | anad_zero | (sp & (pm < prose_p_max))) & cmo)
            | loop_zero
        )
        bonus_pos = (c_i > 0) & (c_i <= gamma) & (j == (c_i - 1)) & jv
        rep_zero = rep_zero | (bonus_pos & cmo & (cur_ng_streak >= rep_thr_col))
        hi90_clean = tl.where(rep_zero, 0.0, is_hi90)
        anad_lo_obs = acc_draft & anad_zero
        if HAS_PROSE:
            pr_m = (tl.load(prose_rep_ptr + base, mask=jv, other=0) != 0) & jv
            prose_lo_obs = acc_draft & pr_m & (pm < prose_p_max)
        else:
            prose_lo_obs = j < 0

        s_val = hi90_clean - warp_lo_weight * is_lo50 - prose_lo_obs.to(tl.float32) - 2.0 * anad_lo_obs.to(tl.float32)
        clean_mask = obs_mask & pm_fin
        if HAS_STRUCT_GRAM:
            sg_m = (tl.load(struct_gram_ptr + base, mask=jv, other=0) != 0) & jv
            clean_mask = clean_mask & (~sg_m)
        n_clean = tl.sum(clean_mask.to(tl.float32), axis=0)
        step_s_sum = tl.sum(tl.where(clean_mask, s_val, 0.0), axis=0)
        s_mean = step_s_sum / tl.maximum(n_clean, 1.0)

        raw_ent_val = is_hi90 - 0.75 * is_lo50
        step_raw_ent_sum = tl.sum(tl.where(clean_mask, raw_ent_val, 0.0), axis=0)
        step_raw_ent_mean = step_raw_ent_sum / tl.maximum(n_clean, 1.0)

        cur_ema = tl.load(ema_hi90_ptr + r)
        prev_obs = tl.load(obs_toks_ptr + r)
        one_m_a = tl.maximum(tl.minimum(1.0 - warp_ema_alpha, 0.999), 0.01)
        w_ema = 1.0 - tl.exp(tl.log(one_m_a) * n_clean)
        w_unb = n_clean / tl.maximum(prev_obs.to(tl.float32) + n_clean, 1.0)
        w = tl.where(prev_obs < 20, tl.maximum(w_ema, w_unb), w_ema)
        upd_ema = tl.where(n_clean > 0.0, cur_ema + w * (s_mean - cur_ema), cur_ema)

        if HAS_HARD:
            hl_mask = obs_mask & cmo
            if HAS_STRUCT_GRAM:
                hl_mask = hl_mask & (~sg_m)
            hr_m = (tl.load(hard_rep_ptr + base, mask=jv, other=0) != 0) & jv
            hard_loop_row = tl.sum((hl_mask & hr_m).to(tl.int32), axis=0) > 0
        else:
            hard_loop_row = tl.full((), False, dtype=tl.int1)

        prose_decay_row = prose_sev_row | chained_anad_row | hard_loop_row
        rep_decay_row = tl.where(was_conf | is_code_trend, warp_real_sev | hard_loop_row, prose_decay_row)
        cur_strikes = tl.load(strikes_ptr + r).to(tl.int32)
        hard_crush = chained_anad_row | hard_loop_row | (warp_real_sev & (cur_strikes >= 2)) | ((~was_conf) & (~is_code_trend))
        decay_cap = tl.where(hard_crush, warp_ema_decay_cap, warp_code_decay_cap)
        raw_dec = tl.minimum(upd_ema - warp_ema_decay, decay_cap)
        decayed = tl.where(hard_crush, raw_dec, tl.maximum(raw_dec, warp_code_decay_cap))
        new_ema = tl.maximum(tl.minimum(tl.where(rep_decay_row, decayed, upd_ema), 1.0), -1.0)

        upd_row = (c_i > 0) & non_gram
        strike_inc = (was_conf & warp_real_sev) | hard_loop_row
        new_strikes = tl.where(
            hard_loop_row,
            tl.full((), 3, dtype=tl.int32),
            tl.where(
                strike_inc,
                tl.minimum(cur_strikes + 1, 4),
                tl.where(
                    was_conf & (c_i >= 5) & (cur_strikes < 3) & (cur_ng_streak == 0),
                    tl.maximum(cur_strikes - 1, 0),
                    cur_strikes,
                ),
            ),
        )
        reset_ng_strike = upd_row & strike_inc & (cur_strikes < 2) & (~hard_loop_row)
        cur_ng_out = tl.where(reset_ng_strike, tl.full((), 0, dtype=tl.int32), cur_ng_streak)

        prev_ps = tl.load(phase_steps_ptr + r)
        prev_pt = tl.load(phase_acc_ptr + r)
        new_ps = prev_ps + tl.where(upd_row, 1, 0)
        new_pt = prev_pt + tl.where(upd_row, c_i, 0)
        phase_tau = new_pt.to(tl.float32) / tl.maximum(new_ps, 1).to(tl.float32)

        cur_tau_ema = tl.load(tau_ema_ptr + r)
        c_f32 = c_i.to(tl.float32)
        w_tau = tl.where(prev_ps < 12, 1.0 / tl.maximum(new_ps, 1).to(tl.float32), 0.08)
        new_tau_ema = tl.where(upd_row, cur_tau_ema + w_tau * (c_f32 - cur_tau_ema), cur_tau_ema)

        new_obs = prev_obs + tl.where(upd_row, n_clean.to(tl.int32), 0)
        cur_raw_sum = tl.load(raw_ent_sum_ptr + r)
        new_raw_ent_sum = cur_raw_sum + tl.where(upd_row, step_raw_ent_sum, 0.0)
        raw_ent_mean = new_raw_ent_sum / tl.maximum(new_obs, 1).to(tl.float32)

        w_re_ema = 1.0 - tl.exp(tl.log(0.96) * n_clean)
        w_re = tl.where(prev_obs < 20, tl.maximum(w_re_ema, w_unb), w_re_ema)
        cur_raw_ema = tl.load(raw_ent_ema_ptr + r)
        new_raw_ema = tl.maximum(tl.minimum(tl.where(n_clean > 0.0, cur_raw_ema + w_re * (step_raw_ent_mean - cur_raw_ema), cur_raw_ema), 1.0), -1.0)

        cur_tll = tl.load(tll_ptr + r) != 0
        tll_loop = was_conf & (hard_loop_row | warp_real_sev | (cur_ng_streak >= 32) | (new_strikes >= 3))
        tll_trig = (
            (~seen_et)
            & (
                ((new_obs >= 48) & (raw_ent_mean < -0.01))
                | ((new_obs >= 64) & (new_raw_ema < -0.12) & (raw_ent_mean < 0.06))
                | ((new_obs >= 512) & (raw_ent_mean < 0.12) & (phase_tau < 3.8))
                | ((new_obs >= 1024) & (phase_tau < 4.5))
                | tll_loop
            )
        )
        new_tll = cur_tll | tll_trig

        cur_cum_s = tl.load(cum_s_sum_ptr + r)
        raw_cum_s = cur_cum_s + tl.where(upd_row, step_s_sum, 0.0)
        cum_crush_trig = chained_anad_row | hard_loop_row
        crush_cum = tl.minimum(raw_cum_s, -0.25 * tl.maximum(new_obs, 1).to(tl.float32))
        new_cum_s = tl.where(upd_row & rep_decay_row & cum_crush_trig, crush_cum, raw_cum_s)
        cum_s_mean = new_cum_s / tl.maximum(new_obs, 1).to(tl.float32)

        cum_enter_ok = (warp_cum_min <= -0.999) | (cum_s_mean >= warp_cum_min)
        cum_stay_ok = (warp_cum_min <= -0.999) | (cum_s_mean >= warp_cum_exit)

        phase_allows = post_nc | ((warp_in_think_max_obs > 0) & (~cur_cl) & (new_obs <= warp_in_think_max_obs))
        base_ok = phase_allows & t_ok & non_gram & (cur_cd_val <= 0) & (~rep_decay_row) & (new_strikes < 3)
        sprt_fast_conf = post_nc & (new_obs >= 6) & (cum_s_mean >= 0.25) & (new_ema >= warp_ema_thresh)
        std_conf = (new_obs >= warp_min_obs) & (new_ema >= warp_ema_thresh) & cum_enter_ok
        post_raw_ok = post_nc & t_ok & non_gram & (cur_cd_val <= 0) & (~warp_real_sev) & (~hard_loop_row) & (new_strikes < 3)
        post_raw_enter = (
            post_raw_ok
            & (cum_s_mean >= 0.00)
            & (
                ((new_obs >= 6) & (raw_ent_mean >= 0.15) & (new_raw_ema >= 0.15))
                | ((new_obs >= 8) & (new_ps >= 4) & (raw_ent_mean >= 0.08) & (new_raw_ema >= 0.08) & (new_tau_ema >= 3.2))
            )
        )
        post_raw_stay = (
            post_raw_ok
            & (raw_ent_mean >= 0.03)
            & (new_raw_ema >= 0.03)
            & (cum_s_mean >= -0.05)
            & ((new_ps < 4) | (new_tau_ema >= 2.8))
        )
        can_confirm = (base_ok & (sprt_fast_conf | std_conf)) | post_raw_enter
        can_stay_conf = (base_ok & (new_ema >= warp_exit_thresh) & cum_stay_ok) | post_raw_stay

        think_struct_enter = (
            (THINK_STRUCT_WARP != 0)
            & (~seen_et)
            & (~new_tll)
            & (~cur_cl)
            & (new_obs >= 16)
            & (phase_tau >= 2.5)
            & (raw_ent_mean >= 0.18)
            & (new_raw_ema >= 0.18)
            & (cum_s_mean >= 0.00)
            & ((n_clean <= 0.0) | (step_raw_ent_mean >= -0.05))
            & t_ok
            & non_gram
            & (~warp_real_sev)
            & (~hard_loop_row)
            & (new_strikes < 3)
            & ((cur_strikes == 0) | (cur_cd_val <= 0))
        )
        think_struct_stay = (
            (THINK_STRUCT_WARP != 0)
            & was_conf
            & (~seen_et)
            & (~new_tll)
            & (~cur_cl)
            & (raw_ent_mean >= 0.10)
            & (new_raw_ema >= 0.10)
            & (cum_s_mean >= -0.05)
            & t_ok
            & non_gram
            & (~warp_real_sev)
            & (~hard_loop_row)
            & (new_strikes < 3)
            & (cur_cd_val <= 0)
        )
        think_struct_conf = tl.where(was_conf, think_struct_stay, think_struct_enter)
        if HAS_COOLDOWN:
            cur_cd_val = tl.where(upd_row & think_struct_enter & (~was_conf) & (cur_strikes == 0), 0, cur_cd_val)

        next_confirmed = tl.where(was_conf, can_stay_conf, can_confirm) | think_struct_conf
        stay_startup = (
            was_startup
            & post_nc
            & (~next_confirmed)
            & base_ok
            & (~prose_sev_row)
            & (new_obs < warp_min_obs)
            & ((new_obs < 4) | (n_clean <= 0.0) | ((raw_ent_mean >= 0.0) & (step_raw_ent_mean >= 0.0)))
        )
        next_warp = next_confirmed | stay_startup

        new_seen_et = seen_et
        post_creative_trig = (
            post_nc
            & (~was_conf)
            & (
                ((new_obs >= 48) & (raw_ent_mean < -0.02))
                | ((new_obs >= 64) & (new_raw_ema < -0.12) & (raw_ent_mean < 0.05))
                | (new_strikes >= 3)
                | hard_loop_row
                | (chained_anad_row & (raw_ent_mean < 0.08))
            )
        )
        new_cl = cur_cl | post_creative_trig
        next_confirmed = tl.where(post_creative_trig, tl.full((), False, dtype=tl.int1), next_confirmed)
        next_warp = tl.where(post_creative_trig, tl.full((), False, dtype=tl.int1), next_warp)
        if HAS_TE:
            # Check all committed tokens (0..block_size-1) for think_end_id
            jb_v = j < block_size
            tok_b = tl.load(out_tokens_ptr + b.to(tl.int64) * stride_ob + j, mask=jb_v, other=-1).to(tl.int64)
            et_hit_full = (tok_b == te_id) & (j < c_i) & jb_v
            end_think_row = (tl.sum(et_hit_full.to(tl.int32), axis=0) > 0) & (~seen_et) & upd_row
            new_seen_et = seen_et | end_think_row
            et_g = et_hit_full & jv
            et_csum = tl.cumsum(et_g.to(tl.int32), axis=0)
            pre_et_mask = (et_csum == 0) & clean_mask
            pre_et_n = tl.sum(pre_et_mask.to(tl.float32), axis=0)
            pre_et_raw_sum = tl.sum(tl.where(pre_et_mask, raw_ent_val, 0.0), axis=0)
            think_total_obs = prev_obs + pre_et_n.to(tl.int32)
            think_total_raw_mean = (cur_raw_sum + pre_et_raw_sum) / tl.maximum(think_total_obs, 1).to(tl.float32)
            think_had_tll = cur_tll | tll_trig
            think_phase_tau = prev_pt.to(tl.float32) / tl.maximum(prev_ps, 1).to(tl.float32)
            think_was_creative = (
                ((think_total_obs >= 32) & (think_total_raw_mean < 0.00))
                | (think_had_tll & (think_total_obs >= 512) & (think_phase_tau < 3.6))
                | ((think_total_obs >= 2048) & (think_phase_tau < 4.5))
            )
            new_cl = new_cl | (end_think_row & think_was_creative)
            new_tll = tl.where(end_think_row, tl.full((), False, dtype=tl.int1), new_tll)
            handoff_warp = end_think_row & (~think_was_creative) & (~cur_cl) & (POST_THINK_START_ON != 0) & t_ok & non_gram
            post_et_mask = (et_csum > 0) & (~et_g) & clean_mask
            post_n = tl.sum(post_et_mask.to(tl.float32), axis=0)
            post_s_sum = tl.sum(tl.where(post_et_mask, s_val, 0.0), axis=0)
            post_s_mean = post_s_sum / tl.maximum(post_n, 1.0)
            post_raw_sum = tl.sum(tl.where(post_et_mask, raw_ent_val, 0.0), axis=0)
            post_raw_mean = post_raw_sum / tl.maximum(post_n, 1.0)
            post_obs = post_n.to(tl.int32)
            post_bad = ((post_obs > 0) & (post_raw_mean < 0.0)) | warp_real_sev | hard_loop_row | chained_anad_row
            think_was_struct = (
                (~think_was_creative)
                & (~think_had_tll)
                & (
                    (was_conf & (think_total_raw_mean >= 0.10))
                    | ((think_total_obs >= 16) & (think_total_raw_mean >= 0.16))
                )
            )
            post_conf = (((post_obs >= 6) & (post_raw_mean >= 0.20)) | think_was_struct) & (~post_bad)
            et_warp = handoff_warp & (~post_bad)
            et_conf = handoff_warp & post_conf
            et_ema_empty = tl.where(
                et_conf,
                tl.maximum(warp_ema_thresh + 0.05, 0.25),
                tl.where(handoff_warp, 0.0, warp_ema_init),
            )
            et_ema = tl.where(post_obs > 0, tl.maximum(tl.minimum(post_s_mean, 1.0), -1.0), et_ema_empty)
            et_cum_s = tl.where(post_obs > 0, post_s_sum, 0.0)
            et_raw_ent = tl.where(post_obs > 0, post_raw_sum, 0.0)
            et_raw_ema = tl.where(
                post_obs > 0,
                tl.maximum(tl.minimum(post_raw_mean, 1.0), -1.0),
                tl.where(et_conf, 0.25, 0.0),
            )
            et_ps = tl.where(post_obs > 0, 1, 0)
            et_pt = tl.where(post_obs > 0, post_obs, 0)
            et_tau = tl.where(post_obs > 0, post_obs.to(tl.float32), tl.where(et_conf, 4.0, 0.0))

            new_ema = tl.where(end_think_row, et_ema, new_ema)
            new_cum_s = tl.where(end_think_row, et_cum_s, new_cum_s)
            new_raw_ent_sum = tl.where(end_think_row, et_raw_ent, new_raw_ent_sum)
            new_raw_ema = tl.where(end_think_row, et_raw_ema, new_raw_ema)
            new_obs = tl.where(end_think_row, post_obs, new_obs)
            new_ps = tl.where(end_think_row, et_ps, new_ps)
            new_pt = tl.where(end_think_row, et_pt, new_pt)
            new_tau_ema = tl.where(end_think_row, et_tau, new_tau_ema)
            next_warp = tl.where(end_think_row, et_warp, next_warp)
            next_confirmed = tl.where(end_think_row, et_conf, next_confirmed)
            new_strikes = tl.where(end_think_row, 0, new_strikes)

            clr_ring = end_think_row & (~think_was_creative) & (~cur_cl)
            cur_ng_out = tl.where(clr_ring, 0, cur_ng_out)
            tl.store(anad_recent_ptr + r, tl.where(clr_ring, 0, tl.load(anad_recent_ptr + r)))
            tl.store(bi_pos_ptr + r, tl.where(clr_ring, tl.full((), 0, dtype=tl.int64), tl.load(bi_pos_ptr + r)))
            tl.store(tri_pos_ptr + r, tl.where(clr_ring, tl.full((), 0, dtype=tl.int64), tl.load(tri_pos_ptr + r)))
            tl.store(bg_pos_ptr + r, tl.where(clr_ring, tl.full((), 0, dtype=tl.int64), tl.load(bg_pos_ptr + r)))
            if HAS_COOLDOWN:
                cur_cd_val = tl.where(et_warp, 0, cur_cd_val)

        if HAS_COOLDOWN:
            tl.store(cooldown_ptr + r, cur_cd_val)
        tl.store(ng_streak_ptr + r, cur_ng_out)
        tl.store(seen_et_ptr + r, tl.where(upd_row, new_seen_et, seen_et))
        tl.store(cl_ptr + r, tl.where(upd_row, new_cl, cur_cl))
        tl.store(tll_ptr + r, tl.where(upd_row, new_tll, cur_tll))
        tl.store(raw_ent_sum_ptr + r, tl.where(upd_row, new_raw_ent_sum, cur_raw_sum))
        tl.store(raw_ent_ema_ptr + r, tl.where(upd_row, new_raw_ema, cur_raw_ema))
        tl.store(strikes_ptr + r, tl.where(upd_row, new_strikes, cur_strikes).to(tl.int8))
        tl.store(phase_steps_ptr + r, new_ps)
        tl.store(phase_acc_ptr + r, new_pt)
        tl.store(tau_ema_ptr + r, new_tau_ema)
        tl.store(ema_hi90_ptr + r, tl.where(upd_row, new_ema, cur_ema))
        tl.store(cum_s_sum_ptr + r, tl.where(upd_row, new_cum_s, cur_cum_s))
        tl.store(obs_toks_ptr + r, new_obs)
        old_wc = tl.load(wc_ptr + r) != 0
        old_wa = tl.load(wa_ptr + r) != 0
        tl.store(wc_ptr + r, tl.where(upd_row, next_confirmed, tl.where(non_gram, old_wc, tl.full((), False, dtype=tl.int1))))
        tl.store(wa_ptr + r, tl.where(upd_row, next_warp, tl.where(non_gram, old_wa, tl.full((), False, dtype=tl.int1))))

    @triton.jit
    def _fused_selector_accept_core_kernel(
        cands_ptr,
        stride_cb,
        logits_ptr,
        stride_lb,
        stride_lg,
        stride_lv,
        z_max_ptr,
        argmax_ptr,
        lse_ptr,
        lse_raw_ptr,
        neginf_ptr,
        cand_ids_ptr,
        stride_ib,
        stride_ig,
        stride_ik,
        q_rows_ptr,
        stride_qb,
        stride_qg,
        stride_qk,
        temps_ptr,
        greedy_ptr,
        u_mp_ptr,
        prose_rep_ptr,
        severe_rep_ptr,
        watch_rep_ptr,
        hard_rep_ptr,
        warp_req_ptr,
        warp_sev_ptr,
        ws_in_ptr,
        wc_in_ptr,
        wch_in_ptr,
        wcu_in_ptr,
        anad_pos_ptr,
        req_gram_ptr,
        ignore_eos_ptr,
        ctrl_ids_ptr,
        u_rand_ptr,
        u_ctrl_ptr,
        u_pick_ptr,
        out_accept_len_ptr,
        out_pmax_raw_ptr,
        out_struct_gram_ptr,
        out_warp_temp_ok_ptr,
        out_rej_pos_beta_ptr,
        out_rej_tail_p_ptr,
        out_rej_active_ptr,
        out_rej_cids_ptr,
        out_rej_q_ptr,
        out_ctrl_ov_act_ptr,
        out_ctrl_ov_tok_ptr,
        gamma,
        vocab,
        org_vocab,
        mask_tok_id,
        n_think_ctrl,
        n_ctrl,
        beta_lo,
        beta_hi,
        beta_single,
        p_lo,
        p_hi,
        log_beta_ratio,
        prose_p_max,
        watch_beta,
        watch_lp,
        tail_lp,
        abs_p_accept,
        log_relax_rho,
        warp_min_temp,
        warp_pos_p_min,
        log_warp_rho_flat,
        log_warp_rho_sharp,
        log_warp_rho_single,
        protect_p,
        DUAL_BETA: tl.constexpr,
        USER_MP_ACTIVE: tl.constexpr,
        NEED_NINF: tl.constexpr,
        HAS_WATCH: tl.constexpr,
        HAS_PROSE: tl.constexpr,
        HAS_SEVERE: tl.constexpr,
        HAS_ANAD: tl.constexpr,
        HAS_WSTUT: tl.constexpr,
        HAS_WSEV: tl.constexpr,
        HAS_HARD: tl.constexpr,
        HAS_WARP_REQ: tl.constexpr,
        HAS_REQ_GRAM: tl.constexpr,
        HAS_CTRL: tl.constexpr,
        USE_CTRL_BERNOULLI: tl.constexpr,
        HAS_IGNORE_EOS: tl.constexpr,
        USE_ENT_WARP_RHO: tl.constexpr,
        HAS_RELAX_RHO: tl.constexpr,
        HAS_ABS_P: tl.constexpr,
        RESIDUAL: tl.constexpr,
        K_DIM: tl.constexpr,
        C_DIM: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        b = tl.program_id(0)
        j = tl.arange(0, BLOCK_G)
        jv = j < gamma
        base_g = b.to(tl.int64) * gamma + j

        t_val = tl.maximum(tl.load(temps_ptr + b).to(tl.float32), 1e-5)
        is_greedy = tl.load(greedy_ptr + b) != 0
        tl.store(out_warp_temp_ok_ptr + b, (~is_greedy) & (t_val >= warp_min_temp))

        cand_raw = tl.load(cands_ptr + b.to(tl.int64) * stride_cb + (j + 1), mask=jv, other=-1).to(tl.int64)
        draft_tok = tl.maximum(tl.minimum(cand_raw, vocab - 1), 0)
        z_cand = tl.load(
            logits_ptr + b.to(tl.int64) * stride_lb + j.to(tl.int64) * stride_lg + draft_tok * stride_lv,
            mask=jv,
            other=0.0,
        ).to(tl.float32)
        z_max_f = tl.load(z_max_ptr + base_g, mask=jv, other=0.0).to(tl.float32)
        argmax_tok = tl.load(argmax_ptr + base_g, mask=jv, other=-1).to(tl.int64)
        lse = tl.load(lse_ptr + base_g, mask=jv, other=0.0).to(tl.float32)
        lse_raw = tl.load(lse_raw_ptr + base_g, mask=jv, other=0.0).to(tl.float32)

        zc_fin = (z_cand == z_cand) & (z_cand < 3.4e38) & (z_cand > -3.4e38)
        zm_fin = (z_max_f == z_max_f) & (z_max_f < 3.4e38) & (z_max_f > -3.4e38)
        lse_fin = (lse == lse) & (lse < 3.4e38) & (lse > -3.4e38)
        lser_fin = (lse_raw == lse_raw) & (lse_raw < 3.4e38) & (lse_raw > -3.4e38)

        valid_cand = zc_fin & zm_fin & (cand_raw >= 0) & (cand_raw < org_vocab) & (cand_raw != mask_tok_id) & jv
        rel_logp = (z_cand - z_max_f) / t_val

        if USER_MP_ACTIVE:
            ump = tl.maximum(tl.minimum(tl.load(u_mp_ptr + b).to(tl.float32), 1.0), 0.0)
            log_ump = tl.where(ump > 0.0, tl.log(tl.maximum(ump, 1e-12)), -1e9)
            user_mp_ok = (ump <= 0.0) | (rel_logp >= log_ump)
        else:
            ump = 0.0
            log_ump = -1e9
            user_mp_ok = jv

        p_cand = tl.where(
            valid_cand & user_mp_ok & lse_fin,
            tl.exp(tl.maximum(tl.minimum(rel_logp - lse, 0.0), -80.0)),
            0.0,
        )
        p_max_raw = tl.where(
            lser_fin & jv,
            tl.exp(tl.maximum(tl.minimum(-lse_raw, 0.0), -80.0)),
            0.0,
        )
        tl.store(out_pmax_raw_ptr + base_g, p_max_raw, mask=jv)

        # Sum q_rows matching draft_tok across K_DIM candidates
        q_cand = tl.zeros((BLOCK_G,), dtype=tl.float32)
        in_cand = tl.zeros((BLOCK_G,), dtype=tl.int1)
        ci_row_base = b.to(tl.int64) * stride_ib + j.to(tl.int64) * stride_ig
        qr_row_base = b.to(tl.int64) * stride_qb + j.to(tl.int64) * stride_qg
        for k in tl.static_range(0, K_DIM):
            cid_k = tl.load(cand_ids_ptr + ci_row_base + k * stride_ik, mask=jv, other=-1).to(tl.int64)
            qv_k = tl.load(q_rows_ptr + qr_row_base + k * stride_qk, mask=jv, other=0.0).to(tl.float32)
            m_k = (cid_k == draft_tok) & jv
            q_cand += tl.where(m_k, qv_k, 0.0)
            in_cand = in_cand | m_k

        if DUAL_BETA:
            frac = tl.maximum(tl.minimum((p_max_raw - p_lo) / tl.maximum(p_hi - p_lo, 1e-6), 1.0), 0.0)
            pos_beta = beta_lo * tl.exp(frac * log_beta_ratio)
        else:
            pos_beta = tl.full((BLOCK_G,), beta_single, dtype=tl.float32)
        pos_tail_p = tl.full((BLOCK_G,), tail_lp, dtype=tl.float32)

        if HAS_WATCH:
            wr_m = (tl.load(watch_rep_ptr + base_g, mask=jv, other=0) != 0) & jv
            if DUAL_BETA:
                hi_ent_w = wr_m & (p_max_raw < prose_p_max)
                pos_beta = tl.where(hi_ent_w, tl.minimum(pos_beta, watch_beta), pos_beta)
                pos_tail_p = tl.where(hi_ent_w & (watch_lp > tail_lp), watch_lp, pos_tail_p)
            else:
                wb = tl.minimum(beta_single, watch_beta)
                pos_beta = tl.where(wr_m, wb, pos_beta)
                pos_tail_p = tl.where(wr_m & (watch_lp > tail_lp), watch_lp, pos_tail_p)

        is_sg = tl.zeros((BLOCK_G,), dtype=tl.int1)
        if NEED_NINF:
            ninf_v = tl.load(neginf_ptr + base_g, mask=jv, other=0)
            is_sg = (ninf_v > (org_vocab // 4)) & jv
            tl.store(out_struct_gram_ptr + base_g, is_sg, mask=jv)
            pos_beta = tl.where(is_sg, 1.0, pos_beta)

        if HAS_PROSE:
            pr_m = (tl.load(prose_rep_ptr + base_g, mask=jv, other=0) != 0) & jv
            apply_prose = (pr_m & (p_max_raw < prose_p_max)) if DUAL_BETA else pr_m
            pos_beta = tl.where(apply_prose, 1.0, pos_beta)

        sev_m = tl.zeros((BLOCK_G,), dtype=tl.int1)
        if HAS_SEVERE:
            sev_m = (tl.load(severe_rep_ptr + base_g, mask=jv, other=0) != 0) & jv
            pos_beta = tl.where(sev_m, 1.0, pos_beta)

        warp_anad_sev = tl.zeros((BLOCK_G,), dtype=tl.int1)
        warp_anad_conf = tl.zeros((BLOCK_G,), dtype=tl.int1)
        if HAS_ANAD:
            ap_m = (tl.load(anad_pos_ptr + base_g, mask=jv, other=0) != 0) & jv
            anad_lo = (ap_m & (p_max_raw < prose_p_max)) if DUAL_BETA else ap_m
            warp_anad_sev = (tl.cumsum(anad_lo.to(tl.int32), axis=0) > 0) & jv
            anad_clo = (ap_m & (p_max_raw < 0.40)) if DUAL_BETA else ap_m
            warp_anad_conf = (tl.cumsum(anad_clo.to(tl.int32), axis=0) > 0) & jv
            pos_beta = tl.where(warp_anad_sev, 1.0, pos_beta)

        wsev_m = (tl.load(warp_sev_ptr + base_g, mask=jv, other=0) != 0) & jv if HAS_WSEV else tl.zeros((BLOCK_G,), dtype=tl.int1)
        if HAS_WSTUT:
            ws_i = (tl.load(ws_in_ptr + base_g, mask=jv, other=0) != 0) & jv
            wc_i = (tl.load(wc_in_ptr + base_g, mask=jv, other=0) != 0) & jv
            wch_i = (tl.load(wch_in_ptr + base_g, mask=jv, other=0) != 0) & jv
            wcu_i = (tl.load(wcu_in_ptr + base_g, mask=jv, other=0) != 0) & jv
            if DUAL_BETA:
                ws_lo = ws_i & (p_max_raw < 0.45)
                wc_lo = (wc_i & (p_max_raw < 0.95)) | (wch_i & (p_max_raw < 0.985)) | wcu_i
            else:
                ws_lo = ws_i
                wc_lo = wc_i | wch_i | wcu_i
            ws_cum = (tl.cumsum((ws_lo | wc_lo).to(tl.int32), axis=0) > 0) & jv
            wsev_m = wsev_m | ws_cum
        if HAS_WSEV or HAS_WSTUT:
            pos_beta = tl.where(wsev_m, 1.0, pos_beta)

        want_prot = tl.zeros((BLOCK_G,), dtype=tl.int1)
        draft_is_ctrl = tl.zeros((BLOCK_G,), dtype=tl.int1)
        p_c_sum = tl.zeros((BLOCK_G,), dtype=tl.float32)
        ie_row = (tl.load(ignore_eos_ptr + b) != 0) if HAS_IGNORE_EOS else tl.full((), False, dtype=tl.int1)
        if HAS_CTRL:
            for c_idx in tl.static_range(0, C_DIM):
                c_active = c_idx < n_ctrl
                cid_c = tl.load(ctrl_ids_ptr + c_idx, mask=c_active, other=0).to(tl.int64)
                drop_c = ie_row & (c_idx >= n_think_ctrl)
                use_c = c_active & (~drop_c) & jv
                zc = tl.load(
                    logits_ptr + b.to(tl.int64) * stride_lb + j.to(tl.int64) * stride_lg + cid_c * stride_lv,
                    mask=use_c,
                    other=-1e9,
                ).to(tl.float32)
                zc_f = (zc == zc) & (zc < 3.4e38) & (zc > -3.4e38)
                rel_c = (zc - z_max_f) / t_val
                pc = tl.where(
                    use_c & zc_f & lse_fin,
                    tl.exp(tl.maximum(tl.minimum(rel_c - lse, 0.0), -80.0)),
                    0.0,
                )
                if USER_MP_ACTIVE:
                    pc = tl.where((ump > 0.0) & (rel_c < log_ump), 0.0, pc)
                dm_c = use_c & (draft_tok == cid_c)
                draft_is_ctrl = draft_is_ctrl | dm_c
                want_prot = want_prot | (pc >= protect_p) | dm_c
                p_c_sum += tl.where(pc >= 0.01, pc, 0.0)
            pos_beta = tl.where(want_prot, 1.0, pos_beta)
            p_c_sum = tl.minimum(tl.maximum(p_c_sum, 0.0), 1.0)

        w_req_i8 = tl.load(warp_req_ptr + b).to(tl.int32) if HAS_WARP_REQ else tl.full((), 0, dtype=tl.int32)
        if HAS_WARP_REQ:
            pos_beta = tl.where(w_req_i8 < 0, 1.0, pos_beta)

        beta_eff = tl.where((pos_tail_p > 0.0) & (p_cand < pos_tail_p), 1.0, pos_beta)
        alpha = tl.minimum(tl.maximum(beta_eff * (p_cand / tl.maximum(q_cand, 1e-12)), 0.0), 1.0)
        if HAS_ABS_P:
            alpha = tl.where((beta_eff > 1.0 + 1e-6) & (p_cand >= abs_p_accept), 1.0, alpha)
        if HAS_RELAX_RHO:
            eff_log_rho = tl.maximum(log_relax_rho, log_ump) if USER_MP_ACTIVE else log_relax_rho
            floor_ok = (beta_eff <= 1.0 + 1e-6) | (rel_logp >= eff_log_rho)
        else:
            floor_ok = jv

        u_v = tl.load(u_rand_ptr + base_g, mask=jv, other=1.0).to(tl.float32)
        stoch_ok = valid_cand & in_cand & (q_cand > 0.0) & user_mp_ok & floor_ok & (u_v < alpha)

        use_warp_pos = tl.zeros((BLOCK_G,), dtype=tl.int1)
        ctrl_gate_hit = tl.zeros((BLOCK_G,), dtype=tl.int1)
        if HAS_WARP_REQ:
            w_is_conf = w_req_i8 >= 2
            w_pos_ok = w_is_conf | (p_max_raw >= warp_pos_p_min)
            use_warp_pos = (w_req_i8 > 0) & (t_val >= warp_min_temp) & w_pos_ok & jv
            if HAS_REQ_GRAM:
                use_warp_pos = use_warp_pos & (tl.load(req_gram_ptr + b) == 0)
            if NEED_NINF:
                use_warp_pos = use_warp_pos & (~is_sg)
            if HAS_WSEV or HAS_WSTUT:
                use_warp_pos = use_warp_pos & (~wsev_m)
            if HAS_ANAD:
                eff_anad_w = tl.where(w_is_conf, warp_anad_conf, warp_anad_sev)
                use_warp_pos = use_warp_pos & (~eff_anad_w)
            if USE_CTRL_BERNOULLI and HAS_CTRL:
                use_warp_pos = use_warp_pos & (~draft_is_ctrl)
            elif HAS_CTRL:
                use_warp_pos = use_warp_pos & (~want_prot)
            if HAS_SEVERE:
                if (HAS_WSEV or HAS_WSTUT) and DUAL_BETA:
                    w_sev_unc = (~w_is_conf) & sev_m & (p_cand < prose_p_max)
                else:
                    w_sev_unc = (~w_is_conf) & sev_m
                use_warp_pos = use_warp_pos & (~w_sev_unc)
            if USE_ENT_WARP_RHO:
                phi_w = tl.maximum(tl.minimum((p_max_raw - 0.65) / 0.30, 1.0), 0.0)
                lwr = log_warp_rho_flat + phi_w * (log_warp_rho_sharp - log_warp_rho_flat)
                if USER_MP_ACTIVE:
                    lwr = tl.maximum(lwr, log_ump)
            else:
                lwr = tl.maximum(log_warp_rho_single, log_ump) if USER_MP_ACTIVE else log_warp_rho_single
            reg_b_ok = valid_cand & user_mp_ok & (rel_logp >= lwr)
            if USE_CTRL_BERNOULLI and HAS_CTRL:
                uc_v = tl.load(u_ctrl_ptr + base_g, mask=jv, other=1.0).to(tl.float32)
                ctrl_gate_hit = use_warp_pos & reg_b_ok & (p_c_sum > 0.0) & (uc_v < p_c_sum)
                reg_b_ok = reg_b_ok & (~ctrl_gate_hit)
            stoch_ok = tl.where(use_warp_pos, reg_b_ok, stoch_ok)

        hard_m = tl.zeros((BLOCK_G,), dtype=tl.int1)
        if HAS_HARD:
            hard_m = (tl.load(hard_rep_ptr + base_g, mask=jv, other=0) != 0) & jv
            stoch_ok = stoch_ok & (~hard_m)

        greedy_ok = valid_cand & (draft_tok == argmax_tok)
        ok = tl.where(is_greedy, greedy_ok, stoch_ok) & jv
        # Leading ones count: positions where cumulative failure count == 0
        fail_csum = tl.cumsum((jv & (~ok)).to(tl.int32), axis=0)
        acc_len = tl.sum((jv & ok & (fail_csum == 0)).to(tl.int32), axis=0)
        tl.store(out_accept_len_ptr + b, acc_len)

        safe_j = tl.maximum(tl.minimum(acc_len, gamma - 1), 0)
        is_sj = (j == safe_j) & jv
        if RESIDUAL:
            r_pb = tl.sum(tl.where(is_sj, pos_beta, 0.0), axis=0)
            r_tp = tl.sum(tl.where(is_sj, pos_tail_p, 0.0), axis=0)
            r_fl = tl.sum(tl.where(is_sj, floor_ok.to(tl.int32), 0), axis=0) > 0
            r_uw = tl.sum(tl.where(is_sj, use_warp_pos.to(tl.int32), 0), axis=0) > 0
            r_hm = tl.sum(tl.where(is_sj, hard_m.to(tl.int32), 0), axis=0) > 0
            r_act = (acc_len < gamma) & (~is_greedy) & r_fl & (~r_uw) & (~r_hm)
            tl.store(out_rej_pos_beta_ptr + b, r_pb)
            tl.store(out_rej_tail_p_ptr + b, r_tp)
            tl.store(out_rej_active_ptr + b, r_act)
            ci_sj_base = b.to(tl.int64) * stride_ib + safe_j.to(tl.int64) * stride_ig
            qr_sj_base = b.to(tl.int64) * stride_qb + safe_j.to(tl.int64) * stride_qg
            rk_base = b.to(tl.int64) * K_DIM
            for k in tl.static_range(0, K_DIM):
                rk_cid = tl.load(cand_ids_ptr + ci_sj_base + k * stride_ik).to(tl.int64)
                rk_q = tl.load(q_rows_ptr + qr_sj_base + k * stride_qk).to(tl.float32)
                tl.store(out_rej_cids_ptr + rk_base + k, rk_cid)
                tl.store(out_rej_q_ptr + rk_base + k, rk_q)

        if USE_CTRL_BERNOULLI and HAS_CTRL:
            hit_sj = tl.sum(tl.where(is_sj, ctrl_gate_hit.to(tl.int32), 0), axis=0) > 0
            pc_tot_sj = tl.sum(tl.where(is_sj, p_c_sum, 0.0), axis=0)
            ov_act = (~is_greedy) & (acc_len < gamma) & hit_sj & (pc_tot_sj > 0.0)
            tl.store(out_ctrl_ov_act_ptr + b, ov_act)
            z_max_sj = tl.sum(tl.where(is_sj, z_max_f, 0.0), axis=0)
            lse_sj = tl.sum(tl.where(is_sj, lse, 0.0), axis=0)
            lse_sj_fin = (lse_sj == lse_sj) & (lse_sj < 3.4e38) & (lse_sj > -3.4e38)
            target_u = tl.maximum(tl.minimum(tl.load(u_pick_ptr + b).to(tl.float32), 1.0 - 1e-6), 0.0) * pc_tot_sj
            running_cdf = 0.0
            chosen_tok = tl.load(ctrl_ids_ptr + 0, mask=ov_act, other=0).to(tl.int64)
            found = tl.full((), False, dtype=tl.int1)
            for c_idx in tl.static_range(0, C_DIM):
                c_active = c_idx < n_ctrl
                drop_c = ie_row & (c_idx >= n_think_ctrl)
                use_c = ov_act & c_active & (~drop_c)
                cid_c = tl.load(ctrl_ids_ptr + c_idx, mask=use_c, other=0).to(tl.int64)
                zc = tl.load(
                    logits_ptr + b.to(tl.int64) * stride_lb + safe_j.to(tl.int64) * stride_lg + cid_c * stride_lv,
                    mask=use_c,
                    other=-1e9,
                ).to(tl.float32)
                zc_f = (zc == zc) & (zc < 3.4e38) & (zc > -3.4e38)
                rel_c = (zc - z_max_sj) / t_val
                pc = tl.where(
                    use_c & zc_f & lse_sj_fin,
                    tl.exp(tl.maximum(tl.minimum(rel_c - lse_sj, 0.0), -80.0)),
                    0.0,
                )
                if USER_MP_ACTIVE:
                    pc = tl.where((ump > 0.0) & (rel_c < log_ump), 0.0, pc)
                pc_g = tl.where(pc >= 0.01, pc, 0.0)
                running_cdf += pc_g
                pick_now = (~found) & (pc_g > 0.0) & (running_cdf > target_u)
                chosen_tok = tl.where(pick_now, cid_c, chosen_tok)
                found = found | pick_now
                # Keep last active positive token as fallback against fp32 rounding
                chosen_tok = tl.where((~found) & (pc_g > 0.0), cid_c, chosen_tok)
            tl.store(out_ctrl_ov_tok_ptr + b, tl.where(ov_act, chosen_tok, tl.full((), 0, dtype=tl.int64)))
        else:
            tl.store(out_ctrl_ov_act_ptr + b, tl.full((), False, dtype=tl.int1))
            tl.store(out_ctrl_ov_tok_ptr + b, tl.full((), 0, dtype=tl.int64))


def fused_warp_get_mask(
    *,
    rows: torch.Tensor,
    cooldown: torch.Tensor,
    seen_end_think: torch.Tensor,
    creative_lock: torch.Tensor,
    think_lossless_lock: torch.Tensor,
    warp_active: torch.Tensor,
    warp_confirmed: torch.Tensor,
    obs_toks: torch.Tensor,
    stale_gpu: Optional[torch.Tensor],
    anchor_toks: Optional[torch.Tensor],
    prompt_et_gpu: Optional[torch.Tensor],
    num_rows: int,
    te_id: int,
    has_te: bool,
    use_warp: bool,
    think_struct_warp: bool,
    in_think_max_obs: int,
    lossless_in_think: bool,
    post_think_start_on: bool,
    warp_start_on: bool,
) -> Optional[torch.Tensor]:
    if not (_HAS_TRITON and rows.is_cuda):
        return None
    bs = int(rows.shape[0])
    if bs <= 0:
        return torch.empty((0,), dtype=torch.int8, device=rows.device)
    out = torch.empty((bs,), dtype=torch.int8, device=rows.device)
    dummy_b = seen_end_think
    dummy_i = rows
    _fused_warp_get_mask_kernel[(bs,)](
        rows.contiguous(),
        cooldown,
        seen_end_think,
        creative_lock,
        think_lossless_lock,
        warp_active,
        warp_confirmed,
        obs_toks,
        stale_gpu.contiguous() if stale_gpu is not None else dummy_b,
        anchor_toks.contiguous() if anchor_toks is not None else dummy_i,
        prompt_et_gpu.contiguous() if prompt_et_gpu is not None else dummy_b,
        out,
        int(num_rows),
        int(te_id),
        HAS_TE=bool(has_te),
        USE_WARP=bool(use_warp),
        THINK_STRUCT_WARP=bool(think_struct_warp),
        IN_THINK_MAX_OBS=int(in_think_max_obs),
        LOSSLESS_IN_THINK=bool(lossless_in_think),
        POST_THINK_START_ON=bool(post_think_start_on),
        WARP_START_ON=bool(warp_start_on),
        HAS_STALE=stale_gpu is not None,
        HAS_ANCHOR=anchor_toks is not None,
        HAS_PROMPT_ET=prompt_et_gpu is not None,
        num_warps=1,
    )
    return out


def fused_warp_prepare_reset(
    *,
    rows: torch.Tensor,
    pref_i64: torch.Tensor,
    candidates: torch.Tensor,
    rid_reset_gpu: Optional[torch.Tensor],
    prompt_et_gpu: Optional[torch.Tensor],
    last_seq_len: torch.Tensor,
    last_tok: torch.Tensor,
    cooldown: torch.Tensor,
    seen_end_think: torch.Tensor,
    creative_lock: torch.Tensor,
    raw_ent_sum: torch.Tensor,
    raw_ent_ema: torch.Tensor,
    think_lossless_lock: torch.Tensor,
    ema_hi90: torch.Tensor,
    cum_s_sum: torch.Tensor,
    obs_toks: torch.Tensor,
    warp_active: torch.Tensor,
    warp_confirmed: torch.Tensor,
    warp_strikes: torch.Tensor,
    phase_steps: torch.Tensor,
    phase_acc_toks: torch.Tensor,
    tau_ema: torch.Tensor,
    num_rows: int,
    warp_ema_init: float,
    te_id: int,
    has_te: bool,
    use_warp: bool,
    post_think_start_on: bool,
    warp_start_on: bool,
    think_struct_warp: bool,
    in_think_max_obs: int,
    lossless_in_think: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if not (_HAS_TRITON and rows.is_cuda):
        return None
    bs = int(rows.shape[0])
    if bs <= 0:
        return None
    out_wrm = torch.empty((bs,), dtype=torch.int8, device=rows.device)
    out_cd = torch.empty((bs,), dtype=torch.int32, device=rows.device)
    dummy_b = seen_end_think
    _fused_warp_prepare_reset_kernel[(bs,)](
        rows.contiguous(),
        pref_i64.contiguous(),
        candidates,
        int(candidates.stride(0)),
        rid_reset_gpu.contiguous() if rid_reset_gpu is not None else dummy_b,
        prompt_et_gpu.contiguous() if prompt_et_gpu is not None else dummy_b,
        last_seq_len,
        last_tok,
        cooldown,
        seen_end_think,
        creative_lock,
        raw_ent_sum,
        raw_ent_ema,
        think_lossless_lock,
        ema_hi90,
        cum_s_sum,
        obs_toks,
        warp_active,
        warp_confirmed,
        warp_strikes,
        phase_steps,
        phase_acc_toks,
        tau_ema,
        out_wrm,
        out_cd,
        int(num_rows),
        float(warp_ema_init),
        int(te_id),
        HAS_TE=bool(has_te),
        HAS_RID_RESET=rid_reset_gpu is not None,
        HAS_PROMPT_ET=prompt_et_gpu is not None,
        USE_WARP=bool(use_warp),
        POST_THINK_START_ON=bool(post_think_start_on),
        WARP_START_ON=bool(warp_start_on),
        THINK_STRUCT_WARP=bool(think_struct_warp),
        IN_THINK_MAX_OBS=int(in_think_max_obs),
        LOSSLESS_IN_THINK=bool(lossless_in_think),
        num_warps=1,
    )
    return out_wrm, out_cd


def fused_warp_post_check(
    *,
    self_loop_core: torch.Tensor,
    warp_stutter: torch.Tensor,
    consec_ng: torch.Tensor,
    copy_mask: Optional[torch.Tensor],
    cur_cd: torch.Tensor,
    warp_consec_ng: int,
    compute_warp: bool,
):
    if not (_HAS_TRITON and self_loop_core.is_cuda):
        return None
    bs, gamma = int(self_loop_core.shape[0]), int(self_loop_core.shape[1])
    if bs <= 0 or gamma <= 0 or gamma > 16:
        return None
    dev = self_loop_core.device
    cm_ok = torch.empty((bs, gamma), dtype=torch.bool, device=dev)
    sl_eff = torch.empty((bs, gamma), dtype=torch.bool, device=dev)
    ws_only = torch.empty((bs, gamma), dtype=torch.bool, device=dev) if compute_warp else cm_ok
    cw = torch.empty((bs, gamma), dtype=torch.bool, device=dev) if compute_warp else cm_ok
    cwh = torch.empty((bs, gamma), dtype=torch.bool, device=dev) if compute_warp else cm_ok
    cwu = torch.empty((bs, gamma), dtype=torch.bool, device=dev) if compute_warp else cm_ok
    w_sev_rep = torch.empty((bs, gamma), dtype=torch.bool, device=dev) if compute_warp else cm_ok
    has_cm = copy_mask is not None and tuple(copy_mask.shape) == (bs, gamma)
    cm_arg = copy_mask.to(device=dev, dtype=torch.bool).contiguous() if has_cm else cm_ok
    w_hi = max(240, int(1.5 * warp_consec_ng)) if warp_consec_ng > 0 else 0
    w_usl = max(160, warp_consec_ng) if warp_consec_ng > 0 else 0
    w_uall = max(320, 2 * warp_consec_ng) if warp_consec_ng > 0 else 0
    _fused_warp_post_check_kernel[(bs,)](
        self_loop_core,
        warp_stutter,
        consec_ng,
        cm_arg,
        cur_cd,
        cm_ok,
        sl_eff,
        ws_only,
        cw,
        cwh,
        cwu,
        w_sev_rep,
        gamma,
        int(warp_consec_ng),
        int(w_hi),
        int(w_usl),
        int(w_uall),
        HAS_COPY_MASK=has_cm,
        COMPUTE_WARP=bool(compute_warp),
        BLOCK_G=16,
        num_warps=1,
    )
    if compute_warp:
        return cm_ok, sl_eff, (ws_only, cw, cwh, cwu), w_sev_rep
    return cm_ok, sl_eff, None, None


def fused_warp_pre_commit(
    *,
    rows: torch.Tensor,
    cooldown: torch.Tensor,
    anad_recent: torch.Tensor,
    seen_end_think: torch.Tensor,
    creative_lock: torch.Tensor,
    obs_toks: torch.Tensor,
    warp_active: torch.Tensor,
    warp_confirmed: torch.Tensor,
    warp_strikes: torch.Tensor,
    ema_hi90: torch.Tensor,
    cum_s_sum: torch.Tensor,
    raw_ent_sum: torch.Tensor,
    raw_ent_ema: torch.Tensor,
    warp_req_mask: Optional[torch.Tensor],
    warp_temp_ok: Optional[torch.Tensor],
    p_max_raw: torch.Tensor,
    severe_pos: torch.Tensor,
    anad_pos: torch.Tensor,
    consec_ng: torch.Tensor,
    self_loop_eff: torch.Tensor,
    cm_ok: torch.Tensor,
    ws_raw: torch.Tensor,
    wc_raw: torch.Tensor,
    wch_raw: torch.Tensor,
    wcu_raw: torch.Tensor,
    code_consec_thr: int,
    rep_consec_sev: int,
    code_trend_thr: float,
    warp_cum_min: float,
    warp_cum_exit: float,
    prose_p_max: float,
    dual_beta: bool,
):
    if not (_HAS_TRITON and rows.is_cuda):
        return None
    bs, gamma = int(p_max_raw.shape[0]), int(p_max_raw.shape[1])
    if bs <= 0 or gamma <= 0 or gamma > 16:
        return None
    dev = rows.device
    prev_cd = torch.empty((bs,), dtype=torch.int32, device=dev)
    prev_anad = torch.empty((bs,), dtype=torch.int32, device=dev)
    is_code = torch.empty((bs,), dtype=torch.bool, device=dev)
    eff_ww = torch.empty((bs,), dtype=torch.bool, device=dev)
    eff_wc = torch.empty((bs,), dtype=torch.bool, device=dev)
    wsp = torch.empty((bs, gamma), dtype=torch.bool, device=dev)
    psc = torch.empty((bs, gamma), dtype=torch.bool, device=dev)
    c_sev = torch.empty((bs, gamma), dtype=torch.bool, device=dev)
    c_anad = torch.empty((bs, gamma), dtype=torch.bool, device=dev)
    wrm_v = warp_req_mask.view(-1)[:bs].to(device=dev, dtype=torch.int8).contiguous() if warp_req_mask is not None else is_code
    wtok_v = warp_temp_ok.view(-1)[:bs].to(device=dev, dtype=torch.bool).contiguous() if warp_temp_ok is not None else is_code
    _fused_warp_pre_commit_kernel[(bs,)](
        rows.contiguous(),
        cooldown,
        anad_recent,
        seen_end_think,
        creative_lock,
        obs_toks,
        warp_active,
        warp_confirmed,
        warp_strikes,
        ema_hi90,
        cum_s_sum,
        raw_ent_sum,
        raw_ent_ema,
        wrm_v,
        wtok_v,
        p_max_raw.contiguous(),
        severe_pos.contiguous(),
        anad_pos.contiguous(),
        consec_ng.contiguous(),
        self_loop_eff.contiguous(),
        ws_raw.contiguous(),
        wc_raw.contiguous(),
        wch_raw.contiguous(),
        wcu_raw.contiguous(),
        prev_cd,
        prev_anad,
        is_code,
        eff_ww,
        eff_wc,
        wsp,
        psc,
        c_sev,
        c_anad,
        gamma,
        int(code_consec_thr),
        int(rep_consec_sev),
        float(code_trend_thr),
        float(warp_cum_min),
        float(warp_cum_exit),
        float(prose_p_max),
        DUAL_BETA=bool(dual_beta),
        HAS_REP_CONSEC_SEV=int(rep_consec_sev) > 0,
        HAS_WRM=warp_req_mask is not None,
        HAS_WTOK=warp_temp_ok is not None,
        BLOCK_G=16,
        num_warps=1,
    )
    return prev_cd, prev_anad, is_code, eff_ww, eff_wc, wsp, psc, c_sev, c_anad


def fused_warp_post_commit(
    *,
    rows: torch.Tensor,
    out_tokens: torch.Tensor,
    commit_lens: torch.Tensor,
    p_max_raw: torch.Tensor,
    prose_repeat: Optional[torch.Tensor],
    is_struct_grammar: Optional[torch.Tensor],
    warp_temp_ok: Optional[torch.Tensor],
    temps: Optional[torch.Tensor],
    severe_pos: torch.Tensor,
    anad_pos: torch.Tensor,
    consec_ng: torch.Tensor,
    self_loop_eff: torch.Tensor,
    cm_ok: torch.Tensor,
    hard_rep: Optional[torch.Tensor],
    req_gram: Optional[torch.Tensor],
    prev_cd: torch.Tensor,
    prev_anad: torch.Tensor,
    is_code_trend: torch.Tensor,
    eff_was_warp: torch.Tensor,
    eff_was_conf: torch.Tensor,
    warp_sev_pos: torch.Tensor,
    prose_sev_commit: torch.Tensor,
    cooldown: torch.Tensor,
    ng_streak: torch.Tensor,
    anad_recent: torch.Tensor,
    bi_pos: torch.Tensor,
    tri_pos: torch.Tensor,
    bg_pos: torch.Tensor,
    ema_hi90: torch.Tensor,
    cum_s_sum: torch.Tensor,
    obs_toks: torch.Tensor,
    warp_active: torch.Tensor,
    warp_confirmed: torch.Tensor,
    warp_strikes: torch.Tensor,
    seen_end_think: torch.Tensor,
    creative_lock: torch.Tensor,
    raw_ent_sum: torch.Tensor,
    raw_ent_ema: torch.Tensor,
    think_lossless_lock: torch.Tensor,
    phase_steps: torch.Tensor,
    phase_acc_toks: torch.Tensor,
    tau_ema: torch.Tensor,
    block_size: int,
    cooldown_steps: int,
    anad_win: int,
    code_consec_thr: int,
    rep_consec_sev: int,
    warp_consec_ng: int,
    prose_p_max: float,
    warp_p_thresh: float,
    warp_lo_weight: float,
    warp_ema_alpha: float,
    warp_ema_decay: float,
    warp_ema_decay_cap: float,
    warp_code_decay_cap: float,
    warp_ema_thresh: float,
    warp_exit_thresh: float,
    warp_min_obs: int,
    warp_cum_min: float,
    warp_cum_exit: float,
    warp_in_think_max_obs: int,
    warp_ema_init: float,
    te_id: int,
    has_te: bool,
    dual_beta: bool,
    think_struct_warp: bool,
    post_think_start_on: bool,
) -> bool:
    if not (_HAS_TRITON and rows.is_cuda):
        return False
    bs, gamma = int(p_max_raw.shape[0]), int(p_max_raw.shape[1])
    if bs <= 0 or gamma <= 0 or gamma > 16 or block_size > 16:
        return False
    dev = rows.device
    cl_1d = commit_lens.reshape(-1)[:bs].to(device=dev, dtype=torch.int32).contiguous()
    dummy_2d = severe_pos
    dummy_1d = is_code_trend
    dummy_f1 = temps.reshape(-1)[:bs].to(device=dev, dtype=torch.float32).contiguous() if temps is not None else tau_ema
    wtok_1d = warp_temp_ok.view(-1)[:bs].to(device=dev, dtype=torch.bool).contiguous() if warp_temp_ok is not None else dummy_1d
    rg_1d = req_gram.view(-1)[:bs].to(device=dev, dtype=torch.bool).contiguous() if req_gram is not None else dummy_1d
    pr_2d = prose_repeat.to(device=dev, dtype=torch.bool).contiguous() if prose_repeat is not None else dummy_2d
    sg_2d = is_struct_grammar.to(device=dev, dtype=torch.bool).contiguous() if is_struct_grammar is not None else dummy_2d
    hr_2d = hard_rep.to(device=dev, dtype=torch.bool).contiguous() if hard_rep is not None else dummy_2d
    out_tok_c = out_tokens.contiguous()
    w_hi = max(240, int(1.5 * warp_consec_ng)) if warp_consec_ng > 0 else 0
    w_un = max(320, 2 * warp_consec_ng) if warp_consec_ng > 0 else 0
    _fused_warp_post_commit_kernel[(bs,)](
        rows.contiguous(),
        out_tok_c,
        int(out_tok_c.stride(0)),
        cl_1d,
        p_max_raw.contiguous(),
        pr_2d,
        sg_2d,
        wtok_1d,
        dummy_f1,
        severe_pos.contiguous(),
        anad_pos.contiguous(),
        consec_ng.contiguous(),
        self_loop_eff.contiguous(),
        cm_ok.contiguous(),
        hr_2d,
        rg_1d,
        prev_cd,
        prev_anad,
        is_code_trend,
        eff_was_warp,
        eff_was_conf,
        warp_sev_pos,
        prose_sev_commit,
        cooldown,
        ng_streak,
        anad_recent,
        bi_pos,
        tri_pos,
        bg_pos,
        ema_hi90,
        cum_s_sum,
        obs_toks,
        warp_active,
        warp_confirmed,
        warp_strikes,
        seen_end_think,
        creative_lock,
        raw_ent_sum,
        raw_ent_ema,
        think_lossless_lock,
        phase_steps,
        phase_acc_toks,
        tau_ema,
        int(block_size),
        int(gamma),
        int(cooldown_steps),
        int(anad_win),
        int(code_consec_thr),
        int(rep_consec_sev),
        int(warp_consec_ng),
        int(w_hi),
        int(w_un),
        float(prose_p_max),
        float(warp_p_thresh),
        float(warp_lo_weight),
        float(warp_ema_alpha),
        float(warp_ema_decay),
        float(warp_ema_decay_cap),
        float(warp_code_decay_cap),
        float(warp_ema_thresh),
        float(warp_exit_thresh),
        int(warp_min_obs),
        float(warp_cum_min),
        float(warp_cum_exit),
        int(warp_in_think_max_obs),
        float(warp_ema_init),
        int(te_id),
        HAS_TE=bool(has_te),
        HAS_COOLDOWN=int(cooldown_steps) > 0,
        HAS_WARP_CONSEC=int(warp_consec_ng) > 0,
        DUAL_BETA=bool(dual_beta),
        THINK_STRUCT_WARP=bool(think_struct_warp),
        POST_THINK_START_ON=bool(post_think_start_on),
        HAS_PROSE=prose_repeat is not None,
        HAS_STRUCT_GRAM=is_struct_grammar is not None,
        HAS_WTOK=warp_temp_ok is not None,
        HAS_TEMPS=temps is not None,
        HAS_HARD=hard_rep is not None,
        HAS_REQ_GRAM=req_gram is not None,
        BLOCK_G=16,
        num_warps=1,
    )
    return True


def fused_selector_accept_core(
    *,
    candidates: torch.Tensor,
    step_logits: torch.Tensor,
    z_max_f: torch.Tensor,
    argmax_tok: torch.Tensor,
    lse: torch.Tensor,
    lse_raw: torch.Tensor,
    neginf_cnt: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temps: torch.Tensor,
    greedy: torch.Tensor,
    u_mp: Optional[torch.Tensor],
    prose_repeat_mask: Optional[torch.Tensor],
    severe_repeat_mask: Optional[torch.Tensor],
    watch_repeat_mask: Optional[torch.Tensor],
    hard_repeat_mask: Optional[torch.Tensor],
    warp_req_mask: Optional[torch.Tensor],
    warp_severe_mask: Optional[torch.Tensor],
    warp_stutter_tuple: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    anad_pos_mask: Optional[torch.Tensor],
    req_gram_mask: Optional[torch.Tensor],
    ignore_eos_mask: Optional[torch.Tensor],
    ctrl_ids: Optional[torch.Tensor],
    n_think_ctrl: int,
    vocab: int,
    org_vocab: int,
    mask_tok_id: int,
    dual_beta: bool,
    beta_lo: float,
    beta_hi: float,
    beta_single: float,
    p_lo: float,
    p_hi: float,
    prose_p_max: float,
    watch_beta: float,
    watch_lp: float,
    tail_lp: float,
    abs_p_accept: float,
    relax_rho: float,
    warp_min_temp: float,
    warp_pos_p_min: float,
    warp_rho_flat: float,
    warp_rho_sharp: float,
    warp_rho_single: float,
    protect_p: float,
    need_ninf: bool,
    use_ctrl_bernoulli: bool,
    residual: bool,
    u_rand: Optional[torch.Tensor] = None,
    u_ctrl: Optional[torch.Tensor] = None,
    u_pick: Optional[torch.Tensor] = None,
):
    import math as _math

    if not (_HAS_TRITON and candidates.is_cuda):
        return None
    bs = int(candidates.shape[0])
    gamma = int(z_max_f.shape[1])
    k_dim = int(candidate_ids.shape[-1])
    n_ctrl = int(ctrl_ids.numel()) if ctrl_ids is not None else 0
    if bs <= 0 or gamma <= 0 or gamma > 16 or k_dim <= 0 or k_dim > 64 or n_ctrl > 8:
        return None
    if warp_stutter_tuple is not None and not (isinstance(warp_stutter_tuple, tuple) and len(warp_stutter_tuple) == 4):
        return None
    dev = candidates.device
    c_dim = max(1, _next_pow2(max(n_ctrl, 1))) if n_ctrl > 0 else 1
    out_acc = torch.empty((bs,), dtype=torch.int32, device=dev)
    out_pm = torch.empty((bs, gamma), dtype=torch.float32, device=dev)
    out_sg = torch.empty((bs, gamma), dtype=torch.bool, device=dev) if need_ninf else None
    out_wtok = torch.empty((bs,), dtype=torch.bool, device=dev)
    out_cov_act = torch.empty((bs,), dtype=torch.bool, device=dev)
    out_cov_tok = torch.empty((bs,), dtype=torch.int64, device=dev)
    out_rpb = torch.empty((bs,), dtype=torch.float32, device=dev) if residual else out_pm[:, 0]
    out_rtp = torch.empty((bs,), dtype=torch.float32, device=dev) if residual else out_pm[:, 0]
    out_ract = torch.empty((bs,), dtype=torch.bool, device=dev) if residual else out_wtok
    out_rcids = torch.empty((bs, k_dim), dtype=torch.int64, device=dev) if residual else out_cov_tok.unsqueeze(1)
    out_rq = torch.empty((bs, k_dim), dtype=torch.float32, device=dev) if residual else out_pm

    if u_rand is None:
        u_rand = torch.rand((bs, gamma), dtype=torch.float32, device=dev)
    if u_ctrl is None:
        u_ctrl = torch.rand((bs, gamma), dtype=torch.float32, device=dev) if (use_ctrl_bernoulli and n_ctrl > 0) else u_rand
    if u_pick is None:
        u_pick = torch.rand((bs,), dtype=torch.float32, device=dev) if (use_ctrl_bernoulli and n_ctrl > 0) else u_rand[:, 0]

    t_1d = temps.reshape(-1)[:bs].contiguous()
    g_1d = greedy.reshape(-1)[:bs].contiguous()
    ump_1d = u_mp.reshape(-1)[:bs].contiguous() if u_mp is not None else t_1d
    dummy_2d = out_wtok.unsqueeze(1).expand(bs, gamma).contiguous()
    dummy_1d = out_wtok
    dummy_i1 = out_cov_tok
    wrm_1d = warp_req_mask.view(-1)[:bs].to(device=dev, dtype=torch.int8).contiguous() if warp_req_mask is not None else dummy_1d
    rg_1d = req_gram_mask.view(-1)[:bs].to(device=dev, dtype=torch.bool).contiguous() if req_gram_mask is not None else dummy_1d
    ie_1d = ignore_eos_mask.view(-1)[:bs].to(device=dev, dtype=torch.bool).contiguous() if ignore_eos_mask is not None else dummy_1d

    use_ent_wr = warp_rho_flat > 0.0 and warp_rho_sharp > 0.0
    log_beta_ratio = _math.log(max(beta_hi / max(beta_lo, 1.0), 1.0)) if dual_beta else 0.0
    log_relax_rho = _math.log(max(relax_rho, 1e-12)) if relax_rho > 0.0 else -1e9
    log_wr_flat = _math.log(max(warp_rho_flat, 1e-12)) if use_ent_wr else -1e9
    log_wr_sharp = _math.log(max(warp_rho_sharp, 1e-12)) if use_ent_wr else -1e9
    log_wr_single = _math.log(max(warp_rho_single, 1e-12))

    cands_c = candidates.contiguous()
    _fused_selector_accept_core_kernel[(bs,)](
        cands_c,
        int(cands_c.stride(0)),
        step_logits,
        int(step_logits.stride(0)),
        int(step_logits.stride(1)),
        int(step_logits.stride(2)),
        z_max_f.contiguous(),
        argmax_tok.contiguous(),
        lse.contiguous(),
        lse_raw.contiguous(),
        neginf_cnt.contiguous(),
        candidate_ids,
        int(candidate_ids.stride(0)),
        int(candidate_ids.stride(1)),
        int(candidate_ids.stride(2)),
        q_rows,
        int(q_rows.stride(0)),
        int(q_rows.stride(1)),
        int(q_rows.stride(2)),
        t_1d,
        g_1d,
        ump_1d,
        prose_repeat_mask.contiguous() if prose_repeat_mask is not None else dummy_2d,
        severe_repeat_mask.contiguous() if severe_repeat_mask is not None else dummy_2d,
        watch_repeat_mask.contiguous() if watch_repeat_mask is not None else dummy_2d,
        hard_repeat_mask.contiguous() if hard_repeat_mask is not None else dummy_2d,
        wrm_1d,
        warp_severe_mask.contiguous() if warp_severe_mask is not None else dummy_2d,
        warp_stutter_tuple[0].contiguous() if warp_stutter_tuple is not None else dummy_2d,
        warp_stutter_tuple[1].contiguous() if warp_stutter_tuple is not None else dummy_2d,
        warp_stutter_tuple[2].contiguous() if warp_stutter_tuple is not None else dummy_2d,
        warp_stutter_tuple[3].contiguous() if warp_stutter_tuple is not None else dummy_2d,
        anad_pos_mask.contiguous() if anad_pos_mask is not None else dummy_2d,
        rg_1d,
        ie_1d,
        ctrl_ids.contiguous() if (ctrl_ids is not None and n_ctrl > 0) else dummy_i1,
        u_rand.contiguous(),
        u_ctrl.contiguous(),
        u_pick.contiguous(),
        out_acc,
        out_pm,
        out_sg if out_sg is not None else dummy_2d,
        out_wtok,
        out_rpb,
        out_rtp,
        out_ract,
        out_rcids,
        out_rq,
        out_cov_act,
        out_cov_tok,
        gamma,
        int(vocab),
        int(org_vocab),
        int(mask_tok_id),
        int(n_think_ctrl),
        int(n_ctrl),
        float(beta_lo),
        float(beta_hi),
        float(beta_single),
        float(p_lo),
        float(p_hi),
        float(log_beta_ratio),
        float(prose_p_max),
        float(watch_beta),
        float(watch_lp),
        float(tail_lp),
        float(abs_p_accept),
        float(log_relax_rho),
        float(warp_min_temp),
        float(warp_pos_p_min),
        float(log_wr_flat),
        float(log_wr_sharp),
        float(log_wr_single),
        float(protect_p),
        DUAL_BETA=bool(dual_beta),
        USER_MP_ACTIVE=u_mp is not None,
        NEED_NINF=bool(need_ninf),
        HAS_WATCH=watch_repeat_mask is not None,
        HAS_PROSE=prose_repeat_mask is not None,
        HAS_SEVERE=severe_repeat_mask is not None,
        HAS_ANAD=anad_pos_mask is not None,
        HAS_WSTUT=warp_stutter_tuple is not None,
        HAS_WSEV=warp_severe_mask is not None,
        HAS_HARD=hard_repeat_mask is not None,
        HAS_WARP_REQ=warp_req_mask is not None,
        HAS_REQ_GRAM=req_gram_mask is not None,
        HAS_CTRL=n_ctrl > 0,
        USE_CTRL_BERNOULLI=bool(use_ctrl_bernoulli and n_ctrl > 0),
        HAS_IGNORE_EOS=ignore_eos_mask is not None,
        USE_ENT_WARP_RHO=bool(use_ent_wr),
        HAS_RELAX_RHO=relax_rho > 0.0,
        HAS_ABS_P=abs_p_accept > 0.0,
        RESIDUAL=bool(residual),
        K_DIM=k_dim,
        C_DIM=c_dim,
        BLOCK_G=16,
        num_warps=1,
    )
    return (
        out_acc,
        out_pm,
        out_sg,
        out_wtok,
        out_rpb if residual else None,
        out_rtp if residual else None,
        out_ract if residual else None,
        out_rcids if residual else None,
        out_rq if residual else None,
        out_cov_act,
        out_cov_tok,
    )


def prewarm_verify_kernels(
    device: torch.device,
    org_vocab: int = 154879,
    block_size: int = 8,
    selector_top_k: int = 16,
) -> None:
    """Eagerly JIT-compile fused_verify_stats, fused_bonus_prepare, fused_draft_sample_prep & copy kernels."""
    if not (_HAS_TRITON and device.type == "cuda"):
        return
    gamma = max(1, int(block_size) - 1)
    _tk = max(1, int(selector_top_k))
    w = min(4096, int(org_vocab))
    ov = (w - ((w - int(org_vocab)) % 16)) if w >= 16 else int(org_vocab)
    if ov <= 0:
        ov = int(org_vocab)
    ov_pad = ((ov + 15) // 16) * 16
    # Prewarm all 3 adaptive SPLIT_V buckets (rows<=32 -> 16, <=128 -> 8, >128 -> 4) with 16-aligned row stride
    bs_mid = min(32, max(2, (33 + gamma - 1) // gamma))
    bs_hi = min(32, max(bs_mid + 1, (129 + gamma - 1) // gamma))
    for dt in (torch.float32, torch.bfloat16):
        for pw_bs in sorted({1, bs_mid, bs_hi}):
            dummy_full = torch.zeros((pw_bs, gamma, ov_pad), dtype=dt, device=device)
            dummy = dummy_full[:, :, :ov]
            t_pw = torch.ones((pw_bs,), dtype=torch.float32, device=device)
            mp_pw = torch.zeros((pw_bs,), dtype=torch.float32, device=device)
            for cn in (False, True):
                fused_verify_stats(dummy, t_pw, ov, None, count_neginf=cn)
                fused_verify_stats(dummy, t_pw, ov, mp_pw, count_neginf=cn)
        for pw_bs in (1, 17):
            t_pw = torch.ones((pw_bs,), dtype=torch.float32, device=device)
            mp_pw = torch.zeros((pw_bs,), dtype=torch.float32, device=device)
            acc_pw = torch.zeros((pw_bs,), dtype=torch.int64, device=device)
            dummy_b = torch.zeros((pw_bs, max(2, int(block_size)), ov_pad), dtype=dt, device=device)
            fused_bonus_prepare(dummy_b, acc_pw, t_pw, ov, None)
            fused_bonus_prepare(dummy_b, acc_pw, t_pw, ov, mp_pw)
        # Prewarm fused_draft_sample_prep on real 4D lattice [bs, gamma, K, K] + 3D fallback
        _t_pw = torch.ones((1,), dtype=torch.float32, device=device)
        _g_pw = torch.zeros((1,), dtype=torch.bool, device=device)
        _w_pw = torch.zeros((1,), dtype=torch.int8, device=device)
        _m_pw = torch.zeros((1,), dtype=torch.float32, device=device)
        for _sc_pw in (
            torch.zeros((1, gamma, _tk, _tk), dtype=dt, device=device),
            torch.zeros((1, gamma, _tk), dtype=dt, device=device),
        ):
            for _hw in (None, _w_pw):
                for _hm in (None, _m_pw):
                    fused_draft_sample_prep(
                        _sc_pw, _t_pw, _g_pw,
                        min_ps=_hm, warp_mask=_hw,
                        dt_lo=0.96, dt_hi=0.75, dp_lo=0.58, dp_hi=0.86,
                        mp_lo=0.01, mp_hi=0.06, wt_lo=0.96, wt_hi=0.01, wmp_hi=0.15,
                    )
    # Prewarm prompt-only Copy-Draft Triton kernels (eliminates first-request JIT)
    try:
        _pt = torch.zeros((1, 262144), dtype=torch.int32, device=device)
        _hp0 = torch.full((1, 524288), -1, dtype=torch.int32, device=device)
        _hp1 = torch.full((1, 524288), -1, dtype=torch.int32, device=device)
        _pl = torch.tensor([16], dtype=torch.int32, device=device)
        fused_prompt_copy_build(_pt[0], _hp0[0], _hp1[0], 16, vocab_size=int(org_vocab))
        _sl = torch.tensor([0], dtype=torch.int32, device=device)
        _fr = torch.tensor([1], dtype=torch.int8, device=device)
        _rr = torch.tensor([0], dtype=torch.int64, device=device)
        _an = torch.tensor([0], dtype=torch.int64, device=device)
        _tr = torch.full((1, 64), -1, dtype=torch.int32, device=device)
        _tp = torch.zeros((1,), dtype=torch.int64, device=device)
        _lt = torch.full((1,), -1, dtype=torch.int32, device=device)
        _dn = torch.zeros((1, gamma), dtype=torch.int64, device=device)
        _ci = torch.zeros((1, gamma, 16), dtype=torch.int64, device=device)
        _qr = torch.zeros((1, gamma, 16), dtype=torch.float32, device=device)
        fused_prompt_copy_apply(_sl, _fr, _rr, _an, _pt, _pl, _hp0, _hp1, _tr, _tp, _lt, _dn, _ci, _qr, vocab_size=int(org_vocab))
        fused_prompt_copy_apply(_sl, _fr, _rr, _an, _pt, _pl, _hp0, _hp1, _tr, _tp, _lt, _dn, None, None, vocab_size=int(org_vocab))
    except Exception:
        pass
    # Prewarm V15.16 zero-overhead Warp state machine & selector accept Triton kernels (hot production specializations)
    try:
        _pw_r = torch.zeros((1,), dtype=torch.int64, device=device)
        _pw_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
        _pw_i8 = torch.zeros((1,), dtype=torch.int8, device=device)
        _pw_i64 = torch.zeros((1,), dtype=torch.int64, device=device)
        _pw_b = torch.zeros((1,), dtype=torch.bool, device=device)
        _pw_f = torch.zeros((1,), dtype=torch.float32, device=device)
        _pw_t1 = torch.ones((1,), dtype=torch.float32, device=device)
        _pw_c64 = torch.zeros((1, int(block_size)), dtype=torch.int64, device=device)
        _pw_b2 = torch.zeros((1, gamma), dtype=torch.bool, device=device)
        _pw_i2 = torch.zeros((1, gamma), dtype=torch.int32, device=device)
        _pw_f2 = torch.full((1, gamma), 0.5, dtype=torch.float32, device=device)
        for _lit in (False, True):
            for _st in (None, _pw_b):
                fused_warp_get_mask(
                    rows=_pw_r, cooldown=_pw_i32, seen_end_think=_pw_b, creative_lock=_pw_b,
                    think_lossless_lock=_pw_b, warp_active=_pw_b, warp_confirmed=_pw_b, obs_toks=_pw_i32,
                    stale_gpu=_st, anchor_toks=_pw_i64, prompt_et_gpu=_st, num_rows=1, te_id=151649,
                    has_te=True, use_warp=True, think_struct_warp=True, in_think_max_obs=0,
                    lossless_in_think=_lit, post_think_start_on=True, warp_start_on=False,
                )
            for _rr_t in (None, _pw_b):
                fused_warp_prepare_reset(
                    rows=_pw_r, pref_i64=_pw_i64, candidates=_pw_c64, rid_reset_gpu=_rr_t, prompt_et_gpu=_rr_t,
                    last_seq_len=_pw_i64, last_tok=_pw_i32, cooldown=_pw_i32, seen_end_think=_pw_b,
                    creative_lock=_pw_b, raw_ent_sum=_pw_f, raw_ent_ema=_pw_f, think_lossless_lock=_pw_b,
                    ema_hi90=_pw_f, cum_s_sum=_pw_f, obs_toks=_pw_i32, warp_active=_pw_b, warp_confirmed=_pw_b,
                    warp_strikes=_pw_i8, phase_steps=_pw_i32, phase_acc_toks=_pw_i32, tau_ema=_pw_f,
                    num_rows=1, warp_ema_init=-0.05, te_id=151649, has_te=True, use_warp=True,
                    post_think_start_on=True, warp_start_on=False, think_struct_warp=True,
                    in_think_max_obs=0, lossless_in_think=_lit,
                )
        for _cm in (None, _pw_b2):
            fused_warp_post_check(
                self_loop_core=_pw_b2, warp_stutter=_pw_b2, consec_ng=_pw_i2,
                copy_mask=_cm, cur_cd=_pw_i32, warp_consec_ng=256, compute_warp=True,
            )
        fused_warp_pre_commit(
            rows=_pw_r, cooldown=_pw_i32, anad_recent=_pw_i32, seen_end_think=_pw_b, creative_lock=_pw_b,
            obs_toks=_pw_i32, warp_active=_pw_b, warp_confirmed=_pw_b, warp_strikes=_pw_i8,
            ema_hi90=_pw_f, cum_s_sum=_pw_f, raw_ent_sum=_pw_f, raw_ent_ema=_pw_f,
            warp_req_mask=_pw_i8, warp_temp_ok=_pw_b, p_max_raw=_pw_f2, severe_pos=_pw_b2,
            anad_pos=_pw_b2, consec_ng=_pw_i2, self_loop_eff=_pw_b2, cm_ok=_pw_b2,
            ws_raw=_pw_b2, wc_raw=_pw_b2, wch_raw=_pw_b2, wcu_raw=_pw_b2,
            code_consec_thr=32, rep_consec_sev=4, code_trend_thr=0.01,
            warp_cum_min=0.0, warp_cum_exit=-0.04, prose_p_max=0.76, dual_beta=True,
        )
        for _sg_t in (None, _pw_b2):
            fused_warp_post_commit(
                rows=_pw_r, out_tokens=_pw_c64, commit_lens=_pw_i32, p_max_raw=_pw_f2,
                prose_repeat=_pw_b2, is_struct_grammar=_sg_t, warp_temp_ok=_pw_b, temps=_pw_t1,
                severe_pos=_pw_b2, anad_pos=_pw_b2, consec_ng=_pw_i2, self_loop_eff=_pw_b2,
                cm_ok=_pw_b2, hard_rep=None, req_gram=None, prev_cd=_pw_i32, prev_anad=_pw_i32,
                is_code_trend=_pw_b, eff_was_warp=_pw_b, eff_was_conf=_pw_b, warp_sev_pos=_pw_b2,
                prose_sev_commit=_pw_b2, cooldown=_pw_i32, ng_streak=_pw_i32, anad_recent=_pw_i32,
                bi_pos=_pw_i64, tri_pos=_pw_i64, bg_pos=_pw_i64, ema_hi90=_pw_f, cum_s_sum=_pw_f,
                obs_toks=_pw_i32, warp_active=_pw_b, warp_confirmed=_pw_b, warp_strikes=_pw_i8,
                seen_end_think=_pw_b, creative_lock=_pw_b, raw_ent_sum=_pw_f, raw_ent_ema=_pw_f,
                think_lossless_lock=_pw_b, phase_steps=_pw_i32, phase_acc_toks=_pw_i32, tau_ema=_pw_f,
                block_size=int(block_size), cooldown_steps=3, anad_win=6, code_consec_thr=32,
                rep_consec_sev=4, warp_consec_ng=256, prose_p_max=0.76, warp_p_thresh=0.80,
                warp_lo_weight=1.0, warp_ema_alpha=0.05, warp_ema_decay=0.25,
                warp_ema_decay_cap=-0.35, warp_code_decay_cap=0.03, warp_ema_thresh=0.05,
                warp_exit_thresh=0.05, warp_min_obs=24, warp_cum_min=0.0, warp_cum_exit=-0.04,
                warp_in_think_max_obs=0, warp_ema_init=-0.05, te_id=151649, has_te=True,
                dual_beta=True, think_struct_warp=True, post_think_start_on=True,
            )
        _pw_ctrl = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=device)
        _pw_cids = torch.zeros((1, gamma, _tk), dtype=torch.int64, device=device)
        _pw_q = torch.full((1, gamma, _tk), 1.0 / _tk, dtype=torch.float32, device=device)
        _pw_zm = torch.zeros((1, gamma), dtype=torch.float32, device=device)
        _pw_am = torch.zeros((1, gamma), dtype=torch.int64, device=device)
        for _dt in (torch.bfloat16, torch.float32):
            _pw_lg = torch.zeros((1, gamma, 64), dtype=_dt, device=device)
            for _nn in (False, True):
                fused_selector_accept_core(
                    candidates=_pw_c64, step_logits=_pw_lg, z_max_f=_pw_zm, argmax_tok=_pw_am,
                    lse=_pw_zm, lse_raw=_pw_zm, neginf_cnt=_pw_i2, candidate_ids=_pw_cids, q_rows=_pw_q,
                    temps=_pw_t1, greedy=_pw_b, u_mp=None, prose_repeat_mask=_pw_b2,
                    severe_repeat_mask=_pw_b2, watch_repeat_mask=_pw_b2, hard_repeat_mask=None,
                    warp_req_mask=_pw_i8, warp_severe_mask=_pw_b2,
                    warp_stutter_tuple=(_pw_b2, _pw_b2, _pw_b2, _pw_b2),
                    anad_pos_mask=_pw_b2, req_gram_mask=None, ignore_eos_mask=None,
                    ctrl_ids=_pw_ctrl, n_think_ctrl=1, vocab=64, org_vocab=63, mask_tok_id=63,
                    dual_beta=True, beta_lo=1.0, beta_hi=64.0, beta_single=64.0,
                    p_lo=0.58, p_hi=0.76, prose_p_max=0.76, watch_beta=2.0,
                    watch_lp=0.35, tail_lp=0.008, abs_p_accept=0.0, relax_rho=0.01,
                    warp_min_temp=0.90, warp_pos_p_min=0.50, warp_rho_flat=0.01,
                    warp_rho_sharp=0.003, warp_rho_single=0.01, protect_p=0.015,
                    need_ninf=_nn, use_ctrl_bernoulli=True, residual=True,
                )
    except Exception:
        pass
