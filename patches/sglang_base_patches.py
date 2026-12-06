# SPDX-License-Identifier: Apache-2.0
"""Prerequisite GLM-5.3-Flash + DFlash2 + NVFP4 base patches for upstream SGLang (`5007cbd6`).

Includes:
  - Compressed-tensors NVFP4 W4A4 dynamic activation + gate/up scale folding + SwiGLU clamp
  - Per-request DFlash2 draft KV ring (`GLM53U_DRAFT_RING=1`, saves ~16.5 GiB VRAM)
  - NVRTC KDA fold & verify kernel dispatch hooks (`GLM53_KDA_FOLD`, `GLM53_KDA_VERIFY`)
  - KDA input projection fusion for compressed-tensors checkpoints (`kda-proj-fuse`)
  - Zero-RoPE MLA reserved slot-0 write skip (SGLang #47013, prevents FP8 KV NaN corruption)
  - Speculative grammar tree branch prune on matcher reject (SGLang #48117)
  - DFlash bonus token repair & NaN target row abort (`dflash-bonus` + `nan-abort`)
  - TP=1 sampler NCCL sync skip (avoids 512 MiB lazy NCCL allocation on first grammar req)
  - CPU multimodal image decode (`glm4v`), HRRN prefill reserve, reasoning token clamp,
    retracted stream protection, and best-effort XGrammar JSON schema lowering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Union


@dataclass(frozen=True)
class TextReplacement:
    description: str
    marker: Union[str, Tuple[str, ...]]
    old: str
    new: str


BASE_PATCH_GROUPS: Dict[str, Tuple[Tuple[str, TextReplacement], ...]] = {
    'w4a4-dynamic-activation': (
        (
            'srt/layers/quantization/compressed_tensors/compressed_tensors.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#1)',
                marker='return CompressedTensorsW4A4Nvfp4MoE(dynamic_activation=glm53u_dynamic)',
                old='                logger.info_once("Using CompressedTensorsW4A4Nvfp4MoE")\n                return CompressedTensorsW4A4Nvfp4MoE()\n',
                new='                # glm53u engine.py "w4a4-dynamic-activation": `dynamic: true` = per-token activation scales.\n                glm53u_dynamic = input_quant.dynamic is True\n                logger.info_once(\n                    "Using CompressedTensorsW4A4Nvfp4MoE (glm53u: activations "\n                    + ("dynamic, per-token)" if glm53u_dynamic else "static)")\n                )\n                return CompressedTensorsW4A4Nvfp4MoE(dynamic_activation=glm53u_dynamic)\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#2)',
                marker='import os  # glm53u engine.py\n',
                old='import logging\n',
                new='import logging\nimport os  # glm53u engine.py\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#3)',
                marker='def __init__(self, dynamic_activation: bool = False):',
                old='    def __init__(self):\n        if self.requires_blackwell and not get_platform().is_blackwell:\n',
                new='    def __init__(self, dynamic_activation: bool = False):\n        if self.requires_blackwell and not get_platform().is_blackwell:\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#4)',
                marker='self.dynamic_activation = dynamic_activation\n',
                old='        self.group_size = 16\n        self.use_flashinfer_trtllm = get_moe_runner_backend().is_flashinfer_trtllm()\n',
                new='        self.group_size = 16\n        self.use_flashinfer_trtllm = get_moe_runner_backend().is_flashinfer_trtllm()\n        # glm53u engine.py "w4a4-dynamic-activation": no input_global_scale on disk; the TRT-LLM kernel\n        # quantizes activations per token. The CUTLASS path has no per-token mode and would need static scales.\n        self.dynamic_activation = dynamic_activation\n        if dynamic_activation and not self.use_flashinfer_trtllm:\n            raise ValueError(\n                "NVFP4 W4A4 MoE with dynamic activations (no input_global_scale) needs "\n                "--moe-runner-backend flashinfer_trtllm (per-token activation scales)."\n            )\n        if dynamic_activation:\n            logger.info_once(\n                "glm53u: NVFP4 MoE per-token dynamic activation scales "\n                "(flashinfer_trtllm use_per_token_activation=True)"\n            )\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#5)',
                marker='torch.full((num_experts, 2), float("nan"), dtype=torch.float32)',
                old='        w13_input_scale = torch.nn.Parameter(\n            torch.empty(num_experts, 2, dtype=torch.float32), requires_grad=False\n        )\n',
                new='        # glm53u engine.py "w4a4-dynamic-activation": NaN until loaded, checked after loading.\n        w13_input_scale = torch.nn.Parameter(\n            torch.full((num_experts, 2), float("nan"), dtype=torch.float32),\n            requires_grad=False,\n        )\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#6)',
                marker='torch.full((num_experts,), float("nan"), dtype=torch.float32)',
                old='        w2_input_scale = torch.nn.Parameter(\n            torch.empty(num_experts, dtype=torch.float32), requires_grad=False\n        )\n',
                new='        w2_input_scale = torch.nn.Parameter(\n            torch.full((num_experts,), float("nan"), dtype=torch.float32),\n            requires_grad=False,\n        )\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#7)',
                marker='glm53u_input_scales = (layer.w13_input_global_scale, layer.w2_input_global_scale)',
                old='    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n        # From packed to weight\n',
                new='    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:\n        # glm53u engine.py "w4a4-dynamic-activation": dynamic activations take neutral static input scales\n        # (the kernel scales per token); a static checkpoint must have loaded every input scale.\n        glm53u_input_scales = (layer.w13_input_global_scale, layer.w2_input_global_scale)\n        if self.dynamic_activation:\n            for glm53u_scale in glm53u_input_scales:\n                glm53u_scale.data.fill_(1.0)\n        elif not all(\n            bool(torch.isfinite(s).all()) and bool((s > 0).all()) for s in glm53u_input_scales\n        ):\n            raise ValueError(\n                "NVFP4 W4A4 MoE: input_global_scale missing (NaN) or not positive for a "\n                "static-activation checkpoint; refusing to serve from uninitialized scales "\n                "(glm53u engine.py w4a4-dynamic-activation)."\n            )\n        # From packed to weight\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#8)',
                marker='glm53u_ratios = (glm53u_decode.flip(1)',
                old='        if not torch.allclose(\n            layer.w13_weight_global_scale[:, 0], layer.w13_weight_global_scale[:, 1]\n        ):\n            logger.warning_once(\n                "w1_weight_global_scale must match w3_weight_global_scale. "\n                "Accuracy may be affected."\n            )\n',
                new='        if self.use_flashinfer_trtllm and not torch.allclose(\n            layer.w13_weight_global_scale[:, 0], layer.w13_weight_global_scale[:, 1]\n        ):\n            # glm53u engine.py "w4a4-dynamic-activation": the kernel takes one GEMM1 alpha (and one clamp) for both\n            # halves, so move gate and up onto the larger decode scale by rescaling the other half\'s E4M3 block\n            # scales (ModelOptNvFp4FusedMoEMethod\'s method). Global scales on disk are encode scales.\n            glm53u_decode = 1.0 / layer.w13_weight_global_scale.data.float()  # [E, 2] = [gate, up]\n            glm53u_shared = glm53u_decode.max(dim=1).values\n            # Block-scale rows are [up; gate] after reorder_w1w3_to_w3w1.\n            glm53u_ratios = (glm53u_decode.flip(1) / glm53u_shared[:, None]).to(\n                layer.w13_weight_scale.device\n            )\n            glm53u_bs = layer.w13_weight_scale.data\n            glm53u_rescaled = (\n                glm53u_bs.float().unflatten(1, (2, -1)) * glm53u_ratios[:, :, None, None]\n            ).flatten(1, 2).to(glm53u_bs.dtype)\n            layer.w13_weight_scale = torch.nn.Parameter(glm53u_rescaled, requires_grad=False)\n            layer.w13_weight_global_scale = torch.nn.Parameter(\n                (1.0 / glm53u_shared)[:, None].expand(-1, 2).contiguous(),\n                requires_grad=False,\n            )\n            logger.info_once(\n                f"glm53u: gate/up global scales differ in "\n                f"{int((glm53u_ratios < 1).any(dim=1).sum())}/{glm53u_ratios.shape[0]} experts of a layer; "\n                "folded into the GEMM1 block scales"\n            )\n        elif not torch.allclose(\n            layer.w13_weight_global_scale[:, 0], layer.w13_weight_global_scale[:, 1]\n        ):\n            logger.warning_once(\n                "w1_weight_global_scale must match w3_weight_global_scale. "\n                "Accuracy may be affected."\n            )\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#9)',
                marker='layer.glm53u_gemm1_clamp_limit = None\n',
                old='            layer.g1_scale_c = torch.nn.Parameter(\n                (layer.w2_input_scale_quant * layer.g1_alphas).to(torch.float32),\n                requires_grad=False,\n            )\n',
                new='            layer.g1_scale_c = torch.nn.Parameter(\n                (layer.w2_input_scale_quant * layer.g1_alphas).to(torch.float32),\n                requires_grad=False,\n            )\n            # glm53u engine.py "w4a4-dynamic-activation": the kernel clamps raw GEMM1 outputs, so the SwiGLU\n            # limit is divided by the dequant alpha (ModelOptNvFp4FusedMoEMethod\'s formula).\n            glm53u_cfg = layer.moe_runner_config\n            glm53u_clamp = glm53u_cfg.gemm1_clamp_limit or glm53u_cfg.swiglu_limit\n            layer.glm53u_gemm1_clamp_limit = None\n            if (\n                glm53u_clamp is not None\n                and glm53u_cfg.is_gated\n                and os.environ.get("GLM53U_MOE_SWIGLU_CLAMP", "1") != "0"\n            ):\n                layer.glm53u_gemm1_clamp_limit = (glm53u_clamp / layer.g1_alphas).to(\n                    torch.float32\n                )\n                logger.info_once(\n                    f"glm53u: routed-expert SwiGLU clamp limit {glm53u_clamp} "\n                    "passed to the FP4 MoE kernel"\n                )\n            else:\n                logger.warning_once("glm53u: routed-expert SwiGLU clamp NOT applied")\n',
            ),
        ),
        (
            'srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py',
            TextReplacement(
                description='w4a4-dynamic-activation (#10)',
                marker='use_per_token_activation=self.dynamic_activation,',
                old='                use_per_token_activation=False,\n                gemm1_clamp_limit=None,\n',
                new='                use_per_token_activation=self.dynamic_activation,\n                gemm1_clamp_limit=layer.glm53u_gemm1_clamp_limit,\n',
            ),
        ),
    ),
    'dflash-draft-ring': (
        (
            'srt/speculative/dflash_utils.py',
            TextReplacement(
                description='dflash-draft-ring (#1)',
                marker='def glm53u_draft_ring_pool_tokens(',
                old='def dflash_draft_cell_size_per_token(\n',
                new='# glm53u engine.py "dflash-draft-ring": per-request draft KV ring, see engine.py.\ndef glm53u_draft_ring_config() -> Optional[Tuple[int, int, int, int, int]]:\n    # (window, page, block, ring tokens per request row, reserved head tokens), or None when the ring is off.\n    import os\n\n    if os.environ.get("GLM53U_DRAFT_RING", "0") != "1":\n        return None\n    from sglang.srt.runtime_context import get_schedule\n\n    spec = get_spec()\n    if str(spec.speculative_algorithm or "").upper() != "DFLASH":\n        return None\n    window = spec.speculative_draft_window_size\n    block = spec.speculative_num_draft_tokens\n    if window is None or block is None:\n        raise ValueError(\n            "GLM53U_DRAFT_RING=1 needs --speculative-draft-window-size and "\n            "--speculative-num-draft-tokens."\n        )\n    page = max(int(get_schedule().page_size or 1), 1)\n    need = int(window) + page + int(block)\n    ring = -(-need // page) * page\n    return int(window), page, int(block), ring, page\n\n\ndef glm53u_draft_ring_pool_tokens(max_running_requests) -> Optional[int]:\n    # Tokens of the draft KV pool: the reserved head (slot 0 is the sink of padded graph lanes) plus one ring per\n    # request-table row. The table has max_running_requests + 1 rows; 3 more are slack.\n    cfg = glm53u_draft_ring_config()\n    if cfg is None:\n        return None\n    if max_running_requests is None:\n        raise ValueError("GLM53U_DRAFT_RING=1 needs an explicit --max-running-requests.")\n    ring, head = cfg[3], cfg[4]\n    return head + (int(max_running_requests) + 4) * ring\n\n\ndef dflash_draft_cell_size_per_token(\n',
            ),
        ),
        (
            'srt/model_executor/pool_configurator.py',
            TextReplacement(
                description='dflash-draft-ring (#2)',
                marker='glm53u_ring_tokens = glm53u_draft_ring_pool_tokens(',
                old='        if kvc.spec_algorithm.is_dflash_family() and not kvc.is_draft_worker:\n',
                new='        # glm53u engine.py "dflash-draft-ring": a per-request draft ring costs fixed bytes, not bytes per token.\n        glm53u_ring_tokens = None\n        if kvc.spec_algorithm.is_dflash_family() and not kvc.is_draft_worker:\n            from sglang.srt.speculative.dflash_utils import glm53u_draft_ring_pool_tokens\n\n            glm53u_ring_tokens = glm53u_draft_ring_pool_tokens(\n                get_schedule().max_running_requests\n            )\n            if glm53u_ring_tokens is not None:\n                glm53u_cell = _dflash_draft_cell_size(kvc)\n                if not glm53u_cell:\n                    raise ValueError(\n                        "GLM53U_DRAFT_RING=1: the draft KV bytes/token could not be resolved."\n                    )\n                self._fixed_overhead_bytes += glm53u_ring_tokens * glm53u_cell\n                logger.info(\n                    "glm53u draft ring: target KV budget reserves %.2f GB for the draft pool "\n                    "(%d tokens x %d B) instead of %d B per target token.",\n                    glm53u_ring_tokens * glm53u_cell / (1 << 30),\n                    glm53u_ring_tokens,\n                    glm53u_cell,\n                    glm53u_cell,\n                )\n        if (\n            kvc.spec_algorithm.is_dflash_family()\n            and not kvc.is_draft_worker\n            and glm53u_ring_tokens is None\n        ):\n',
            ),
        ),
        (
            'srt/mem_cache/kv_cache_configurator.py',
            TextReplacement(
                description='dflash-draft-ring (#3)',
                marker='glm53u_draft_ring_tokens = glm53u_draft_ring_pool_tokens(max_running_requests)',
                old='        loc_scale = self.loc_space_scale\n        max_total_num_tokens *= loc_scale\n',
                new='        loc_scale = self.loc_space_scale\n        max_total_num_tokens *= loc_scale\n        if self.is_draft_worker and self.spec_algorithm.is_dflash_family():\n            # glm53u engine.py "dflash-draft-ring": the draft pool holds one ring per request row.\n            from sglang.srt.speculative.dflash_utils import glm53u_draft_ring_pool_tokens\n\n            glm53u_draft_ring_tokens = glm53u_draft_ring_pool_tokens(max_running_requests)\n            if glm53u_draft_ring_tokens is not None:\n                logger.info(\n                    "glm53u draft ring: draft KV pool %d tokens (was %d, one per target token).",\n                    glm53u_draft_ring_tokens,\n                    max_total_num_tokens,\n                )\n                max_total_num_tokens = glm53u_draft_ring_tokens\n',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-draft-ring (#4)',
                marker='class _Glm53uDraftRing:',
                old='class DFlashWorkerV2(BaseSpecWorker):\n    """DFLASH speculative decoding worker (spec-v2).\n',
                new='# ---- glm53u engine.py "dflash-draft-ring" begin ----\nclass _Glm53uDraftRing:\n    # Per-request ring of draft KV slots: row r, position p -> head + r * ring + p % ring.\n    # A draft forward reads positions [start, seq_len + block) of one request, at most `width` of them, so they\n    # never collide inside one ring. `valid_start[r]` is the first position whose draft KV the row\'s current\n    # occupant wrote; `end[r]` is one past the last one. Everything on the device is enqueued, never synced.\n    BUCKETS = (256, 512, 1024, 2048)\n\n    def __init__(self, *, window, page_size, block_size, ring, head, log_every=4000):\n        self.window = int(window)\n        self.page_size = int(page_size)\n        self.block_size = int(block_size)\n        self.ring = int(ring)\n        self.head = int(head)\n        # Tail of a prefill chunk a later draft forward can still read.\n        self.keep = self.window + self.page_size\n        # Widest compact row: window + page alignment + the verify block.\n        self.width = self.window + self.page_size + self.block_size\n        if self.ring % self.page_size or self.head % self.page_size:\n            raise ValueError("glm53u draft ring: ring and head must be page multiples.")\n        if self.ring < self.width or self.head < 1:\n            raise ValueError("glm53u draft ring: ring smaller than one draft read.")\n        self.log_every = int(log_every)\n        self.rows = 0\n        self.valid_start = None\n        self.end = None\n        self._offsets = None\n        self._bounds = None\n        self._stat = None\n        self._rids = {}\n        self._steps = 0\n\n    @classmethod\n    def from_config(cls):\n        from sglang.srt.speculative.dflash_utils import glm53u_draft_ring_config\n\n        cfg = glm53u_draft_ring_config()\n        if cfg is None:\n            return None\n        window, page, block, ring, head = cfg\n        return cls(window=window, page_size=page, block_size=block, ring=ring, head=head)\n\n    def bind(self, *, table, pool_tokens, device):\n        rows = int(table.shape[0])\n        need = self.head + rows * self.ring\n        if need > int(pool_tokens):\n            raise RuntimeError(\n                f"glm53u draft ring: the draft KV pool has {int(pool_tokens)} tokens but "\n                f"{rows} request rows x {self.ring} + {self.head} = {need} are needed."\n            )\n        if int(table.shape[1]) < self.width:\n            raise RuntimeError("glm53u draft ring: draft req_to_token rows are narrower than one read.")\n        if self.valid_start is not None and self.rows == rows:\n            return\n        self.rows = rows\n        self.valid_start = torch.zeros(rows, dtype=torch.int64, device=device)\n        self.end = torch.full((rows,), -1, dtype=torch.int64, device=device)\n        self._offsets = torch.arange(self.width, dtype=torch.int64, device=device)\n        self._bounds = torch.tensor(self.BUCKETS, dtype=torch.int64, device=device)\n        # Row 0: request-steps per context bucket. Row 1: tokens committed. Row 2, column 0: rows out of step.\n        self._stat = torch.zeros((3, len(self.BUCKETS) + 1), dtype=torch.int64, device=device)\n        logger.info(\n            "glm53u draft ring: on. window=%d page=%d block=%d ring=%d head=%d rows=%d pool_tokens=%d",\n            self.window,\n            self.page_size,\n            self.block_size,\n            self.ring,\n            self.head,\n            rows,\n            int(pool_tokens),\n        )\n\n    def ids(self, rows, positions):\n        # Draft pool slots of `positions` (int64, broadcast against `rows`).\n        return self.head + rows * self.ring + torch.remainder(positions, self.ring)\n\n    def plan_extend(self, *, rows, prefix_lens, extend_lens, rids):\n        # Host side of a prefill batch: which rows of the flat token batch to keep (the last `keep` tokens of each\n        # request\'s chunk), their positions and their ring slots. select is None when every row is kept.\n        select, positions, slots, kept, reset = [], [], [], [], []\n        offset = 0\n        full = True\n        for row, prefix, n, rid in zip(rows, prefix_lens, extend_lens, rids):\n            row, prefix, n = int(row), int(prefix), int(n)\n            k = max(min(n, self.keep), 0)\n            full = full and k == n\n            if k > 0:\n                p = torch.arange(prefix + n - k, prefix + n, dtype=torch.int64)\n                select.append(torch.arange(offset + n - k, offset + n, dtype=torch.int64))\n                positions.append(p)\n                slots.append(self.head + row * self.ring + torch.remainder(p, self.ring))\n            kept.append(k)\n            # Another request has taken this row since the ring was last written.\n            reset.append(self._rids.get(row) != rid)\n            self._rids[row] = rid\n            offset += max(n, 0)\n        if not positions:\n            return None, None, None, kept, reset\n        return (\n            None if full else torch.cat(select),\n            torch.cat(positions),\n            torch.cat(slots),\n            kept,\n            reset,\n        )\n\n    def note_extend(self, *, rows, prefix_lens, extend_lens, kept, reset):\n        # Device side: a chunk continues the ring only if it starts where the ring ended, for the same request,\n        # and none of it was dropped.\n        ends = prefix_lens + extend_lens\n        reset = reset | (self.end[rows] != prefix_lens) | (kept < extend_lens)\n        self.valid_start[rows] = torch.where(reset, ends - kept, self.valid_start[rows])\n        self.end[rows] = ends\n\n    def compact(self, rows, seq_lens):\n        # (draft_prefix_lens int32, start int64): the draft reads positions [start, seq_len) of each request.\n        seq = seq_lens.to(torch.int64)\n        page = self.page_size\n        start = seq - torch.clamp(seq, max=self.window)\n        start = start - torch.remainder(start, page)\n        in_step = self.end[rows] == seq\n        self._stat[2, 0] += (~in_step).sum()\n        # A row out of step with the committed length has no usable context.\n        valid = torch.where(in_step, self.valid_start[rows], seq)\n        valid = valid + torch.remainder(-valid, page)\n        # The compact row starts on a page boundary and always holds the last committed token.\n        last = seq - 1\n        valid = torch.minimum(valid, last - torch.remainder(last, page))\n        start = torch.maximum(start, valid).clamp_(min=0)\n        return (seq - start).to(torch.int32), start\n\n    def write_table(self, table, rows, start):\n        # Draft-private req_to_token rows: column j is the slot of position start + j.\n        slots = self.ids(rows[:, None], start[:, None] + self._offsets)\n        table[rows, : self.width] = slots.to(table.dtype)\n\n    def note_decode(self, rows, new_seq_lens, context_lens, commit_lens):\n        self.end[rows] = new_seq_lens.to(torch.int64)\n        bucket = torch.bucketize(context_lens.to(torch.int64), self._bounds, right=True)\n        self._stat[0].index_add_(0, bucket, torch.ones_like(bucket))\n        self._stat[1].index_add_(0, bucket, commit_lens.to(torch.int64))\n        self._steps += 1\n        if self._steps % self.log_every == 0:\n            self.log_stats()\n\n    def log_stats(self):\n        stat = self._stat.tolist()\n        self._stat.zero_()\n        names = [f"<{b}" for b in self.BUCKETS] + [f">={self.BUCKETS[-1]}"]\n        total = max(sum(stat[0]), 1)\n        parts = [\n            f"{name}: {n / total:.1%} of steps, {c / n:.2f} tok/step"\n            for name, n, c in zip(names, stat[0], stat[1])\n            if n\n        ]\n        logger.info(\n            "glm53u draft ring: committed tokens per step by draft context length (%d request-steps): "\n            "%s; all: %.2f tok/step; rows out of step: %d",\n            total,\n            "; ".join(parts),\n            sum(stat[1]) / total,\n            stat[2][0],\n        )\n\n\n# ---- glm53u engine.py "dflash-draft-ring" end ----\n\n\nclass DFlashWorkerV2(BaseSpecWorker):\n    """DFLASH speculative decoding worker (spec-v2).\n',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-draft-ring (#5)',
                marker='self._glm53u_ring = _Glm53uDraftRing.from_config()',
                old='        self.use_compact_draft_cache = self.draft_window_size is not None\n        self.device = target_worker.device\n',
                new='        self.use_compact_draft_cache = self.draft_window_size is not None\n        self.device = target_worker.device\n        # glm53u engine.py "dflash-draft-ring": None unless GLM53U_DRAFT_RING=1.\n        self._glm53u_ring = _Glm53uDraftRing.from_config()\n',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-draft-ring (#6)',
                marker='def _glm53u_ring_extend(self, batch, target_hidden, prefix_lens, extend_lens)',
                old='    def init_attention_backends(self):\n        with (\n            draft_pp_context(),\n            draft_tp_context(self.draft_parallel_layout),\n        ):\n            self._draft_worker.init_attention_backends()\n',
                new='    def _build_hicache_draft_plan(self):\n        # glm53u engine.py "dflash-draft-ring": ring slots are not the target\'s slots, so the draft KV cannot ride\n        # HiCache\'s per-token backup. No draft host pool; after a load-back the ring starts empty like any hit.\n        if self._glm53u_ring is None:\n            return super()._build_hicache_draft_plan()\n        from sglang.srt.speculative.base_spec_worker import HiCacheDraftPlan\n\n        target_model_runner = self.target_worker.model_runner\n        target_model_runner.mtp_draft_device_pools = ()\n        target_model_runner.mtp_draft_mamba_pools = ()\n        logger.info("glm53u draft ring: draft KV is not backed up by HiCache (no draft host pool).")\n        return HiCacheDraftPlan()\n\n    def _glm53u_ring_bind(self) -> None:\n        runner = self.draft_model_runner\n        if runner.req_to_token_pool is self.model_runner.req_to_token_pool:\n            raise RuntimeError("glm53u draft ring: the draft must own its req_to_token table.")\n        self._glm53u_ring.bind(\n            table=runner.req_to_token_pool.req_to_token,\n            pool_tokens=runner.token_to_kv_pool.size,\n            device=self.device,\n        )\n        model_window = None\n        if hasattr(self.draft_model, "get_attention_sliding_window_size"):\n            model_window = self.draft_model.get_attention_sliding_window_size()\n        if model_window is None or int(model_window) > self._glm53u_ring.window:\n            logger.warning(\n                "glm53u draft ring: the draft model\'s own attention window is %s but the ring keeps %d "\n                "tokens; a wider or full-attention draft loses context.",\n                model_window,\n                self._glm53u_ring.window,\n            )\n\n    def _glm53u_ring_extend(self, batch, target_hidden, prefix_lens, extend_lens) -> None:\n        # Prefill: write only the tail of each request\'s chunk that a windowed draft can read, into its ring.\n        ring = self._glm53u_ring\n        device = self.device\n        rows_cpu = getattr(batch, "req_pool_indices_cpu", None)\n        rows_list = (\n            rows_cpu.tolist() if rows_cpu is not None else batch.req_pool_indices.tolist()\n        )\n        select, positions, slots, kept, reset = ring.plan_extend(\n            rows=rows_list,\n            prefix_lens=batch.prefix_lens,\n            extend_lens=batch.extend_lens,\n            rids=[req.rid for req in batch.reqs],\n        )\n        ring.note_extend(\n            rows=batch.req_pool_indices.to(torch.int64),\n            prefix_lens=prefix_lens.to(torch.int64),\n            extend_lens=extend_lens.to(torch.int64),\n            kept=async_h2d(kept, dtype=torch.int64, device=device),\n            reset=async_h2d(reset, dtype=torch.bool, device=device),\n        )\n        if positions is None:\n            return\n\n        def to_device(host):\n            pin = device != "cpu" and torch.cuda.is_available()\n            return (host.pin_memory() if pin else host).to(device, non_blocking=pin)\n\n        if select is not None:\n            target_hidden = target_hidden.index_select(0, to_device(select))\n        self._append_target_hidden_to_draft_kv_by_loc(\n            target_hidden=target_hidden,\n            cache_loc=to_device(slots),\n            positions=to_device(positions),\n            extend_lens=async_h2d(kept, dtype=torch.int32, device=device),\n        )\n\n    def init_attention_backends(self):\n        if self._glm53u_ring is not None:\n            self._glm53u_ring_bind()\n        with (\n            draft_pp_context(),\n            draft_tp_context(self.draft_parallel_layout),\n        ):\n            self._draft_worker.init_attention_backends()\n',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-draft-ring (#7)',
                marker='self._glm53u_ring_extend(\n                    batch, logits_output.hidden_states, draft_seq_lens, ctx_lens',
                old='            # The draft KV goes to the slots the target prefill just wrote.\n            self._append_target_hidden_to_draft_kv_by_loc(\n                target_hidden=logits_output.hidden_states,\n                cache_loc=self._draft_write_ids(iteration_ids),\n                positions=positions,\n                extend_lens=ctx_lens,\n            )\n',
                new='            # The draft KV goes to the slots the target prefill just wrote.\n            if self._glm53u_ring is not None:\n                # glm53u engine.py "dflash-draft-ring": the readable tail only, into the request\'s ring.\n                self._glm53u_ring_extend(\n                    batch, logits_output.hidden_states, draft_seq_lens, ctx_lens\n                )\n            else:\n                self._append_target_hidden_to_draft_kv_by_loc(\n                    target_hidden=logits_output.hidden_states,\n                    cache_loc=self._draft_write_ids(iteration_ids),\n                    positions=positions,\n                    extend_lens=ctx_lens,\n                )\n',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-draft-ring (#8)',
                marker='glm53u_ring_block = self._glm53u_ring.ids(',
                old='        seq_lens_cpu = self._draft_seq_lens_cpu_buf[:bs]\n        if self.use_compact_draft_cache:\n',
                new='        seq_lens_cpu = self._draft_seq_lens_cpu_buf[:bs]\n        glm53u_ring_block = None\n        if self._glm53u_ring is not None:\n            # glm53u engine.py "dflash-draft-ring": the draft reads and writes its own per-request ring.\n            glm53u_rows = batch.req_pool_indices.to(torch.int64)\n            draft_prefix_lens, glm53u_start = self._glm53u_ring.compact(glm53u_rows, prefix_lens)\n            self._fill_compact_seq_lens_cpu_bound(\n                batch_seq_lens_cpu=batch.seq_lens_cpu,\n                nxt_kv_lens_cpu=draft_input.nxt_kv_lens_cpu,\n                out=seq_lens_cpu,\n            )\n            self._glm53u_ring.write_table(\n                self.draft_model_runner.req_to_token_pool.req_to_token,\n                glm53u_rows,\n                glm53u_start,\n            )\n            glm53u_ring_block = self._glm53u_ring.ids(\n                glm53u_rows[:, None], positions_2d.to(torch.int64)\n            )\n            draft_seq_lens = draft_prefix_lens\n            draft_seq_lens_sum = int(seq_lens_cpu.sum().item())\n        elif self.use_compact_draft_cache:\n',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-draft-ring (#9)',
                marker='draft_plan.write_virtual = glm53u_ring_ids',
                old='        draft_plan.bind(forward_batch, draft_translator)\n',
                new="        if glm53u_ring_block is not None:\n            # The draft's write window is its ring slots, not the target's. A fresh dict: the target's plan keeps\n            # its own write ids.\n            glm53u_ring_ids = glm53u_ring_block.reshape(-1)\n            draft_plan.write_virtual = glm53u_ring_ids\n            draft_plan.write_physical = glm53u_ring_ids\n            draft_plan._write_ids = {}\n        draft_plan.bind(forward_batch, draft_translator)\n",
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-draft-ring (#10)',
                marker='self._glm53u_ring.note_decode(',
                old='        cache_loc = self._draft_write_ids(iteration_ids)\n        self._append_target_hidden_to_draft_kv_by_loc(\n',
                new='        if glm53u_ring_block is not None:\n            cache_loc = glm53u_ring_block.reshape(-1)\n            self._glm53u_ring.note_decode(\n                glm53u_rows, new_seq_lens, draft_prefix_lens, commit_lens\n            )\n        else:\n            cache_loc = self._draft_write_ids(iteration_ids)\n        self._append_target_hidden_to_draft_kv_by_loc(\n',
            ),
        ),
    ),
    'mm-cpu-image-decode': (
        (
            'srt/multimodal/processors/glm4v.py',
            TextReplacement(
                description='mm-cpu-image-decode (#1)',
                marker='glm53u engine.py "mm-cpu-image-decode"',
                old='class Glm4vImageProcessor(SGLangBaseProcessor):\n    smart_rgb_conversion = True\n    video_preprocessing_device = "cpu"\n',
                new='class Glm4vImageProcessor(SGLangBaseProcessor):\n    smart_rgb_conversion = True\n    video_preprocessing_device = "cpu"\n    # glm53u engine.py "mm-cpu-image-decode": decode JPEGs with PIL on CPU, not nvJPEG on cuda:0 (the scheduler\n    # leaves the tokenizer process ~1-3 GiB; image-processor-backend: pil expects PIL images).\n    gpu_image_decode = False\n',
            ),
        ),
    ),
    'reasoning-clamp': (
        (
            'srt/managers/scheduler_components/output_streamer.py',
            TextReplacement(
                description='reasoning-clamp (#1)',
                marker='min(req.reasoning_tokens, len(output_ids_))',
                old='        self.reasoning_tokens.append(req.reasoning_tokens)\n',
                new='        # Speculative decode accepts a run that can cross max_new_tokens; only\n        # the emitted prefix (output_ids_through_stop) is billed. Cap the\n        # reasoning count at the emitted length so the OpenAI invariant\n        # completion_tokens_details.reasoning_tokens <= completion_tokens holds.\n        self.reasoning_tokens.append(\n            req.reasoning_tokens\n            if req.beam_group is not None\n            else min(req.reasoning_tokens, len(output_ids_))\n        )\n',
            ),
        ),
    ),
    'hrrn-prefill-reserve': (
        (
            'srt/managers/schedule_policy.py',
            TextReplacement(
                description='hrrn-prefill-reserve (#1)',
                marker='glm53 engine.py "hrrn-prefill-reserve": HRRN reserves',
                old='            self.policy != CacheAwarePolicy.SHORTEST_PREFILL_FIRST\n            or budget < 2 * page_size\n',
                new='            # glm53 engine.py "hrrn-prefill-reserve": HRRN reserves budget for shorter waiters too.\n            self.policy\n            not in (CacheAwarePolicy.SHORTEST_PREFILL_FIRST, CacheAwarePolicy.HRRN)\n            or budget < 2 * page_size\n',
            ),
        ),
        (
            'srt/managers/schedule_policy.py',
            TextReplacement(
                description='hrrn-prefill-reserve (#2)',
                marker='get_schedule().schedule_policy in ("shortest-prefill-first", "hrrn")',
                old='                and get_schedule().schedule_policy == "shortest-prefill-first"\n',
                new='                # glm53 engine.py "hrrn-prefill-reserve": also under HRRN, which reserves chunk budget.\n                and get_schedule().schedule_policy in ("shortest-prefill-first", "hrrn")\n',
            ),
        ),
        (
            'srt/managers/schedule_policy.py',
            TextReplacement(
                description='hrrn-prefill-reserve (#3)',
                marker='return (-ratio_delta, uncached, rid)',
                old='            return (-ratio_delta, rid)\n',
                new='            # glm53 engine.py "hrrn-prefill-reserve": equal ratio -> shortest uncached work first.\n            return (-ratio_delta, uncached, rid)\n',
            ),
        ),
    ),
    'retracted-keep-stream': (
        (
            'srt/managers/scheduler.py',
            TextReplacement(
                description='retracted-keep-stream (#1)',
                marker='glm53u engine.py "retracted-keep-stream": a retracted request already streams',
                old='        if self.disaggregation_mode == DisaggregationMode.NULL:\n            if self._abort_on_queued_limit(req):\n',
                new='        if self.disaggregation_mode == DisaggregationMode.NULL:\n            # glm53u engine.py "retracted-keep-stream": a retracted request already streams; never abort it here.\n            if not is_retracted and self._abort_on_queued_limit(req):\n',
            ),
        ),
        (
            'srt/managers/scheduler.py',
            TextReplacement(
                description='retracted-keep-stream (#2)',
                marker='glm53u engine.py "retracted-keep-stream": the waiting timeout is for requests that have not started.',
                old='            for req in self.waiting_queue:\n                entry_time = req.time_stats.wait_queue_entry_time\n                if 0 < entry_time < deadline:\n',
                new='            for req in self.waiting_queue:\n                entry_time = req.time_stats.wait_queue_entry_time\n                # glm53u engine.py "retracted-keep-stream": the waiting timeout is for requests that have not started.\n                if 0 < entry_time < deadline and not req.retraction_count:\n',
            ),
        ),
    ),
    'json-schema-best-effort': (
        (
            'srt/constrained/xgrammar_backend.py',
            TextReplacement(
                description='json-schema-best-effort (#1)',
                marker='def _glm53_best_effort_schema(schema, key_string):',
                old='from sglang.srt.constrained.json_schema_validation import (\n    UnsupportedJSONSchemaFeature,\n    validate_xgrammar_json_schema,\n)\n',
                new='from sglang.srt.constrained.json_schema_validation import (\n    UnsupportedJSONSchemaFeature,\n    validate_xgrammar_json_schema,\n)\nfrom sglang.srt.constrained.json_schema_validation import (\n    _XGRAMMAR_STRING_FORMATS,\n    _XGRAMMAR_UNSUPPORTED_KEYWORDS,\n    _can_describe_string,\n    _iter_subschemas,\n)\n\n\ndef _glm53_best_effort_schema(schema, key_string):\n    """glm53 engine.py "json-schema-best-effort": the schema XGrammar can enforce. Unchanged key_string when it\n    validates; else drop the unenforceable keywords (pattern > format > length) and return the new JSON."""\n    try:\n        validate_xgrammar_json_schema(schema)\n        return key_string\n    except UnsupportedJSONSchemaFeature as e:\n        reason = str(e)\n    dropped = []\n    for sub, pointer in list(_iter_subschemas(schema)):\n        for key in sorted(_XGRAMMAR_UNSUPPORTED_KEYWORDS.intersection(sub)):\n            sub.pop(key)\n            dropped.append(f"{pointer}/{key}")\n        if not _can_describe_string(sub):\n            continue\n        fmt = sub.get("format")\n        if "format" in sub and (\n            "pattern" in sub or not isinstance(fmt, str) or fmt not in _XGRAMMAR_STRING_FORMATS\n        ):\n            sub.pop("format")\n            dropped.append(f"{pointer}/format")\n        if "pattern" in sub or "format" in sub:\n            for key in ("minLength", "maxLength"):\n                if key in sub:\n                    sub.pop(key)\n                    dropped.append(f"{pointer}/{key}")\n    logger.warning("json_schema best effort (%s); dropped %s", reason, ", ".join(dropped) or "nothing")\n    return json.dumps(schema)\n',
            ),
        ),
        (
            'srt/constrained/xgrammar_backend.py',
            TextReplacement(
                description='json-schema-best-effort (#2)',
                marker='schema=_glm53_best_effort_schema(schema, key_string),',
                old='                validate_xgrammar_json_schema(schema)\n                ctx = self.grammar_compiler.compile_json_schema(\n                    schema=key_string,\n',
                new='                # glm53 engine.py "json-schema-best-effort": enforce what XGrammar can, no 400 for the rest.\n                ctx = self.grammar_compiler.compile_json_schema(\n                    schema=_glm53_best_effort_schema(schema, key_string),\n',
            ),
        ),
    ),
    'kda-nvrtc-hooks': (
        (
            'kernels/ops/attention/linear/kda_replayssm_spec_decode.py',
            TextReplacement(
                description='kda-nvrtc-hook (kda_replayssm_spec_decode.py)',
                marker='# [kda-kar] NVRTC fold (kar kda_fold c0006), in place; False = not handled, the Triton kernel below runs.\n    from sglang.kernels.ops.attention.linear.kda_fold_nvrtc import fold_all_layers\n\n    if fold_all_layers(\n        checkpoint_state,\n        rawv_cache,\n        rawk_cache,\n        gk_cache,\n        beta_cache,\n        ssm_state_indices,\n        accept_lens,\n        max_cache_len,\n        num_k_heads,\n        mamba_track_indices,\n        mamba_steps_to_track,\n        use_qk_l2norm_in_kernel,\n        null_block_id,\n    ):\n        return',
                old='    num_layers, num_slots, HV, V, K = checkpoint_state.shape\n',
                new='    # [kda-kar] NVRTC fold (kar kda_fold c0006), in place; False = not handled, the Triton kernel below runs.\n    from sglang.kernels.ops.attention.linear.kda_fold_nvrtc import fold_all_layers\n\n    if fold_all_layers(\n        checkpoint_state,\n        rawv_cache,\n        rawk_cache,\n        gk_cache,\n        beta_cache,\n        ssm_state_indices,\n        accept_lens,\n        max_cache_len,\n        num_k_heads,\n        mamba_track_indices,\n        mamba_steps_to_track,\n        use_qk_l2norm_in_kernel,\n        null_block_id,\n    ):\n        return\n    num_layers, num_slots, HV, V, K = checkpoint_state.shape\n',
            ),
        ),
        (
            'kernels/ops/attention/kda_decode_mtp.py',
            TextReplacement(
                description='kda-nvrtc-hook (kda_decode_mtp.py)',
                marker='# [kda-kar] NVRTC verify (kar kda_verify c0007) for ring mode without the fused output norm; None = not\n    # handled, the CuTe kernel below runs.\n    if cache_ring and not apply_onorm:\n        from sglang.kernels.ops.attention.kda_verify_nvrtc import try_verify\n\n        kar_out = try_verify(\n            x_q=x_q,\n            x_k=x_k,\n            x_v=x_v,\n            w_q=w_q,\n            w_k=w_k,\n            w_v=w_v,\n            cs_q=cs_q,\n            cs_k=cs_k,\n            cs_v=cs_v,\n            g=g,\n            beta=beta,\n            A_log=A_log,\n            dt_bias=dt_bias,\n            recurrent_state=recurrent_state,\n            intermediate_state_indices=intermediate_state_indices,\n            intermediate_conv_q=intermediate_conv_q,\n            intermediate_conv_k=intermediate_conv_k,\n            intermediate_conv_v=intermediate_conv_v,\n            ssm_state_indices=ssm_state_indices,\n            cu_seqlens=cu_seqlens,\n            lower_bound=lower_bound,\n            scale=scale,\n            replayssm_rawv=replayssm_rawv,\n            replayssm_rawk=replayssm_rawk,\n            replayssm_g=replayssm_g,\n            replayssm_beta=replayssm_beta,\n        )\n        if kar_out is not None:\n            return kar_out',
                old='    block_threads = _block_threads(H=H, N=N)\n    out = torch.empty_like(x_v)\n',
                new='    # [kda-kar] NVRTC verify (kar kda_verify c0007) for ring mode without the fused output norm; None = not\n    # handled, the CuTe kernel below runs.\n    if cache_ring and not apply_onorm:\n        from sglang.kernels.ops.attention.kda_verify_nvrtc import try_verify\n\n        kar_out = try_verify(\n            x_q=x_q,\n            x_k=x_k,\n            x_v=x_v,\n            w_q=w_q,\n            w_k=w_k,\n            w_v=w_v,\n            cs_q=cs_q,\n            cs_k=cs_k,\n            cs_v=cs_v,\n            g=g,\n            beta=beta,\n            A_log=A_log,\n            dt_bias=dt_bias,\n            recurrent_state=recurrent_state,\n            intermediate_state_indices=intermediate_state_indices,\n            intermediate_conv_q=intermediate_conv_q,\n            intermediate_conv_k=intermediate_conv_k,\n            intermediate_conv_v=intermediate_conv_v,\n            ssm_state_indices=ssm_state_indices,\n            cu_seqlens=cu_seqlens,\n            lower_bound=lower_bound,\n            scale=scale,\n            replayssm_rawv=replayssm_rawv,\n            replayssm_rawk=replayssm_rawk,\n            replayssm_g=replayssm_g,\n            replayssm_beta=replayssm_beta,\n        )\n        if kar_out is not None:\n            return kar_out\n    block_threads = _block_threads(H=H, N=N)\n    out = torch.empty_like(x_v)\n',
            ),
        ),
    ),
    'kda-proj-fuse': (
        (
            'srt/models/glm5_next.py',
            TextReplacement(
                description='kda-proj-fuse (#1)',
                marker='            "compressed_tensors",  # glm53fu hotfix "kda-proj-fuse": fuse unquantized KDA projections',
                old='        if quant_config.get_name() not in {\n            "fp8",\n            "mxfp8",\n            "modelopt_fp8",\n            "modelopt_fp4",\n            "modelopt_mixed",\n            "quark",\n        }:\n            return False\n',
                new='        if quant_config.get_name() not in {\n            "fp8",\n            "mxfp8",\n            "modelopt_fp8",\n            "modelopt_fp4",\n            "modelopt_mixed",\n            "quark",\n            "compressed_tensors",  # glm53fu hotfix "kda-proj-fuse": fuse unquantized KDA projections\n        }:\n            return False\n',
            ),
        ),
        (
            'srt/models/glm5_next.py',
            TextReplacement(
                description='kda-proj-fuse (#2)',
                marker='# ---- glm53fu hotfix "kda-proj-fuse" ----',
                old='        self.do_fuse_qkvbfg = self._can_fuse_proj(\n            quant_config, prefix, "fused_qkvbfg_a_proj", "fused_fg_b_proj"\n        )\n        self.fuse_bfg = not self.do_fuse_qkvbfg and self._can_fuse_proj(\n            quant_config, prefix, "fused_bfg_a_proj", "fused_fg_b_proj"\n        )\n',
                new='        self.do_fuse_qkvbfg = self._can_fuse_proj(\n            quant_config, prefix, "fused_qkvbfg_a_proj", "fused_fg_b_proj"\n        )\n        self.fuse_bfg = not self.do_fuse_qkvbfg and self._can_fuse_proj(\n            quant_config, prefix, "fused_bfg_a_proj", "fused_fg_b_proj"\n        )\n        # ---- glm53fu hotfix "kda-proj-fuse" ----\n        if not getattr(Glm5NextLinearAttention, "_glm53fu_logged_proj_fuse", False):\n            Glm5NextLinearAttention._glm53fu_logged_proj_fuse = True\n            log_info_on_rank0(\n                logger,\n                f"glm53fu kda-proj-fuse: do_fuse_qkvbfg={self.do_fuse_qkvbfg}, "\n                f"fuse_bfg={self.fuse_bfg}, "\n                f"quant={quant_config.get_name() if quant_config is not None else None}",\n            )\n',
            ),
        ),
    ),
    'slot0-skip': (
        (
            'kernels/ops/kvcache/mla_buffer.py',
            TextReplacement(
                description='slot0-skip (#1)',
                marker='def set_mla_kv_buffer_kernel_norope(\n    kv_buffer_ptr,\n    cache_k_nope_ptr,\n    loc_ptr,\n    reserved_skip_index,\n    buffer_stride: tl.constexpr,\n',
                old='def set_mla_kv_buffer_kernel_norope(\n    kv_buffer_ptr,\n    cache_k_nope_ptr,\n    loc_ptr,\n    buffer_stride: tl.constexpr,\n',
                new='def set_mla_kv_buffer_kernel_norope(\n    kv_buffer_ptr,\n    cache_k_nope_ptr,\n    loc_ptr,\n    reserved_skip_index,\n    buffer_stride: tl.constexpr,\n',
            ),
        ),
        (
            'kernels/ops/kvcache/mla_buffer.py',
            TextReplacement(
                description='slot0-skip (#2)',
                marker='# ---- glm53fu hotfix "slot0-skip" (SGLang #47013) ----',
                old='    loc = tl.load(loc_ptr + pid_loc).to(tl.int64)\n    dst_ptr = kv_buffer_ptr + loc * buffer_stride + offs\n\n    src = tl.load(\n        cache_k_nope_ptr + pid_loc * nope_stride + offs,\n        mask=mask,\n    )\n    tl.store(dst_ptr, src, mask=mask)\n',
                new='    loc = tl.load(loc_ptr + pid_loc).to(tl.int64)\n    # ---- glm53fu hotfix "slot0-skip" (SGLang #47013) ----\n    # Slot 0 is reserved: CUDA-graph padding rows and the rejected draft rows of a speculative verify\n    # (set_mla_kv_buffer_prefix_valid) are aimed at it, with undefined or NaN inputs. Skip it like the RoPE writers.\n    is_valid = loc != reserved_skip_index\n    safe_loc = tl.where(is_valid, loc, 0)\n    dst_ptr = kv_buffer_ptr + safe_loc * buffer_stride + offs\n\n    src = tl.load(\n        cache_k_nope_ptr + pid_loc * nope_stride + offs,\n        mask=mask,\n    )\n    tl.store(dst_ptr, src, mask=mask & is_valid)\n',
            ),
        ),
        (
            'kernels/ops/kvcache/mla_buffer.py',
            TextReplacement(
                description='slot0-skip (#3)',
                marker='    is_valid = loc != reserved_skip_index  # glm53fu hotfix "slot0-skip": zero RoPE skips it too',
                old='    loc = loc.to(torch.int64)\n    if has_rope:\n        is_valid = loc != reserved_skip_index\n    else:\n        # set_mla_kv_buffer_kernel_norope takes no skip index and writes every\n        # loc; keep the two paths bit-identical rather than fixing it here.\n        is_valid = torch.ones_like(loc, dtype=torch.bool)\n',
                new='    loc = loc.to(torch.int64)\n    is_valid = loc != reserved_skip_index  # glm53fu hotfix "slot0-skip": zero RoPE skips it too\n',
            ),
        ),
        (
            'kernels/ops/kvcache/mla_buffer.py',
            TextReplacement(
                description='slot0-skip (#4)',
                marker='        set_mla_kv_buffer_kernel_norope[grid](\n            kv_buffer,\n            cache_k_nope,\n            loc,\n            reserved_skip_index,\n            kv_buffer.stride(0),\n',
                old='        set_mla_kv_buffer_kernel_norope[grid](\n            kv_buffer,\n            cache_k_nope,\n            loc,\n            kv_buffer.stride(0),\n',
                new='        set_mla_kv_buffer_kernel_norope[grid](\n            kv_buffer,\n            cache_k_nope,\n            loc,\n            reserved_skip_index,\n            kv_buffer.stride(0),\n',
            ),
        ),
    ),
    'pr48117': (
        (
            'srt/speculative/spec_utils.py',
            TextReplacement(
                description='pr48117 (#1)',
                marker='prune this branch rather than raising to -- and',
                old='        if is_accepted:\n            if curr != 0:\n                # Accept the current token\n                grammar.accept_token(int(draft_tokens[curr]))\n            if not grammar.is_terminated():\n                # Generate the bitmask for the current token\n                grammar.fill_vocab_mask(allocate_token_bitmask, curr)\n                if retrieve_next_token[curr] != -1:\n                    # Visit the child node\n                    dfs(\n                        int(retrieve_next_token[curr]),\n                        retrieve_next_token,\n                        retrieve_next_sibling,\n                        curr,\n                    )\n\n            if curr != 0:\n                # Rollback the current token\n                grammar.rollback(1)\n',
                new="        if is_accepted:\n            if curr != 0:\n                # Accept the current token\n                try:\n                    grammar.accept_token(int(draft_tokens[curr]))\n                except ValueError:\n                    # The matcher can reject a draft token that passed the parent\n                    # mask row (mask/matcher desync, e.g. a disagg retracted-request\n                    # double-accept). Clear it in the parent row so verify won't\n                    # accept it, and prune this branch rather than raising to -- and\n                    # killing -- the scheduler. The accept failed, so the grammar is\n                    # still at the parent state; no rollback is owed for this node.\n                    parent_bitmask[int(current_token) // 32] &= ~(\n                        1 << (int(current_token) % 32)\n                    )\n                    is_accepted = False\n            if is_accepted:\n                if not grammar.is_terminated():\n                    # Generate the bitmask for the current token\n                    grammar.fill_vocab_mask(allocate_token_bitmask, curr)\n                    if retrieve_next_token[curr] != -1:\n                        # Visit the child node\n                        dfs(\n                            int(retrieve_next_token[curr]),\n                            retrieve_next_token,\n                            retrieve_next_sibling,\n                            curr,\n                        )\n\n                if curr != 0:\n                    # Rollback the current token\n                    grammar.rollback(1)\n",
            ),
        ),
    ),
    'dflash-bonus': (
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-bonus (#1)',
                marker='# ---- glm53fu hotfix "dflash-bonus" begin ----',
                old='    return out_tokens, accept_len.to(torch.int32) + 1\n\n\ndef _resolve_dflash_embedding_module(',
                new='    return out_tokens, accept_len.to(torch.int32) + 1\n\n\n# ---- glm53fu hotfix "dflash-bonus" begin ----\nclass _BonusRepair:\n    """Never commit a bonus token the target distribution rules out.\n\n    The rejection samplers (chain_speculative_sampling_triton, and the target-only\n    tree sampler) start their final CDF walk at VOCAB_SIZE - 1 and keep it when no\n    cumulative sum passes coin * norm_sum: an all-zero residual, a NaN row, or float\n    rounding with the coin near 1 (pass 1 sums each block as a tree, pass 2 as a\n    scan), which bites when the mass sits in the last block, where GLM\'s special\n    tokens are. On GLM-5 that id (154879) is vocabulary padding: a request under a\n    grammar (every request with tools) is aborted with "Tokens not accepted:\n    154879", and one without streams an empty token. The same rounding past the\n    last non-zero block lands on a zero-probability token, whose masked logit is\n    -inf. Such a bonus is replaced by the argmax of its (grammar-masked) target row:\n    a token the grammar allows.\n\n    A NaN target row has no distribution to take a token from, and the request\'s\n    later rows stay NaN. Its bonus is set to VOCAB_SIZE - 1 whatever the sampler\n    returned, and the result processor ("nan-abort" hotfix) ends that request with\n    an error. Counted on the device, logged every LOG_EVERY steps.\n    """\n\n    LOG_EVERY = 4000  # verify steps between reads of the counters (one host sync)\n\n    def __init__(self):\n        self.counts = None  # int64: steps with a repair, rows repaired, NaN target rows\n        self.calls = 0\n        self.logged = [0, 0, 0]\n\n    def __call__(self, bonus, accept_len, next_token_logits, block):\n        bs = int(bonus.shape[0])\n        vocab = int(next_token_logits.shape[-1])\n        bonus = bonus.to(torch.int64)\n        # The bonus of request b is sampled from target row b * block + accept_len[b].\n        rows = torch.arange(bs, dtype=torch.int64, device=bonus.device) * int(block)\n        rows += accept_len.to(torch.int64)\n        logits = next_token_logits.index_select(0, rows)\n        picked = logits.gather(1, bonus.clamp(0, vocab - 1).view(bs, 1)).view(bs)\n        nan_rows = torch.isnan(logits).any(dim=1)\n        bad = (bonus < 0) | (bonus >= vocab - 1) | ~torch.isfinite(picked)\n        fix = bad & ~nan_rows\n        repaired = torch.where(fix, logits.argmax(dim=1), bonus)\n        # The NaN sentinel: the result processor aborts the request on it.\n        repaired = repaired.masked_fill(nan_rows, vocab - 1)\n        if self.counts is None:\n            self.counts = torch.zeros(3, dtype=torch.int64, device=bonus.device)\n        self.counts += torch.stack((fix.any().long(), fix.sum(), nan_rows.sum()))\n        self.calls += 1\n        if self.calls % self.LOG_EVERY == 0:\n            self.log()\n        return repaired\n\n    def log(self):\n        totals = self.counts.tolist() if self.counts is not None else [0, 0, 0]\n        if totals != self.logged:\n            logger.warning(\n                "glm53fu dflash-bonus: %d verify steps had a bonus token outside the "\n                "target distribution (%d rows, replaced by the target argmax); %d bonus "\n                "rows had NaN target logits (set to VOCAB_SIZE - 1, request aborted) "\n                "(totals since start)",\n                *totals,\n            )\n            self.logged = totals\n\n\n_bonus_repair = _BonusRepair()\n# ---- glm53fu hotfix "dflash-bonus" end ----\n\n\ndef _resolve_dflash_embedding_module(',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-bonus (#2)',
                marker=(
                    '            # glm53fu hotfix "dflash-bonus": repair a padding/masked bonus, mark NaN rows.\n            bonus = _bonus_repair(\n                bonus, accept_len, next_token_logits, int(candidates.shape[1])\n            )\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)\n',
                    '_bmeta = self._glm53_last_bonus_meta',
                ),
                old='            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)\n',
                new='            # glm53fu hotfix "dflash-bonus": repair a padding/masked bonus, mark NaN rows.\n            bonus = _bonus_repair(\n                bonus, accept_len, next_token_logits, int(candidates.shape[1])\n            )\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)\n',
            ),
        ),
        (
            'srt/speculative/dflash_worker_v2.py',
            TextReplacement(
                description='dflash-bonus (#3)',
                marker='            # glm53fu hotfix "dflash-bonus": repair a padding/masked bonus, mark NaN rows.\n            bonus = _bonus_repair(\n                bonus, accept_len, next_token_logits, int(candidates.shape[1])\n            )\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accept_len)\n',
                old='            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accept_len)\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)\n',
                new='            # glm53fu hotfix "dflash-bonus": repair a padding/masked bonus, mark NaN rows.\n            bonus = _bonus_repair(\n                bonus, accept_len, next_token_logits, int(candidates.shape[1])\n            )\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, accept_len)\n            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_SAMPLE, bonus)\n',
            ),
        ),
    ),
    'nan-abort': (
        (
            'srt/managers/scheduler_components/batch_result_processor.py',
            TextReplacement(
                description='nan-abort (#1)',
                marker='# ---- glm53fu hotfix "nan-abort" begin ----',
                old='    return stride\n\n\n@dataclass(kw_only=True, slots=True, frozen=True)\nclass SchedulerBatchResultProcessor:\n',
                new='    return stride\n\n\n# ---- glm53fu hotfix "nan-abort" begin ----\ndef _glm53fu_nan_abort(req, run, accept_tokens, sentinel):\n    """End a request whose target logits went NaN; return the run to commit.\n\n    dflash_worker_v2\'s "dflash-bonus" hotfix sets the bonus token to VOCAB_SIZE - 1\n    (154879, vocabulary padding on GLM-5) when its target row is NaN. The request\n    would produce nothing but junk from there, so it is finished now with an error\n    the client sees, as a grammar failure finishes one. ``run`` is the verified run\n    (drafts + bonus); ``accept_tokens`` is what would be committed (``run``, or the\n    grammar-retained prefix of it). The sentinel and anything after it is dropped,\n    and the request is not inserted into the prefix cache.\n    """\n    if sentinel not in run:\n        return accept_tokens\n    if req.grammar is not None and req.grammar.is_terminated():\n        return accept_tokens  # the grammar finished the request before the sentinel\n    cut = run.index(sentinel)\n    logger.error(\n        "glm53fu nan-abort: req %s aborted, NaN target logits "\n        "(prompt %d tokens, %d output tokens)",\n        req.rid,\n        len(req.origin_input_ids),\n        len(req.output_ids) + cut,\n    )\n    req.to_finish = FINISH_ABORT(\n        "The model produced NaN logits for this request; generation was stopped.",\n        HTTPStatus.INTERNAL_SERVER_ERROR,\n        "InternalServerError",\n    )\n    # Its last KV / KDA state may hold NaN: keep it out of the prefix cache, so a\n    # retry of the same prompt starts clean.\n    req.skip_radix_cache_insert = True\n    return accept_tokens[:cut]\n# ---- glm53fu hotfix "nan-abort" end ----\n\n\n@dataclass(kw_only=True, slots=True, frozen=True)\nclass SchedulerBatchResultProcessor:\n',
            ),
        ),
        (
            'srt/managers/scheduler_components/batch_result_processor.py',
            TextReplacement(
                description='nan-abort (#2)',
                marker='                # glm53fu hotfix "nan-abort": a NaN target row ends the request. The',
                old='                if req.grammar is not None:\n                    # FSM already advanced + truncated by advance_grammar_fsm; reuse\n                    # the retained (grammar-legal) run instead of advancing again.\n                    accept_tokens = result.grammar_retained_tokens[i]\n\n                # Commit the full accepted run (drafts + bonus).\n',
                new='                if req.grammar is not None:\n                    # FSM already advanced + truncated by advance_grammar_fsm; reuse\n                    # the retained (grammar-legal) run instead of advancing again.\n                    accept_tokens = result.grammar_retained_tokens[i]\n\n                # glm53fu hotfix "nan-abort": a NaN target row ends the request. The\n                # cut run is recorded as retained, like a grammar truncation, so the\n                # mamba bookkeeping sees what was really committed.\n                kept = _glm53fu_nan_abort(\n                    req,\n                    next_token_ids[i * stride : i * stride + accept_lens[i]],\n                    accept_tokens,\n                    self.model_config.vocab_size - 1,\n                )\n                if kept is not accept_tokens:\n                    accept_tokens = kept\n                    if result.grammar_retained_tokens is None:\n                        result.grammar_retained_tokens = [None] * len(batch.reqs)\n                    result.grammar_retained_tokens[i] = accept_tokens\n\n                # Commit the full accepted run (drafts + bonus).\n',
            ),
        ),
    ),
    'sampler-tp1-sync': (
        (
            'srt/layers/sampler.py',
            TextReplacement(
                description='sampler-tp1-sync (#1)',
                marker='# ---- glm53fu hotfix "sampler-tp1-sync" ----',
                old='    def _sync_token_ids_across_tp(\n        self, batch_next_token_ids: torch.Tensor, sampling_info: SamplingBatchInfo\n    ):\n        if SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars:\n            # For performance reasons, SGLang does not sync the final token IDs across TP ranks by default.\n',
                new='    def _sync_token_ids_across_tp(\n        self, batch_next_token_ids: torch.Tensor, sampling_info: SamplingBatchInfo\n    ):\n        # ---- glm53fu hotfix "sampler-tp1-sync" ----\n        # Match line 595: skip the no-op 1-rank NCCL all_reduce at tp_size=1 so the first grammar/tool request does\n        # not lazy-initialize a 512 MiB NCCL communicator (cudaCalloc) outside PyTorch\'s caching allocator.\n        if (\n            (SYNC_TOKEN_IDS_ACROSS_TP or sampling_info.grammars)\n            and dist.is_initialized()\n            and self.tp_sync_group is not None\n            and dist.get_world_size(self.tp_sync_group) > 1\n        ):\n            # For performance reasons, SGLang does not sync the final token IDs across TP ranks by default.\n',
            ),
        ),
    ),
}
