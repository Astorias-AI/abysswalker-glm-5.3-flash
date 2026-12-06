"""Drafter-only per-channel FP8 (`float8_e4m3fn`) shadow `lm_head` for GLM-5.3-Flash DFlash2.

Extracted verbatim from the B300 SXM6 AC (`sm_103`) verified implementation (`cos=0.99932` vs BF16,
`605.6 MiB` vs `1.27 GB` BF16 for `[154880, 4096]`).

Contract:
- Strictly READ-ONLY on target `lm_head.weight`; NEVER mutates target parameters.
- Used exclusively for DFlash2 draft candidate proposals — NEVER for target verification logits.
- Probes `torch._scaled_mm` / `sgl_kernel.fp8_scaled_mm` once at init (CUDA-graph capture safe).
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

FP8_E4M3_MAX: float = 448.0
FP8_SCALE_MIN: float = 1e-12
_MAX_SINGLE_PASS_DIM: int = 16384

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    import sgl_kernel

    _HAS_SGL_KERNEL_FP8 = hasattr(sgl_kernel, "fp8_scaled_mm")
except Exception:  # pragma: no cover
    sgl_kernel = None
    _HAS_SGL_KERNEL_FP8 = False


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _choose_num_warps(block_size: int) -> int:
    if block_size <= 256:
        return 4
    if block_size <= 2048:
        return 8
    return 16


if _HAS_TRITON:

    @triton.jit
    def _fused_per_token_fp8_quant_kernel(
        x_ptr,
        out_fp8_ptr,
        scale_ptr,
        stride_xb,
        stride_ob,
        B_real,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        FP8_MAX: tl.constexpr,
        SCALE_MIN: tl.constexpr,
    ):
        b = tl.program_id(0)
        b64 = b.to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        if b < B_real:
            xf = tl.load(
                x_ptr + b64 * stride_xb + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            amax = tl.max(tl.abs(xf), axis=0)
            scale = tl.minimum(tl.maximum(amax / FP8_MAX, SCALE_MIN), 1e30)
            q = tl.maximum(tl.minimum(xf / scale, FP8_MAX), -FP8_MAX)
            tl.store(
                out_fp8_ptr + b64 * stride_ob + offs_d,
                q.to(out_fp8_ptr.dtype.element_ty),
                mask=mask_d,
            )
            tl.store(scale_ptr + b64, scale)
        else:
            zeros = tl.zeros([BLOCK_D], dtype=tl.float32)
            tl.store(
                out_fp8_ptr + b64 * stride_ob + offs_d,
                zeros.to(out_fp8_ptr.dtype.element_ty),
                mask=mask_d,
            )
            tl.store(scale_ptr + b64, tl.full([], 1.0, dtype=tl.float32))


def fused_per_token_fp8_quant(
    x: torch.Tensor,
    *,
    pad_to_multiple: int = 1,
    use_triton: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token symmetric FP8 (`float8_e4m3fn`) quantization with optional M-padding."""
    if x.ndim != 2:
        raise ValueError(f"Expected 2D x, got {tuple(x.shape)}")
    bsz, d_model = int(x.shape[0]), int(x.shape[1])
    if pad_to_multiple < 1:
        raise ValueError(f"pad_to_multiple must be >= 1, got {pad_to_multiple}")
    b_pad = 0 if bsz == 0 else ((bsz + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple

    if bsz == 0:
        return (
            torch.empty((0, d_model), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0, 1), dtype=torch.float32, device=x.device),
        )

    can_triton = (
        use_triton
        and _HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and x.stride(-1) == 1
        and 1 <= d_model <= _MAX_SINGLE_PASS_DIM
    )
    if can_triton:
        dst_q = torch.empty((b_pad, d_model), dtype=torch.float8_e4m3fn, device=x.device)
        dst_s = torch.empty((b_pad, 1), dtype=torch.float32, device=x.device)
        block_d = _next_pow2(d_model)
        _fused_per_token_fp8_quant_kernel[(b_pad,)](
            x,
            dst_q,
            dst_s.view(-1),
            x.stride(0),
            dst_q.stride(0),
            bsz,
            D=d_model,
            BLOCK_D=block_d,
            FP8_MAX=FP8_E4M3_MAX,
            SCALE_MIN=FP8_SCALE_MIN,
            num_warps=_choose_num_warps(block_d),
        )
        return dst_q, dst_s

    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / FP8_E4M3_MAX).clamp(min=FP8_SCALE_MIN)
    q = (xf / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    if b_pad > bsz:
        q_full = torch.zeros((b_pad, d_model), dtype=torch.float8_e4m3fn, device=x.device)
        q_full[:bsz].copy_(q)
        s_full = torch.ones((b_pad, 1), dtype=torch.float32, device=x.device)
        s_full[:bsz].copy_(scale)
        q, scale = q_full, s_full
    return q.contiguous(), scale.contiguous()


def quantize_weight_per_channel_fp8(
    weight: torch.Tensor,
    *,
    pad_n_to_multiple: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Chunked per-output-channel FP8 quantization (`[V, D]` -> `[V_pad, D]` + `[1, V_pad]` scales)."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [V, D], got {tuple(weight.shape)}")
    vocab_size, d_model = int(weight.shape[0]), int(weight.shape[1])
    v_pad = (
        ((vocab_size + pad_n_to_multiple - 1) // pad_n_to_multiple) * pad_n_to_multiple
        if pad_n_to_multiple > 1 and vocab_size > 0
        else vocab_size
    )
    with torch.no_grad():
        weight_fp8 = torch.zeros((v_pad, d_model), dtype=torch.float8_e4m3fn, device=weight.device)
        weight_scale = torch.ones((1, v_pad), dtype=torch.float32, device=weight.device)
        chunk_rows = 16384
        for start in range(0, vocab_size, chunk_rows):
            end = min(start + chunk_rows, vocab_size)
            wf = weight[start:end].detach().float()
            amax = wf.abs().amax(dim=-1)
            scale = (amax / FP8_E4M3_MAX).clamp(min=FP8_SCALE_MIN)
            q = (wf / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            weight_fp8[start:end].copy_(q)
            weight_scale[0, start:end].copy_(scale)
    return weight_fp8.contiguous(), weight_scale.contiguous(), vocab_size


class DraftFP8LMHead(nn.Module):
    """Drafter-only per-channel FP8 shadow projection (`torch._scaled_mm` / `sgl_kernel`)."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        num_org_elements: Optional[int] = None,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D lm_head weight, got {tuple(weight.shape)}")
        w_src = weight.detach()[: int(num_org_elements)] if num_org_elements is not None else weight.detach()
        self.vocab_size = int(w_src.shape[0])
        self.hidden_size = int(w_src.shape[1])
        self.requested_backend = backend

        w_fp8, w_scale, orig_v = quantize_weight_per_channel_fp8(w_src, pad_n_to_multiple=16)
        assert orig_v == self.vocab_size
        self.padded_vocab_size = int(w_fp8.shape[0])

        self.register_buffer("weight_fp8", w_fp8, persistent=False)
        self.register_buffer("weight_scale", w_scale, persistent=False)
        self._weight_fp8_t = self.weight_fp8.t()

        self.active_backend: str = "dequant"
        self.pad_m_to_multiple: int = 1
        self._probed_device: Optional[torch.device] = None
        self._probe_backend()

    def _apply(self, fn):  # type: ignore[override]
        # Preserve FP8 weight / FP32 scale dtypes even if parent calls .bfloat16()/.half();
        # only follow device migrations.
        probe = torch.empty(0, device=self.weight_fp8.device, dtype=torch.bfloat16)
        target_device = fn(probe).device
        if target_device != self.weight_fp8.device:
            self.weight_fp8 = self.weight_fp8.to(device=target_device)
            self.weight_scale = self.weight_scale.to(device=target_device)
        self._weight_fp8_t = self.weight_fp8.t()
        if self._probed_device != self.weight_fp8.device:
            self._probe_backend()
        return self

    @classmethod
    def from_lm_head(cls, lm_head: nn.Module, *, backend: str = "auto") -> "DraftFP8LMHead":
        weight = getattr(lm_head, "weight", None)
        if weight is None or not isinstance(weight, torch.Tensor):
            raise ValueError("lm_head module does not expose a dense `.weight` tensor.")
        if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"DraftFP8LMHead requires dense FP16/BF16/FP32 lm_head weight, got {weight.dtype}."
            )
        quant_method = getattr(lm_head, "quant_method", None)
        if quant_method is not None and type(quant_method).__name__ not in (
            "UnquantizedLinearMethod",
            "UnquantizedEmbeddingMethod",
        ):
            raise ValueError(
                f"DraftFP8LMHead does not support quantized lm_head ({type(quant_method).__name__})."
            )
        shard = getattr(lm_head, "shard_indices", None)
        if shard is not None and int(getattr(shard, "num_added_elements", 0)) != 0:
            raise ValueError("DraftFP8LMHead does not support added vocabulary elements.")
        org_vocab = getattr(lm_head, "org_vocab_size", None)
        if org_vocab is not None and int(org_vocab) > 0:
            num_org: Optional[int] = min(int(org_vocab), int(weight.shape[0]))
        elif shard is not None:
            num_org = min(int(shard.num_org_elements), int(weight.shape[0]))
        else:
            num_org = None
        return cls(weight, num_org_elements=num_org, backend=backend)

    @property
    def shadow_nbytes(self) -> int:
        return int(
            self.weight_fp8.numel() * self.weight_fp8.element_size()
            + self.weight_scale.numel() * self.weight_scale.element_size()
        )

    def _run_scaled_mm(self, a_fp8: torch.Tensor, scale_a: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        res = torch._scaled_mm(
            a_fp8,
            self._weight_fp8_t,
            scale_a=scale_a,
            scale_b=self.weight_scale,
            out_dtype=out_dtype,
            use_fast_accum=False,
        )
        return res[0] if isinstance(res, tuple) else res

    def _run_sgl_kernel_mm(self, a_fp8: torch.Tensor, scale_a: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return sgl_kernel.fp8_scaled_mm(
            a_fp8, self._weight_fp8_t, scale_a, self.weight_scale, out_dtype
        )

    def _verify_probe_accuracy(self, probe_x: torch.Tensor, probe_out: torch.Tensor) -> bool:
        if probe_out.shape[0] < 1 or probe_out.shape[1] != self.padded_vocab_size:
            return False
        if not torch.isfinite(probe_out[:1]).all():
            return False
        cols = min(self.vocab_size, 256)
        a_q, s_a = fused_per_token_fp8_quant(probe_x[:1], pad_to_multiple=1, use_triton=False)
        a_deq = a_q.float() * s_a
        w_deq = self.weight_fp8[:cols].float() * self.weight_scale[0, :cols].unsqueeze(-1)
        ref = F.linear(a_deq, w_deq)
        got = probe_out[:1, :cols].float()
        if float(ref.norm().item()) < 1e-6:
            return float((got - ref).abs().max().item()) < 1e-2
        return float(F.cosine_similarity(got, ref, dim=-1).item()) > 0.99

    def _probe_backend(self) -> None:
        self._probed_device = self.weight_fp8.device
        if not self.weight_fp8.is_cuda or self.requested_backend == "dequant":
            self.active_backend = "dequant"
            self.pad_m_to_multiple = 1
            return
        if self.hidden_size % 16 != 0 or self.padded_vocab_size % 16 != 0:
            self.active_backend = "dequant"
            self.pad_m_to_multiple = 1
            return
        candidates = ("scaled_mm", "sgl_kernel") if self.requested_backend == "auto" else (self.requested_backend,)
        probe_x = torch.linspace(-0.5, 0.5, self.hidden_size, device=self.weight_fp8.device, dtype=torch.bfloat16).unsqueeze(0)
        for cand in candidates:
            if cand == "sgl_kernel" and not _HAS_SGL_KERNEL_FP8:
                continue
            runner = self._run_scaled_mm if cand == "scaled_mm" else self._run_sgl_kernel_mm
            for pad_m in (1, 16):
                try:
                    a_q, s_a = fused_per_token_fp8_quant(probe_x, pad_to_multiple=pad_m, use_triton=False)
                    out = runner(a_q, s_a, torch.bfloat16)
                    if self._verify_probe_accuracy(probe_x, out):
                        self.active_backend = cand
                        self.pad_m_to_multiple = pad_m
                        return
                except Exception as exc:
                    logger.debug("DraftFP8LMHead probe failed (%s pad=%d): %s", cand, pad_m, exc)
        self.active_backend = "dequant"
        self.pad_m_to_multiple = 1

    def warmup(self, bs_list: Sequence[int] = (7, 14, 28, 56, 91, 112, 168, 224)) -> None:
        if not self.weight_fp8.is_cuda:
            return
        for bs in bs_list:
            if bs > 0:
                x = torch.zeros((int(bs), self.hidden_size), dtype=torch.bfloat16, device=self.weight_fp8.device)
                _ = self.forward(x)

    def forward(self, hidden: torch.Tensor, *, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        if hidden.ndim != 2 or int(hidden.shape[1]) != self.hidden_size:
            raise ValueError(f"Expected hidden [B, {self.hidden_size}], got {tuple(hidden.shape)}")
        bsz = int(hidden.shape[0])
        target_out_dtype = (
            out_dtype
            if out_dtype is not None
            else (hidden.dtype if hidden.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16)
        )
        if bsz == 0:
            return hidden.new_empty((0, self.vocab_size), dtype=target_out_dtype)

        if self.active_backend in ("scaled_mm", "sgl_kernel") and hidden.is_cuda:
            a_fp8, scale_a = fused_per_token_fp8_quant(hidden, pad_to_multiple=self.pad_m_to_multiple)
            mm_out_dtype = target_out_dtype if target_out_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
            logits = (
                self._run_scaled_mm(a_fp8, scale_a, mm_out_dtype)
                if self.active_backend == "scaled_mm"
                else self._run_sgl_kernel_mm(a_fp8, scale_a, mm_out_dtype)
            )
            if logits.shape[0] != bsz or logits.shape[1] != self.vocab_size:
                logits = logits[:bsz, : self.vocab_size]
            if logits.dtype != target_out_dtype:
                logits = logits.to(target_out_dtype)
            return logits

        a_fp8, scale_a = fused_per_token_fp8_quant(hidden, pad_to_multiple=1, use_triton=False)
        a_deq = a_fp8.float() * scale_a
        w_deq = self.weight_fp8[: self.vocab_size].float() * self.weight_scale[0, : self.vocab_size].unsqueeze(-1)
        return F.linear(a_deq, w_deq).to(target_out_dtype)


def attach_dflash_fp8_backbone(
    draft_model: nn.Module,
    *,
    warm_m: Sequence[int] = (8, 16, 32, 64, 128, 192, 256),
    backend: str = "auto",
) -> Tuple[int, float]:
    """Attach read-only per-channel FP8 shadow projections to DFlash2's 5-layer backbone.

    Strictly drafter-only (100% lossless because target verifies every drafted token).
    Leaves original `.weight` intact so `_fused_kv_helper` / `kv_proj_only` work unchanged.
    Returns `(num_attached, total_mib)`.
    """
    layers = getattr(draft_model, "layers", None)
    if layers is None:
        return 0, 0.0
    attached = 0
    total_bytes = 0
    for layer in layers:
        targets = []
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for attr in ("qkv_proj", "o_proj"):
                mod = getattr(attn, attr, None)
                if mod is not None:
                    targets.append(mod)
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for attr in ("gate_up_proj", "down_proj"):
                mod = getattr(mlp, attr, None)
                if mod is not None:
                    targets.append(mod)
        for mod in targets:
            if getattr(mod, "_glm53_fp8_shadow", None) is not None:
                continue
            w = getattr(mod, "weight", None)
            if (
                w is None
                or not isinstance(w, torch.Tensor)
                or not w.is_cuda
                or w.ndim != 2
                or w.dtype not in (torch.bfloat16, torch.float16)
                or getattr(mod, "bias", None) is not None
                or int(w.shape[0]) % 16 != 0
                or int(w.shape[1]) % 16 != 0
            ):
                continue
            qm = getattr(mod, "quant_method", None)
            if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
                continue
            shadow = DraftFP8LMHead(w, num_org_elements=None, backend=backend)
            if shadow.active_backend == "dequant":
                continue
            shadow.warmup(warm_m)
            mod._glm53_fp8_shadow = shadow
            attached += 1
            total_bytes += shadow.shadow_nbytes
    return attached, total_bytes / (1024.0 * 1024.0)
