"""Decode-only W8/W4 weight copy for Mistral 5 BF16 linears.

On bandwidth-bound decode the BF16 trunk linears (GDP mixer, shared experts,
dense MLP, DSA attention) re-read all weights every token. Keeping a packed
W8 (int8 + UE8M0 block-32) or W4 (affine int4 + bf16 block-32) copy beside the
BF16 weight cuts the decode read and dequantizes inside a Triton GEMV; prefill
and wider batches keep using the original BF16 weight.

Enabled by ``SGLANG_MISTRAL5_W8_DECODE=1`` or ``SGLANG_MISTRAL5_W4_DECODE=1``
(W4 wins when both set); default off.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.gemm.fp8w_block32_gemv import (
    fp8w_block32_gemv,
    quantize_fp8w_block32,
)
from sglang.kernels.ops.gemm.w4_block32_gemv import (
    quantize_w4_block32,
    w4_block32_gemv,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

_MX_BLOCK = 32
_MAX_M = 8
_WARMED: set = set()


def fp8w_enabled() -> bool:
    return envs.SGLANG_MISTRAL5_W8_DECODE.get()


def w4_enabled() -> bool:
    return envs.SGLANG_MISTRAL5_W4_DECODE.get()


def decode_weight_enabled() -> bool:
    return fp8w_enabled() or w4_enabled()


def _warmup_gemv(w_u8: torch.Tensor, scale_u8: torch.Tensor) -> None:
    """Compile the kernel for each decode M variant before graph capture."""
    n = w_u8.shape[0]
    k = w_u8.shape[1]
    key = ("w8", n, k, w_u8.device)
    if key in _WARMED:
        return
    _WARMED.add(key)
    out = torch.empty((_MAX_M, n), dtype=torch.bfloat16, device=w_u8.device)
    for m in (1, 2, 4, 8):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=w_u8.device)
        fp8w_block32_gemv(x, w_u8, scale_u8, out=out[:m])


def _warmup_w4(w_u8: torch.Tensor, step: torch.Tensor, zero: torch.Tensor) -> None:
    """Compile the W4 kernel for each decode M variant before graph capture."""
    n = w_u8.shape[0]
    k = w_u8.shape[1] * 2
    key = ("w4", n, k, w_u8.device)
    if key in _WARMED:
        return
    _WARMED.add(key)
    out = torch.empty((_MAX_M, n), dtype=torch.bfloat16, device=w_u8.device)
    for m in (1, 2, 4, 8):
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=w_u8.device)
        w4_block32_gemv(x, w_u8, step, zero, out=out[:m])


def _eligible_weight(w: torch.Tensor) -> bool:
    return (
        w.dim() == 2
        and w.dtype == torch.bfloat16
        and w.is_cuda
        and w.shape[0] > 0
        and w.shape[1] % _MX_BLOCK == 0
    )


class Mistral5Fp8wLinearMethod(UnquantizedLinearMethod):
    """BF16 linear with an optional W8 copy for decode GEMV."""

    def __init__(self, prefix: str):
        super().__init__()
        self.prefix = prefix

    def _selected(self) -> bool:
        # Router logits pick experts; keep their full BF16 precision.
        return decode_weight_enabled() and not self.prefix.endswith(".gate")

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        layer.fp8w_weight = None
        layer.fp8w_scale = None
        layer.w4_weight = None
        layer.w4_step = None
        layer.w4_zero = None
        if not self._selected():
            return
        w = layer.weight.data
        if not _eligible_weight(w):
            return
        if w4_enabled():
            w_u8, step, zero = quantize_w4_block32(w)
            layer.w4_weight = w_u8
            layer.w4_step = step
            layer.w4_zero = zero
            _warmup_w4(w_u8, step, zero)
            return
        w_u8, scale_u8 = quantize_fp8w_block32(w)
        layer.fp8w_weight = w_u8
        layer.fp8w_scale = scale_u8
        _warmup_gemv(w_u8, scale_u8)

    def _gemv_applies(
        self, w_u8: Optional[torch.Tensor], x: torch.Tensor, bias, w4: bool
    ) -> bool:
        return (
            w_u8 is not None
            and bias is None
            and x.dim() == 2
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape[1] == w_u8.shape[1] * (2 if w4 else 1)
            and 0 < x.shape[0] <= _MAX_M
        )

    def _gemv(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor],
        out: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self._gemv_applies(layer.w4_weight, x, bias, w4=True):
            return w4_block32_gemv(
                x, layer.w4_weight, layer.w4_step, layer.w4_zero, out=out
            )
        if self._gemv_applies(layer.fp8w_weight, x, bias, w4=False):
            return fp8w_block32_gemv(x, layer.fp8w_weight, layer.fp8w_scale, out=out)
        return None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self._gemv(layer, x, bias)
        if out is not None:
            return out
        return super().apply(layer, x, bias)

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        output: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w = layer.w4_weight if layer.w4_weight is not None else layer.fp8w_weight
        out = None
        if (
            w is not None
            and output.is_contiguous()
            and output.dtype == torch.bfloat16
            and output.shape == (x.shape[0], w.shape[0])
        ):
            out = self._gemv(layer, x, bias, out=output)
        if out is not None:
            return out
        return super().apply_into(layer, x, output, bias)


def prepare_fp8w_lm_head(lm_head: torch.nn.Module) -> None:
    """Attach the W8/W4 copy and a matching quant method to the LM head."""
    if not decode_weight_enabled():
        return
    w = lm_head.weight
    if not _eligible_weight(w):
        return
    if w4_enabled():
        lm_head.fp8w_weight = None
        lm_head.fp8w_scale = None
        w_u8, step, zero = quantize_w4_block32(w.data)
        lm_head.w4_weight = w_u8
        lm_head.w4_step = step
        lm_head.w4_zero = zero
        lm_head.quant_method = Mistral5Fp8wLinearMethod("lm_head")
        _warmup_w4(w_u8, step, zero)
        return
    lm_head.w4_weight = None
    lm_head.w4_step = None
    lm_head.w4_zero = None
    w_u8, scale_u8 = quantize_fp8w_block32(w.data)
    lm_head.fp8w_weight = w_u8
    lm_head.fp8w_scale = scale_u8
    lm_head.quant_method = Mistral5Fp8wLinearMethod("lm_head")
    _warmup_gemv(w_u8, scale_u8)
