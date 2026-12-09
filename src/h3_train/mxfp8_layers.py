"""MXFP8 GEMMs for the transformer blocks on sm100: q, k, v, the attention output, the PRoPE branch's projection and
the feed-forward.

Every GEMM reads its weight through `mxfp8.weight_packs`: the packs the FSDP2 unshard quantized when the block's
`_mxfp8_weights` are installed, else a quantization of the bf16 master at every call. A weight that trains runs its
forward, dgrad and wgrad in MXFP8; a frozen one runs no wgrad. A LoRA sidecar rides its frozen base's GEMM where the
fused kernels take its rank, `LORA_RANK_MAX["mxfp8_linear"]` or less: the low-rank term adds in the forward's
accumulator, and the backward's one pass over the output gradient forms both factor gradients. A wider sidecar serves
inference only, of adapters trained in bf16: its output adds after the GEMM, rounding twice.
"""

import torch
from mxfp8 import LORA_RANK_MAX, Scheme, mxfp8_linear, mxfp8_lora_linear, mxfp8_mlp_swiglu

from .dit import Attention
from .layers import FeedForward
from .lora import lora_downs


def mxfp8_linears_with_lora(bases, loras, hidden_states: torch.Tensor) -> list[torch.Tensor]:
    """`lora.linears_with_lora` with every base GEMM in MXFP8."""
    adapted = [lora is not None for lora in loras]
    assert all(adapted) or not any(adapted), adapted
    rows = hidden_states.flatten(0, -2)
    if not any(adapted):
        outputs = [mxfp8_linear(rows, base.weight, base.bias, scheme=Scheme.MXFP8) for base in bases]
    elif all(lora.A.out_features <= LORA_RANK_MAX["mxfp8_linear"] for lora in loras):
        outputs = [
            mxfp8_lora_linear(
                rows, base.weight, base.bias, lora.A.weight, lora.B.weight, lora.power, scheme=Scheme.MXFP8
            )
            for base, lora in zip(bases, loras)
        ]
    else:
        assert not torch.is_grad_enabled(), "MXFP8 trains only the sidecars the fused kernels take"
        outputs = [mxfp8_linear(rows, base.weight, base.bias, scheme=Scheme.MXFP8) for base in bases]
        outputs = [output + lora(part) for output, lora, part in zip(outputs, loras, lora_downs(loras, rows))]
    return [output.view(*hidden_states.shape[:-1], -1) for output in outputs]


class Mxfp8Attention(Attention):
    linears = staticmethod(mxfp8_linears_with_lora)

    def add_branch(self, output: torch.Tensor, branch_rows: torch.Tensor) -> torch.Tensor:
        """The MXFP8 GEMM's epilogue adds a bias, not a tensor, so the branch's product rounds to bf16 before the add."""
        return output + mxfp8_linear(branch_rows, self.to_out_prope.weight, scheme=Scheme.MXFP8).view_as(output)


class Mxfp8FeedForward(FeedForward):
    linears = staticmethod(mxfp8_linears_with_lora)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """`FeedForward` as one fused GLU MLP: `proj` holds `[value; gate]`, the kernels' `[up, gate]`. Under sidecars
        the two GEMMs run apart around the activation, since the fused kernels have no low-rank term."""
        if self.up_lora is not None:
            return super().forward(hidden_states)
        up, down = self.net[0].proj, self.net[2]
        assert up.bias is None, "the fused MLP has no bias"
        assert down.bias is None, "the fused MLP has no bias"
        return mxfp8_mlp_swiglu(hidden_states, up.weight, down.weight, scheme=Scheme.MXFP8)
