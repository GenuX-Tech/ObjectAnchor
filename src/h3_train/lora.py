"""LoRA as sidecar modules, without peft.

A sidecar is a sibling named `<base>_lora`, so the base checkpoint's keys are untouched and load
with `strict=False` leaving only the adapter keys missing.
"""

import re

import torch
import torch.nn as nn

LORA_SUFFIX = "_lora"
# What a run trains, saves and loads: the LoRA sidecars, and the parallel PRoPE branch's full-rank output
# projection, its mixer, its gate and its AdaLN, which have no base weight and so no sidecar name.
ADAPTER_NAME = re.compile(
    rf"{LORA_SUFFIX}|\.to_out_prope\.|\.branch_mixer\.|\.branch_gate\.|(^|\.)branch_modulation\.|\.branch_table$"
    r"|\.branch_adaln\."
)


class LoRa(nn.Module):
    """Rank-`rank` sidecar. `B` is zero-initialized, so the adapter starts as an exact zero delta.

    `power` scales the rank-wide intermediate, not the output: exact because `B` is linear and
    bias-free, and it moves the scaling off a 291 MB activation onto a 10 MB one.
    """

    def __init__(self, dim_in: int, dim_out: int, rank: int, power: float = 1.0):
        super().__init__()
        self.power = power
        self.A = nn.Linear(dim_in, rank, bias=False)
        self.B = nn.Linear(rank, dim_out, bias=False)
        self.init_parameters()

    @torch.no_grad()
    def init_parameters(self) -> None:
        # `A` carries the width-invariant init; `B` starts at zero, so folding `power` into it
        # leaves the adapter an exact zero delta whatever `power` is.
        nn.init.normal_(self.A.weight, std=self.A.in_features**-0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, down: torch.Tensor) -> torch.Tensor:
        """`B(down * power)` for `(rows, rank)` rows of this sidecar's `A` output."""
        if self.power != 1.0:
            down = down * self.power
        return torch.mm(down, self.B.weight.t())


def lora_downs(loras, rows: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Every sidecar's `A` output for the same `(rows, features)` input, from one GEMM over their `A`s."""
    # Concatenated per call, so every sidecar keeps its own parameters and keys.
    down = nn.functional.linear(rows, torch.cat([lora.A.weight for lora in loras]))
    return down.split([lora.A.out_features for lora in loras], dim=-1)


def linears_with_lora(bases, loras, hidden_states: torch.Tensor) -> list[torch.Tensor]:
    """`base(x)` for every bias-free base, each plus its sidecar, whose `A`s run as one GEMM.

    Each base GEMM adds its sidecar's `B` output in the epilogue: the base sum rounds to bf16 once, not
    twice, and is not re-read (claude_tmp_code/perf_nontensor/{probe_lora_order_error,bench_block_variants}.py)."""
    if all(lora is None for lora in loras):
        return [base(hidden_states) for base in bases]
    rows = hidden_states.flatten(0, -2)
    outputs = []
    for base, lora, part in zip(bases, loras, lora_downs(loras, rows)):
        assert base.bias is None, "the epilogue add would drop the base bias"
        outputs.append(torch.addmm(lora(part), rows, base.weight.t()).view(*hidden_states.shape[:-1], -1))
    return outputs


def freeze_base(model: nn.Module) -> tuple[int, int]:
    """Leave only adapter parameters trainable. Returns `(trainable, total)` counts."""
    trainable = total = 0
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(ADAPTER_NAME.search(name) is not None)
        total += parameter.numel()
        trainable += parameter.numel() if parameter.requires_grad else 0
    if trainable == 0:
        raise ValueError("No adapter parameters found; the model was built without LoRA or a PRoPE branch.")
    return trainable, total


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Just the adapter, on the host, with DTensors gathered."""
    from torch.distributed.tensor import DTensor

    return {
        name: (p.full_tensor() if isinstance(p, DTensor) else p).detach().cpu()
        for name, p in model.named_parameters()
        if ADAPTER_NAME.search(name)
    }


@torch.no_grad()
def merge_lora_sidecars(model: nn.Module) -> int:
    """Fold every sidecar into its base weight in float32 and delete it. Returns how many merged.

    A sidecar's base is its sibling of the same name, or what its module's `lora_base` names; one with no base of
    its own, such as the PRoPE branch's, cannot merge."""
    merged = 0
    for module in model.modules():
        for name, child in list(module.named_children()):
            if not (name.endswith(LORA_SUFFIX) and isinstance(child, LoRa)):
                continue
            if hasattr(module, "lora_base"):
                base = module.lora_base(name)
            else:
                base = getattr(module, name.removesuffix(LORA_SUFFIX), None)
            if base is None:
                raise ValueError(f"{name} has no base weight to merge into.")
            delta = child.B.weight.float() @ (child.A.weight.float() * child.power)
            base.weight.copy_(base.weight.float() + delta)
            delattr(module, name)
            merged += 1
    return merged
