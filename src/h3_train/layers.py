"""The building blocks MiniMax-H3's checkpoint defines, as plain modules.

Shapes and parameter names are a checkpoint contract: `ff.net.0.proj`, `ff.net.2`,
`time_embedder.linear_1` / `.linear_2` are what the conversion script writes.
"""

import math

import torch
import torch.nn as nn

from .lora import LoRa, linears_with_lora

# MiniMax-H3's sinusoidal timestep embedding: cosines first, no frequency shift.
TIMESTEP_MAX_PERIOD = 10000


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of an unscaled `[0, 1]` timestep, `(N,) -> (N, dim)`."""
    half = dim // 2
    exponent = -math.log(TIMESTEP_MAX_PERIOD) * torch.arange(half, dtype=torch.float32, device=timesteps.device)
    frequencies = torch.exp(exponent / half)
    angles = timesteps[:, None].float() * frequencies[None, :]
    # Cosines lead, which is diffusers' `flip_sin_to_cos=True` and what the checkpoint expects.
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class TimestepEmbedding(nn.Module):
    """The two-layer projection on top of `timestep_embedding`."""

    def __init__(self, in_channels: int, time_embed_dim: int, out_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, out_dim)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class SwiGLU(nn.Module):
    """Gated linear unit with SiLU. `proj` emits `[value; gate]`, in that order."""

    def __init__(self, dim_in: int, dim_out: int, bias: bool = False):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=bias)

    @staticmethod
    def activation(projected: torch.Tensor) -> torch.Tensor:
        """`value * silu(gate)` of `proj`'s output."""
        value, gate = projected.chunk(2, dim=-1)
        return value * nn.functional.silu(gate)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.activation(self.proj(hidden_states))


class FeedForward(nn.Module):
    """SwiGLU feed-forward. `net` is indexed, not named, because the checkpoint keys are. With `lora_rank`, the up
    and down projections carry the sidecars `up_lora` and `down_lora`, which cannot sit beside their bases inside
    `net`."""

    # The projections' GEMMs, as a class attribute so a subclass can swap them without touching the keys.
    linears = staticmethod(linears_with_lora)

    def __init__(self, dim: int, inner_dim: int, bias: bool = False, lora_rank: int = 0, lora_power: float = 1.0):
        super().__init__()
        self.net = nn.ModuleList([SwiGLU(dim, inner_dim, bias=bias), nn.Identity(), nn.Linear(inner_dim, dim, bias=bias)])
        if lora_rank > 0:
            assert not bias, "a sidecar rides a bias-free base"
            self.up_lora = LoRa(dim, 2 * inner_dim, lora_rank, power=lora_power)
            self.down_lora = LoRa(inner_dim, dim, lora_rank, power=lora_power)
        else:
            self.up_lora = self.down_lora = None

    def lora_base(self, name: str) -> nn.Linear:
        """The base of the sidecar `name`."""
        return {"up_lora": self.net[0].proj, "down_lora": self.net[2]}[name]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        swiglu, _, down = self.net
        if self.up_lora is None:
            return down(swiglu(hidden_states))
        (projected,) = self.linears((swiglu.proj,), (self.up_lora,), hidden_states)
        (output,) = self.linears((down,), (self.down_lora,), swiglu.activation(projected))
        return output
