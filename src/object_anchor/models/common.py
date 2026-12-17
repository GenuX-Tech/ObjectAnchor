"""Layers and checkpoint reading shared by the ObjectAnchor transformer and VAE."""

import dataclasses
import json
import pathlib

import torch
import torch.nn as nn
from safetensors.torch import load_file


class SwiGLU(nn.Module):
    """Gated linear unit with SiLU."""

    def __init__(self, dim_in: int, dim_out: int, bias: bool):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        value, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return value * nn.functional.silu(gate)


class FeedForward(nn.Module):
    """SwiGLU feed-forward."""

    def __init__(self, dim: int, inner_dim: int, bias: bool):
        super().__init__()
        self.net = nn.ModuleList([SwiGLU(dim, inner_dim, bias), nn.Identity(), nn.Linear(inner_dim, dim, bias=bias)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[0](hidden_states))


def read_checkpoint(directory: pathlib.Path, config_class: type) -> tuple:
    raw = json.loads((directory / "config.json").read_text())
    fields = {field.name for field in dataclasses.fields(config_class)}
    config = config_class(
        **{key: tuple(value) if isinstance(value, list) else value for key, value in raw.items() if key in fields}
    )
    shards = sorted(directory.glob("*.safetensors"))
    assert shards, directory
    state = {}
    for shard in shards:
        state.update(load_file(str(shard)))
    return config, state
