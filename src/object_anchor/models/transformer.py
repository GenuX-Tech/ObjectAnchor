"""ObjectAnchor transformer: one packed sequence of text, video and audio rows, with the InstRoPE branch beside every
block's attention; loaded from the MiniMax-H3 Ref2VA weights with the Object Anchor checkpoint's LoRA merged in."""

import math
import pathlib
from dataclasses import dataclass

import torch
import torch.nn as nn
from flash_attn_interface import flash_attn_func
from safetensors.torch import load_file

from .common import FeedForward, read_checkpoint
from .inst_rope import InstRoPEMetadata, inst_rope_transform

MODALITY_NUM = 3
TIMESTEP_MAX_PERIOD = 10000


def apply_rotary_emb(hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int):
    half = rotary_dim // 2
    upcast = hidden_states.float()
    rotated = torch.cat((-upcast[..., half:rotary_dim], upcast[..., :half], upcast[..., rotary_dim:]), dim=-1)
    return (upcast * cos[None, :, None, :] + rotated * sin[None, :, None, :]).to(hidden_states.dtype)


class RotaryPosEmbed(nn.Module):
    """Three-axis (t, h, w) rotary position embedding."""

    def __init__(self, rope_freq_dim: int, rope_theta: float, head_dim: int):
        super().__init__()
        self.rotary_dim = 2 * 3 * rope_freq_dim
        self.head_dim = head_dim
        exponent = torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32, device="cpu") / (2 * rope_freq_dim)
        self.register_buffer("inv_freq", 1.0 / (rope_theta**exponent), persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frequencies = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        time, height, width = frequencies.unbind(dim=1)
        frequencies = torch.cat((time, height, width), dim=-1)
        frequencies = torch.cat((frequencies, frequencies), dim=-1)
        passthrough = self.head_dim - self.rotary_dim
        return (
            nn.functional.pad(frequencies.cos(), (0, passthrough), value=1.0),
            nn.functional.pad(frequencies.sin(), (0, passthrough), value=0.0),
        )


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    exponent = -math.log(TIMESTEP_MAX_PERIOD) * torch.arange(half, dtype=torch.float32, device=timesteps.device)
    angles = timesteps[:, None].float() * torch.exp(exponent / half)[None, :]
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int, out_dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, out_dim)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class AdaLayerNormModulation(nn.Module):
    """Per-block projection of the timestep embedding into AdaLN shift, scale and gate rows."""

    def __init__(self, time_embed_dim: int, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(time_embed_dim, 6 * hidden_size * MODALITY_NUM, bias=True)


class AdaLayerNormOut(nn.Module):
    """Final timestep-modulated norm before the output heads."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor):
        shift, scale = nn.functional.linear(
            nn.functional.silu(temb), self.linear.weight.float(), self.linear.bias.float()
        ).chunk(2, dim=-1)
        hidden_states = nn.functional.rms_norm(
            hidden_states.float(), self.norm.normalized_shape, self.norm.weight.float(), self.norm.eps
        )
        return hidden_states * (1.0 + scale).index_select(0, timestep_indices) + shift.index_select(
            0, timestep_indices
        )


class Attention(nn.Module):
    """Self-attention of the text refiner."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, qk_norm_eps: float):
        super().__init__()
        self.heads = heads
        inner_dim = heads * dim_head
        self.to_q = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, hidden_size, bias=False), nn.Identity()])

    def projections(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query, key, value = (
            projection(hidden_states).unflatten(-1, (self.heads, -1))
            for projection in (self.to_q, self.to_k, self.to_v)
        )
        return self.norm_q(query), self.norm_k(key), value

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        query, key, value = self.projections(hidden_states)
        return self.to_out[0](flash_attn_func(query, key, value).flatten(2, 3))


class InstRoPEAttention(Attention):
    """Native rotary attention plus the gated InstRoPE branch, batched as one attention call."""

    def __init__(self, hidden_size: int, heads: int, dim_head: int, qk_norm_eps: float, rotary_dim: int):
        super().__init__(hidden_size, heads, dim_head, qk_norm_eps)
        self.rotary_dim = rotary_dim
        self.to_out_prope = nn.Linear(heads * dim_head, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        branch_input: torch.Tensor,
        branch_gate: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        inst_rope: InstRoPEMetadata,
    ) -> torch.Tensor:
        query, key, value = self.projections(hidden_states)
        query = apply_rotary_emb(query, *rotary_emb, self.rotary_dim)
        key = apply_rotary_emb(key, *rotary_emb, self.rotary_dim)
        phases = (inst_rope.identity_cosine, inst_rope.identity_sine)
        branch_query, branch_key, branch_value = self.projections(branch_input)
        branch_query = inst_rope_transform(branch_query, inst_rope.geometry.transpose(-1, -2), *phases)
        branch_key = inst_rope_transform(branch_key, inst_rope.geometry_inverse, *phases)
        attended = flash_attn_func(
            torch.cat((query, branch_query)), torch.cat((key, branch_key)), torch.cat((value, branch_value))
        )
        output = self.to_out[0](attended[:1].flatten(2, 3))
        branch_output = self.to_out_prope(attended[1:].flatten(2, 3).flatten(0, 1))
        return output + branch_gate.unsqueeze(0) * branch_output.view_as(output)


class TokenRefinerBlock(nn.Module):
    """Pre-norm block refining the text stream."""

    def __init__(self, config: "ObjectAnchorTransformer.Config"):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = Attention(
            config.hidden_size, config.num_attention_heads, config.attention_head_dim, config.qk_norm_eps
        )
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ff = FeedForward(config.hidden_size, config.ffn_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        return hidden_states + self.ff(self.norm2(hidden_states))


class TokenRefiner(nn.Module):
    """Text refiner stack and its final norm."""

    def __init__(self, config: "ObjectAnchorTransformer.Config"):
        super().__init__()
        self.refiner_blocks = nn.ModuleList([TokenRefinerBlock(config) for _ in range(config.num_refiner_layers)])
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.final_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class ObjectAnchorTransformerBlock(nn.Module):
    """AdaLN-modulated attention and feed-forward block, with the InstRoPE branch's own AdaLN."""

    def __init__(self, config: "ObjectAnchorTransformer.Config", rotary_dim: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = InstRoPEAttention(
            config.hidden_size, config.num_attention_heads, config.attention_head_dim, config.qk_norm_eps, rotary_dim
        )
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ff = FeedForward(config.hidden_size, config.ffn_dim, bias=False)
        self.adaln_proj = AdaLayerNormModulation(config.time_embed_dim, config.hidden_size)
        self.branch_table = nn.Parameter(torch.zeros(3 * config.hidden_size))

    def forward(
        self,
        hidden_states: torch.Tensor,
        activated_temb: torch.Tensor,
        branch_modulation: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        inst_rope: InstRoPEMetadata,
    ) -> torch.Tensor:
        six = self.adaln_proj.linear(activated_temb).reshape(-1, 6 * self.hidden_size).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            rows.index_select(0, adaln_indices) for rows in six
        )
        branch_rows = (branch_modulation.to(self.branch_table.dtype) + self.branch_table).view(
            -1, 3, self.hidden_size
        )
        shift, scale, gate = branch_rows.index_select(0, adaln_indices // MODALITY_NUM).unbind(1)

        normalized = self.norm1(hidden_states)
        hidden_states = hidden_states + gate_msa * self.attn(
            normalized * (1.0 + scale_msa) + shift_msa, normalized * (1.0 + scale) + shift, gate, rotary_emb, inst_rope
        )
        normalized = self.norm2(hidden_states)
        return hidden_states + gate_mlp * self.ff(normalized * (1.0 + scale_mlp) + shift_mlp)


class ObjectAnchorTransformer(nn.Module):
    """The 33B ObjectAnchor transformer: the MiniMax-H3 Ref2VA transformer plus the InstRoPE branch."""

    @dataclass(kw_only=True)
    class Config:
        num_attention_heads: int = 56
        attention_head_dim: int = 128
        hidden_size: int = 5376
        num_layers: int = 50
        num_refiner_layers: int = 2
        ffn_dim: int = 14336
        in_channels: int = 24
        audio_in_channels: int = 32
        patch_size: tuple[int, int, int] = (1, 2, 2)
        text_dim: int = 5120
        freq_dim: int = 256
        time_embed_hidden_dim: int = 5376
        time_embed_dim: int = 2688
        rope_freq_dim: int = 16
        rope_theta: float = 10000.0
        norm_eps: float = 1e-5
        qk_norm_eps: float = 1e-5
        final_norm_eps: float = 1e-5

    def __init__(self, config: "ObjectAnchorTransformer.Config"):
        super().__init__()
        self.config = config
        video_patch_dim = config.in_channels * math.prod(config.patch_size)

        self.proj_in = nn.Linear(video_patch_dim, config.hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(config.audio_in_channels, config.hidden_size, bias=True)
        self.context_embedder = nn.Linear(config.text_dim, config.hidden_size, bias=True)
        self.time_embedder = TimestepEmbedding(config.freq_dim, config.time_embed_hidden_dim, config.time_embed_dim)
        self.rope = RotaryPosEmbed(config.rope_freq_dim, config.rope_theta, config.attention_head_dim)
        self.token_refiner = TokenRefiner(config)
        self.transformer_blocks = nn.ModuleList(
            [ObjectAnchorTransformerBlock(config, self.rope.rotary_dim) for _ in range(config.num_layers)]
        )
        self.branch_modulation = nn.Linear(config.time_embed_dim, 3 * config.hidden_size, bias=True)
        self.norm_out = AdaLayerNormOut(config.hidden_size, config.time_embed_dim, config.final_norm_eps)
        self.proj_out = nn.Linear(config.hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(config.hidden_size, config.audio_in_channels, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        inst_rope: InstRoPEMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sequence_length = position_ids.shape[0]
        assert position_ids.shape == (sequence_length, 3), position_ids.shape
        assert token_tags.shape == (sequence_length,), token_tags.shape
        assert timestep_indices.shape == (sequence_length,), timestep_indices.shape

        rotary_emb = self.rope(position_ids)

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text_embeds = self.token_refiner(text_embeds)

        packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        packed.index_copy_(1, text_indices, text_embeds)
        packed.index_copy_(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed.index_copy_(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = timestep_embedding(timestep, self.config.freq_dim)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        adaln_indices = timestep_indices * MODALITY_NUM + token_tags
        activated = nn.functional.silu(temb)
        activated_temb = activated.to(packed.dtype)
        branch_modulation = self.branch_modulation(activated.to(self.branch_modulation.weight.dtype))
        for block in self.transformer_blocks:
            packed = block(packed, activated_temb, branch_modulation, adaln_indices, rotary_emb, inst_rope)

        video_rows = self.norm_out(
            packed.index_select(1, video_indices), temb, timestep_indices.index_select(0, video_indices)
        )
        audio_rows = self.norm_out(
            packed.index_select(1, audio_indices), temb, timestep_indices.index_select(0, audio_indices)
        )
        return (
            self.proj_out(video_rows.to(self.proj_out.weight.dtype)),
            self.audio_proj_out(audio_rows.to(self.audio_proj_out.weight.dtype)),
        )


@torch.no_grad()
def load_transformer(
    directory: pathlib.Path, checkpoint_path: pathlib.Path, lora_power: float
) -> ObjectAnchorTransformer:
    config, state = read_checkpoint(directory, ObjectAnchorTransformer.Config)
    with torch.device("meta"):
        model = ObjectAnchorTransformer(config)
    checkpoint = {name: tensor.to(torch.bfloat16) for name, tensor in load_file(str(checkpoint_path)).items()}
    down_suffix, up_suffix = "_lora.A.weight", "_lora.B.weight"
    down_names = [name for name in checkpoint if name.endswith(down_suffix)]
    assert down_names, f"{checkpoint_path}: no LoRA projections"
    for name in down_names:
        prefix = name.removesuffix(down_suffix)
        down, up = checkpoint.pop(name), checkpoint.pop(prefix + up_suffix)
        base = state[f"{prefix}.0.weight" if prefix.endswith(".to_out") else f"{prefix}.weight"]
        base.copy_(base.float() + up.float() @ (down.float() * lora_power))
    state.update(checkpoint)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def _move(value, device, memo):
    if isinstance(value, torch.Tensor):
        if value.device == device:
            return value
        hit = memo.get(id(value))
        if hit is not None and hit[0] is value:
            return hit[1]
        moved = value.to(device, non_blocking=True)
        memo[id(value)] = (value, moved)
        return moved
    if isinstance(value, tuple):
        moved = (_move(item, device, memo) for item in value)
        return type(value)(*moved) if hasattr(value, "_fields") else tuple(moved)
    return value


class DeviceBlock(nn.Module):
    """A transformer block pinned to one GPU."""

    def __init__(self, block, device, memo, return_device=None):
        super().__init__()
        self.block, self.device, self.memo, self.return_device = block, device, memo, return_device

    def forward(self, *args):
        args = _move(args, self.device, self.memo.setdefault(self.device, {}))
        out = self.block(*args)
        return out if self.return_device is None else out.to(self.return_device)


def split_over_devices(transformer: ObjectAnchorTransformer, devices: list[torch.device]) -> ObjectAnchorTransformer:
    first = devices[0]
    for name, child in transformer.named_children():
        if name != "transformer_blocks":
            child.to(first)
    blocks = transformer.transformer_blocks
    count, memo = len(blocks), {}
    per_device = -(-count // len(devices))
    for index in range(count):
        device = devices[index // per_device]
        blocks[index].to(device)
        last = index == count - 1
        blocks[index] = DeviceBlock(blocks[index], device, memo, first if last and device != first else None)
    transformer.register_forward_pre_hook(lambda module, args, kwargs: memo.clear(), with_kwargs=True)
    return transformer
