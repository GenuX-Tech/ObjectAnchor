"""The MiniMax-H3 omni-transformer as a plain `nn.Module`.

Ported from the diffusers implementation at 7221eef with its mixins removed; every module name,
shape and constant is unchanged, because they are the checkpoint's contract.
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor, Shard, distribute_tensor

from .attention import SequenceShards, dot_product_attention
from .checkpointing import DEFAULT_SAVES, HostOffload, checkpoint as selective_checkpoint
from .compile_utils import compile_dynamic_sequence
from .layers import FeedForward, TimestepEmbedding, timestep_embedding
from .lora import ADAPTER_NAME, LoRa, linears_with_lora, lora_downs
from .prope import (
    DisjointPropeMetadata,
    ParallelPropeMetadata,
    PropeMetadata,
    SurfacePropeMetadata,
    apply_disjoint_id_qk,
    apply_id_bbox_qk,
    apply_surface_id_qk,
    prope_branch_inputs,
    prope_branch_output,
)
from .prope_kernels import prope_branch_stack

# One set of AdaLN modulation parameters per (timestep, modality) pair: 0 video, 1 text, 2 audio.
MODALITY_NUM = 3


@dataclass
class DiTOutput:
    """Velocity for the rows addressed by `video_indices` and `audio_indices`, in that order."""

    sample: torch.Tensor
    audio_sample: torch.Tensor


def parameter_dtype(module: nn.Module) -> torch.dtype:
    """The dtype of a module's first parameter; the checkpoint is mixed precision."""
    return next(module.parameters()).dtype


def apply_rotary_emb(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
):
    """Rotate the leading `rotary_dim` channels of every head; the tables give the rest cos 1 and sin 0.

    `hidden_states` is `(batch, sequence, heads, head_dim)`; `cos`/`sin` are `RotaryPosEmbed`'s float32 tables.
    One whole-head float32 expression rounded once, as blueberry rotates, fused by compile into the qk norm."""
    half = rotary_dim // 2
    upcast = hidden_states.float()
    rotated = torch.cat(
        (-upcast[..., half:rotary_dim], upcast[..., :half], upcast[..., rotary_dim:]),
        dim=-1,
    )
    return (upcast * cos[None, :, None, :] + rotated * sin[None, :, None, :]).to(
        hidden_states.dtype
    )


class RotaryPosEmbed(nn.Module):
    """Three-axis rotary embedding over the `(t, h, w)` coordinates of the packed sequence.

    One `inv_freq` of `rope_freq_dim` frequencies serves all three axes; the blocks are concatenated
    and then doubled so `rotate_half` covers `rotary_dim = 2 * 3 * rope_freq_dim` of `head_dim` channels."""

    def __init__(self, rope_freq_dim: int, rope_theta: float, head_dim: int):
        super().__init__()
        self.rope_freq_dim = rope_freq_dim
        self.rope_theta = rope_theta
        self.rotary_dim = 2 * 3 * rope_freq_dim
        self.head_dim = head_dim
        self.register_buffer("inv_freq", self._inv_freq(), persistent=False)

    def _inv_freq(self) -> torch.Tensor:
        exponent = torch.arange(0, 2 * self.rope_freq_dim, 2, dtype=torch.float32) / (
            2 * self.rope_freq_dim
        )
        return 1.0 / (self.rope_theta**exponent)

    @torch.no_grad()
    def init_buffers(self) -> None:
        self.inv_freq.copy_(self._inv_freq().to(self.inv_freq.device))

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Float32 `(sequence, head_dim)` cos and sin; past `rotary_dim` they are 1 and 0.

        Padded here, once per forward, so every block shares the same tables instead of padding and saving
        its own (claude_tmp_code/efficiency/probe_precision_path_costs.py)."""
        frequencies = position_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq.view(
            1, 1, -1
        )
        time, height, width = frequencies.unbind(dim=1)
        frequencies = torch.cat((time, height, width), dim=-1)
        frequencies = torch.cat((frequencies, frequencies), dim=-1)
        passthrough = self.head_dim - self.rotary_dim
        return (
            nn.functional.pad(frequencies.cos(), (0, passthrough), value=1.0),
            nn.functional.pad(frequencies.sin(), (0, passthrough), value=0.0),
        )


class AdaLayerNormModulation(nn.Module):
    """One block's projection of the timestep embedding into its six modulation parameters.

    `MiniMaxH3DiT.unit_modulations` applies it for every block at once; nothing calls it as a module.
    Row layout is `[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]`, as `adaln_indices` addresses."""

    def __init__(self, time_embed_dim: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(
            time_embed_dim, 6 * hidden_size * MODALITY_NUM, bias=True
        )


class AdaLayerNormOut(nn.Module):
    """Final norm of the packed sequence, shift/scale modulated per row. Halves are shift then scale.

    Float32 throughout, for the float32 output heads: in bf16 it rounded four times where the loss gradient
    enters (claude_tmp_code/precision/probe_precision_candidates.py, `head_fp32`)."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
    ):
        shift, scale = nn.functional.linear(
            nn.functional.silu(temb),
            self.linear.weight.float(),
            self.linear.bias.float(),
        ).chunk(2, dim=-1)
        hidden_states = nn.functional.rms_norm(
            hidden_states.float(),
            self.norm.normalized_shape,
            self.norm.weight.float(),
            self.norm.eps,
        )
        # `1 + scale` on the three-row table, not on every gathered row.
        return hidden_states * (1.0 + scale).index_select(
            0, timestep_indices
        ) + shift.index_select(0, timestep_indices)


class BranchMixer(nn.Module):
    """Per-row softmax mixture of the native attention output and the PRoPE branch's, both past their output
    projections, the way imeshygen's `DeepStackMixer` mixes text-encoder layers.

    A candidate's score is its RMS-normalized row against `query` plus its `bias` entry, so the learnt preference
    reads content rather than scale; the weights then mix the candidates as they are."""

    # Near 1, so a block starts at MiniMax-H3's own attention output: bf16 rounds 0.999 times any value back to it.
    NATIVE_WEIGHT_INIT = 0.999

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps, elementwise_affine=False)
        self.query = nn.Parameter(torch.empty(hidden_size))
        # Logits of `[native, branch]`.
        self.bias = nn.Parameter(torch.empty(2))
        self.init_parameters()

    @torch.no_grad()
    def init_parameters(self) -> None:
        """A zero query, so every row starts at the bias's weights: `NATIVE_WEIGHT_INIT` native, the rest branch."""
        self.query.zero_()
        logits = torch.zeros(2, device=self.bias.device, dtype=self.bias.dtype)
        logits[0] = math.log(self.NATIVE_WEIGHT_INIT / (1.0 - self.NATIVE_WEIGHT_INIT))
        if isinstance(self.bias, DTensor):
            # A sharded parameter takes only a DTensor source.
            logits = distribute_tensor(logits, self.bias.device_mesh, self.bias.placements)
        self.bias.copy_(logits)

    def forward(self, native: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        """The mixture of two `(..., hidden)` candidates, in their dtype. Scores, softmax and sum run in float32, so
        the mixture rounds once and a weight of 0.999 is not rounded to bf16's 1.0."""
        assert native.shape == branch.shape, (native.shape, branch.shape)
        assert native.dtype == branch.dtype, (native.dtype, branch.dtype)
        candidates = (native.float(), branch.float())
        query = self.query.float()
        logits = torch.stack([(self.norm(candidate) * query).sum(dim=-1) for candidate in candidates], dim=-1)
        weights = (logits + self.bias.float()).softmax(dim=-1).unsqueeze(-1)
        return (weights[..., 0, :] * candidates[0] + weights[..., 1, :] * candidates[1]).to(native.dtype)


class Attention(nn.Module):
    """Full self-attention within each packed document. MiniMax-H3 has no cross-attention.

    LoRA rides as `<base>_lora` sidecars, so the base keys stay exactly as the checkpoint names them. With
    `prope_branch` a second attention over PRoPE-transformed Q, K and V runs beside the native one, and its
    full-rank `to_out_prope`, zero at initialization and with no base to merge into, adds it to the output. The
    branch transforms the bare Q, K and V projections, so the sidecars adapt the native attention only; with
    `branch_reads_lora`, it transforms the adapted ones the native attention reads. With `branch_mixer` as well, a
    `BranchMixer` mixes the two outputs per row instead. Gated by its own AdaLN (`branch_adaln_single` or
    `branch_adaln_zero`), the branch projects its own modulated input; with `branch_lora` through the base weights
    under its own sidecars, `to_*_prope_lora`, and its output through `to_out` under `to_out_prope_lora` instead of
    a full-rank `to_out_prope`. With `branch_kernels`, the branch's per-row transforms run as the `prope_kernels`
    Triton passes, forward only.
    """

    # The projections' GEMMs, as a class attribute so a subclass can swap them without touching the keys.
    linears = staticmethod(linears_with_lora)

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        dim_head: int,
        qk_norm_eps: float = 1e-5,
        lora_rank: int = 0,
        lora_power: float = 1.0,
        backend: str | None = None,
        rotary_dim: int | None = None,
        *,
        prope_branch: bool = False,
        branch_mixer: bool = False,
        branch_reads_lora: bool = False,
        branch_values: bool = True,
        branch_adaln: bool = False,
        branch_adaln_single: bool = False,
        branch_adaln_zero: bool = False,
        branch_lora: bool = False,
        branch_kernels: bool = False,
    ):
        super().__init__()
        own_adaln = branch_adaln_single or branch_adaln_zero
        if prope_branch:
            assert rotary_dim is not None, "only rotary blocks receive PRoPE metadata"
        if branch_mixer:
            assert prope_branch, "the mixer mixes the PRoPE branch"
        if branch_reads_lora:
            assert prope_branch, "only the PRoPE branch reads the projections beside the native attention"
        if branch_kernels:
            assert prope_branch, "the kernels transform the PRoPE branch"
            assert branch_values, "the kernels carry V and the output through G"
        if not branch_values:
            assert prope_branch, "only the PRoPE branch has a value path"
        if branch_adaln or own_adaln:
            assert prope_branch, "the gate scales the PRoPE branch"
            assert not branch_mixer, "the branch is mixed or gated, not both"
            assert sum((branch_adaln, branch_adaln_single, branch_adaln_zero)) == 1, "one gate recipe"
        if branch_kernels:
            assert not own_adaln, "the kernels read the native projections, which the branch's AdaLN leaves"
        if branch_lora:
            assert own_adaln, "the branch's sidecars read its own modulated input"
            assert not branch_reads_lora, "a branch with its own sidecars does not read the native ones"
            assert lora_rank > 0, "branch_lora takes the sidecar rank"
        self.prope_branch = prope_branch
        self.branch_reads_lora = branch_reads_lora
        self.branch_values = branch_values
        # Gated: the branch output scaled by a zero-initialized gate, from the timestep alone (`branch_adaln`) or
        # from the branch's own AdaLN (`branch_adaln_single`, `branch_adaln_zero`).
        self.branch_gated = branch_adaln or own_adaln
        self.branch_kernels = branch_kernels
        self.backend = backend
        self.rotary_dim = rotary_dim
        self.heads = heads
        self.head_dim = dim_head
        inner_dim = heads * dim_head

        self.to_q = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList(
            [nn.Linear(inner_dim, hidden_size, bias=False), nn.Identity()]
        )

        if lora_rank > 0:
            self.to_q_lora = LoRa(hidden_size, inner_dim, lora_rank, power=lora_power)
            self.to_k_lora = LoRa(hidden_size, inner_dim, lora_rank, power=lora_power)
            self.to_v_lora = LoRa(hidden_size, inner_dim, lora_rank, power=lora_power)
            self.to_out_lora = LoRa(inner_dim, hidden_size, lora_rank, power=lora_power)
        else:
            self.to_q_lora = self.to_k_lora = self.to_v_lora = self.to_out_lora = None
        # Bias-free as WorldPlay's `img_attn_prope_proj`, which follows the QKV bias and H3's QKV has none.
        self.to_out_prope = nn.Linear(inner_dim, hidden_size, bias=False) if prope_branch and not branch_lora else None
        if branch_lora:
            # The branch's own sidecars over the base q, k, v and out weights, which the native attention keeps
            # reading under its own.
            self.to_q_prope_lora = LoRa(hidden_size, inner_dim, lora_rank, power=lora_power)
            self.to_k_prope_lora = LoRa(hidden_size, inner_dim, lora_rank, power=lora_power)
            self.to_v_prope_lora = LoRa(hidden_size, inner_dim, lora_rank, power=lora_power)
            self.to_out_prope_lora = LoRa(inner_dim, hidden_size, lora_rank, power=lora_power)
        else:
            self.to_q_prope_lora = self.to_k_prope_lora = self.to_v_prope_lora = self.to_out_prope_lora = None
        self.branch_mixer = BranchMixer(hidden_size, qk_norm_eps) if branch_mixer else None
        self.init_parameters()

    @torch.no_grad()
    def init_parameters(self) -> None:
        """Zero the branch projection, so the branch starts out contributing nothing; without a mixer, a block with the
        branch then equals one without it. Gated by AdaLN, the zero sits on the gate and the projection is seeded from
        the base once that is loaded (`MiniMaxH3DiT.seed_branch_from_base`)."""
        if self.to_out_prope is not None:
            nn.init.zeros_(self.to_out_prope.weight)

    @torch.no_grad()
    def seed_branch_from_base(self) -> None:
        """Start an AdaLN-gated branch's projection as the native output projection: zero on the projection and the
        gate at once would leave both without a gradient. After the base weights are loaded, which `init_parameters`
        runs before. A branch under sidecars reads `to_out` itself and needs no seed."""
        if self.branch_gated and self.to_out_prope is not None:
            assert self.to_out_prope.weight.shape == self.to_out[0].weight.shape
            self.to_out_prope.weight.copy_(self.to_out[0].weight)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb=None,
        prope_metadata=None,
        prope_strength=1.0,
        shards: SequenceShards | None = None,
        cu_seqlens: torch.Tensor | None = None,
        branch_gate: torch.Tensor | None = None,
        branch_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bases = (self.to_q, self.to_k, self.to_v)
        loras = (self.to_q_lora, self.to_k_lora, self.to_v_lora)
        # A branch that reads the bare projections shares one base GEMM with the native attention, whose sidecars'
        # outputs are then added after it.
        bare_branch = (
            isinstance(prope_metadata, ParallelPropeMetadata)
            and self.to_q_lora is not None
            and not self.branch_reads_lora
        )
        if bare_branch:
            bare = self.linears(bases, (None, None, None), hidden_states)
            downs = lora_downs(loras, hidden_states.flatten(0, -2))
            adapted = [output + lora(down).view_as(output) for output, lora, down in zip(bare, loras, downs)]
        else:
            adapted = bare = self.linears(bases, loras, hidden_states)
        query, key, value = (projection.unflatten(-1, (self.heads, -1)) for projection in adapted)
        bare_query, bare_key, bare_value = (projection.unflatten(-1, (self.heads, -1)) for projection in bare)

        if self.branch_kernels and isinstance(prope_metadata, ParallelPropeMetadata):
            assert not torch.is_grad_enabled(), "the branch kernels have no backward"
            assert self.norm_q.eps == self.norm_k.eps, (self.norm_q.eps, self.norm_k.eps)
            weights = (self.norm_q.weight, self.norm_k.weight, self.norm_q.eps, *rotary_emb, self.rotary_dim)
            stacked = prope_branch_stack(query, key, value, *weights, *prope_metadata)
            if bare_branch:
                # The kernel derives a native and a branch row from one projection; the branch rows come from a
                # second pass over the bare projections.
                branch_stacked = prope_branch_stack(bare_query, bare_key, bare_value, *weights, *prope_metadata)
                stacked = tuple(
                    torch.cat((native[:1], branch[1:])) for native, branch in zip(stacked, branch_stacked)
                )
            return self.stacked_attention(stacked, prope_metadata, shards, cu_seqlens, branch_gate)

        query, key = self.norm_q(query), self.norm_k(key)
        if bare_branch:
            bare_query, bare_key = self.norm_q(bare_query), self.norm_k(bare_key)
        else:
            bare_query, bare_key = query, key
        branch = None
        if rotary_emb is not None:
            query_rotary = apply_rotary_emb(query, *rotary_emb, self.rotary_dim)
            key_rotary = apply_rotary_emb(key, *rotary_emb, self.rotary_dim)
            if prope_metadata is None:
                query, key = query_rotary, key_rotary
            elif isinstance(prope_metadata, ParallelPropeMetadata):
                assert self.prope_branch, "branch metadata needs a model built with prope_branch"
                source = (bare_query, bare_key, bare_value)
                if branch_input is not None:
                    # The branch's own modulated input through the base projections under its own sidecars, under
                    # the native ones with `branch_reads_lora`, else bare.
                    sidecars = (None, None, None)
                    if self.to_q_prope_lora is not None:
                        sidecars = (self.to_q_prope_lora, self.to_k_prope_lora, self.to_v_prope_lora)
                    elif self.branch_reads_lora:
                        sidecars = loras
                    own = self.linears(bases, sidecars, branch_input)
                    own_query, own_key, own_value = (p.unflatten(-1, (self.heads, -1)) for p in own)
                    source = (self.norm_q(own_query), self.norm_k(own_key), own_value)
                branch = prope_branch_inputs(*source, prope_metadata, self.branch_values)
                query, key = query_rotary, key_rotary
            elif isinstance(prope_metadata, DisjointPropeMetadata):
                query, key = apply_disjoint_id_qk(
                    query, key, query_rotary, key_rotary, prope_metadata, prope_strength
                )
            elif isinstance(prope_metadata, SurfacePropeMetadata):
                query, key = apply_surface_id_qk(
                    query, key, query_rotary, key_rotary, prope_metadata, prope_strength
                )
            else:
                query, key = apply_id_bbox_qk(
                    query, key, query_rotary, key_rotary, prope_metadata, prope_strength
                )

        if branch is None:
            attention = (
                dot_product_attention(query, key, value, self.backend, shards, cu_seqlens)
                .flatten(2, 3)
                .type_as(query)
            )
            (output,) = self.linears((self.to_out[0],), (self.to_out_lora,), attention)
            return output

        stacked = tuple(torch.cat(pair, dim=0) for pair in zip((query, key, value), branch))
        return self.stacked_attention(stacked, prope_metadata, shards, cu_seqlens, branch_gate)

    def stacked_attention(self, stacked, prope_metadata, shards, cu_seqlens, branch_gate=None) -> torch.Tensor:
        """Native and branch attention from `(2, rows, heads, dim)` q, k, v, through their projections, added, mixed,
        or added under the AdaLN `branch_gate` rows.

        The two ride the batch axis of one call, so a compiled block keeps a single attention op."""
        attention = dot_product_attention(*stacked, self.backend, shards, cu_seqlens).type_as(stacked[0])
        (output,) = self.linears((self.to_out[0],), (self.to_out_lora,), attention[:1].flatten(2, 3))
        branch = prope_branch_output(attention[1:], prope_metadata, self.branch_values)
        branch_rows = branch.flatten(2, 3).flatten(0, 1)
        if self.branch_mixer is None and not self.branch_gated:
            return self.add_branch(output, branch_rows)
        if self.to_out_prope is None:
            (branch_output,) = self.linears((self.to_out[0],), (self.to_out_prope_lora,), branch_rows)
        else:
            (branch_output,) = self.linears((self.to_out_prope,), (None,), branch_rows)
        if self.branch_gated:
            assert branch_gate is not None, "a gated branch needs its gate rows"
            return output + branch_gate.unsqueeze(0) * branch_output.view_as(output)
        return self.branch_mixer(output, branch_output.view_as(output))

    def add_branch(self, output: torch.Tensor, branch_rows: torch.Tensor) -> torch.Tensor:
        """`output` plus the `(rows, inner_dim)` branch through `to_out_prope`, added in the GEMM's epilogue so the
        sum rounds once. A method so a subclass can swap the GEMM, as `linears` is."""
        return torch.addmm(output.flatten(0, 1), branch_rows, self.to_out_prope.weight.t()).view_as(output)


class TokenRefinerBlock(nn.Module):
    """Plain pre-norm block refining the projected text stream. No AdaLN, no rotary embedding."""

    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        attention_head_dim,
        ffn_dim,
        norm_eps,
        qk_norm_eps,
        lora_rank=0,
        lora_power=1.0,
        backend=None,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = Attention(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            qk_norm_eps,
            lora_rank,
            lora_power,
            backend,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = FeedForward(hidden_size, inner_dim=ffn_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cu_seqlens=cu_seqlens)
        return hidden_states + self.ff(self.norm2(hidden_states))


class TokenRefiner(nn.Module):
    """The text stream's refiner stack and its final norm."""

    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        attention_head_dim,
        ffn_dim,
        num_layers,
        norm_eps,
        qk_norm_eps,
        final_norm_eps,
        lora_rank=0,
        lora_power=1.0,
        backend=None,
    ):
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                TokenRefinerBlock(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_dim,
                    norm_eps,
                    qk_norm_eps,
                    lora_rank,
                    lora_power,
                    backend,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=final_norm_eps)
        self.gradient_checkpointing = False
        self.checkpoint_saves = DEFAULT_SAVES

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor | None = None) -> torch.Tensor:
        """`cu_seqlens` bounds each clip's text, which attends only itself; None is one clip."""
        for block in self.refiner_blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden_states = selective_checkpoint(
                    block, hidden_states, cu_seqlens, saves=self.checkpoint_saves
                )
            else:
                hidden_states = block(hidden_states, cu_seqlens)
        return self.final_norm(hidden_states)


class TransformerBlock(nn.Module):
    """Pre-norm attention and feed-forward, each modulated per row from the `(timestep, modality)` table."""

    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        attention_head_dim,
        ffn_dim,
        time_embed_dim,
        norm_eps,
        qk_norm_eps,
        lora_rank=0,
        lora_power=1.0,
        backend=None,
        *,
        rotary_dim,
        mxfp8=False,
        prope_branch=False,
        prope_branch_mixer=False,
        prope_branch_reads_lora=False,
        prope_branch_values=True,
        prope_branch_adaln=False,
        prope_branch_adaln_single=False,
        prope_branch_adaln_zero=False,
        prope_branch_lora=False,
        prope_branch_kernels=False,
        lora_ffn=False,
    ):
        super().__init__()
        attention_type, feed_forward_type = Attention, FeedForward
        # Read by `mxfp8` beside `_mxfp8_weights` below; None leaves every weight a plain bf16 parameter.
        self.fp8_scheme = None
        if mxfp8:
            # Imported only when enabled, so a bf16 model never installs the inductor fusion pass importing mxfp8
            # installs; and `mxfp8_layers` imports this module.
            from mxfp8 import Scheme

            from .mxfp8_layers import Mxfp8Attention as attention_type, Mxfp8FeedForward as feed_forward_type

            self.fp8_scheme = Scheme.MXFP8
        # The weights the MXFP8 GEMMs read, which FSDP2 can then quantize once per unshard; the feed-forward's
        # up projection is a gated `[value; gate]` stack.
        self._mxfp8_weights = (
            "attn.to_q.weight",
            "attn.to_k.weight",
            "attn.to_v.weight",
            "attn.to_out.0.weight",
            *(("attn.to_out_prope.weight",) if prope_branch and not prope_branch_lora else ()),
            "ff.net.0.proj.weight",
            "ff.net.2.weight",
        )
        # Under feed-forward sidecars the up projection is read by the LoRA GEMM, which takes the plain packed pack
        # and refuses a gated one; the two coincide while the inner width is a multiple of 128, as the released
        # 14336 is, so the stack goes undeclared.
        self._mxfp8_gated_weights = () if lora_ffn else ("ff.net.0.proj.weight",)
        if lora_ffn and mxfp8:
            assert ffn_dim % 128 == 0, "feed-forward sidecars need the GLU halves on whole 128-row tiles"
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = attention_type(
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            qk_norm_eps,
            lora_rank,
            lora_power,
            backend,
            rotary_dim,
            prope_branch=prope_branch,
            branch_mixer=prope_branch_mixer,
            branch_reads_lora=prope_branch_reads_lora,
            branch_values=prope_branch_values,
            branch_adaln=prope_branch_adaln,
            branch_adaln_single=prope_branch_adaln_single,
            branch_adaln_zero=prope_branch_adaln_zero,
            branch_lora=prope_branch_lora,
            branch_kernels=prope_branch_kernels,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = feed_forward_type(
            hidden_size, inner_dim=ffn_dim, bias=False, lora_rank=lora_rank if lora_ffn else 0, lora_power=lora_power
        )
        self.adaln_proj = AdaLayerNormModulation(
            time_embed_dim=time_embed_dim, hidden_size=hidden_size
        )
        # A branch gated by AdaLN: the gate's own projection of the timestep embedding, trained from zero.
        self.branch_gate = nn.Linear(time_embed_dim, hidden_size, bias=True) if prope_branch_adaln else None
        # The branch's own AdaLN as PixArt's adaLN-single: this block's shift, scale and gate rows, added to the
        # model's shared projection of the timestep embedding. Flat like a bias: three vectors, not a matrix.
        self.branch_table = nn.Parameter(torch.zeros(3 * hidden_size)) if prope_branch_adaln_single else None
        # The branch's own AdaLN as DiT's adaLN-Zero: this block's projection of the activated timestep embedding to
        # the branch's shift, scale and gate, trained from zero.
        self.branch_adaln = nn.Linear(time_embed_dim, 3 * hidden_size, bias=True) if prope_branch_adaln_zero else None
        self.init_parameters()

    @torch.no_grad()
    def init_parameters(self) -> None:
        """Zero the branch gate, table or AdaLN, so a gated block starts at its native attention."""
        for projection in (self.branch_gate, self.branch_adaln):
            if projection is not None:
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)
        if self.branch_table is not None:
            nn.init.zeros_(self.branch_table)

    def forward(
        self,
        hidden_states,
        modulation,
        adaln_indices,
        rotary_emb,
        prope_metadata=None,
        prope_strength=1.0,
        cu_seqlens=None,
        branch_condition=None,
        shards=None,
    ):
        """`modulation` is this block's `adaln_proj` output, any leading shape over its rows. `branch_condition` is
        the timestep embedding for a branch gated from it (activated, for one with adaLN-Zero), or the model's shared
        branch modulation for a branch with adaLN-single; all are projected here, inside the unsharded unit, as their
        parameters train."""
        six = modulation.reshape(-1, 6 * self.adaln_proj.hidden_size).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = six

        residual = hidden_states
        normalized = self.norm1(hidden_states)
        normed = normalized * (
            1.0 + scale_msa.index_select(0, adaln_indices)
        ) + shift_msa.index_select(0, adaln_indices)
        branch_gate, branch_input = None, None
        # One row per timestep, whatever the modality.
        timestep_rows = adaln_indices // MODALITY_NUM
        if self.branch_gate is not None:
            table = self.branch_gate(branch_condition.to(self.branch_gate.weight.dtype))
            branch_gate = table.index_select(0, timestep_rows)
        rows = None
        if self.branch_table is not None:
            rows = branch_condition.to(self.branch_table.dtype) + self.branch_table
        elif self.branch_adaln is not None:
            rows = self.branch_adaln(branch_condition.to(self.branch_adaln.weight.dtype))
        if rows is not None:
            rows = rows.view(-1, 3, self.adaln_proj.hidden_size).index_select(0, timestep_rows)
            shift, scale, gate = rows.unbind(1)
            branch_input = normalized * (1.0 + scale) + shift
            branch_gate = gate
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * self.attn(
            normed, rotary_emb, prope_metadata, prope_strength, shards, cu_seqlens, branch_gate, branch_input
        )

        residual = hidden_states
        normed = self.norm2(hidden_states)
        normed = normed * (
            1.0 + scale_mlp.index_select(0, adaln_indices)
        ) + shift_mlp.index_select(0, adaln_indices)
        return residual + gate_mlp.index_select(0, adaln_indices) * self.ff(normed)


class BlockGroup(nn.Module):
    """Several transformer blocks behind one module, so FSDP unshards them in one collective.

    Each unshard carries a fixed runtime cost that does not shrink with the shard.
    """

    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        # The group is the FSDP unit, so it declares its blocks' MXFP8 weights.
        schemes = {block.fp8_scheme for block in blocks}
        assert len(schemes) == 1, schemes
        (self.fp8_scheme,) = schemes
        self._mxfp8_weights = tuple(
            f"blocks.{index}.{path}" for index, block in enumerate(blocks) for path in block._mxfp8_weights
        )
        self._mxfp8_gated_weights = tuple(
            f"blocks.{index}.{path}" for index, block in enumerate(blocks) for path in block._mxfp8_gated_weights
        )

    def forward(
        self,
        hidden_states,
        modulation,
        adaln_indices,
        rotary_emb,
        prope_metadata=None,
        prope_strength=1.0,
        cu_seqlens=None,
        branch_condition=None,
        shards=None,
    ):
        for block, block_modulation in zip(
            self.blocks, modulation.unbind(0), strict=True
        ):
            hidden_states = block(
                hidden_states,
                block_modulation,
                adaln_indices,
                rotary_emb,
                prope_metadata,
                prope_strength,
                cu_seqlens,
                branch_condition,
                shards,
            )
        return hidden_states


def group_state_dict_key(key: str, group_size: int) -> str:
    """Map a flat checkpoint key onto the grouped module tree.

    `transformer_blocks.7.attn...` becomes `transformer_blocks.1.blocks.3.attn...` at group size 4.
    """
    if group_size <= 1 or not key.startswith("transformer_blocks."):
        return key
    _, index, rest = key.split(".", 2)
    position = int(index)
    return f"transformer_blocks.{position // group_size}.blocks.{position % group_size}.{rest}"


class MiniMaxH3DiT(nn.Module):
    """MiniMax-H3's 33B omni-transformer: one packed sequence of text, video and audio rows."""

    # Kept for the blueberry model Protocol; `fsdp_units` is what the trainer shards by, because
    # a grouped stack nests one wrap type inside another and sharding both is a mesh conflict.
    _fsdp2_wrap_types = [TransformerBlock, BlockGroup, TokenRefinerBlock]
    # Modules the released checkpoint stores in float32 and that must not be cast.
    _keep_in_fp32_modules = [
        "proj_in",
        "audio_proj_in",
        "time_embedder",
        "proj_out",
        "audio_proj_out",
        "rope",
    ]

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
        lora_rank: int = 0
        lora_power: float = 1.0
        attention_backend: str | None = None
        # The transformer blocks' projections, the PRoPE branch's included, and feed-forward as MXFP8 GEMMs
        # (`mxfp8_layers`); sm100 only.
        mxfp8: bool = False
        fsdp_group_size: int = 1
        # Every block gains the parallel PRoPE attention and its output projection, for mode `rel_prope_wp`.
        prope_branch: bool = False
        # Every block mixes that branch's output with the native one by a `BranchMixer` instead of adding them.
        prope_branch_mixer: bool = False
        # The branch reads the LoRA-adapted Q, K and V instead of the bare projections.
        prope_branch_reads_lora: bool = False
        # The branch carries V and its output through G as well; off, only its logits are relative.
        prope_branch_values: bool = True
        # The branch's output under a zero-initialized AdaLN gate of the timestep, instead of a mixer.
        prope_branch_adaln: bool = False
        # The branch's own AdaLN in PixArt's adaLN-single form, zero at initialization, instead of a mixer.
        prope_branch_adaln_single: bool = False
        # The branch's own AdaLN in DiT's adaLN-Zero form: a projection per block, zero at initialization.
        prope_branch_adaln_zero: bool = False
        # The branch's Q, K, V and output as the base weights under its own sidecars of `lora_rank`, instead of the
        # native sidecars and a full-rank `to_out_prope`.
        prope_branch_lora: bool = False
        # The branch's per-row transforms as `prope_kernels` Triton passes, which have no backward: inference only.
        prope_branch_kernels: bool = False
        # Sidecars of `lora_rank` on the feed-forward's up and down projections too.
        lora_ffn: bool = False

    def __init__(self, config: "MiniMaxH3DiT.Config"):
        super().__init__()
        self.config = config
        video_patch_dim = (
            config.in_channels
            * config.patch_size[0]
            * config.patch_size[1]
            * config.patch_size[2]
        )
        self.freq_dim = config.freq_dim
        lora = (config.lora_rank, config.lora_power, config.attention_backend)

        self.proj_in = nn.Linear(video_patch_dim, config.hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(
            config.audio_in_channels, config.hidden_size, bias=True
        )
        self.context_embedder = nn.Linear(
            config.text_dim, config.hidden_size, bias=True
        )
        self.time_embedder = TimestepEmbedding(
            config.freq_dim, config.time_embed_hidden_dim, config.time_embed_dim
        )
        self.rope = RotaryPosEmbed(
            config.rope_freq_dim, config.rope_theta, config.attention_head_dim
        )
        self.token_refiner = TokenRefiner(
            config.hidden_size,
            config.num_attention_heads,
            config.attention_head_dim,
            config.ffn_dim,
            config.num_refiner_layers,
            config.norm_eps,
            config.qk_norm_eps,
            config.final_norm_eps,
            *lora,
        )
        blocks = [
            TransformerBlock(
                config.hidden_size,
                config.num_attention_heads,
                config.attention_head_dim,
                config.ffn_dim,
                config.time_embed_dim,
                config.norm_eps,
                config.qk_norm_eps,
                *lora,
                rotary_dim=self.rope.rotary_dim,
                mxfp8=config.mxfp8,
                prope_branch=config.prope_branch,
                prope_branch_mixer=config.prope_branch_mixer,
                prope_branch_reads_lora=config.prope_branch_reads_lora,
                prope_branch_values=config.prope_branch_values,
                prope_branch_adaln=config.prope_branch_adaln,
                prope_branch_adaln_single=config.prope_branch_adaln_single,
                prope_branch_adaln_zero=config.prope_branch_adaln_zero,
                prope_branch_lora=config.prope_branch_lora,
                prope_branch_kernels=config.prope_branch_kernels,
                lora_ffn=config.lora_ffn,
            )
            for _ in range(config.num_layers)
        ]
        size = config.fsdp_group_size
        self.transformer_blocks = nn.ModuleList(
            blocks
            if size <= 1
            else [
                BlockGroup(blocks[at : at + size]) for at in range(0, len(blocks), size)
            ]
        )
        # Shared by every block's branch AdaLN: the timestep embedding's projection to shift, scale and gate.
        self.branch_modulation = (
            nn.Linear(config.time_embed_dim, 3 * config.hidden_size, bias=True)
            if config.prope_branch_adaln_single
            else None
        )
        if self.branch_modulation is not None:
            nn.init.zeros_(self.branch_modulation.weight)
            nn.init.zeros_(self.branch_modulation.bias)
        self.norm_out = AdaLayerNormOut(
            config.hidden_size, config.time_embed_dim, config.final_norm_eps
        )
        self.proj_out = nn.Linear(config.hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(
            config.hidden_size, config.audio_in_channels, bias=True
        )
        self.gradient_checkpointing = False
        self.checkpoint_saves = DEFAULT_SAVES
        self.fully_recomputed_blocks = 0
        self.saves_offload = HostOffload(range(0))
        self.uncheckpointed_blocks = 0

    @torch.no_grad()
    def init_parameters(self) -> None:
        """Re-seed the adapters and the rotary buffer; base weights come from the checkpoint."""
        self.rope.init_buffers()
        for module in self.modules():
            if isinstance(module, (LoRa, Attention, BranchMixer, TransformerBlock)):
                module.init_parameters()
        if self.branch_modulation is not None:
            nn.init.zeros_(self.branch_modulation.weight)
            nn.init.zeros_(self.branch_modulation.bias)

    @torch.no_grad()
    def seed_branch_from_base(self) -> None:
        """Every AdaLN-gated branch's projection from its block's loaded base weights; see `Attention`'s."""
        for module in self.modules():
            if isinstance(module, Attention):
                module.seed_branch_from_base()

    def apply_regional_compile(self, **compile_kwargs) -> None:
        """Compile repeated blocks after FSDP hooks create the actual forward inputs.

        This keeps dynamic marks identical in forward and checkpoint recomputation.
        """
        for unit in self.transformer_blocks:
            unit.forward = compile_dynamic_sequence(unit.forward, **compile_kwargs)

    def fsdp_units(self) -> list[nn.Module]:
        """The modules to shard, one collective each: the block units and the refiner blocks.

        Never a group and its own blocks: that raises `Cannot concatenate overlapping meshes`.
        """
        return [*self.transformer_blocks, *self.token_refiner.refiner_blocks]

    def modulation_projections(self) -> list[AdaLayerNormModulation]:
        """Every block's `adaln_proj`, in block order."""
        return [
            module
            for module in self.transformer_blocks.modules()
            if isinstance(module, AdaLayerNormModulation)
        ]

    @staticmethod
    def checkpoint_policy(module: nn.Module) -> bool:
        """Which modules selective activation checkpointing wraps."""
        return isinstance(module, TransformerBlock)

    def enable_gradient_checkpointing(
        self,
        saves=DEFAULT_SAVES,
        uncheckpointed_blocks: int = 0,
        fully_recomputed_blocks: int = 0,
        offloaded_blocks: int = 0,
    ) -> None:
        """Recompute blocks in the backward pass, keeping the ops named by `saves`.

        Front to back, the first `fully_recomputed_blocks` entries of `transformer_blocks` recompute the `saves` ops
        too, the next `offloaded_blocks` keep them in pinned host memory, the recomputed units after those keep them on
        the device, and the last `uncheckpointed_blocks` keep every activation. A device save lives until the backward
        reaches its unit, so those sit in the recomputed units the backward reaches first."""
        units = len(self.transformer_blocks)
        if not 0 <= uncheckpointed_blocks <= units:
            raise ValueError(f"`uncheckpointed_blocks` must be within [0, {units}], got {uncheckpointed_blocks}.")
        if not 0 <= fully_recomputed_blocks <= units - uncheckpointed_blocks:
            raise ValueError(
                f"`fully_recomputed_blocks` must be within [0, {units - uncheckpointed_blocks}] beside "
                f"{uncheckpointed_blocks} uncheckpointed blocks, got {fully_recomputed_blocks}."
            )
        offloadable = units - uncheckpointed_blocks - fully_recomputed_blocks
        if not 0 <= offloaded_blocks <= offloadable:
            raise ValueError(
                f"`offloaded_blocks` must be within [0, {offloadable}] beside {uncheckpointed_blocks} uncheckpointed "
                f"and {fully_recomputed_blocks} fully recomputed blocks, got {offloaded_blocks}."
            )
        if offloaded_blocks > 0 and not saves:
            raise ValueError("`offloaded_blocks` offloads the `saves` ops, and none are named.")
        self.gradient_checkpointing = True
        self.checkpoint_saves = tuple(saves)
        self.fully_recomputed_blocks = fully_recomputed_blocks
        self.saves_offload = HostOffload(range(fully_recomputed_blocks, fully_recomputed_blocks + offloaded_blocks))
        self.uncheckpointed_blocks = uncheckpointed_blocks
        self.token_refiner.gradient_checkpointing = True
        self.token_refiner.checkpoint_saves = tuple(saves)

    @property
    def recomputed_units(self) -> int:
        """How many leading `transformer_blocks` units a grad-recording forward recomputes in the backward pass.

        The retained units are the trailing ones: the backward frees them first, so the recomputes that follow it
        run with the least activation memory still alive."""
        if not self.gradient_checkpointing:
            return 0
        return len(self.transformer_blocks) - self.uncheckpointed_blocks

    def unit_modulations(
        self, temb: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, ...]:
        """Every block's `adaln_proj(temb)` in `dtype`, one `(unit blocks, timesteps, width)` per unit.

        Sharded, each rank projects every rank's `temb` through its own rows and an all-to-all returns
        the columns, so the weights (40% of the model, read for three rows) are never gathered."""
        linears = [projection.linear for projection in self.modulation_projections()]
        sharded = isinstance(linears[0].weight, DTensor)
        if sharded:
            # `all_gather_into_tensor` is not differentiable, so nothing upstream of it may train.
            assert not temb.requires_grad, (
                "sharded AdaLN drops the gradient of the timestep embedder"
            )
            assert not any(
                p.requires_grad for linear in linears for p in linear.parameters()
            ), "sharded AdaLN drops the gradient of `adaln_proj`"
            assert linears[0].weight.placements[-1] == Shard(0), linears[
                0
            ].weight.placements
            mesh = linears[0].weight.device_mesh
            group = mesh.get_group(mesh.ndim - 1)
            world = group.size()
            assert (
                linears[0].weight.to_local().shape[0] * world == linears[0].out_features
            ), "uneven row shards"
            # Each rank samples its own noise levels; all must pass as many, checked on device.
            levels = torch.full((1,), temb.shape[0], device=temb.device)
            every_levels = levels.new_empty(world)
            torch.distributed.all_gather_into_tensor(every_levels, levels, group=group)
            torch._assert_async(
                (every_levels == levels).all(),
                "ranks passed different numbers of noise levels",
            )
            every_temb = temb.new_empty((world, *temb.shape))
            torch.distributed.all_gather_into_tensor(
                every_temb, temb.contiguous(), group=group
            )
        # The activation runs at `temb`'s own float32 precision and only its result is cast down:
        # every block reads the same `temb`, so an early rounding biases them all identically.
        activated = nn.functional.silu(every_temb if sharded else temb).to(dtype)
        if not sharded:
            projections = torch.stack([linear(activated) for linear in linears])
        else:
            local = torch.stack(
                [
                    nn.functional.linear(
                        activated,
                        linear.weight.to_local().to(dtype),
                        linear.bias.to_local().to(dtype),
                    )
                    for linear in linears
                ],
                dim=1,
            )
            # `local[s]` is rank s's `temb` through this rank's rows; afterwards `exchanged[s]` is this
            # rank's `temb` through rank s's rows, which are its columns from `s * rows` on.
            exchanged = torch.empty_like(local)
            torch.distributed.all_to_all_single(exchanged, local, group=group)
            projections = exchanged.permute(1, 2, 0, 3).flatten(2)
        counts = [
            len(unit.blocks) if isinstance(unit, BlockGroup) else 1
            for unit in self.transformer_blocks
        ]
        return projections.split(counts)

    def lora_parameters(self) -> list[nn.Parameter]:
        """Every adapter parameter, which is the whole trainable set of a LoRA run."""
        return [p for name, p in self.named_parameters() if ADAPTER_NAME.search(name)]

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
        prope_metadata: PropeMetadata
        | SurfacePropeMetadata
        | DisjointPropeMetadata
        | ParallelPropeMetadata
        | None = None,
        prope_strength: float | torch.Tensor = 1.0,
        cu_seqlens: torch.Tensor | None = None,
        text_cu_seqlens: torch.Tensor | None = None,
        sequence_group: torch.distributed.ProcessGroup | None = None,
    ) -> DiTOutput:
        """One denoising evaluation of the packed sequence.

        `timestep` holds the distinct noise levels; `timestep_indices` maps every row onto one. `cu_seqlens` and
        `text_cu_seqlens`, int32 `(clips + 1,)`, bound the clips packed in the sequence's rows and in the text stream,
        so each clip attends only itself, in the blocks and in the refiner alike; None for both is one clip. With
        `sequence_group`, every rank of it passes the same inputs and gets the same outputs, and each carries only its
        `SequenceShards` rows through the blocks: the inference-only context parallelism that spreads one request over
        several cards.
        """
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(
                f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}."
            )
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (
            sequence_length,
        ):
            raise ValueError(
                "`token_tags` and `timestep_indices` must match `position_ids` in length."
            )
        if (cu_seqlens is None) != (text_cu_seqlens is None):
            raise ValueError("`cu_seqlens` and `text_cu_seqlens` bound the same clips; pass both or neither.")
        if cu_seqlens is not None and cu_seqlens.shape != text_cu_seqlens.shape:
            raise ValueError(
                f"{cu_seqlens.shape[0] - 1} clips in the rows, {text_cu_seqlens.shape[0] - 1} in the text."
            )
        if not isinstance(prope_strength, torch.Tensor) and prope_strength == 0:
            prope_metadata = None
        if isinstance(prope_metadata, ParallelPropeMetadata):
            if not self.config.prope_branch:
                raise ValueError("Parallel PRoPE metadata needs a model built with `prope_branch`.")
            # The zero-initialized branch projection takes the place of a warmup, so only full strength is defined.
            if isinstance(prope_strength, torch.Tensor) or prope_strength != 1.0:
                raise ValueError("The parallel PRoPE branch runs only at host strength 1.0.")
        elif prope_metadata is not None and self.config.prope_branch:
            raise ValueError("A model with the PRoPE branch takes only parallel PRoPE metadata.")

        rotary_emb = self.rope(position_ids)

        # Each stream is aligned with its projection's own dtype: the checkpoint keeps the patch
        # projections in float32 while the block stack is bfloat16. Text sets the packed dtype.
        video_embeds = self.proj_in(hidden_states.to(parameter_dtype(self.proj_in)))
        audio_embeds = self.audio_proj_in(
            audio_hidden_states.to(parameter_dtype(self.audio_proj_in))
        )
        text_embeds = self.context_embedder(
            encoder_hidden_states.to(parameter_dtype(self.context_embedder))
        )
        text_embeds = self.token_refiner(text_embeds, text_cu_seqlens)

        # In place on a buffer with no autograd history: the out-of-place form clones the whole
        # packed tensor per modality and keeps all four alive for the backward pass.
        packed = text_embeds.new_zeros(
            (text_embeds.shape[0], sequence_length, text_embeds.shape[-1])
        )
        packed.index_copy_(1, text_indices, text_embeds)
        packed.index_copy_(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed.index_copy_(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = timestep_embedding(timestep, self.freq_dim)
        temb = self.time_embedder(temb.to(parameter_dtype(self.time_embedder)))
        adaln_indices = timestep_indices * MODALITY_NUM + token_tags

        shards = None
        if sequence_group is not None:
            # Every block op but attention is row-wise, so slicing the rows here is exact up to kernel choice.
            assert prope_metadata is None, "PRoPE metadata addresses the whole sequence"
            assert cu_seqlens is None, "a sequence spread over several cards is one clip"
            assert not torch.is_grad_enabled(), "the sequence-parallel attention has no backward"
            shards = SequenceShards.split(sequence_length, sequence_group)
            begin = sum(shards.rows[: sequence_group.rank()])
            local_rows = slice(begin, begin + shards.rows[sequence_group.rank()])
            packed, adaln_indices = packed[:, local_rows], adaln_indices[local_rows]
            rotary_emb = tuple(table[local_rows] for table in rotary_emb)

        modulations = self.unit_modulations(temb, packed.dtype)
        branch_condition = temb
        if self.branch_modulation is not None:
            activated = nn.functional.silu(temb).to(parameter_dtype(self.branch_modulation))
            branch_condition = self.branch_modulation(activated)
        elif self.config.prope_branch_adaln_zero:
            # Each block projects the activated embedding, as its own `adaln_proj` does.
            branch_condition = nn.functional.silu(temb)
        for index, (block, modulation) in enumerate(
            zip(self.transformer_blocks, modulations, strict=True)
        ):
            if torch.is_grad_enabled() and index < self.recomputed_units:
                packed = selective_checkpoint(
                    block,
                    packed,
                    modulation,
                    adaln_indices,
                    rotary_emb,
                    prope_metadata,
                    prope_strength,
                    cu_seqlens,
                    branch_condition,
                    saves=() if index < self.fully_recomputed_blocks else self.checkpoint_saves,
                    offload=(self.saves_offload, index) if index in self.saves_offload.units else None,
                )
            else:
                packed = block(
                    packed,
                    modulation,
                    adaln_indices,
                    rotary_emb,
                    prope_metadata,
                    prope_strength,
                    cu_seqlens,
                    branch_condition,
                    shards=shards,
                )
        if shards is not None:
            # An all-gather of uneven shards, sent as an all-to-all of this rank's rows to every rank: gloo has no
            # uneven all-gather.
            size = sequence_group.size()
            gathered = packed.new_empty((1, sequence_length, packed.shape[-1]))
            torch.distributed.all_to_all_single(
                gathered[0],
                packed[0].repeat(size, 1),
                output_split_sizes=list(shards.rows),
                input_split_sizes=[packed.shape[1]] * size,
                group=sequence_group,
            )
            packed = gathered

        # Each head keeps one modality's rows and `norm_out` is row-wise, so selecting before it is
        # the same arithmetic over fewer rows. Projecting first spends every row on the audio head.
        video_rows = self.norm_out(
            packed.index_select(1, video_indices),
            temb,
            timestep_indices.index_select(0, video_indices),
        )
        audio_rows = self.norm_out(
            packed.index_select(1, audio_indices),
            temb,
            timestep_indices.index_select(0, audio_indices),
        )
        return DiTOutput(
            sample=self.proj_out(video_rows.to(parameter_dtype(self.proj_out))),
            audio_sample=self.audio_proj_out(
                audio_rows.to(parameter_dtype(self.audio_proj_out))
            ),
        )
