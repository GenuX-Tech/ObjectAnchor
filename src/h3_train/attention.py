"""Attention backend selection for the MiniMax-H3 DiT: FA4 on Blackwell (sm100), SDPA on any other card.

One clip packs into a single unmasked attention document; several clips packed in one sequence are as many documents,
each attending only itself, which FA4 and the inter-sequence `varlen` kernel take as `cu_seqlens` boundaries. Both
sm100 kernels are torch custom ops, so a compiled block keeps attention in its graph.

A sequence split row-wise over a process group attends through Ulysses context parallelism: an all-to-all trades each
rank's rows of every head for every row of its share of the heads, the backend runs on those, and a second all-to-all
trades back. Heads are independent, so each one still sees the whole sequence."""

from typing import NamedTuple

import torch

# FA4 and the varlen kernel are sm100-only and come from Meshy's monorepo; on A800 (sm80) only SDPA is used.
try:
    from flash_attn.cute import flash_fwd_sm100
    from flash_attn.cute import interface as fa4_interface
    from MeshyLearning.nn.flash_attn.fa4_op import flash_attn_func, flash_attn_varlen_func
    from MeshyLearning.nn.inter_sequence_attn.inter_sequence import varlen_sdpa
    HAVE_FA4 = True
except ImportError:
    HAVE_FA4 = False
from torch.distributed.distributed_c10d import _resolve_process_group

BACKENDS = ("fa4", "varlen", "sdpa")


class SequenceShards(NamedTuple):
    """One packed sequence split row-wise over a process group: rank `r` holds the `rows[r]` rows after `sum(rows[:r])`.

    Only a name and ints, so a compiled block guards on it as a constant and the collectives stay inside one opaque op.
    """

    group_name: str
    rows: tuple[int, ...]

    @classmethod
    def split(cls, length: int, group: torch.distributed.ProcessGroup) -> "SequenceShards":
        """Balanced contiguous shards: the first `length % size` ranks take one row more."""
        size = group.size()
        assert length >= size, (length, size)
        rows = tuple(length // size + (rank < length % size) for rank in range(size))
        assert sum(rows) == length, (rows, length)
        return cls(group.group_name, rows)


@torch.library.custom_op("h3_train::ulysses_attention", mutates_args=(), device_types="cuda")
def ulysses_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, backend: str, group_name: str, rows: list[int]
) -> torch.Tensor:
    """`dot_product_attention` over the rows of every rank in the group; this rank's `(1, rows, heads, dim)` in, out."""
    group = _resolve_process_group(group_name)
    size, rank = group.size(), group.rank()
    batch, local_rows, heads, head_dim = query.shape
    assert batch == 1, "one packed document"
    assert local_rows == rows[rank], (local_rows, rows)
    assert heads % size == 0, f"{heads} heads do not split over {size} ranks"
    group_heads = heads // size

    def gather_rows(tensor: torch.Tensor) -> torch.Tensor:
        # Head-group-major, so destination `j` receives one contiguous block: this rank's rows of its heads.
        send = tensor[0].unflatten(1, (size, group_heads)).transpose(0, 1).contiguous()
        received = tensor.new_empty((sum(rows), group_heads, head_dim))
        torch.distributed.all_to_all_single(
            received, send.flatten(0, 1), output_split_sizes=rows, input_split_sizes=[local_rows] * size, group=group
        )
        return received[None]

    attention = dot_product_attention(gather_rows(query), gather_rows(key), gather_rows(value), backend)
    received = attention.new_empty((size * local_rows, group_heads, head_dim))
    torch.distributed.all_to_all_single(
        received, attention[0].contiguous(), output_split_sizes=[local_rows] * size, input_split_sizes=rows, group=group
    )
    # Block `j` holds head group `j` of this rank's rows; the head order is restored by putting the groups side by side.
    return received.unflatten(0, (size, local_rows)).transpose(0, 1).flatten(1, 2)[None]


@ulysses_attention.register_fake
def _(query, key, value, backend, group_name, rows):
    return torch.empty_like(query)


def set_fa4_exp2_emulation(period: int) -> None:
    """How many of FA4's exp2 its dense head-dim-128 forward computes by polynomial on the FMA pipes instead of on the
    MUFU: of every `period` scores, the last four (FA4's `ex2_emu_freq`, which it sets to 10; 0 emulates none).

    The forward reads the choice from a table of `flash_fwd_sm100` when it compiles, so this runs before the
    process's first FA4 forward, and only the dense kernel a single-clip DiT attention runs is changed."""
    assert period >= 0, period
    if not HAVE_FA4:
        return
    assert not fa4_interface._flash_attn_fwd.compile_cache.cache, "an FA4 forward compiled before the choice was made"
    # (2-CTA, causal, padded head dim, sm103): the dense non-causal head-dim-128 forward on sm100.
    flash_fwd_sm100._TUNING_CONFIG[(True, False, 128, False)]["ex2_emu_freq"] = period


def available_backend(device: torch.device) -> str:
    """`"fa4"` on an sm100 card, where neither sm100 kernel may fall back; `"sdpa"` anywhere else."""
    if HAVE_FA4 and device.type == "cuda" and torch.cuda.get_device_properties(device).major == 10:
        return "fa4"
    return "sdpa"


def flattened_documents(
    cu_seqlens: torch.Tensor | None, batch: int, sequence: int, device: torch.device
) -> torch.Tensor:
    """The boundaries of every batch row's documents over the `batch * sequence` rows flattened, int32.

    None is one document per row. Made on device from Python ints and `cu_seqlens`, so no host-to-device copy."""
    rows = torch.arange(0, (batch + 1) * sequence, sequence, dtype=torch.int32, device=device)
    if cu_seqlens is None:
        return rows
    return torch.cat([(cu_seqlens[:-1] + rows[:-1, None]).flatten(), rows[-1:]])


def dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    backend: str | None = None,
    shards: SequenceShards | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Self-attention within each document of each batch row. `(batch, sequence, heads, head_dim)` in and out.

    `cu_seqlens`, int32 `(documents + 1,)` from 0 to `sequence`, splits every batch row alike; None is one document.
    FA4 and the varlen kernel take this layout directly; SDPA wants heads second, hence the transposes. With `shards`,
    the sequence axis holds this rank's rows only, and the batch row is the whole sequence over the group's ranks.
    """
    assert query.shape == key.shape, (query.shape, key.shape)
    assert query.shape == value.shape, (query.shape, value.shape)
    if cu_seqlens is not None:
        assert cu_seqlens.dtype == torch.int32, cu_seqlens.dtype
        assert cu_seqlens.ndim == 1, cu_seqlens.shape
    if backend is None:
        backend = available_backend(query.device)
    batch, sequence = query.shape[:2]

    if shards is not None:
        assert cu_seqlens is None, "a sharded sequence is one document"
        return ulysses_attention(query, key, value, backend, shards.group_name, list(shards.rows))

    if backend == "fa4":
        if cu_seqlens is None:
            return flash_attn_func(query, key, value, softmax_scale=None, causal=False)
        bounds = flattened_documents(cu_seqlens, batch, sequence, query.device)
        # The row length bounds every document, and unlike the longest one it is no new host value per step.
        output = flash_attn_varlen_func(
            query.flatten(0, 1), key.flatten(0, 1), value.flatten(0, 1), bounds, bounds, sequence, sequence
        )
        return output.unflatten(0, (batch, sequence))

    if backend == "varlen":
        bounds = flattened_documents(cu_seqlens, batch, sequence, query.device)
        output = varlen_sdpa(
            query.flatten(0, 1), key.flatten(0, 1), value.flatten(0, 1), bounds, max_seqlen_k=sequence
        )
        return output.unflatten(0, (batch, sequence))

    if backend == "sdpa":
        mask = None
        if cu_seqlens is not None:
            # Quadratic in the rows: a fallback off sm100 and the CPU reference, never a training path.
            document = torch.searchsorted(
                cu_seqlens[1:], torch.arange(sequence, dtype=torch.int32, device=query.device), right=True
            )
            mask = document[:, None] == document[None, :]
        output = torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask=mask, is_causal=False
        )
        return output.transpose(1, 2)

    raise ValueError(f"Unknown attention backend {backend!r}; expected one of {BACKENDS}.")
