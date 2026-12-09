"""Selective activation checkpointing: recompute the cheap ops, keep the expensive ones.

Recomputing a whole block re-runs its GEMMs and its attention, which for this model is 27% of
every step's arithmetic. Pinning those and recomputing only the memory-bound work around them
is the same math for a fraction of the recompute. What is kept can wait in pinned host memory
instead (`HostOffload`), which frees its device memory between the forward and the backward.
"""

import functools

import torch
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

# Host slots start on page boundaries, so each copy is one transfer of whole pages.
HOST_SLOT_ALIGNMENT = 4096

# Matched against the op's qualified name rather than by identity, so one marker covers an op
# under any namespace, e.g. `_meshylearning_fa4._flash_attn_forward.default`.
SAVE_GROUPS = {
    # One (rows, inner_dim) tensor per block, and the most expensive thing to re-run.
    "attention": (
        "_flash_attn_forward",
        ".varlen_sdpa.",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_flash_attention_forward",
    ),
    # Cheaper to re-run per byte saved: the SwiGLU pre-activation alone is 4x the hidden width.
    "matmul": ("aten.mm", "aten.addmm", "aten.bmm", "aten._scaled_mm"),
}
DEFAULT_SAVES = ("attention",)


def _markers(groups) -> tuple[str, ...]:
    unknown = set(groups) - set(SAVE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown checkpoint save groups {sorted(unknown)}; have {sorted(SAVE_GROUPS)}.")
    return tuple(marker for group in groups for marker in SAVE_GROUPS[group])


def _policy(markers, context, op, *args, **kwargs) -> CheckpointPolicy:
    name = str(op)
    if any(marker in name for marker in markers):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def checkpoint(function, *args, saves=DEFAULT_SAVES, offload: tuple["HostOffload", int] | None = None):
    """Checkpoint `function`, keeping the ops named by `saves` rather than recomputing them.

    An empty `saves` recomputes the whole block, which is the cheapest in memory. `offload`, a `HostOffload` and the
    unit `function` is in it, keeps them in pinned host memory instead of on the device.
    """
    if not saves:
        assert offload is None, "a full recompute keeps nothing to offload"
        return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=False)
    policy = functools.partial(_policy, _markers(saves))
    context_fn = functools.partial(create_selective_checkpoint_contexts, policy)
    if offload is None:
        return torch.utils.checkpoint.checkpoint(function, *args, use_reentrant=False, context_fn=context_fn)
    host_offload, unit = offload
    return host_offload.checkpoint(unit, function, *args, context_fn=context_fn)


class HostOffload:
    """What selective checkpointing keeps in the block units `units`, held in pinned host memory from a unit's forward
    to its backward, so that it neither occupies the device between the two nor is recomputed.

    Every copy runs on one side stream, which orders a slot's reload in one backward before its rewrite in the next
    forward. The host never waits on a copy; the compute stream waits for a unit's copies to host at the end of its
    forward, and for its reload before its backward. While the backward runs a unit it reloads the unit it reaches
    next, so only the first unit it reaches waits for its own reload.
    """

    def __init__(self, units: range) -> None:
        assert units.step == 1, units
        self.units = units
        self.stream: torch.cuda.Stream | None = None
        # Per position among a unit's saves, one pinned buffer holding every unit's slot side by side.
        self.pools: list[torch.Tensor] = []
        # Per unit between its forward and its reload, the host slot of each save, in the order the forward made them.
        self.saved: dict[int, list[torch.Tensor]] = {}
        # Per unit between its reload and its backward, the device copies of its saves and the event that fills them.
        self.reloads: dict[int, tuple[list[torch.Tensor], torch.cuda.Event]] = {}
        # The running unit's offloaded device tensors, held until the compute stream has waited on their copies.
        self.copying: list[torch.Tensor] = []
        self.running_unit: int | None = None

    def checkpoint(self, unit: int, function, *args, context_fn):
        """`torch.utils.checkpoint` of `function`, the unit `unit`, under the selective-checkpoint `context_fn`."""
        assert unit in self.units, (unit, self.units)
        assert unit not in self.reloads, f"unit {unit}'s reload outlived its backward"
        self.saved[unit] = []

        def region(*region_args):
            # The checkpoint packs its own inputs through the same hooks before it calls this; they stay where they are.
            self.running_unit = unit
            try:
                return function(*region_args)
            finally:
                self.running_unit = None

        with torch.autograd.graph.saved_tensors_hooks(self._offload, self._reload_saved):
            output = torch.utils.checkpoint.checkpoint(
                region, *args, use_reentrant=False, context_fn=context_fn, respect_saved_tensors_hooks=True
            )
        if self.copying:
            # Freed behind a compute-stream wait, their memory is reusable at once in stream order. Freed under
            # `record_stream`, it waits on the copy's event while the host runs ahead, and the device segments grow.
            torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)
            self.copying.clear()
        return output

    def _offload(self, tensor: torch.Tensor) -> torch.Tensor | tuple[int, int]:
        """Pack hook: copy a kept tensor into its host slot on the side stream, behind the kernel that wrote it."""
        unit = self.running_unit
        if unit is None:
            return tensor
        assert tensor.is_cuda, f"offloading takes device tensors, got one on {tensor.device}"
        assert tensor.is_contiguous(), "offloading takes contiguous tensors, as the attention ops return them"
        saved = self.saved[unit]
        host = self._host_slot(unit, len(saved), tensor)
        if self.stream is None:
            self.stream = torch.cuda.Stream(tensor.device)
        self.stream.wait_stream(torch.cuda.current_stream(tensor.device))
        with torch.cuda.stream(self.stream):
            host.copy_(tensor, non_blocking=True)
        self.copying.append(tensor)
        saved.append(host)
        return unit, len(saved) - 1

    def _host_slot(self, unit: int, position: int, tensor: torch.Tensor) -> torch.Tensor:
        """The slot `tensor` is copied into, shaped as it is; a pool whose slots are too small is replaced."""
        assert position <= len(self.pools), (position, len(self.pools))
        size = tensor.numel() * tensor.element_size()
        aligned = -(-size // HOST_SLOT_ALIGNMENT) * HOST_SLOT_ALIGNMENT
        units = len(self.units)
        if position == len(self.pools) or self.pools[position].numel() < units * aligned:
            # The pinned allocator rounds every block up to a power of two, so the pool takes the whole block and its
            # slots share the slack. A pool replaced mid-forward lives on in the slots already filled from it.
            pool = torch.empty(1 << (units * aligned - 1).bit_length(), dtype=torch.uint8, pin_memory=True)
            if position == len(self.pools):
                self.pools.append(pool)
            else:
                self.pools[position] = pool
        slot_size = self.pools[position].numel() // units // HOST_SLOT_ALIGNMENT * HOST_SLOT_ALIGNMENT
        assert slot_size >= aligned, (slot_size, aligned)
        offset = (unit - self.units.start) * slot_size
        return self.pools[position][offset : offset + size].view(tensor.dtype).view(tensor.shape)

    def _reload(self, unit: int) -> None:
        """Start copying a unit's saves back to the device, into memory taken on the compute stream."""
        assert unit not in self.reloads, f"unit {unit} is already reloading"
        hosts = self.saved.pop(unit)
        compute = torch.cuda.current_stream(self.stream.device)
        tensors = [torch.empty(host.shape, dtype=host.dtype, device=self.stream.device) for host in hosts]
        # Kernels queued on the compute stream may still read the memory the new tensors were given.
        self.stream.wait_stream(compute)
        with torch.cuda.stream(self.stream):
            for tensor, host in zip(tensors, hosts, strict=True):
                tensor.copy_(host, non_blocking=True)
        self.reloads[unit] = (tensors, self.stream.record_event())

    def _reload_saved(self, packed) -> torch.Tensor:
        """Unpack hook: a kept tensor back on the device, the compute stream waiting on its copy alone."""
        if isinstance(packed, torch.Tensor):
            return packed
        unit, position = packed
        if unit not in self.reloads:
            self._reload(unit)
        tensors, copied = self.reloads[unit]
        torch.cuda.current_stream(self.stream.device).wait_event(copied)
        if position == 0 and unit - 1 in self.units:
            # The backward reaches the previous unit next, so its reload overlaps this unit's recompute and backward.
            self._reload(unit - 1)
        if position == len(tensors) - 1:
            del self.reloads[unit]
        return tensors[position]


def saved_op_names(function, *args, saves=DEFAULT_SAVES) -> list[str]:
    """Which ops the policy would pin for one call. For probes, not training."""
    seen: list[str] = []
    markers = _markers(saves)

    class Recorder(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, call_args=(), call_kwargs=None):
            if _policy(markers, None, func) is CheckpointPolicy.MUST_SAVE:
                seen.append(str(func))
            return func(*call_args, **(call_kwargs or {}))

    with Recorder():
        function(*args)
    return list(dict.fromkeys(seen))
