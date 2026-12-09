"""Reading the converted MiniMax-H3 checkpoint into a model, sharded or not.

The sharded path follows mvecset's `init_from_ckpt`: rank 0 reads the shards once and
`broadcast_from_rank0` scatters them, so no rank ever materializes the full 61.7 GB.
"""

import json
import pathlib
import resource
from collections.abc import Collection

import torch
import torch.nn as nn
from safetensors.torch import load_file

from .dit import MiniMaxH3DiT, group_state_dict_key
from .lora import ADAPTER_NAME

# Written by the conversion script; the rest of the JSON is diffusers bookkeeping.
CONFIG_FILE = "config.json"


def lift_data_limit() -> None:
    """Raise this process's RLIMIT_DATA soft limit to its hard limit, before any checkpoint is memory-mapped.

    Safetensors maps shards privately, which RLIMIT_DATA counts. SLURM propagates the login node's 64 GiB soft limit
    into jobs, which the 61.7 GB DiT only just fits under and the 66 GB Qwen3-VL does not."""
    resource.setrlimit(resource.RLIMIT_DATA, (resource.getrlimit(resource.RLIMIT_DATA)[1],) * 2)


def read_config(directory: str | pathlib.Path, **overrides) -> MiniMaxH3DiT.Config:
    """Build a `Config` from a converted `transformer/` folder, applying any overrides."""
    raw = json.loads((pathlib.Path(directory) / CONFIG_FILE).read_text())
    fields = {f.name for f in MiniMaxH3DiT.Config.__dataclass_fields__.values()}
    known = {key: value for key, value in raw.items() if key in fields}
    if "patch_size" in known:
        known["patch_size"] = tuple(known["patch_size"])
    return MiniMaxH3DiT.Config(**{**known, **overrides})


def shard_paths(directory: str | pathlib.Path) -> list[pathlib.Path]:
    """The checkpoint's safetensors shards, in index order."""
    directory = pathlib.Path(directory)
    paths = sorted(directory.glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"No safetensors shards under {directory}.")
    return paths


def read_state_dict(
    directory: str | pathlib.Path, group_size: int = 1, device: torch.device | None = None
) -> dict[str, torch.Tensor]:
    """Every shard of a converted checkpoint, merged, keyed for the live module tree.

    The checkpoint is flat; `group_size` rewrites the block indices when the model groups blocks. `device` reads each
    shard straight onto it (`read_shard`); unset leaves the tensors memory-mapped on the host.
    """
    state: dict[str, torch.Tensor] = {}
    for path in shard_paths(directory):
        state.update(load_file(str(path)) if device is None else read_shard(path, device))
    if group_size <= 1:
        return state
    return {group_state_dict_key(key, group_size): value for key, value in state.items()}


SAFETENSORS_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}


def read_shard(
    path: pathlib.Path, device: torch.device, names: Collection[str] | None = None
) -> dict[str, torch.Tensor]:
    """One shard's tensors on `device`, or only those in `names`, as views of a single copy of the bytes holding them.

    One sequential read into pinned memory and one copy: on Lustre, moving memory-mapped tensors one by one runs at
    about 1 GB/s, this at several (claude_tmp_code/b200_fa4/infer/probe_fast_load.py). `names` narrows the read to the
    span from the first of them to the last. A tensor whose offset into the span is not a multiple of its element size
    is copied out instead of viewed."""
    with open(path, "rb", buffering=0) as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_size))
        header.pop("__metadata__", None)
        if names is not None:
            header = {name: header[name] for name in names}
        assert header, path
        span_begin = min(info["data_offsets"][0] for info in header.values())
        span_end = max(info["data_offsets"][1] for info in header.values())
        handle.seek(8 + header_size + span_begin)
        data = torch.empty(span_end - span_begin, dtype=torch.uint8, pin_memory=True)
        buffer = memoryview(data.numpy())
        filled = 0
        while filled < len(buffer):
            read = handle.readinto(buffer[filled:])
            assert read, f"{path}: ended at byte {filled} of {len(buffer)}"
            filled += read
    data = data.to(device)
    tensors = {}
    for name, info in header.items():
        begin, end = (offset - span_begin for offset in info["data_offsets"])
        dtype = SAFETENSORS_DTYPES[info["dtype"]]
        raw = data[begin:end] if begin % dtype.itemsize == 0 else data[begin:end].clone()
        tensors[name] = raw.view(dtype).view(info["shape"])
    return tensors


def assert_only_adapters_missing(missing: list[str], unexpected: list[str]) -> None:
    """A base checkpoint may only be short of adapter parameters; anything else is a silent half-load."""
    if unexpected:
        raise ValueError(f"Checkpoint holds {len(unexpected)} keys the model does not: {unexpected[:4]}")
    stray = [key for key in missing if not ADAPTER_NAME.search(key)]
    if stray:
        raise ValueError(f"Checkpoint is missing {len(stray)} non-adapter keys: {stray[:4]}")


def load_unsharded(
    model: MiniMaxH3DiT, directory: str | pathlib.Path, group_size: int = 1, device: torch.device | None = None
) -> None:
    """Load a checkpoint into a model that is not sharded, its tensors placed on `device` or left on the host."""
    state = read_state_dict(directory, group_size, device)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    assert_only_adapters_missing(list(missing), list(unexpected))


def load_sharded(model: nn.Module, directory: str | pathlib.Path, rank: int, group_size: int = 1) -> None:
    """Load into an already-sharded FSDP2 model, reading the shards on rank 0 only.

    Call after `fully_shard` and after `init_parameters`, which seeds the adapters this overwrites
    nothing of.
    """
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

    state = read_state_dict(directory, group_size) if rank == 0 else {}
    result = set_model_state_dict(
        model,
        model_state_dict=state,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True, strict=False),
    )
    assert_only_adapters_missing(list(result.missing_keys), list(result.unexpected_keys))
