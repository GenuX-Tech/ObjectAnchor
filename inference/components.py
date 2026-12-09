"""Inference-only helpers extracted from the original model implementation."""
import pathlib
from fractions import Fraction
from typing import Any, Literal

import av
import numpy as np
import torch
from safetensors.torch import load_file
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from h3_train import MiniMaxH3DiT, load_unsharded, read_config
from h3_train.lora import ADAPTER_NAME
from h3_train.instance_identity import IDENTITY_DIM, RANDOM_PHASE_VERSION
from h3_train.prope import (
    BRANCH_GEOMETRY_DIM, select_geo_indices, select_surface_geo_indices,
    DisjointPropeMetadata, ParallelPropeMetadata, PropeMetadata, SurfacePropeMetadata,
)
from h3_train.packing import CONTROL_TIMES, control_on_target_time
from h3_train.pipeline.references import MiniMaxH3ImageReference, MiniMaxH3VideoReference

ADAPTER_FILE = "{adapter}.safetensors"
RUN_CONFIG_FILE = "run_config.json"
HOST_KEYS = ("num_condition_video_rows", "clip_target_rows", "clip_audio_rows")

class PropeConfig(BaseModel):
    """A shared geometric channel budget and an optimizer-step warmup."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["none", "camera", "bbox", "rel_cam_rope", "3D_point_rope", "rel_prope_wp"] = "none"
    geometry_dim: int = Field(default=64, gt=0, multiple_of=4)
    surface_dim: int = Field(default=36, gt=0, multiple_of=6)
    identity_dim: int = Field(default=12, gt=0, multiple_of=2)
    identity_encoding: Literal["legacy", "separate_random", "uniform_slots"] = "legacy"
    identity_phase_version: str = RANDOM_PHASE_VERSION
    # `uniform_slots`: points evenly around the circle, background on slot 0.
    identity_slots: int = Field(default=100, ge=2)
    # Metres. An object farther than this from a latent's camera gives up its coverage in that latent: the geometry's
    # translation grows with the distance, and the branch's gradients with it. None keeps every object.
    max_object_distance: float | None = Field(default=None, gt=0)
    strength: float = Field(default=1.0, ge=0.0, le=1.0)
    warmup_steps: int = Field(default=0, ge=0)
    # rel_prope_wp only: mix the branch's output with the native one per row by a learnt softmax (`dit.BranchMixer`)
    # instead of adding them.
    branch_mixer: bool = False
    # rel_prope_wp only: the branch reads the LoRA-adapted Q, K and V, so the sidecars also learn from it; else the
    # bare projections.
    branch_reads_lora: bool = False
    # rel_prope_wp only: the branch also carries V through G⁻¹ and its output back through G, as GTA does, so a
    # received value arrives in the receiving row's frame. False leaves V and the output untouched: only the logits
    # are relative, as CaPE's.
    branch_values: bool = True
    # rel_prope_wp only: the branch's output scaled per row by a zero-initialized gate the timestep embedding
    # projects, as DiT's adaLN-Zero gates its blocks, instead of a mixer; `to_out_prope` then starts as `to_out`.
    branch_adaln: bool = False
    # rel_prope_wp only: the branch's own AdaLN in PixArt's adaLN-single form: one projection of the timestep
    # embedding shared by every block plus a per-block table give the branch its shift, scale and gate, all zero at
    # initialization, so the branch starts as the native attention; `to_out_prope` starts as `to_out`.
    branch_adaln_single: bool = False
    # rel_prope_wp only: the branch's own AdaLN in DiT's adaLN-Zero form: each block projects the timestep embedding
    # to the branch's shift, scale and gate, zero at initialization, as the base's own `adaln_proj` is per block.
    branch_adaln_zero: bool = False
    # rel_prope_wp only: the branch's Q, K, V and output are the base weights under the branch's own sidecars of
    # `lora_rank`, instead of the native sidecars and a full-rank `to_out_prope`; needs the branch's own AdaLN.
    branch_lora: bool = False

    @field_validator("mode", mode="before")
    @classmethod
    def normalize_mode(cls, value: Any) -> Any:
        """Read previous config/checkpoint names while serializing canonical names."""
        if value == "id_bbox":
            return "rel_cam_rope"
        if value == "surface_id":
            return "3D_point_rope"
        return value

    @model_validator(mode="after")
    def validate_surface_budget(self) -> "PropeConfig":
        if self.branch_mixer and self.mode != "rel_prope_wp":
            raise ValueError("branch_mixer mixes the rel_prope_wp branch, which no other mode has.")
        if self.branch_reads_lora and self.mode != "rel_prope_wp":
            raise ValueError("branch_reads_lora feeds the rel_prope_wp branch, which no other mode has.")
        if not self.branch_values and self.mode != "rel_prope_wp":
            raise ValueError("branch_values selects the rel_prope_wp branch's value path, which no other mode has.")
        if self.branch_adaln and self.mode != "rel_prope_wp":
            raise ValueError("branch_adaln gates the rel_prope_wp branch, which no other mode has.")
        if self.branch_adaln and self.branch_mixer:
            raise ValueError("The branch is mixed or gated by AdaLN, not both.")
        if self.branch_adaln_single and self.mode != "rel_prope_wp":
            raise ValueError("branch_adaln_single modulates the rel_prope_wp branch, which no other mode has.")
        if self.branch_adaln_single and (self.branch_mixer or self.branch_adaln):
            raise ValueError("The branch takes one of mixer, AdaLN gate and its own AdaLN.")
        if self.branch_adaln_zero and self.mode != "rel_prope_wp":
            raise ValueError("branch_adaln_zero modulates the rel_prope_wp branch, which no other mode has.")
        if self.branch_adaln_zero and (self.branch_mixer or self.branch_adaln or self.branch_adaln_single):
            raise ValueError("The branch takes one of mixer, AdaLN gate, adaLN-single and adaLN-Zero.")
        if self.branch_lora and self.mode != "rel_prope_wp":
            raise ValueError("branch_lora adapts the rel_prope_wp branch, which no other mode has.")
        if self.branch_lora and not (self.branch_adaln_single or self.branch_adaln_zero):
            raise ValueError("branch_lora needs the branch's own AdaLN: branch_adaln_single or branch_adaln_zero.")
        if self.branch_lora and self.branch_reads_lora:
            raise ValueError("A branch with its own sidecars does not read the native ones.")
        if self.mode == "rel_prope_wp":
            # The branch has one recipe. Its zero-initialized output projection starts it at an exact zero, so a
            # strength ramp would only repeat that.
            if self.identity_encoding != "uniform_slots":
                raise ValueError("rel_prope_wp requires uniform_slots identity.")
            if self.identity_phase_version != RANDOM_PHASE_VERSION:
                raise ValueError("Unsupported separate identity phase version.")
            if self.geometry_dim != BRANCH_GEOMETRY_DIM:
                raise ValueError(f"rel_prope_wp requires geometry_dim {BRANCH_GEOMETRY_DIM}.")
            if self.identity_dim != IDENTITY_DIM:
                raise ValueError(f"rel_prope_wp requires identity_dim {IDENTITY_DIM}.")
            if self.warmup_steps != 0:
                raise ValueError("rel_prope_wp has no strength warmup.")
            if self.strength != 1.0:
                raise ValueError("rel_prope_wp runs at strength 1.0.")
            return self
        if self.identity_encoding != "legacy":
            if self.identity_phase_version != RANDOM_PHASE_VERSION:
                raise ValueError("Unsupported separate identity phase version.")
            if self.mode not in ("rel_cam_rope", "3D_point_rope"):
                raise ValueError("Separate identity requires an instance RoPE method.")
            if self.identity_dim != IDENTITY_DIM:
                raise ValueError("Separate identity requires sixteen channels.")
            if self.geometry_dim != 64:
                raise ValueError("Separate identity requires a 64-channel replacement budget.")
            if self.mode == "3D_point_rope" and self.surface_dim != 36:
                raise ValueError("Separate identity point RoPE requires 36 surface channels.")
        camera_dim = self.geometry_dim - self.surface_dim - self.identity_dim
        if self.mode == "3D_point_rope" and (camera_dim <= 0 or camera_dim % 4):
            raise ValueError(
                "3D_point_rope requires a positive camera remainder divisible by four."
            )
        return self

    def select_channels(self, rope_freq_dim: int, head_dim: int) -> tuple[int, ...]:
        """Validate the recipe against actual model dimensions before loading weights."""
        if self.mode == "none":
            return ()
        if self.mode == "rel_prope_wp":
            # The branch transforms its own copy of Q, K and V and replaces no native rotary channel.
            if BRANCH_GEOMETRY_DIM + self.identity_dim > head_dim:
                raise ValueError("The PRoPE branch's geometry and identity channels exceed the head.")
            return ()
        if self.mode == "3D_point_rope":
            return select_surface_geo_indices(
                self.geometry_dim, rope_freq_dim, head_dim
            )
        return select_geo_indices(self.geometry_dim, rope_freq_dim, head_dim)

    def strength_at_step(self, step: int) -> float:
        """The first optimizer step uses the exact native path during warmup."""
        if step < 0:
            raise ValueError("PRoPE step must be nonnegative.")
        if self.mode == "none":
            return 0.0
        fraction = min(step / self.warmup_steps, 1.0) if self.warmup_steps else 1.0
        return self.strength * fraction


def prope_metadata(
    prope: PropeConfig,
    geo_indices: torch.Tensor,
    arrays: dict[str, np.ndarray],
    sequence_length: int,
    video_indices: torch.Tensor,
) -> PropeMetadata | DisjointPropeMetadata | ParallelPropeMetadata:
    """One sample's PRoPE tables over a packed sequence of `sequence_length` rows, from `load_sample_geometry`'s arrays.

    Each video row takes its token's time, instance and phase, so a picture row matches target latent 0's and a
    control row the target row at its position. Text and audio rows keep G = I and phase 0."""
    row_tokens = arrays["row_tokens"]
    assert len(row_tokens) == len(video_indices), (len(row_tokens), len(video_indices))
    times, instances = arrays["token_time"][row_tokens], arrays["token_instance"][row_tokens]
    if prope.mode == "camera":
        instances = np.zeros_like(instances)
    geometry = torch.eye(4).expand(1, sequence_length, 4, 4).clone()
    inverse = geometry.clone()
    use_geometry = torch.zeros(1, sequence_length, dtype=torch.bool)
    geometry[0, video_indices] = torch.from_numpy(arrays["geometry"][times, instances])
    inverse[0, video_indices] = torch.from_numpy(arrays["geometry_inverse"][times, instances])
    use_geometry[0, video_indices] = True
    if prope.identity_encoding != "legacy":
        phases = torch.from_numpy(arrays["identity_angles"][instances])
        cosine = torch.ones(1, sequence_length, prope.identity_dim // 2)
        sine = torch.zeros_like(cosine)
        cosine[0, video_indices] = phases.cos()
        sine[0, video_indices] = phases.sin()
        if prope.mode == "rel_prope_wp":
            return ParallelPropeMetadata(geometry, inverse, cosine, sine)
        return DisjointPropeMetadata(
            geometry,
            inverse,
            torch.empty(1, sequence_length, 0),
            torch.empty(1, sequence_length, 0),
            cosine,
            sine,
            use_geometry,
            torch.zeros_like(use_geometry),
            geo_indices,
        )
    phases = torch.from_numpy(arrays["phase_angles"][instances])
    if prope.mode != "rel_cam_rope":
        phases = torch.zeros_like(phases)
    cosine = torch.ones(1, sequence_length, len(geo_indices) // 4, 2)
    sine = torch.zeros_like(cosine)
    cosine[0, video_indices] = phases.cos()
    sine[0, video_indices] = phases.sin()
    return PropeMetadata(geometry, inverse, cosine, sine, use_geometry, geo_indices)


def drop_far_coverage(
    entries: np.ndarray,
    instances: np.ndarray,
    pixels: np.ndarray,
    token_time: np.ndarray,
    extrinsics: np.ndarray,
    objects: np.ndarray,
    max_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The coverage without each entry whose object centre lies farther than `max_distance` from the camera of its
    token's latent. An object keeps its coverage in the latents where it is near, and stays in the registry.

    `objects` holds one pose per instance `[M, 4, 4]`, or one per latent `[T, M, 4, 4]` for moving objects."""
    assert len(instances) == len(pixels) == int(entries.sum(dtype=np.int64))
    assert len(token_time) == len(entries)
    assert objects.ndim == 3 or len(objects) == len(extrinsics), (objects.shape, extrinsics.shape)
    camera_centres = np.linalg.inv(extrinsics)[:, :3, 3]
    distances = np.linalg.norm(objects[..., :3, 3] - camera_centres[:, None], axis=-1)
    entry_tokens = np.repeat(np.arange(len(entries)), entries)
    near = distances[token_time[entry_tokens], instances - 1] <= max_distance
    return np.bincount(entry_tokens[near], minlength=len(entries)), instances[near], pixels[near]


def dominant_instances(entries: np.ndarray, instances: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """One local instance per token: the one covering most of the token's pixels, the lowest local id on a tie; 0
    where none covers it."""
    assert len(instances) == len(pixels) == int(entries.sum(dtype=np.int64))
    assert np.all(pixels > 0)
    token_instance = np.zeros(len(entries), dtype=np.int64)
    covered = np.flatnonzero(entries)
    if len(covered) == 0:
        return token_instance
    counts = entries[covered].astype(np.int64)
    begins = np.cumsum(counts) - counts
    most = np.repeat(np.maximum.reduceat(pixels, begins), counts)
    token_instance[covered] = np.minimum.reduceat(np.where(pixels == most, instances, np.iinfo(np.int64).max), begins)
    assert np.all(token_instance[covered] > 0)
    return token_instance


def to_device(sample: dict, device: torch.device) -> dict:
    """Move one pinned sample onto the accelerator without blocking the host."""
    moved = {}
    for key, value in sample.items():
        if key in HOST_KEYS:
            moved[key] = value
        elif isinstance(
            value, (DisjointPropeMetadata, ParallelPropeMetadata, PropeMetadata, SurfacePropeMetadata)
        ):
            moved[key] = type(value)(
                *(tensor.to(device, non_blocking=True) for tensor in value)
            )
        else:
            moved[key] = value.to(device, non_blocking=True)
    return moved


def build_transformer(
    run_config: dict, adapter: pathlib.Path | None, device: torch.device
) -> MiniMaxH3DiT:
    """The run's DiT on one card, base weights in their checkpoint dtypes, sidecars from `adapter`.

    `adapter=None` builds without sidecars: the released base model.
    """
    checkpoint = pathlib.Path(run_config["weights"]) / run_config["dit_subfolder"]
    # The branch exists only in adapters trained with it; the released base has none.
    prope_branch = adapter is not None and run_config.get("prope", {}).get("mode") == "rel_prope_wp"
    branch_values = run_config.get("prope", {}).get("branch_values", True)
    branch_adaln_single = adapter is not None and run_config.get("prope", {}).get("branch_adaln_single", False)
    branch_adaln_zero = adapter is not None and run_config.get("prope", {}).get("branch_adaln_zero", False)
    config = read_config(
        checkpoint,
        lora_rank=run_config["lora_rank"] if adapter is not None else 0,
        lora_power=run_config["lora_power"],
        attention_backend=run_config["attention_backend"],
        # Runs saved before the switch existed trained in bf16.
        mxfp8=run_config.get("mxfp8", False),
        fsdp_group_size=run_config["fsdp_group_size"],
        prope_branch=prope_branch,
        # Runs saved before the mixer existed added the branch.
        prope_branch_mixer=adapter is not None and run_config.get("prope", {}).get("branch_mixer", False),
        # Runs saved before the switch existed fed the branch the bare projections.
        prope_branch_reads_lora=adapter is not None and run_config.get("prope", {}).get("branch_reads_lora", False),
        # Runs saved before the switch existed carried V and the output through G.
        prope_branch_values=branch_values,
        # Runs saved before the gate existed mixed or added the branch.
        prope_branch_adaln=adapter is not None and run_config.get("prope", {}).get("branch_adaln", False),
        prope_branch_adaln_single=branch_adaln_single,
        prope_branch_adaln_zero=branch_adaln_zero,
        prope_branch_lora=adapter is not None and run_config.get("prope", {}).get("branch_lora", False),
        lora_ffn=adapter is not None and run_config.get("lora_ffn", False),
        # Sampling runs no backward, so the branch takes its forward-only kernels, which carry V through G and read
        # the native projections.
        prope_branch_kernels=prope_branch and branch_values and not (branch_adaln_single or branch_adaln_zero),
    )
    # Built on meta so the host never holds a float32 copy of 33B parameters; loading assigns.
    with torch.device("meta"):
        transformer = MiniMaxH3DiT(config)
    load_unsharded(transformer, checkpoint, config.fsdp_group_size, device)
    if adapter is not None:
        load_adapter(transformer, adapter)
    # The one non-persistent buffer: no checkpoint carries it, so it is still on meta.
    transformer.rope.to_empty(device=device)
    transformer.rope.init_buffers()
    transformer.to(device).eval().requires_grad_(False)
    assert not any(
        tensor.is_meta for tensor in [*transformer.parameters(), *transformer.buffers()]
    )
    return transformer


def load_adapter(transformer: MiniMaxH3DiT, path: pathlib.Path) -> None:
    """Assign every adapter parameter from `path` in bf16. Any key or shape mismatch raises.

    The trainer saves fp32 but computes in its `MixedPrecisionPolicy`'s bf16, so the cast is its numerics.
    """
    adapter = load_file(str(path))
    expected = {
        name for name, _ in transformer.named_parameters() if ADAPTER_NAME.search(name)
    }
    if set(adapter) != expected:
        missing, unexpected = (
            sorted(expected - set(adapter)),
            sorted(set(adapter) - expected),
        )
        raise ValueError(
            f"{path}: {len(missing)} adapter keys missing {missing[:4]}, "
            f"{len(unexpected)} unexpected {unexpected[:4]}"
        )
    adapter = {name: tensor.to(torch.bfloat16) for name, tensor in adapter.items()}
    # Shape mismatches raise inside `load_state_dict` whatever `strict` is.
    missing, unexpected = transformer.load_state_dict(
        adapter, strict=False, assign=True
    )
    assert not unexpected
    assert not [key for key in missing if ADAPTER_NAME.search(key)]


def to_pixels(video: torch.Tensor) -> np.ndarray:
    """A decoded clip, float (frames, 3, height, width) in [0, 1] on its device, as uint8 (frames, height, width, 3).

    Rounded where it was decoded, so a quarter of the bytes cross to the host. `torch.round` rounds half to even as
    numpy does, so the pixels are those of rounding the float frames on the host."""
    assert video.ndim == 4, video.shape
    assert video.shape[1] == 3, video.shape
    assert video.dtype == torch.float32, video.dtype
    low, high = video.aminmax()
    assert low >= 0, low
    assert high <= 1, high
    return (video * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()


def write_video(pixels: np.ndarray, fps: int, path: pathlib.Path) -> None:
    """Write a decoded clip, uint8 (frames, height, width, 3) from `to_pixels`, as FFV1 RGB in Matroska.

    Lossless and bit-exact: a reread returns the pixels, and identical frames give an identical file.
    libx264 mp4 gives neither.
    """
    assert pixels.ndim == 4, pixels.shape
    assert pixels.shape[-1] == 3, pixels.shape
    assert pixels.dtype == np.uint8, pixels.dtype
    assert path.suffix == ".mkv", path
    with av.open(str(path), mode="w", format="matroska", container_options={"fflags": "+bitexact"}) as container:
        stream = container.add_stream(
            "ffv1", rate=fps, options={"level": "3", "g": "1", "slicecrc": "1", "flags": "+bitexact"}
        )
        # FFV1's only 8-bit RGB input; rgb24 to bgr0 is a byte shuffle.
        stream.width, stream.height, stream.pix_fmt = pixels.shape[2], pixels.shape[1], "bgr0"
        stream.time_base = Fraction(1, fps)
        for index, array in enumerate(pixels):
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts = index
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


class PipelineDiT(torch.nn.Module):
    """`MiniMaxH3DiT` behind the vendored denoise loop: its keyword call in, a `(video, audio)` tuple out.

    The loop forwards only the layout fields `forward`'s signature names, so they are spelled out, not `**kwargs`.
    `prope_arrays` holds the current job's per-token tables; their metadata is laid over the first call's layout.
    With `control_time="target"` the control rows of that layout take their target rows' rotary times, as the
    checkpoint trained. `sequence_group` is the current job's process group when it runs sequence-parallel, else None.
    `start_job` clears what the previous job's layout left."""

    def __init__(self, dit: torch.nn.Module, prope=None, prope_strength=1.0, control_time="own_span"):
        super().__init__()
        assert control_time in CONTROL_TIMES, control_time
        self.dit = dit
        self.config = dit.config
        self.prope = prope
        self.prope_strength = prope_strength
        self.control_time = control_time
        self.prope_arrays = None
        self.sequence_group = None
        self.start_job()

    def start_job(self) -> None:
        self.metadata = None
        self.video_rows = None
        self.positions = None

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
        attention_kwargs: dict | None = None,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert attention_kwargs is None, "the training DiT takes no attention kwargs"
        assert not return_dict, "the vendored loop unpacks a tuple"
        # Built once per job, on the host: the one readback is the layout's video row indices.
        if self.video_rows is None and (self.prope_arrays is not None or self.control_time == "target"):
            self.video_rows = video_indices.cpu()
        if self.control_time == "target":
            if self.positions is None:
                self.positions = control_on_target_time(position_ids, self.video_rows)
            position_ids = self.positions
        prope_kwargs = {}
        if self.prope_arrays is not None:
            if self.metadata is None:
                metadata = prope_metadata(
                    *self.prope, self.prope_arrays, token_tags.shape[0], self.video_rows
                )
                self.metadata = to_device({"prope_metadata": metadata}, hidden_states.device)["prope_metadata"]
            prope_kwargs = {"prope_metadata": self.metadata, "prope_strength": self.prope_strength}
        output = self.dit(
            hidden_states=hidden_states,
            audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position_ids,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            sequence_group=self.sequence_group,
            **prope_kwargs,
        )
        return output.sample, output.audio_sample


def read_references(job: dict) -> list:
    """A job's references in packed order: its first-frame picture, if it names one, then its control video."""
    video = MiniMaxH3VideoReference.from_file(str(job["reference_video"]))
    if "reference_image" in job:
        return [MiniMaxH3ImageReference.from_file(str(job["reference_image"])), video]
    return [video]
