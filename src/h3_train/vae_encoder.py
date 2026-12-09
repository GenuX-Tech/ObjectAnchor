"""The MiniMax-H3 video VAE's encoder in plain torch, for encoding clips inside the training step.

Ported from the encode half of the vendored `models/autoencoder_kl_minimax_h3.py`: the same module tree and state-dict
keys, the same 17-frame chunks, the same 256-pixel tiles blended in the same order. In float32 its moments equal the
vendored model's bit for bit, and `encode_target` and `encode_condition` equal the packed splits' rows.
"""

import collections
import dataclasses
import json
import math
import pathlib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .loading import CONFIG_FILE, read_shard
from .packing import patchify_video_latents

# The VAE reads [0, 1] RGB normalized by ImageNet's statistics, the pipeline's `pixel_mean` and `pixel_std`.
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
# A condition's posterior is sampled under a generator of its own, the pipeline's `keyframe_encode_seed`.
CONDITION_SEED = 42
# MiniMax-H3 encodes with tiling on, so its latents are the blended tiles' and these sizes are part of the recipe.
TILE_SIZE = 256
TILE_OVERLAP_MIN = 64
WEIGHT_INDEX = "diffusion_pytorch_model.safetensors.index.json"
ENCODE_PREFIXES = ("encoder.", "quant_conv.")


class CausalConv3d(nn.Conv3d):
    """A 3D convolution padded symmetrically in space and causally in time: `temporal_padding` zero frames before the
    first frame, none after the last."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int | tuple[int, int, int] = 1,
        spatial_padding: int = 0,
        temporal_padding: int = 0,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0)
        self.spatial_padding = spatial_padding
        self.temporal_padding = temporal_padding
        self.spatial_padding_mode = spatial_padding_mode

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.spatial_padding > 0:
            padding = self.spatial_padding
            hidden_states = F.pad(
                hidden_states, (padding, padding, padding, padding, 0, 0), mode=self.spatial_padding_mode
            )
        if self.temporal_padding > 0:
            hidden_states = F.pad(hidden_states, (0, 0, 0, 0, self.temporal_padding, 0), mode="constant")
        return F.conv3d(hidden_states, self.weight, self.bias, stride=self.stride, padding=0, dilation=self.dilation)


class FrameGroupNorm(nn.GroupNorm):
    """Group normalization of every frame on its own (the checkpoint's `use_t_isolated_gn`): frames fold into the
    batch, so statistics never mix across time."""

    def forward(self, hidden_states: Tensor) -> Tensor:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        hidden_states = hidden_states.permute(0, 2, 1, 3, 4).contiguous()
        hidden_states = hidden_states.view(batch_size * num_frames, num_channels, 1, height, width)
        hidden_states = super().forward(hidden_states)
        hidden_states = hidden_states.view(batch_size, num_frames, num_channels, height, width)
        return hidden_states.permute(0, 2, 1, 3, 4).contiguous()


class ResnetBlock3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_num_groups: int, norm_eps: float, mode: str) -> None:
        super().__init__()
        self.norm1 = FrameGroupNorm(norm_num_groups, in_channels, eps=norm_eps, affine=True)
        self.conv1 = CausalConv3d(
            in_channels, out_channels, kernel_size=3, spatial_padding=1, temporal_padding=2, spatial_padding_mode=mode
        )
        self.norm2 = FrameGroupNorm(norm_num_groups, out_channels, eps=norm_eps, affine=True)
        self.conv2 = CausalConv3d(
            out_channels, out_channels, kernel_size=3, spatial_padding=1, temporal_padding=2, spatial_padding_mode=mode
        )
        self.conv_shortcut = None
        if in_channels != out_channels:
            self.conv_shortcut = CausalConv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, hidden_states: Tensor) -> Tensor:
        residual = hidden_states
        hidden_states = self.conv1(F.silu(self.norm1(hidden_states)))
        hidden_states = self.conv2(F.silu(self.norm2(hidden_states)))
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        return residual + hidden_states


class Downsample3d(nn.Module):
    """A strided 3x3x3 convolution. A spatial stride of 2 follows a bottom and right pad of 1 instead of a symmetric
    one, so the output is exactly `ceil(size / 2)`."""

    def __init__(self, channels: int, temporal_stride: int, spatial_stride: int, mode: str) -> None:
        super().__init__()
        assert spatial_stride in (1, 2), spatial_stride
        self.spatial_stride = spatial_stride
        self.spatial_padding_mode = mode
        self.conv = CausalConv3d(
            channels,
            channels,
            kernel_size=3,
            stride=(temporal_stride, spatial_stride, spatial_stride),
            temporal_padding=2,
            spatial_padding_mode=mode,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.spatial_stride == 2:
            hidden_states = F.pad(hidden_states, (0, 1, 0, 1, 0, 0), mode=self.spatial_padding_mode)
        return self.conv(hidden_states)


class DownBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        temporal_stride: int,
        spatial_stride: int,
        norm_num_groups: int,
        norm_eps: float,
        mode: str,
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            ResnetBlock3d(in_channels if index == 0 else out_channels, out_channels, norm_num_groups, norm_eps, mode)
            for index in range(num_layers)
        )
        self.downsamplers = None
        if temporal_stride * spatial_stride > 1:
            self.downsamplers = nn.ModuleList([Downsample3d(out_channels, temporal_stride, spatial_stride, mode)])

    def forward(self, hidden_states: Tensor) -> Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
        return hidden_states


class Encoder3d(nn.Module):
    """The causal 3D CNN from pixels to the posterior's `2 * latent_channels` moments."""

    def __init__(self, config: "VideoVaeEncoder.Config") -> None:
        super().__init__()
        channels = config.block_out_channels
        mode = config.spatial_padding_mode
        self.conv_in = CausalConv3d(
            config.in_channels,
            channels[0],
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=mode,
        )
        strides = zip(config.temporal_downsample_factors, config.spatial_downsample_factors, strict=True)
        self.down_blocks = nn.ModuleList(
            DownBlock3d(
                channels[max(index - 1, 0)],
                channels[index],
                config.layers_per_block,
                temporal_stride,
                spatial_stride,
                config.norm_num_groups,
                config.norm_eps,
                mode,
            )
            for index, (temporal_stride, spatial_stride) in enumerate(strides)
        )
        self.norm_out = FrameGroupNorm(config.norm_num_groups, channels[-1], eps=config.norm_eps, affine=True)
        self.conv_out = CausalConv3d(
            channels[-1],
            2 * config.latent_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=mode,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.conv_in(hidden_states)
        for down_block in self.down_blocks:
            hidden_states = down_block(hidden_states)
        return self.conv_out(F.silu(self.norm_out(hidden_states)))


def split_tiles(length: int, ratio: int) -> tuple[list[int], int, list[int]]:
    """The starts, size and overlaps of the tiles laid over `length` pixels: the fewest `TILE_SIZE` tiles covering it
    with every overlap at least `TILE_OVERLAP_MIN`, the slack spread over the overlaps round-robin in steps of `ratio`
    so every boundary stays on the latent grid. A length within one tile is one tile of that length."""
    assert length % ratio == 0, (length, ratio)
    if length <= TILE_SIZE:
        return [0], length, []
    num_tiles = math.ceil((length - TILE_OVERLAP_MIN) / (TILE_SIZE - TILE_OVERLAP_MIN))
    overlaps = [TILE_OVERLAP_MIN] * (num_tiles - 1)
    slack = TILE_SIZE * num_tiles - TILE_OVERLAP_MIN * (num_tiles - 1) - length
    for step in range(slack // ratio):
        overlaps[step % (num_tiles - 1)] += ratio
    starts = [0]
    for overlap in overlaps:
        assert overlap < TILE_SIZE, overlaps
        starts.append(starts[-1] + TILE_SIZE - overlap)
    assert starts[-1] + TILE_SIZE == length, (length, starts)
    return starts, TILE_SIZE, overlaps


def blend(previous: Tensor, tile: Tensor, extent: int, dim: int) -> Tensor:
    """`tile` with its first `extent` entries along `dim` faded in linearly from the last `extent` of `previous`."""
    assert previous.shape == tile.shape, (previous.shape, tile.shape)
    assert 0 < extent < tile.shape[dim], (extent, tile.shape, dim)
    positions = torch.arange(extent, device=tile.device, dtype=tile.dtype)
    shape = [1] * tile.ndim
    shape[dim] = extent
    fade_out = (1 - positions / extent).view(shape)
    fade_in = (positions / extent).view(shape)
    blended = (
        previous.narrow(dim, previous.shape[dim] - extent, extent) * fade_out + tile.narrow(dim, 0, extent) * fade_in
    )
    return torch.cat([blended, tile.narrow(dim, extent, tile.shape[dim] - extent)], dim=dim)


def stitch_tiles(tiles: list[list[Tensor]], height_overlaps: list[int], width_overlaps: list[int]) -> Tensor:
    """One latent from a row-major grid of overlapping tile latents. Every tile fades in from the unblended tile above
    it, then from the unblended tile to its left, and is cut where the next tile takes over."""
    assert len(height_overlaps) == len(tiles) - 1, (len(tiles), height_overlaps)
    rows = []
    for row_index, row in enumerate(tiles):
        assert len(width_overlaps) == len(row) - 1, (len(row), width_overlaps)
        pieces = []
        for column_index, tile in enumerate(row):
            if row_index > 0:
                tile = blend(tiles[row_index - 1][column_index], tile, height_overlaps[row_index - 1], dim=-2)
            if column_index > 0:
                tile = blend(row[column_index - 1], tile, width_overlaps[column_index - 1], dim=-1)
            if row_index < len(tiles) - 1:
                tile = tile[..., : tile.shape[-2] - height_overlaps[row_index], :]
            if column_index < len(row) - 1:
                tile = tile[..., : tile.shape[-1] - width_overlaps[column_index]]
            pieces.append(tile)
        rows.append(torch.cat(pieces, dim=-1))
    return torch.cat(rows, dim=-2)


class VideoVaeEncoder(nn.Module):
    """MiniMax-H3's video VAE encoder and `quant_conv`, with packing's target and condition recipes on top.

    `from_pretrained` casts only the convolutions and norms to the requested dtype: the pixel and latent statistics stay
    float32 buffers, and every step after the moments runs in float32. So in bfloat16 only the network itself rounds
    differently, while the noise, the float16 rounding and the normalization stay packing's.
    """

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class Config:
        in_channels: int
        latent_channels: int
        block_out_channels: tuple[int, ...]
        layers_per_block: int
        spatial_downsample_factors: tuple[int, ...]
        temporal_downsample_factors: tuple[int, ...]
        norm_num_groups: int
        norm_eps: float
        spatial_padding_mode: str
        clip_length: int
        token_drop: int
        latents_mean: tuple[float, ...]
        latents_std: tuple[float, ...]

    def __init__(self, config: Config) -> None:
        super().__init__()
        assert len(config.latents_mean) == config.latent_channels, config
        assert len(config.latents_std) == config.latent_channels, config
        self.config = config
        self.spatial_compression_ratio = math.prod(config.spatial_downsample_factors)
        self.temporal_compression_ratio = math.prod(config.temporal_downsample_factors)
        self.encoder = Encoder3d(config)
        self.quant_conv = nn.Conv3d(2 * config.latent_channels, 2 * config.latent_channels, kernel_size=1)
        for name, values in (
            ("pixel_mean", PIXEL_MEAN),
            ("pixel_std", PIXEL_STD),
            ("latents_mean", config.latents_mean),
            ("latents_std", config.latents_std),
        ):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)

    @classmethod
    def from_pretrained(
        cls, directory: str | pathlib.Path, dtype: torch.dtype, device: torch.device
    ) -> "VideoVaeEncoder":
        """The converted checkpoint's `vae/` encoder and `quant_conv`, frozen, on `device` in `dtype`.

        Only their byte span of the shards is read, not the decoder's. float32 reproduces the packed splits bit for
        bit; bfloat16 is the training choice."""
        assert dtype in (torch.float32, torch.bfloat16), dtype
        directory = pathlib.Path(directory)
        raw = json.loads((directory / CONFIG_FILE).read_text())
        config = cls.Config(
            **{
                field.name: tuple(raw[field.name]) if isinstance(raw[field.name], list) else raw[field.name]
                for field in dataclasses.fields(cls.Config)
            }
        )
        names_by_shard = collections.defaultdict(list)
        for name, shard in json.loads((directory / WEIGHT_INDEX).read_text())["weight_map"].items():
            if name.startswith(ENCODE_PREFIXES):
                names_by_shard[shard].append(name)
        state = {}
        for shard, names in names_by_shard.items():
            state.update(read_shard(directory / shard, device, names))
        with torch.device(device):
            model = cls(config)
        # Copied into parameters of their own rather than assigned as views of the read span, whose offsets carry no
        # alignment the convolution kernels could rely on.
        model.load_state_dict(state, strict=True)
        model.encoder.to(dtype)
        model.quant_conv.to(dtype)
        return model.requires_grad_(False)

    def apply_regional_compile(self, **compile_kwargs) -> None:
        """Compile the encoder in place (`_compiled_call_impl`), keeping the module tree and its keys. Every tile of a
        geometry has one shape, so `dynamic=False` compiles a video chunk's tile and a single frame's tile once each.

        The convolution weights go channels-last first. Inductor's channels-last pass covers 2D convolutions only and
        lays out a 3D one after its inputs, so this makes every convolution, and the fused kernel feeding it, NDHWC:
        cuDNN's own layout, which it would otherwise transpose into and out of around each call. Eager keeps the
        checkpoint's layout, under which float32 reproduces the packed rows."""
        self.encoder.to(memory_format=torch.channels_last_3d)
        self.encoder.compile(dynamic=False, **compile_kwargs)

    def forward(self, pixels: Tensor) -> Tensor:
        """The posterior's moments of normalized pixels `(batch, 3, frames, height, width)`, in the encoder's dtype.

        Frames go through in `clip_length` chunks, the last padded with copies of the last frame, each chunk tiled in
        space; the `token_drop` latents at the end are dropped. A single frame is one chunk of its own, unpadded, and
        gives one latent frame."""
        assert pixels.ndim == 5, pixels.shape
        assert pixels.shape[1] == self.config.in_channels, pixels.shape
        pixels = pixels.to(self.quant_conv.weight.dtype)
        num_frames = pixels.shape[2]
        if num_frames == 1:
            return self.encode_chunk(pixels)
        clip_length = self.config.clip_length
        pad_frames = -num_frames % clip_length
        if pad_frames > 0:
            pixels = torch.cat([pixels, pixels[:, :, -1:].repeat(1, 1, pad_frames, 1, 1)], dim=2)
        moments = torch.cat([self.encode_chunk(chunk) for chunk in pixels.split(clip_length, dim=2)], dim=2)
        return moments[:, :, : moments.shape[2] - self.config.token_drop]

    def encode_chunk(self, chunk: Tensor) -> Tensor:
        """One chunk's moments, encoded one tile at a time: a batch of tiles would pick other convolution kernels and
        round differently."""
        ratio = self.spatial_compression_ratio
        tops, tile_height, height_overlaps = split_tiles(chunk.shape[-2], ratio)
        lefts, tile_width, width_overlaps = split_tiles(chunk.shape[-1], ratio)
        tiles = [
            [
                self.quant_conv(self.encoder(chunk[..., top : top + tile_height, left : left + tile_width]))
                for left in lefts
            ]
            for top in tops
        ]
        return stitch_tiles(
            tiles, [overlap // ratio for overlap in height_overlaps], [overlap // ratio for overlap in width_overlaps]
        )

    def condition_noise(self, num_frames: int, height: int, width: int) -> Tensor:
        """The noise `encode_condition` samples a condition of this geometry under, on the encoder's device.

        Packing draws it for every condition from a fresh CPU generator seeded with `CONDITION_SEED`, as diffusers'
        `randn_tensor` does under a CPU generator, so it depends on the latent shape alone: one draw per geometry,
        made before the step loop, serves every step without host work or copies."""
        assert height % self.spatial_compression_ratio == 0, height
        assert width % self.spatial_compression_ratio == 0, width
        num_latent_frames = 1
        if num_frames > 1:
            chunk_latent_frames = math.ceil(self.config.clip_length / self.temporal_compression_ratio)
            num_chunks = math.ceil(num_frames / self.config.clip_length)
            num_latent_frames = num_chunks * chunk_latent_frames - self.config.token_drop
        shape = (
            1,
            self.config.latent_channels,
            num_latent_frames,
            height // self.spatial_compression_ratio,
            width // self.spatial_compression_ratio,
        )
        generator = torch.Generator(device="cpu").manual_seed(CONDITION_SEED)
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(self.latents_mean.device)

    @torch.no_grad()
    def encode_target(self, frames: Tensor, patch_size: tuple[int, int, int]) -> Tensor:
        """A target video's rows, `(1, rows, latent_channels * prod(patch_size))` float32 on the frames' device: the
        posterior mean, normalized and patchified, as packing encodes its targets.

        `frames` are `(frames, height, width, 3)` uint8 RGB on the encoder's device."""
        mean, _ = self.posterior(frames)
        return self.rows(mean, patch_size)

    @torch.no_grad()
    def encode_condition(self, frames: Tensor, noise: Tensor, patch_size: tuple[int, int, int]) -> Tensor:
        """A picture's or a control video's rows, as `encode_target`'s, by the pipeline's conditioning recipe: a
        posterior sample under `noise`, from `condition_noise`, rounded through float16 before it is normalized."""
        mean, logvar = self.posterior(frames)
        assert noise.shape == mean.shape, (noise.shape, mean.shape)
        assert noise.dtype == torch.float32, noise.dtype
        std = torch.exp(0.5 * torch.clamp(logvar, -30.0, 20.0))
        latents = mean + std * noise
        return self.rows(latents.to(torch.float16).float(), patch_size)

    def posterior(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        """The float32 mean and log-variance of uint8 `(frames, height, width, 3)` frames normalized as packing does."""
        assert frames.dtype == torch.uint8, frames.dtype
        assert frames.ndim == 4, frames.shape
        assert frames.shape[-1] == 3, frames.shape
        assert frames.device == self.pixel_mean.device, (frames.device, self.pixel_mean.device)
        pixels = frames.permute(3, 0, 1, 2)[None]
        pixels = (pixels.to(torch.float32).div(255.0) - self.pixel_mean) / self.pixel_std
        return self(pixels).float().chunk(2, dim=1)

    def rows(self, latents: Tensor, patch_size: tuple[int, int, int]) -> Tensor:
        """Float32 latents normalized by the checkpoint's per-channel statistics and packed into transformer rows."""
        assert latents.dtype == torch.float32, latents.dtype
        # A `.to(dtype)` of the whole module would have cast these too.
        assert self.latents_mean.dtype == torch.float32, self.latents_mean.dtype
        # Subtracting and dividing by a tensor round exactly on either device, so this equals packing's host-side
        # normalization of a condition. A Python-float divisor would not: CUDA multiplies by its reciprocal instead.
        return patchify_video_latents((latents - self.latents_mean) / self.latents_std, patch_size)[None]
