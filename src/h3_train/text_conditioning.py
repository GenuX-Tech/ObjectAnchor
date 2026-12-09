"""MiniMax-H3's Qwen3-VL text conditioning, computed inside the training job instead of read from a packed split.

The conditioning is `hidden_states[50]` of the Qwen3-VL conditioner over a clip's Ref2VA presentation: `"<Picture 1>: "`
and the first frame's vision block, `"<Video 1>: "` and one timestamped vision block per merged pair of the control's
2 fps frames, then the caption verbatim, with no chat template. `TextInputBuilder` builds every tensor of it on the host,
in a dataloader worker, down to the indices a forward without CPU-GPU syncs needs; `TextConditioner` holds the vision
tower and decoder layers 0-49 and runs them on those tensors.

The presentation ports the vendored `MiniMaxH3Ref2VATextEncoderStep`, restricted to one picture and one silent video, and
the rotary positions port `Qwen3VLModel.get_rope_index`; `tests/test_text_conditioning.py` holds both equal to them."""

import dataclasses
import pathlib
import re
from typing import ClassVar

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file
from torch import Tensor
from transformers import Qwen3VLConfig, Qwen3VLProcessor
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextDecoderLayer,
    Qwen3VLTextRotaryEmbedding,
    Qwen3VLVisionModel,
)
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from .loading import shard_paths
from .packing import FPS, TEXT_TAG, VIDEO_TAG

# MiniMax-H3 conditions on the output of decoder layer 49, `components.text_encoder_layer`: the later layers and the
# final norm never reach it.
CONDITIONING_LAYER = 50
# The conditioner reads a control at 2 of its 24 fps, every 12th frame.
VIDEO_SAMPLE_FPS = 2
# How `Qwen3VLVisionModel` resamples its learnt position table to a grid; it sets these in `__init__`, not the config.
POSITION_INTERPOLATION = {"mode": "bilinear", "align_corners": True}
# The tokens around and inside a vision block.
VISION_START, VISION_END = "<|vision_start|>", "<|vision_end|>"
IMAGE_PAD, VIDEO_PAD = "<|image_pad|>", "<|video_pad|>"


@dataclasses.dataclass(frozen=True)
class VisionInputs:
    """One call of the vision tower and the placeholder rows of the text its merged tokens replace.

    `grid_thw` and `cu_seqlens` stay on the host: SDPA splits the tower's attention by `cu_seqlens.tolist()`, a sync on
    a device tensor, and with every precompute given, the tower reads `grid_thw` for nothing."""

    pixels: Tensor  # (patches, channels * temporal patch * patch * patch) bfloat16
    grid_thw: Tensor  # (1, 3) int64, host
    position_ids: Tensor  # (patches, 2) int64, each patch's rotary row and column
    interp_indices: Tensor  # (patches, 4) int64, the position-table taps of each patch
    interp_weights: Tensor  # (patches, 4) float32
    cu_seqlens: Tensor  # (frames + 1,) int32, host: attention runs within each temporal patch
    max_seqlen: int
    rows: Tensor  # (patches / merge**2,) int64, ascending

    device_fields: ClassVar[tuple[str, ...]] = ("pixels", "position_ids", "interp_indices", "interp_weights", "rows")

    def pin_memory(self) -> "VisionInputs":
        return dataclasses.replace(self, **{name: getattr(self, name).pin_memory() for name in self.device_fields})

    def to(self, device: torch.device, non_blocking: bool = True) -> "VisionInputs":
        return dataclasses.replace(
            self, **{name: getattr(self, name).to(device, non_blocking=non_blocking) for name in self.device_fields}
        )


@dataclasses.dataclass(frozen=True)
class TextInputs:
    """Every tensor `TextConditioner` reads for one clip, built on the host by `TextInputBuilder`.

    A plain dataclass on purpose: FSDP2's root moves the tensors of its forward arguments to the device, but does not
    descend into a dataclass, so `to` alone decides what crosses."""

    input_ids: Tensor  # (L,) int64
    position_ids: Tensor  # (3, 1, L) int64, Qwen3-VL's temporal, height and width rotary positions
    text_token_tags: Tensor  # (L,) int64, host: MiniMax-H3's modality tag of each row, a vision block's being video
    picture: VisionInputs
    control: VisionInputs

    def pin_memory(self) -> "TextInputs":
        return dataclasses.replace(
            self,
            input_ids=self.input_ids.pin_memory(),
            position_ids=self.position_ids.pin_memory(),
            picture=self.picture.pin_memory(),
            control=self.control.pin_memory(),
        )

    def to(self, device: torch.device, non_blocking: bool = True) -> "TextInputs":
        return dataclasses.replace(
            self,
            input_ids=self.input_ids.to(device, non_blocking=non_blocking),
            position_ids=self.position_ids.to(device, non_blocking=non_blocking),
            picture=self.picture.to(device, non_blocking),
            control=self.control.to(device, non_blocking),
        )


class TextInputBuilder:
    """Builds a clip's `TextInputs` from its caption, first frame and control frames, on the host.

    Build one per dataloader worker: loading the processor reads its tokenizer."""

    def __init__(self, checkpoint_dir: str | pathlib.Path):
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        processor = Qwen3VLProcessor.from_pretrained(checkpoint_dir / "processor")
        self.tokenizer = processor.tokenizer
        self.image_processor = processor.image_processor
        self.video_processor = processor.video_processor
        vision_config = Qwen3VLConfig.from_pretrained(checkpoint_dir / "text_encoder").vision_config
        assert self.image_processor.merge_size == vision_config.spatial_merge_size
        assert self.video_processor.merge_size == vision_config.spatial_merge_size
        assert self.video_processor.temporal_patch_size == vision_config.temporal_patch_size
        self.merge_size = vision_config.spatial_merge_size
        self.num_grid_per_side = int(vision_config.num_position_embeddings**0.5)
        assert self.num_grid_per_side**2 == vision_config.num_position_embeddings
        self.token_ids = {
            token: self.tokenizer.convert_tokens_to_ids(token)
            for token in (VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD)
        }

    def __call__(self, caption: str, picture: np.ndarray, control: np.ndarray) -> TextInputs:
        """`caption` verbatim, `picture` a `(height, width, 3)` frame and `control` `(frames, height, width, 3)` frames at
        24 fps, both uint8."""
        assert caption, "an empty caption"
        assert picture.dtype == np.uint8, picture.dtype
        assert control.dtype == np.uint8, control.dtype
        assert picture.ndim == 3 and picture.shape[2] == 3, picture.shape
        assert control.ndim == 4 and control.shape[1:] == picture.shape, (control.shape, picture.shape)

        image = self.image_processor(images=[picture], return_tensors="pt")
        temporal_patch = self.video_processor.temporal_patch_size
        sampled = np.ascontiguousarray(control[:: FPS // VIDEO_SAMPLE_FPS])
        assert sampled.shape[0] >= temporal_patch, f"{control.shape[0]} control frames give one sampled frame"
        # The processor's defaults, with the per-frame cap pinned to the current default, which transformers will flip.
        video = self.video_processor(
            videos=[sampled], do_sample_frames=False, cap_pixels_per_frame=False, return_tensors="pt"
        )
        # A merged pair is labelled with the mean of its frames' times, the last frame repeated to fill the last pair.
        timestamps = [index / VIDEO_SAMPLE_FPS for index in range(sampled.shape[0])]
        timestamps += [timestamps[-1]] * (-len(timestamps) % temporal_patch)
        block_timestamps = [
            (timestamps[index] + timestamps[index + temporal_patch - 1]) / 2
            for index in range(0, len(timestamps), temporal_patch)
        ]
        image_grid, video_grid = image["image_grid_thw"], video["video_grid_thw"]
        assert image_grid.shape == (1, 3), image_grid
        assert video_grid.shape == (1, 3), video_grid
        assert int(image_grid[0, 0]) == 1, image_grid
        assert int(video_grid[0, 0]) == len(block_timestamps), (video_grid, block_timestamps)

        # Each vision block is merged `merge x merge` patches of one temporal patch: a picture is one, a control one per
        # timestamp, every block on the same `(height, width)` grid of merged tokens.
        merged_grid = (int(image_grid[0, 1]) // self.merge_size, int(image_grid[0, 2]) // self.merge_size)
        assert merged_grid == (int(video_grid[0, 1]) // self.merge_size, int(video_grid[0, 2]) // self.merge_size)
        block_tokens = merged_grid[0] * merged_grid[1]

        input_ids, text_token_tags = self._presentation(caption, block_timestamps, block_tokens)
        picture_rows = (input_ids == self.token_ids[IMAGE_PAD]).nonzero().squeeze(1)
        control_rows = (input_ids == self.token_ids[VIDEO_PAD]).nonzero().squeeze(1)
        assert picture_rows.shape[0] == block_tokens, picture_rows.shape
        assert control_rows.shape[0] == block_tokens * len(block_timestamps), control_rows.shape
        vision_mask = torch.zeros(input_ids.shape[0], dtype=torch.bool)
        vision_mask[picture_rows] = True
        vision_mask[control_rows] = True
        return TextInputs(
            input_ids=input_ids,
            position_ids=rope_positions(vision_mask, merged_grid)[:, None],
            text_token_tags=text_token_tags,
            picture=self._vision_inputs(image["pixel_values"], image_grid, picture_rows),
            control=self._vision_inputs(video["pixel_values_videos"], video_grid, control_rows),
        )

    def _presentation(self, caption: str, block_timestamps: list[float], block_tokens: int) -> tuple[Tensor, Tensor]:
        """The token ids and MiniMax-H3 tags of the presentation.

        Each piece carries the tag of its rows: a text segment, tokenized on its own as the vendored step does, is text,
        and a vision block, its delimiters included, is video."""
        pieces = [(TEXT_TAG, "<Picture 1>: "), (VIDEO_TAG, IMAGE_PAD), (TEXT_TAG, "<Video 1>: ")]
        for timestamp in block_timestamps:
            # `"{:.1f}"` rounds half to even, so the first pair at 2 fps reads "<0.2 seconds>".
            pieces += [(TEXT_TAG, f"<{timestamp:.1f} seconds>"), (VIDEO_TAG, VIDEO_PAD)]
        pieces.append((TEXT_TAG, caption))
        token_ids, token_tags = [], []
        for tag, value in pieces:
            if tag == TEXT_TAG:
                piece_ids = self.tokenizer(value, add_special_tokens=False)["input_ids"]
            else:
                piece_ids = [self.token_ids[VISION_START], *[self.token_ids[value]] * block_tokens]
                piece_ids.append(self.token_ids[VISION_END])
            token_ids += piece_ids
            token_tags += [tag] * len(piece_ids)
        return torch.tensor(token_ids, dtype=torch.int64), torch.tensor(token_tags, dtype=torch.int64)

    def _vision_inputs(self, pixel_values: Tensor, grid_thw: Tensor, rows: Tensor) -> VisionInputs:
        """The vision tower's precomputes over one reference's grid, by transformers' own helpers on host tensors."""
        assert grid_thw.dtype == torch.int64, grid_thw.dtype
        assert grid_thw.device.type == "cpu", grid_thw.device
        assert pixel_values.shape[0] == int(grid_thw.prod()), (pixel_values.shape, grid_thw)
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            self.num_grid_per_side,
            spatial_merge_size=self.merge_size,
            padding="border",
            **POSITION_INTERPOLATION,
        )
        return VisionInputs(
            # The tower casts its pixels to its own dtype first; rounding here instead halves what crosses.
            pixels=pixel_values.to(torch.bfloat16),
            grid_thw=grid_thw,
            position_ids=get_vision_position_ids(grid_thw, self.merge_size),
            interp_indices=interp_indices,
            interp_weights=interp_weights,
            cu_seqlens=get_vision_cu_seqlens(grid_thw),
            max_seqlen=int(grid_thw[0, 1] * grid_thw[0, 2]),
            rows=rows,
        )


def rope_positions(vision_mask: Tensor, merged_grid: tuple[int, int]) -> Tensor:
    """Qwen3-VL's `(3, L)` multimodal rotary positions, `Qwen3VLModel.get_rope_index` on the host, from which rows are
    vision placeholders.

    A text run counts on along all three axes. A vision block, one temporal patch of merged tokens, holds its time at
    the running position, offsets its height and width from it, and advances it by the longer side."""
    run_values, run_lengths = torch.unique_consecutive(vision_mask, return_counts=True)
    height, width = merged_grid
    position = 0
    pieces = []
    for is_vision, length in zip(run_values.tolist(), run_lengths.tolist()):
        if is_vision:
            assert length == height * width, (length, merged_grid)
            rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
            pieces.append(
                torch.stack([torch.zeros(length, dtype=torch.int64), rows.flatten(), columns.flatten()]) + position
            )
            position += max(height, width)
        else:
            pieces.append(torch.arange(position, position + length).expand(3, -1))
            position += length
    positions = torch.cat(pieces, dim=1)
    assert positions.shape == (3, vision_mask.shape[0]), positions.shape
    return positions


class TextConditioner(nn.Module):
    """Qwen3-VL's vision tower, token embedding and decoder layers 0-49: `hidden_states[50]` over `TextInputs`.

    Built from the stock transformers modules, so the weights load by name; layers 50-63, the final norm and the LM head
    are left out. The forward issues no CPU-GPU sync: every index and length it needs arrives in `TextInputs`, the vision
    tower's segment lengths on the host. Frozen and run under `no_grad`, it is FSDP2-shardable by `fsdp_units`."""

    def __init__(self, config: Qwen3VLConfig):
        super().__init__()
        text_config = config.text_config
        assert text_config.num_hidden_layers > CONDITIONING_LAYER, text_config.num_hidden_layers
        self.visual = Qwen3VLVisionModel(config.vision_config)
        self.embed_tokens = nn.Embedding(text_config.vocab_size, text_config.hidden_size, text_config.pad_token_id)
        self.layers = nn.ModuleList(Qwen3VLTextDecoderLayer(text_config, index) for index in range(CONDITIONING_LAYER))
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(text_config)
        # `TextInputBuilder` resamples the position table on the host with these settings.
        assert self.visual.interpolation_mode == POSITION_INTERPOLATION["mode"], self.visual.interpolation_mode
        assert self.visual.interpolation_align_corners == POSITION_INTERPOLATION["align_corners"]

    @classmethod
    def from_pretrained(
        cls, checkpoint_dir: str | pathlib.Path, dtype: torch.dtype, device: torch.device
    ) -> "TextConditioner":
        """The conditioner of the converted checkpoint at `checkpoint_dir`, frozen in `dtype`.

        On `meta` it holds no weights, for `fully_shard`; then `to_empty`, load `read_state_dict` (on rank 0, broadcast)
        and `init_buffers`, which recomputes the rotary frequencies no checkpoint holds. On any other device it is loaded
        here, which maps every shard: lift RLIMIT_DATA first (`loading.lift_data_limit`)."""
        config = Qwen3VLConfig.from_pretrained(pathlib.Path(checkpoint_dir) / "text_encoder")
        # SDPA, which is also what `from_pretrained` picks for the vendored step.
        config._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = cls(config)
        model.to(dtype)
        model.requires_grad_(False)
        model.eval()
        if device.type == "meta":
            return model
        model.to_empty(device=device)
        model.load_state_dict(cls.read_state_dict(checkpoint_dir), strict=True)
        model.init_buffers()
        return model

    @staticmethod
    def read_state_dict(checkpoint_dir: str | pathlib.Path) -> dict[str, Tensor]:
        """The checkpoint's tensors this module holds, memory-mapped on the host and keyed for it."""
        state = {}
        for path in shard_paths(pathlib.Path(checkpoint_dir) / "text_encoder"):
            for name, tensor in load_file(str(path)).items():
                key = module_key(name)
                if key is not None:
                    state[key] = tensor
        return state

    def init_buffers(self) -> None:
        """Recompute the rotary inverse frequencies, float32 whatever the parameters' dtype; `to_empty` leaves them
        uninitialized."""
        for rotary in (self.rotary_emb, self.visual.rotary_pos_emb):
            with torch.device("cpu"):
                fresh = type(rotary)(rotary.config)
            for name in ("inv_freq", "original_inv_freq"):
                buffer = getattr(fresh, name)
                assert buffer.dtype == torch.float32, (name, buffer.dtype)
                rotary.register_buffer(name, buffer.to(getattr(rotary, name).device), persistent=False)

    def fsdp_units(self) -> list[nn.Module]:
        """The modules to shard, one collective each: the vision blocks and the decoder layers. The rest, the embedding
        table, the patch embedding, position table and mergers, goes with the whole, which must then be sharded as the
        root: a vision block that is its own root would move its host `cu_seqlens` to the device."""
        return [*self.visual.blocks, *self.layers]

    @torch.no_grad()
    def forward(self, inputs: TextInputs) -> Tensor:
        """`(1, L, hidden)` conditioning in the parameters' dtype, from inputs already on the device."""
        hidden_states = self.embed_tokens(inputs.input_ids)[None]
        rows, deepstack = [], []
        # Picture and control run the tower apart, as the vendored step does, so every GEMM sees its row count.
        for vision in (inputs.picture, inputs.control):
            assert vision.cu_seqlens.device.type == "cpu", "SDPA would read device segment lengths with a sync"
            output = self.visual(
                vision.pixels,
                grid_thw=vision.grid_thw,
                cu_seqlens=vision.cu_seqlens,
                position_ids=vision.position_ids,
                interp_indices=vision.interp_indices,
                interp_weights=vision.interp_weights,
                max_seqlen=vision.max_seqlen,
                return_dict=True,
            )
            hidden_states.index_copy_(1, vision.rows, output.pooler_output[None])
            rows.append(vision.rows)
            deepstack.append(output.deepstack_features)
        rows = torch.cat(rows)
        deepstack = [torch.cat(features)[None] for features in zip(*deepstack, strict=True)]

        # One causal sequence with no padding: SDPA's `is_causal` with no mask, as the stock model reduces to.
        position_embeddings = self.rotary_emb(hidden_states, inputs.position_ids)
        for index, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states, position_embeddings=position_embeddings, attention_mask=None)
            # DeepStack adds the tower's intermediate features to the vision rows after the first decoder layers.
            if index < len(deepstack):
                hidden_states = hidden_states.index_copy(
                    1, rows, hidden_states.index_select(1, rows) + deepstack[index]
                )
        return hidden_states


def module_key(checkpoint_key: str) -> str | None:
    """`TextConditioner`'s name for a `Qwen3VLForConditionalGeneration` checkpoint key, or None for one it leaves out."""
    if checkpoint_key.startswith("model.visual."):
        return checkpoint_key.removeprefix("model.")
    if checkpoint_key == "model.language_model.embed_tokens.weight":
        return "embed_tokens.weight"
    layer = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.+)", checkpoint_key)
    if layer is not None:
        return f"layers.{layer[1]}.{layer[2]}" if int(layer[1]) < CONDITIONING_LAYER else None
    assert checkpoint_key in ("model.language_model.norm.weight", "lm_head.weight"), checkpoint_key
    return None
