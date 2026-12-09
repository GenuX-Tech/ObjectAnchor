"""MiniMax-H3 video rows, the Ref2VA video-to-video layout and stream constants, in plain torch.

Lifted from the vendored `pipeline/before_denoise.py`, which keeps its own copy; `tests/test_packing.py`
holds the layout bitwise equal to its `build_ref2va_packed_sequence`."""

import numpy as np
import torch

# MiniMax-H3 generates at 24 fps and carries stereo as two channel-major blocks of audio rows.
FPS = 24
AUDIO_CHANNELS = 2
# The modality tag of a row, `components.video_tag`, `text_tag` and `audio_tag`.
VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2
# One latent frame spans `5/3 * (1, 4, 4, 4, 4)[index % 5]` rotary units, the VAE's 17-to-5 frame grouping.
ROPE_FRAME_RESCALE = 5.0 / 3.0
ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
ROPE_SPATIAL_SCALE = 32
# Where a Ref2VA layout puts the control video's rows on the rotary time axis (`build_ref2va_video_layout`).
CONTROL_TIMES = ("own_span", "target")


def spread_frames(num_frames: int, span_frames: int) -> np.ndarray:
    """The indices of `num_frames` frames spread evenly over a video's first `span_frames`, from frame 0 to the span's
    last, each rounded to the nearest frame; equal counts give the head itself."""
    assert 0 < num_frames <= span_frames, (num_frames, span_frames)
    indices = np.linspace(0, span_frames - 1, num_frames).round().astype(np.int64)
    assert indices[0] == 0, indices
    assert indices[-1] == span_frames - 1, indices
    assert np.all(np.diff(indices) > 0), indices
    return indices


def patchify_video_latents(latents: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    r"""
    Pack video latents into transformer rows.

    Args:
        latents (`torch.Tensor` of shape `(batch_size, channels, num_frames, height, width)`):
            The latents to pack.
        patch_size (`tuple[int, int, int]`): The `(t, h, w)` patch.

    Returns:
        `torch.Tensor` of shape `(batch_size * num_patches, channels * prod(patch_size))`: The packed rows, ordered
        frame-major then row-major.
    """
    patch_t, patch_h, patch_w = patch_size
    batch_size, channels, num_frames, height, width = latents.shape
    if num_frames % patch_t or height % patch_h or width % patch_w:
        raise ValueError(f"Latents of shape {tuple(latents.shape)} are not divisible by the patch {patch_size}.")

    latents = latents.reshape(
        batch_size,
        channels,
        num_frames // patch_t,
        patch_t,
        height // patch_h,
        patch_h,
        width // patch_w,
        patch_w,
    )
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(-1, channels * patch_t * patch_h * patch_w).contiguous()


def spatial_position_grid(size: int, patch: int, sqrt_area: float) -> torch.Tensor:
    """`size // patch` aspect-normalized coordinates over `[0, 32)` for a square canvas, float64.

    numpy's `linspace(endpoint=False)` is not `torch.linspace`, and the grid must match the pipeline's exactly."""
    ratio = size / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, size // patch, endpoint=False) * ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    """The rotary time of every latent frame from `origin`, float64 `(num_latent_frames,)`."""
    spans = torch.tensor(
        [ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[index % len(ROPE_FRAMES_PER_LATENT)]
         for index in range(num_latent_frames)],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def build_ref2va_video_layout(
    text_token_tags: torch.Tensor,
    latent_geometry: tuple[int, int, int],
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
    *,
    picture: bool,
    control_time: str = "own_span",
) -> dict[str, torch.Tensor | int]:
    """`[text | picture | control video | target audio | target video]`, the picture one optional frame, all on the
    target's canvas. `build_ref2va_packed_sequence` for `[image, video]` or `[video]`: float64 `position_ids`
    `(rows, 3)`, int64 `token_tags`, `video_indices` (picture, control, target), `audio_indices`, `text_indices`,
    and the int `num_condition_video_rows`.

    `control_time` places the control on the rotary time axis: `own_span`, the pipeline's, gives it a span of its own
    between the picture and the target; `target` gives control frame i target frame i's time, every other row
    keeping its `own_span` position."""
    assert control_time in CONTROL_TIMES, control_time
    num_latent_frames, latent_height, latent_width = latent_geometry
    _, patch_h, patch_w = patch_size
    num_text_tokens = text_token_tags.shape[0]
    num_frame_rows = (latent_height // patch_h) * (latent_width // patch_w)
    num_video_rows = num_latent_frames * num_frame_rows
    picture_rows = slice(num_text_tokens, num_text_tokens + (num_frame_rows if picture else 0))
    control = slice(picture_rows.stop, picture_rows.stop + num_video_rows)
    audio = slice(control.stop, control.stop + num_audio_latents * AUDIO_CHANNELS)
    target = slice(audio.stop, audio.stop + num_video_rows)
    assert text_token_tags.dtype == torch.int64, text_token_tags.dtype
    assert num_text_tokens > 0

    sqrt_area = np.sqrt(latent_height * latent_width)
    height_grid = spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = spatial_position_grid(latent_width, patch_w, sqrt_area)
    frame_grid = torch.stack([grid.reshape(-1) for grid in torch.meshgrid(height_grid, width_grid, indexing="ij")], -1)

    position_ids = torch.zeros(target.stop, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)
    # One rotary clock from where the text ends: the picture, then the control, then target audio and video.
    rotary_time = float(num_text_tokens)
    if picture:
        position_ids[picture_rows, 0] = rotary_time
        position_ids[picture_rows, 1:] = frame_grid
        # An image takes a single integer rotary slot, not a latent frame's 5/3 units.
        rotary_time += 1.0
    position_ids[control, 0] = temporal_position_grid(num_latent_frames, rotary_time).repeat_interleave(len(frame_grid))
    position_ids[control, 1:] = frame_grid.repeat(num_latent_frames, 1)
    # The control's span is summed sequentially, not by `cumsum`, as the pipeline does; the two differ in the last ulp.
    rotary_time += sum(
        ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[index % len(ROPE_FRAMES_PER_LATENT)]
        for index in range(num_latent_frames)
    )
    position_ids[audio, 0] = (rotary_time + torch.arange(num_audio_latents, dtype=torch.float64)).repeat(AUDIO_CHANNELS)
    # Audio rows carry no height; each channel sits at one end of the width grid.
    position_ids[audio, 2] = width_grid[[0, -1]].repeat_interleave(num_audio_latents)
    position_ids[target, 0] = temporal_position_grid(num_latent_frames, rotary_time).repeat_interleave(len(frame_grid))
    position_ids[target, 1:] = frame_grid.repeat(num_latent_frames, 1)
    if control_time == "target":
        position_ids[control, 0] = position_ids[target, 0]

    token_tags = torch.full((target.stop,), VIDEO_TAG, dtype=torch.int64)
    token_tags[:num_text_tokens] = text_token_tags
    token_tags[audio] = AUDIO_TAG
    # The picture and the control are adjacent, so the condition rows are one run.
    video_indices = torch.cat([torch.arange(picture_rows.start, control.stop), torch.arange(target.start, target.stop)])
    layout = {
        "position_ids": position_ids,
        "token_tags": token_tags,
        "video_indices": video_indices,
        "audio_indices": torch.arange(audio.start, audio.stop),
        "text_indices": torch.arange(num_text_tokens),
        "num_condition_video_rows": control.stop - picture_rows.start,
    }
    assert layout["num_condition_video_rows"] == (num_frame_rows if picture else 0) + num_video_rows
    assert layout["video_indices"].shape == (layout["num_condition_video_rows"] + num_video_rows,)
    assert layout["audio_indices"].shape == (num_audio_latents * AUDIO_CHANNELS,)
    return layout


def control_on_target_time(position_ids: torch.Tensor, video_rows: torch.Tensor) -> torch.Tensor:
    """An `own_span` Ref2VA layout's `position_ids` as `control_time="target"` lays them out, found from the layout's
    `video_indices` on the host: the picture and the control are one run of rows and the target another after the
    audio, so the control is the first run's last rows, as many as the target's."""
    assert video_rows.device.type == "cpu", video_rows.device
    breaks = torch.nonzero(video_rows.diff() != 1).flatten()
    assert len(breaks) == 1, breaks
    condition, target = video_rows[: breaks[0] + 1], video_rows[breaks[0] + 1 :]
    assert len(condition) >= len(target), (len(condition), len(target))
    control = condition[len(condition) - len(target) :].to(position_ids.device)
    target = target.to(position_ids.device)
    aligned = position_ids.clone()
    aligned[control, 0] = position_ids[target, 0]
    return aligned


def video_row_tokens(
    latent_geometry: tuple[int, int, int], patch_size: tuple[int, int, int], *, picture: bool
) -> torch.Tensor:
    """The target token each `video_indices` row of `build_ref2va_video_layout` shows, int64: a picture's rows are
    latent 0's tokens, the control's and the target's every token in order. Per-token tables gather through it."""
    num_latent_frames, latent_height, latent_width = latent_geometry
    _, patch_h, patch_w = patch_size
    num_frame_rows = (latent_height // patch_h) * (latent_width // patch_w)
    tokens = torch.arange(num_latent_frames * num_frame_rows)
    blocks = [tokens[:num_frame_rows], tokens, tokens] if picture else [tokens, tokens]
    return torch.cat(blocks)
