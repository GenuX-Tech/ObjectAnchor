"""Packed sequence layout `[text | picture | control video | audio | target video]` and its rotary positions."""

import numpy as np
import torch

FPS = 24
AUDIO_CHANNELS = 2
AUDIO_LATENT_CHANNELS = 32
AUDIO_LATENTS_PER_SECOND = 40
VIDEO_TAG = 0
TEXT_TAG = 1
AUDIO_TAG = 2
VAE_FRAMES_PER_CHUNK = 17
VAE_LATENTS_PER_CHUNK = 5
VAE_SPATIAL_STRIDE = 16
ROPE_FRAME_RESCALE = 5.0 / 3.0
ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
ROPE_SPATIAL_SCALE = 32


def align_num_frames(num_frames: int) -> int:
    assert num_frames >= 1, num_frames
    return num_frames + (VAE_LATENTS_PER_CHUNK - num_frames) % VAE_FRAMES_PER_CHUNK


def video_latent_num_frames(num_frames: int) -> int:
    assert num_frames % VAE_FRAMES_PER_CHUNK == VAE_LATENTS_PER_CHUNK, num_frames
    return (num_frames - VAE_LATENTS_PER_CHUNK) // VAE_FRAMES_PER_CHUNK * VAE_LATENTS_PER_CHUNK + 2


def patchify_video_latents(latents: torch.Tensor, patch_size: tuple[int, int, int]) -> torch.Tensor:
    patch_t, patch_h, patch_w = patch_size
    batch_size, channels, num_frames, height, width = latents.shape
    assert num_frames % patch_t == 0 and height % patch_h == 0 and width % patch_w == 0, (latents.shape, patch_size)
    latents = latents.reshape(
        batch_size, channels, num_frames // patch_t, patch_t, height // patch_h, patch_h, width // patch_w, patch_w
    )
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(-1, channels * patch_t * patch_h * patch_w).contiguous()


def unpatchify_video_rows(
    rows: torch.Tensor, latent_geometry: tuple[int, int, int], patch_size: tuple[int, int, int]
) -> torch.Tensor:
    num_frames, height, width = latent_geometry
    patch_t, patch_h, patch_w = patch_size
    channels = rows.shape[-1] // (patch_t * patch_h * patch_w)
    rows = rows.reshape(
        -1, num_frames // patch_t, height // patch_h, width // patch_w, channels, patch_t, patch_h, patch_w
    )
    return rows.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(-1, channels, num_frames, height, width).contiguous()


def spatial_position_grid(size: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = size / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, size // patch, endpoint=False) * ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[index % len(ROPE_FRAMES_PER_LATENT)]
         for index in range(num_latent_frames)],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def build_layout(
    text_token_tags: torch.Tensor,
    latent_geometry: tuple[int, int, int],
    num_audio_latents: int,
    patch_size: tuple[int, int, int],
    picture: bool,
) -> dict[str, torch.Tensor | int]:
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
    rotary_time = float(num_text_tokens)
    if picture:
        position_ids[picture_rows, 0] = rotary_time
        position_ids[picture_rows, 1:] = frame_grid
        rotary_time += 1.0
    rotary_time += sum(
        ROPE_FRAME_RESCALE * ROPE_FRAMES_PER_LATENT[index % len(ROPE_FRAMES_PER_LATENT)]
        for index in range(num_latent_frames)
    )
    position_ids[audio, 0] = (rotary_time + torch.arange(num_audio_latents, dtype=torch.float64)).repeat(AUDIO_CHANNELS)
    position_ids[audio, 2] = width_grid[[0, -1]].repeat_interleave(num_audio_latents)
    position_ids[target, 0] = temporal_position_grid(num_latent_frames, rotary_time).repeat_interleave(len(frame_grid))
    position_ids[target, 1:] = frame_grid.repeat(num_latent_frames, 1)
    position_ids[control, 0] = position_ids[target, 0]
    position_ids[control, 1:] = position_ids[target, 1:]

    token_tags = torch.full((target.stop,), VIDEO_TAG, dtype=torch.int64)
    token_tags[:num_text_tokens] = text_token_tags
    token_tags[audio] = AUDIO_TAG
    return {
        "position_ids": position_ids,
        "token_tags": token_tags,
        "video_indices": torch.cat(
            [torch.arange(picture_rows.start, control.stop), torch.arange(target.start, target.stop)]
        ),
        "audio_indices": torch.arange(audio.start, audio.stop),
        "text_indices": torch.arange(num_text_tokens),
        "num_condition_video_rows": control.stop - picture_rows.start,
    }


def video_row_tokens(
    latent_geometry: tuple[int, int, int], patch_size: tuple[int, int, int], picture: bool
) -> torch.Tensor:
    num_latent_frames, latent_height, latent_width = latent_geometry
    _, patch_h, patch_w = patch_size
    num_frame_rows = (latent_height // patch_h) * (latent_width // patch_w)
    tokens = torch.arange(num_latent_frames * num_frame_rows)
    return torch.cat([tokens[:num_frame_rows], tokens, tokens] if picture else [tokens, tokens])
