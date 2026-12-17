"""ObjectAnchor inference: `ObjectAnchorTextEncoder` embeds the prompt and references, `ObjectAnchorPipeline`
denoises and decodes the video. They are separate because both do not fit two 80 GB cards."""

import json
import math
import pathlib

import av
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

from .coverage import IDENTITY_DIM, inst_rope_metadata
from .layout import (
    AUDIO_CHANNELS,
    AUDIO_LATENT_CHANNELS,
    AUDIO_LATENTS_PER_SECOND,
    FPS,
    TEXT_TAG,
    VAE_SPATIAL_STRIDE,
    VIDEO_TAG,
    build_layout,
    patchify_video_latents,
    unpatchify_video_rows,
    video_latent_num_frames,
)
from .models import load_transformer, load_vae, split_over_devices
from .models.inst_rope import INST_ROPE_GEOMETRY_DIM, InstRoPEMetadata

TEXT_ENCODER_LAYER = 50
VIDEO_SAMPLE_FPS = 2.0
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)
CONDITION_ENCODE_SEED = 42
CONDITION_TIMESTEP = 0.999
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
INST_ROPE_RECIPE = {
    "mode": "inst_rope",
    "geometry_dim": INST_ROPE_GEOMETRY_DIM,
    "identity_dim": IDENTITY_DIM,
    "identity_encoding": "uniform_slots",
    "branch_reads_lora": True,
    "branch_values": False,
    "branch_adaln_single": True,
}


def load_references(
    picture_path: pathlib.Path | None, video_path: pathlib.Path, num_frames: int, height: int, width: int
) -> tuple[Image.Image | None, np.ndarray]:
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        frames = np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(stream)])
        fps = float(stream.average_rate or stream.guessed_rate)
    if fps != FPS:
        scale = FPS / fps
        slots = np.floor(np.arange(len(frames)) * scale + 0.5).astype(np.int64)
        frames = np.repeat(frames, np.diff(slots, append=math.floor(len(frames) * scale + 0.5)), axis=0)
    frames = frames[:num_frames]
    assert len(frames) == num_frames, (len(frames), num_frames)
    if frames.shape[1:3] != (height, width):
        frames = np.stack(
            [np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.LANCZOS)) for frame in frames]
        )
    if picture_path is None:
        return None, frames
    picture = ImageOps.exif_transpose(Image.open(picture_path)).convert("RGB")
    if picture.size != (width, height):
        picture = picture.resize((width, height), Image.Resampling.LANCZOS)
    return picture, frames


def sigma_schedule(shift: float, num_inference_steps: int) -> torch.Tensor:
    base = torch.linspace(1.0, 0.0, num_inference_steps, dtype=torch.float32)
    return torch.unique_consecutive(shift * base / (1 + (shift - 1) * base))


def euler_step(sample: torch.Tensor, velocity: torch.Tensor, sigmas: torch.Tensor, step: int) -> torch.Tensor:
    denoised = sample + (1 - (1.0 - sigmas[step])) * velocity
    ratio = sigmas[step + 1] / sigmas[step]
    return ratio * sample + (1.0 - ratio) * denoised


class ObjectAnchorTextEncoder:
    """The Qwen3-VL text encoder: reads the picture, the control video and the prompt."""

    def __init__(self, weights: pathlib.Path, devices: list[torch.device]):
        self.device = devices[0]
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(weights / "text_encoder"),
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_3",
            device_map="auto",
            max_memory={device.index: "72GiB" for device in devices},
        ).eval()
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(weights), subfolder="tokenizer")
        self.processor = Qwen3VLProcessor.from_pretrained(str(weights), subfolder="processor")

    @torch.no_grad()
    def __call__(
        self, prompt: str, picture: Image.Image | None, frames: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_ids, token_tags = [], []

        def text(value: str) -> None:
            ids = self.tokenizer(value, add_special_tokens=False)["input_ids"]
            token_ids.extend(ids)
            token_tags.extend([TEXT_TAG] * len(ids))

        def vision(pad_token: str, num_tokens: int) -> None:
            ids = self.tokenizer.convert_tokens_to_ids(
                ["<|vision_start|>", *[pad_token] * num_tokens, "<|vision_end|>"]
            )
            token_ids.extend(ids)
            token_tags.extend([VIDEO_TAG] * len(ids))

        merge_size = self.processor.image_processor.merge_size**2
        vision_inputs = {}
        if picture is not None:
            features = self.processor.image_processor(images=[picture], return_tensors="pt")
            vision_inputs["pixel_values"] = features["pixel_values"].to(self.device, self.model.dtype)
            vision_inputs["image_grid_thw"] = features["image_grid_thw"].to(self.device)
            text("<Picture 1>: ")
            vision("<|image_pad|>", int(features["image_grid_thw"][0].prod()) // merge_size)

        temporal_patch = self.processor.video_processor.temporal_patch_size
        indices, cursor = [], 0.0
        while round(cursor) < len(frames):
            if not indices or round(cursor) > indices[-1]:
                indices.append(round(cursor))
            cursor += FPS / VIDEO_SAMPLE_FPS
        timestamps = [index / VIDEO_SAMPLE_FPS for index in range(len(indices))]
        timestamps += [timestamps[-1]] * (-len(timestamps) % temporal_patch)
        features = self.processor.video_processor(
            videos=[frames[indices]], do_sample_frames=False, return_tensors="pt"
        )
        vision_inputs["pixel_values_videos"] = features["pixel_values_videos"].to(self.device, self.model.dtype)
        vision_inputs["video_grid_thw"] = features["video_grid_thw"].to(self.device)
        blocks, grid_height, grid_width = (int(size) for size in features["video_grid_thw"][0])
        assert blocks == len(timestamps) // temporal_patch, (blocks, len(timestamps))
        text("<Video 1>: ")
        for block in range(blocks):
            timestamp = (timestamps[block * temporal_patch] + timestamps[(block + 1) * temporal_patch - 1]) / 2
            text(f"<{timestamp:.1f} seconds>")
            vision("<|video_pad|>", grid_height * grid_width // merge_size)
        text(prompt)

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        outputs = self.model.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=torch.tensor(
                self.processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=self.device
            ),
            use_cache=False,
            output_hidden_states=True,
            **vision_inputs,
        )
        prompt_embeds = outputs.hidden_states[TEXT_ENCODER_LAYER].to(self.model.dtype).cpu()
        return prompt_embeds, torch.tensor(token_tags, dtype=torch.long)


class ObjectAnchorPipeline:
    """The ObjectAnchor transformer with the Object Anchor checkpoint merged, split over the cards, plus the
ObjectAnchor VAE."""

    def __init__(
        self,
        weights: pathlib.Path,
        checkpoint_path: pathlib.Path,
        run_config_path: pathlib.Path,
        devices: list[torch.device],
    ):
        run_config = json.loads(run_config_path.read_text())
        inst_rope = run_config["inst_rope"]
        assert {key: inst_rope[key] for key in INST_ROPE_RECIPE} == INST_ROPE_RECIPE, inst_rope
        assert run_config["control_time"] == "target", run_config["control_time"]
        self.identity_slots = inst_rope["identity_slots"]
        self.max_object_distance = inst_rope["max_object_distance"]
        self.device = devices[0]
        transformer = load_transformer(
            weights / run_config["transformer_subfolder"], checkpoint_path, run_config["lora_power"]
        )
        self.transformer = split_over_devices(transformer, devices)
        self.vae = load_vae(weights / "vae").to(self.device)

    def encode_condition(self, pixels: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(PIXEL_MEAN, device=pixels.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(PIXEL_STD, device=pixels.device).view(1, -1, 1, 1, 1)
        moments = self.vae.encode((pixels.to(torch.float32).div(255.0) - mean) / std)
        latent_mean, log_variance = moments.chunk(2, dim=1)
        noise = torch.randn(
            latent_mean.shape, generator=torch.Generator().manual_seed(CONDITION_ENCODE_SEED), dtype=latent_mean.dtype
        ).to(latent_mean.device)
        latents = latent_mean + torch.exp(0.5 * log_variance.clamp(-30.0, 20.0)) * noise
        latents = latents.to(torch.float16).float().cpu()
        latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)
        return (latents - latents_mean) / latents_std

    @torch.no_grad()
    def __call__(
        self,
        prompt_embeds: torch.Tensor,
        text_token_tags: torch.Tensor,
        picture: Image.Image | None,
        frames: np.ndarray,
        coverage_path: pathlib.Path,
        seed: int = 0,
        num_inference_steps: int = 50,
    ) -> torch.Tensor:
        device = self.device
        patch_size = self.transformer.config.patch_size
        num_frames, height, width = frames.shape[:3]
        latent_geometry = (
            video_latent_num_frames(num_frames),
            height // VAE_SPATIAL_STRIDE,
            width // VAE_SPATIAL_STRIDE,
        )
        num_audio_latents = int(round(num_frames / FPS * AUDIO_LATENTS_PER_SECOND))

        conditions = []
        if picture is not None:
            pixels = torch.from_numpy(np.array(picture)).to(device).permute(2, 0, 1)[None, :, None]
            conditions.append(self.encode_condition(pixels))
        pixels = torch.from_numpy(frames.copy()).to(device).permute(3, 0, 1, 2)[None]
        conditions.append(self.encode_condition(pixels))
        assert conditions[-1].shape[2:] == latent_geometry, (conditions[-1].shape, latent_geometry)

        layout = build_layout(text_token_tags, latent_geometry, num_audio_latents, patch_size, picture is not None)
        inst_rope = inst_rope_metadata(
            coverage_path,
            latent_geometry,
            patch_size,
            layout,
            picture is not None,
            self.identity_slots,
            self.max_object_distance,
        )
        inst_rope = InstRoPEMetadata(*(table.to(device) for table in inst_rope))

        generator = torch.Generator().manual_seed(seed)
        condition_timestep = torch.tensor(CONDITION_TIMESTEP, dtype=torch.float32, device=device)
        rows = []
        for condition in conditions:
            noise = torch.randn(condition.shape, generator=generator, dtype=torch.float32).to(device)
            noised = condition_timestep * condition.to(device) + (1.0 - condition_timestep) * noise
            rows.append(patchify_video_latents(noised, patch_size))
        num_condition_rows = layout["num_condition_video_rows"]
        noise_shape = (1, self.vae.config.latent_channels, *latent_geometry)
        noise = torch.randn(noise_shape, generator=generator, dtype=torch.float32).to(device)
        latents = torch.cat([*rows, patchify_video_latents(noise, patch_size)])
        audio_latents = torch.randn(
            (num_audio_latents * AUDIO_CHANNELS, AUDIO_LATENT_CHANNELS), generator=generator, dtype=torch.float32
        ).to(device)

        sigmas = sigma_schedule(VIDEO_SHIFT, num_inference_steps)
        audio_sigmas = sigma_schedule(AUDIO_SHIFT, num_inference_steps)
        assert len(sigmas) == len(audio_sigmas), (len(sigmas), len(audio_sigmas))
        row_timesteps = []
        for timestep, audio_timestep in zip((1.0 - sigmas[:-1]).tolist(), (1.0 - audio_sigmas[:-1]).tolist()):
            levels = torch.full((layout["position_ids"].shape[0],), timestep, dtype=torch.float32)
            levels[layout["video_indices"][:num_condition_rows]] = max(timestep, CONDITION_TIMESTEP)
            levels[layout["audio_indices"]] = audio_timestep
            unique, indices = torch.unique(levels, sorted=True, return_inverse=True)
            row_timesteps.append((unique.to(device), indices.to(device)))
        sigmas, audio_sigmas = sigmas.to(device), audio_sigmas.to(device)
        sequence = {
            name: layout[name].to(device)
            for name in ("token_tags", "position_ids", "video_indices", "audio_indices", "text_indices")
        }
        prompt_embeds = prompt_embeds.to(device)

        for step, (unique, indices) in enumerate(row_timesteps):
            velocity, audio_velocity = self.transformer(
                hidden_states=latents[None],
                audio_hidden_states=audio_latents[None],
                encoder_hidden_states=prompt_embeds,
                timestep=unique,
                timestep_indices=indices,
                inst_rope=inst_rope,
                **sequence,
            )
            latents[num_condition_rows:] = euler_step(
                latents[num_condition_rows:], velocity[0, num_condition_rows:].float(), sigmas, step
            )
            audio_latents = euler_step(audio_latents, audio_velocity[0].float(), audio_sigmas, step)

        video_latents = unpatchify_video_rows(latents[num_condition_rows:], latent_geometry, patch_size)
        latents_mean = torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(self.vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            video = self.vae.decode(video_latents * latents_std + latents_mean)
        mean = torch.tensor(PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
        return (video.float() * std + mean).clamp(0, 1)[0].permute(1, 0, 2, 3)
