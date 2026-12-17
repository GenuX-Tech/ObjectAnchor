"""Turns a clip's instance geometry file (coverage.npz) into the per-row tables of the InstRoPE branch."""

import pathlib

import numpy as np
import torch

from .layout import video_row_tokens
from .models.inst_rope import InstRoPEMetadata

IDENTITY_DIM = 16


def snap_rigid(poses: np.ndarray) -> np.ndarray:
    m = np.array(poses, np.float64, copy=True)
    u, _, vt = np.linalg.svd(m[..., :3, :3])
    u[..., :, 2] = np.where((np.linalg.det(u @ vt) < 0)[..., None], -u[..., :, 2], u[..., :, 2])
    m[..., :3, :3] = u @ vt
    m[..., 3, :] = [0, 0, 0, 1]
    return m


def geometry_tables(
    intrinsics: np.ndarray, cameras: np.ndarray, objects: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    normalized = np.zeros_like(intrinsics, dtype=np.float64)
    normalized[..., 0, 0] = intrinsics[..., 0, 0] / (2 * intrinsics[..., 0, 2])
    normalized[..., 1, 1] = intrinsics[..., 1, 1] / (2 * intrinsics[..., 1, 2])
    normalized[..., 2, 2] = 1
    rotations = cameras[:, None, :3, :3]
    camera_centers = -(rotations.swapaxes(-1, -2) @ cameras[:, None, :3, 3, None])[..., 0]
    relative = np.broadcast_to(np.eye(4), (len(cameras), objects.shape[-3], 4, 4)).copy()
    relative[..., :3, :3] = rotations @ objects[..., :3, :3]
    relative[..., :3, 3] = (rotations @ (objects[..., :3, 3] - camera_centers)[..., None])[..., 0]
    projection = np.broadcast_to(np.eye(4), (len(cameras), 1, 4, 4)).copy()
    projection[:, 0, :3, :3] = normalized
    geometry = projection @ relative
    return geometry.astype(np.float32), np.linalg.inv(geometry).astype(np.float32)


def drop_far_coverage(entries, instances, pixels, token_time, cameras, objects, max_distance):
    camera_centres = np.linalg.inv(cameras)[:, :3, 3]
    distances = np.linalg.norm(objects[..., :3, 3] - camera_centres[:, None], axis=-1)
    entry_tokens = np.repeat(np.arange(len(entries)), entries)
    near = distances[token_time[entry_tokens], instances - 1] <= max_distance
    return np.bincount(entry_tokens[near], minlength=len(entries)), instances[near], pixels[near]


def dominant_instances(entries: np.ndarray, instances: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    token_instance = np.zeros(len(entries), dtype=np.int64)
    covered = np.flatnonzero(entries)
    if len(covered) == 0:
        return token_instance
    counts = entries[covered].astype(np.int64)
    begins = np.cumsum(counts) - counts
    most = np.repeat(np.maximum.reduceat(pixels, begins), counts)
    token_instance[covered] = np.minimum.reduceat(np.where(pixels == most, instances, np.iinfo(np.int64).max), begins)
    return token_instance


def inst_rope_metadata(
    coverage_path: pathlib.Path,
    latent_geometry: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    layout: dict,
    picture: bool,
    identity_slots: int,
    max_object_distance: float,
) -> InstRoPEMetadata:
    data = np.load(coverage_path)
    entries = data["coverage_entries"]
    instances = data["coverage_instance"].astype(np.int64)
    pixels = data["coverage_pixels"].astype(np.int64)
    instance_count = len(data["visible_raw_ids"])
    objects = snap_rigid(np.moveaxis(data["object_poses"], 0, -3))
    cameras = snap_rigid(data["camera_extrinsics"])
    num_latent_frames, latent_height, latent_width = latent_geometry
    num_tokens = num_latent_frames * (latent_height // patch_size[1]) * (latent_width // patch_size[2])
    assert len(cameras) == num_latent_frames, (len(cameras), num_latent_frames)
    assert len(entries) == num_tokens, (len(entries), num_tokens)

    background = np.broadcast_to(np.eye(4), (*objects.shape[:-3], 1, 4, 4))
    geometry, inverse = geometry_tables(
        np.asarray(data["intrinsics"], dtype=np.float64), cameras, np.concatenate([background, objects], axis=-3)
    )
    token_time = np.arange(num_tokens) // (num_tokens // num_latent_frames)
    entries, instances, pixels = drop_far_coverage(
        entries, instances, pixels, token_time, cameras, objects, max_object_distance
    )
    row_tokens = video_row_tokens(latent_geometry, patch_size, picture).numpy()
    times = token_time[row_tokens]
    row_instances = dominant_instances(entries, instances, pixels)[row_tokens]
    period = max(identity_slots, instance_count + 1)
    angles = (2 * np.pi * np.arange(instance_count + 1) / period).astype(np.float32)
    angles = np.repeat(angles[:, None], IDENTITY_DIM // 2, axis=1)
    phases = torch.from_numpy(angles[row_instances])

    video_indices = layout["video_indices"]
    sequence_length = layout["position_ids"].shape[0]
    table = torch.eye(4).expand(1, sequence_length, 4, 4).clone()
    table_inverse = table.clone()
    table[0, video_indices] = torch.from_numpy(geometry[times, row_instances])
    table_inverse[0, video_indices] = torch.from_numpy(inverse[times, row_instances])
    cosine = torch.ones(1, sequence_length, IDENTITY_DIM // 2)
    sine = torch.zeros_like(cosine)
    cosine[0, video_indices] = phases.cos()
    sine[0, video_indices] = phases.sin()
    return InstRoPEMetadata(table, table_inverse, cosine, sine)
