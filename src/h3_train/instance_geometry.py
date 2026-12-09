"""Offline instance registries, rigid geometry, and visible-mask token assignment."""

import hashlib
import json
from collections.abc import Iterable

import numpy as np

SCHEMA_VERSION = "instance-prope-v0.1"
# `data/hyperscene_process/prepare_rel_rope.py` writes it; `train/dataloader_rel_cam_rope.py` reads it.
COVERAGE_FORMAT = "rel_rope_coverage_v1"
PHASE_VERSION = "id-prope-phase-v1"
SURFACE_SCHEMA_VERSION = "instance-surface-v1"
SURFACE_COORDINATE_TOLERANCE = 1e-5
DEPTH_CONVENTION = "camera_z_meters; infinity_on_miss"
SURFACE_CONTRACT = {
    "surface_schema_version": SURFACE_SCHEMA_VERSION,
    "surface_normalization": "object_local_divide_max_half_extent",
    "surface_representative": "nearest_valid_dominant_pixel_to_footprint_center",
    "surface_pixel_order": "xy",
    "surface_spread": "max_euclidean_distance_from_representative",
    "depth_convention": DEPTH_CONVENTION,
}


def visible_registry(
    raw_masks: Iterable[np.ndarray], ignore_raw: tuple[int, ...]
) -> np.ndarray:
    visible = set()
    ignored = set(ignore_raw)
    for mask in raw_masks:
        if mask.dtype.kind not in "iu":
            raise TypeError("Instance masks must contain integers.")
        if mask.size and int(mask.max()) > np.iinfo(np.int64).max:
            raise ValueError("Raw instance IDs exceed int64.")
        visible.update(
            int(value) for value in np.unique(mask) if int(value) not in ignored
        )
    return np.asarray(sorted(visible), dtype=np.int64)


def remap_instances(
    raw_mask: np.ndarray, visible_raw_ids: np.ndarray, ignore_raw: tuple[int, ...]
) -> np.ndarray:
    if raw_mask.dtype.kind not in "iu":
        raise TypeError("Instance masks must contain integers.")
    if raw_mask.size and int(raw_mask.max()) > np.iinfo(np.int64).max:
        raise ValueError("Raw instance IDs exceed int64.")
    if visible_raw_ids.ndim != 1 or np.any(visible_raw_ids[1:] <= visible_raw_ids[:-1]):
        raise ValueError("The visible registry must be a sorted unique vector.")
    if np.any(np.isin(visible_raw_ids, ignore_raw)):
        raise ValueError("Ignored raw labels cannot be registered instances.")
    if len(visible_raw_ids) >= np.iinfo(np.int32).max:
        raise ValueError("The local registry exceeds int32.")
    raw_mask = raw_mask.astype(np.int64, copy=False)
    positions = np.searchsorted(visible_raw_ids, raw_mask)
    known = np.zeros(raw_mask.shape, dtype=bool)
    if len(visible_raw_ids):
        known = (positions < len(visible_raw_ids)) & (
            visible_raw_ids[np.minimum(positions, len(visible_raw_ids) - 1)] == raw_mask
        )
    missing = ~known & ~np.isin(raw_mask, ignore_raw)
    if missing.any():
        raise ValueError(
            f"Labels absent from the trajectory registry: {np.unique(raw_mask[missing])[:20]}"
        )
    return np.where(known, positions + 1, 0).astype(np.int32)


def phase_table(
    visible_raw_ids: np.ndarray, geometry_dim: int, scope: str, seed: int
) -> np.ndarray:
    if geometry_dim <= 0 or geometry_dim % 4:
        raise ValueError("Geometry dimension must be positive and divisible by four.")
    if not scope:
        raise ValueError("Phase scope must identify a scene or trajectory.")
    angles = np.zeros(
        (len(visible_raw_ids) + 1, geometry_dim // 4, 2), dtype=np.float32
    )
    for local_id, raw_id in enumerate(visible_raw_ids, 1):
        for group in range(geometry_dim // 4):
            for pair in range(2):
                payload = json.dumps(
                    [PHASE_VERSION, scope, int(seed), str(int(raw_id)), group, pair],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                bits = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
                angles[local_id, group, pair] = 2 * np.pi * (bits >> 11) / (1 << 53)
    return angles


def fit_bbox_frame(
    vertices: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """World-axis box of Y-up vertices: `(object-to-world [4,4], extents [3])`.
    y is world +Y, x the longer horizontal side (+X, or -Z when the Z side is longer), z = x × y; extents are
    (long, height, short). `rng` picks x when the two horizontal sides are exactly equal."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError("An instance needs at least three complete-mesh vertices.")
    if not np.isfinite(vertices).all():
        raise ValueError("Vertices must be finite.")
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    extents = high - low
    if extents[0] == extents[2]:
        long_side_is_z = bool(rng.integers(2))
    else:
        long_side_is_z = bool(extents[2] > extents[0])
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = (low + high) / 2
    if long_side_is_z:
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        extents = extents[[2, 1, 0]]
    return pose, extents


def recover_camera_poses(
    vertices: np.ndarray, normalized_poses: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Metric camera-to-world poses in the mesh frame from Hyper's normalized `pose`: `(poses, center, radius)`.

    `pose` shares the mesh's axes and is centred on its bounding-box centre and scaled by its radius."""
    vertices = np.asarray(vertices, dtype=np.float64)
    normalized_poses = np.asarray(normalized_poses, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError("Mesh vertices must be a nonempty XYZ array.")
    if normalized_poses.ndim != 3 or normalized_poses.shape[1:] != (4, 4):
        raise ValueError("Camera-to-world poses must have shape [T,4,4].")
    if not np.isfinite(vertices).all() or not np.isfinite(normalized_poses).all():
        raise ValueError("Mesh and camera coordinates must be finite.")
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    radius = float(np.linalg.norm(vertices - center, axis=1).max())
    if radius <= 0:
        raise ValueError("The mesh has zero radius.")
    poses = normalized_poses.copy()
    poses[:, :3, 3] = center + radius * normalized_poses[:, :3, 3]
    return poses, center, radius


def anchor_geometry(
    camera_poses: np.ndarray, object_poses: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Express metric cameras and object frames in the first camera's fixed world frame."""
    camera_extrinsics = np.linalg.inv(np.asarray(camera_poses, dtype=np.float64))
    anchored_cameras = camera_extrinsics @ camera_poses[0]
    anchored_objects = camera_extrinsics[0] @ np.asarray(object_poses, dtype=np.float64)
    return anchored_cameras, anchored_objects


def normalize_intrinsics_by_canvas(
    intrinsics: np.ndarray, width: int, height: int
) -> np.ndarray:
    """Pixel intrinsics `[..., 3, 3]` onto a `width` x `height` canvas spanning [-0.5, 0.5) about its centre."""
    if width <= 0 or height <= 0:
        raise ValueError("Canvas dimensions must be positive.")
    normalization = np.array([[1 / width, 0, -0.5], [0, 1 / height, -0.5], [0, 0, 1]])
    return normalization @ np.asarray(intrinsics, dtype=np.float64)


def normalize_intrinsics_by_principal_point(intrinsics: np.ndarray) -> np.ndarray:
    """WorldPlay's normalization of pixel intrinsics `[..., 3, 3]`: each focal length over twice its principal-point
    coordinate, and the principal point exactly 0.

    Built entry by entry: the equivalent matrix product leaves the principal point a rounding error away from 0."""
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if intrinsics.shape[-2:] != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("Intrinsics must be finite [..., 3, 3] matrices.")
    if np.any(intrinsics[..., 0, 1] != 0) or np.any(intrinsics[..., 1, 0] != 0):
        raise ValueError("Principal-point normalization requires zero skew.")
    if not np.all(intrinsics[..., 2, :] == [0, 0, 1]):
        raise ValueError("Intrinsics must be pinhole matrices.")
    if np.any(intrinsics[..., (0, 1), 2] <= 0):
        raise ValueError("The principal point must lie inside the image.")
    normalized = np.zeros_like(intrinsics)
    normalized[..., 0, 0] = intrinsics[..., 0, 0] / (2 * intrinsics[..., 0, 2])
    normalized[..., 1, 1] = intrinsics[..., 1, 1] / (2 * intrinsics[..., 1, 2])
    normalized[..., 2, 2] = 1
    assert np.all(normalized[..., (0, 1), 2] == 0)
    return normalized


def geometry_tables(
    normalized_intrinsics: np.ndarray,
    camera_extrinsics: np.ndarray,
    object_poses: np.ndarray,
    length_scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct FP32 projection caches from static or per-frame rigid object poses.

    `normalized_intrinsics` `[T, 3, 3]` are already normalized, by one of the two normalizers above."""
    if not np.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("Length scale must be positive.")
    intrinsics = np.asarray(normalized_intrinsics, dtype=np.float64)
    cameras = np.asarray(camera_extrinsics, dtype=np.float64)
    objects = np.asarray(object_poses, dtype=np.float64)
    if intrinsics.shape != (len(cameras), 3, 3) or cameras.shape[1:] != (4, 4):
        raise ValueError(
            "Intrinsics and world-to-camera poses must share their time dimension."
        )
    if objects.ndim not in (3, 4) or objects.shape[-2:] != (4, 4):
        raise ValueError("Object poses must have shape [M,4,4] or [T,M,4,4].")
    if objects.ndim == 4 and objects.shape[0] != len(cameras):
        raise ValueError("Dynamic object poses must match camera times.")
    for poses in (cameras, objects):
        if not np.isfinite(poses).all() or not np.allclose(
            poses[..., 3, :], [0, 0, 0, 1], atol=1e-8
        ):
            raise ValueError("Poses must be finite homogeneous rigid transforms.")
        rotation = poses[..., :3, :3]
        if not np.allclose(rotation.swapaxes(-1, -2) @ rotation, np.eye(3), atol=1e-8):
            raise ValueError("Pose rotations must be orthonormal.")
        if not np.allclose(np.linalg.det(rotation), 1, atol=1e-8):
            raise ValueError("Pose rotations must be right-handed.")
    if not np.isfinite(intrinsics).all() or not np.allclose(
        intrinsics[:, 2], [0, 0, 1]
    ):
        raise ValueError("Intrinsics must be finite pinhole matrices.")
    if np.any(intrinsics[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("Pinhole focal lengths must be positive.")
    rotations = cameras[:, None, :3, :3]
    camera_centers = -(rotations.swapaxes(-1, -2) @ cameras[:, None, :3, 3, None])[
        ..., 0
    ]
    relative = np.broadcast_to(
        np.eye(4), (len(cameras), objects.shape[-3], 4, 4)
    ).copy()
    relative[..., :3, :3] = rotations @ objects[..., :3, :3]
    relative[..., :3, 3] = (
        rotations @ ((objects[..., :3, 3] - camera_centers) / length_scale)[..., None]
    )[..., 0]
    projection = np.broadcast_to(np.eye(4), (len(cameras), 1, 4, 4)).copy()
    projection[:, 0, :3, :3] = intrinsics
    geometry = projection @ relative
    inverse = np.linalg.inv(geometry)
    with np.errstate(over="raise", invalid="raise"):
        geometry = geometry.astype(np.float32)
        inverse = inverse.astype(np.float32)
    if not np.isfinite(geometry).all() or not np.isfinite(inverse).all():
        raise ValueError("Geometry or its inverse is nonfinite.")
    return geometry, inverse


def latent_timestamps(num_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """H3 resets its causal encoder for each 17-frame chunk, retaining every fourth frame."""
    if num_frames != 1 and (num_frames < 5 or (num_frames - 5) % 17):
        raise ValueError(
            "This H3 adapter requires one frame or a canonical 17*m+5 video length."
        )
    times = np.concatenate(
        [
            np.arange(start, min(start + 17, num_frames), 4)
            for start in range(0, num_frames, 17)
        ]
    )
    return times.astype(np.int64), (times // 17 * 17).astype(np.int64)


def token_metadata(
    local_masks: Iterable[np.ndarray],
    num_frames: int,
    latent_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
    instance_count: int,
    purity_threshold: float,
) -> dict[str, np.ndarray]:
    """Vote over actual masks, including background, and each latent's entire causal support."""
    times, support = latent_timestamps(num_frames)
    if latent_shape[0] != len(times) or patch_size[0] != 1:
        raise ValueError(
            "The H3 adapter requires its native latent times and temporal patch size one."
        )
    if not 0 < purity_threshold <= 1 or instance_count < 0:
        raise ValueError("Purity must be in (0,1] and instance count nonnegative.")
    if any(size <= 0 for size in (*latent_shape, *patch_size)):
        raise ValueError("Latent and patch dimensions must be positive.")
    if latent_shape[1] % patch_size[1] or latent_shape[2] % patch_size[2]:
        raise ValueError("Spatial patches must divide the latent canvas.")
    rows, columns = latent_shape[1] // patch_size[1], latent_shape[2] // patch_size[2]
    patch_count = rows * columns
    result = {
        name: []
        for name in (
            "token_instance",
            "token_purity",
            "token_temporal_purity",
            "token_ambiguous",
        )
    }
    expected_shape = None
    next_latent = 0
    seen_frames = 0
    for frame, mask in enumerate(local_masks):
        if frame >= num_frames:
            raise ValueError("More instance frames than the recorded video length.")
        if mask.ndim != 2 or mask.dtype.kind not in "iu":
            raise ValueError("Local masks must be integer images.")
        if expected_shape is None:
            expected_shape = mask.shape
        if (
            mask.shape != expected_shape
            or mask.shape[0] % rows
            or mask.shape[1] % columns
        ):
            raise ValueError("Masks must share a canvas divisible by the token grid.")
        if mask.min() < 0 or mask.max() > instance_count:
            raise ValueError("A mask contains an unregistered local ID.")
        footprint_height, footprint_width = (
            mask.shape[0] // rows,
            mask.shape[1] // columns,
        )
        pixels = footprint_height * footprint_width
        footprints = (
            mask.reshape(rows, footprint_height, columns, footprint_width)
            .transpose(0, 2, 1, 3)
            .reshape(patch_count, pixels)
        )
        encoded = footprints.astype(np.int64) + np.arange(patch_count)[:, None] * (
            instance_count + 1
        )
        coverage = np.bincount(
            encoded.ravel(), minlength=patch_count * (instance_count + 1)
        ).reshape(patch_count, instance_count + 1)
        if frame % 17 == 0:
            accumulated = np.zeros_like(coverage)
        accumulated += coverage
        if next_latent < len(times) and frame == times[next_latent]:
            dominant = coverage.argmax(axis=1)
            purity = coverage[np.arange(patch_count), dominant] / pixels
            temporal_purity = accumulated[np.arange(patch_count), dominant] / (
                pixels * (frame - support[next_latent] + 1)
            )
            ambiguous = (purity < purity_threshold) | (
                temporal_purity < purity_threshold
            )
            result["token_instance"].append(
                np.where(ambiguous, 0, dominant).astype(np.int32)
            )
            result["token_purity"].append(purity.astype(np.float32))
            result["token_temporal_purity"].append(temporal_purity.astype(np.float32))
            result["token_ambiguous"].append(ambiguous)
            next_latent += 1
        seen_frames += 1
    if seen_frames != num_frames or next_latent != len(times):
        raise ValueError("Incomplete instance-mask trajectory.")
    return {
        **{name: np.concatenate(values) for name, values in result.items()},
        "token_time": np.repeat(times, patch_count),
        "token_support_start": np.repeat(support, patch_count),
        "token_valid": np.ones(len(times) * patch_count, dtype=bool),
    }


def backproject_surface_frame(
    frame: dict[str, np.ndarray],
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
    object_poses: np.ndarray,
    object_extents: np.ndarray,
    visible_raw_ids: np.ndarray,
    face_instance: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Recover normalized object-local hit points, leaving unusable pixels finite."""
    instances, faces, depth = (
        frame["instance_local"],
        frame["face_index"],
        frame["depth"],
    )
    if (
        instances.ndim != 2
        or faces.shape != instances.shape
        or depth.shape != instances.shape
    ):
        raise ValueError("Surface passes must share a two-dimensional canvas.")
    if instances.dtype.kind not in "iu" or faces.dtype.kind not in "iu":
        raise TypeError("Surface instance and face passes must be integer arrays.")
    if instances.min() < 0 or instances.max() > len(visible_raw_ids):
        raise ValueError("Surface pass contains an unregistered local instance.")
    usable = (instances > 0) & (faces >= 0) & (faces < len(face_instance))
    usable &= np.isfinite(depth) & (depth > 0)
    selected = np.flatnonzero(usable)
    selected_instances = instances.flat[selected]
    usable.flat[selected] &= (
        face_instance[faces.flat[selected]] == visible_raw_ids[selected_instances - 1]
    )
    coordinates = np.zeros((*instances.shape, 3), dtype=np.float64)
    rows, columns = np.nonzero(usable)
    if not len(rows):
        return coordinates, usable
    pixels = np.column_stack((columns, rows, np.ones(len(rows))))
    camera_points = (
        pixels @ np.linalg.inv(np.asarray(intrinsics, dtype=np.float64)).T
    ) * depth[rows, columns, None]
    camera_pose = np.linalg.inv(np.asarray(extrinsics, dtype=np.float64))
    world_points = camera_points @ camera_pose[:3, :3].T + camera_pose[:3, 3]
    selected_instances = instances[rows, columns]
    poses = np.asarray(object_poses[selected_instances], dtype=np.float64)
    local_points = np.einsum(
        "ni,nij->nj", world_points - poses[:, :3, 3], poses[:, :3, :3]
    )
    half_extent = (
        np.asarray(object_extents[selected_instances], dtype=np.float64).max(axis=1) / 2
    )
    finite_scale = np.isfinite(half_extent) & (half_extent > 0)
    normalized = np.zeros_like(local_points)
    normalized[finite_scale] = (
        local_points[finite_scale] / half_extent[finite_scale, None]
    )
    valid = finite_scale & np.isfinite(normalized).all(axis=1)
    valid &= (np.abs(normalized) <= 1 + SURFACE_COORDINATE_TOLERANCE).all(axis=1)
    coordinates[rows[valid], columns[valid]] = normalized[valid]
    usable[rows, columns] = valid
    return coordinates, usable


def surface_metadata(
    frame_passes: Iterable[dict[str, np.ndarray]],
    metadata: dict[str, np.ndarray],
    manifest: dict,
    face_instance: np.ndarray,
) -> dict[str, np.ndarray]:
    """Select actual visible hits and bound spatial and causal-support surface spread."""
    maximum_spread = manifest["surface_max_spread"]
    if not np.isfinite(maximum_spread) or maximum_spread <= 0:
        raise ValueError("Surface maximum spread must be finite and positive.")
    times, support = latent_timestamps(manifest["num_frames"])
    rows = manifest["latent_height"] // manifest["patch_size"][1]
    columns = manifest["latent_width"] // manifest["patch_size"][2]
    if manifest["patch_size"][0] != 1 or len(times) != manifest["num_latent_frames"]:
        raise ValueError(
            "Surface metadata requires native H3 latent times and temporal patches."
        )
    if (
        rows <= 0
        or columns <= 0
        or manifest["height"] % rows
        or manifest["width"] % columns
    ):
        raise ValueError("Surface canvas must divide into the token grid.")
    footprint_height, footprint_width = (
        manifest["height"] // rows,
        manifest["width"] // columns,
    )
    patch_count = rows * columns
    token_count = len(times) * patch_count
    if not np.array_equal(metadata["token_time"], np.repeat(times, patch_count)):
        raise ValueError("Surface token times must follow the native H3 row order.")
    if not np.array_equal(
        metadata["token_support_start"], np.repeat(support, patch_count)
    ):
        raise ValueError("Surface support must start at the causal chunk boundary.")
    result = {
        "token_surface_coordinates": np.zeros((token_count, 3), dtype=np.float32),
        "token_surface_valid": np.zeros(token_count, dtype=bool),
        "token_surface_pixel": np.full((token_count, 2), -1, dtype=np.int32),
        "token_surface_face_index": np.full(token_count, -1, dtype=np.int64),
        "token_surface_spatial_spread": np.zeros(token_count, dtype=np.float32),
        "token_surface_temporal_spread": np.zeros(token_count, dtype=np.float32),
    }
    center_distance = (
        (np.arange(footprint_height)[:, None] - (footprint_height - 1) / 2) ** 2
        + (np.arange(footprint_width)[None, :] - (footprint_width - 1) / 2) ** 2
    ).ravel()
    eligible = (metadata["token_instance"] > 0) & metadata["token_valid"]
    eligible &= ~metadata["token_ambiguous"]
    eligible &= metadata["token_purity"] >= manifest["purity_threshold"]
    eligible &= metadata["token_temporal_purity"] >= manifest["purity_threshold"]
    chunk, next_latent, seen_frames = [], 0, 0
    for frame_index, frame in enumerate(frame_passes):
        if frame_index >= manifest["num_frames"]:
            raise ValueError("Too many surface frames for the trajectory.")
        if frame["instance_local"].shape != (manifest["height"], manifest["width"]):
            raise ValueError("Surface frame canvas differs from its manifest.")
        coordinates, usable = backproject_surface_frame(
            frame,
            metadata["camera_intrinsics"][frame_index],
            metadata["camera_extrinsics"][frame_index],
            metadata["object_poses"],
            metadata["object_extents"],
            metadata["visible_raw_ids"],
            face_instance,
        )
        if frame_index % 17 == 0:
            chunk = []
        chunk.append((frame["instance_local"], coordinates, usable))
        if next_latent < len(times) and frame_index == times[next_latent]:
            offset = next_latent * patch_count
            for spatial_index in np.flatnonzero(
                eligible[offset : offset + patch_count]
            ):
                token = offset + spatial_index
                token_row, token_column = divmod(spatial_index, columns)
                region = (
                    slice(
                        token_row * footprint_height, (token_row + 1) * footprint_height
                    ),
                    slice(
                        token_column * footprint_width,
                        (token_column + 1) * footprint_width,
                    ),
                )
                instance = metadata["token_instance"][token]
                candidates = np.flatnonzero(
                    (frame["instance_local"][region] == instance) & usable[region]
                )
                if not len(candidates):
                    continue
                selected = candidates[np.argmin(center_distance[candidates])]
                pixel_row, pixel_column = divmod(selected, footprint_width)
                pixel_row += token_row * footprint_height
                pixel_column += token_column * footprint_width
                representative = coordinates[pixel_row, pixel_column]
                result["token_surface_pixel"][token] = pixel_column, pixel_row
                result["token_surface_face_index"][token] = frame["face_index"][
                    pixel_row, pixel_column
                ]
                temporal_spread, invalid_support = 0.0, False
                for support_instances, support_points, support_usable in chunk:
                    selected_instance = support_instances[region] == instance
                    invalid_support |= bool(
                        np.any(selected_instance & ~support_usable[region])
                    )
                    points = support_points[region][
                        selected_instance & support_usable[region]
                    ]
                    distances = np.linalg.norm(points - representative, axis=1)
                    spatial_spread = float(distances.max(initial=0))
                    temporal_spread = max(temporal_spread, spatial_spread)
                result["token_surface_spatial_spread"][token] = spatial_spread
                result["token_surface_temporal_spread"][token] = temporal_spread
                if not invalid_support and temporal_spread <= maximum_spread:
                    result["token_surface_coordinates"][token] = representative
                    result["token_surface_valid"][token] = True
            next_latent += 1
        seen_frames += 1
    if seen_frames != manifest["num_frames"] or next_latent != len(times):
        raise ValueError("Incomplete surface-frame trajectory.")
    validate_surface_metadata({**metadata, **result}, manifest)
    return result


def validate_surface_metadata(arrays: dict[str, np.ndarray], manifest: dict) -> None:
    """Validate the optional surface contract before model loading or publication."""
    for key, expected in SURFACE_CONTRACT.items():
        if manifest.get(key) != expected:
            raise ValueError(f"Surface metadata requires {key}={expected!r}.")
    maximum_spread = manifest.get("surface_max_spread")
    if (
        not isinstance(maximum_spread, (int, float))
        or not np.isfinite(maximum_spread)
        or maximum_spread <= 0
    ):
        raise ValueError("Surface maximum spread must be finite and positive.")
    count = len(arrays["token_time"])
    shapes = {
        "token_surface_coordinates": ((count, 3), np.dtype("float32")),
        "token_surface_valid": ((count,), np.dtype("bool")),
        "token_surface_pixel": ((count, 2), np.dtype("int32")),
        "token_surface_face_index": ((count,), np.dtype("int64")),
        "token_surface_spatial_spread": ((count,), np.dtype("float32")),
        "token_surface_temporal_spread": ((count,), np.dtype("float32")),
    }
    for key, (shape, dtype) in shapes.items():
        if key not in arrays:
            raise ValueError(f"Missing surface metadata array: {key}.")
        if (
            arrays[key].shape != shape
            or arrays[key].dtype != dtype
            or not np.isfinite(arrays[key]).all()
        ):
            raise ValueError(
                f"Surface array {key} must be finite {dtype} with shape {shape}."
            )
    valid = arrays["token_surface_valid"]
    coordinates = arrays["token_surface_coordinates"]
    pixels = arrays["token_surface_pixel"]
    faces = arrays["token_surface_face_index"]
    spatial_spread = arrays["token_surface_spatial_spread"]
    temporal_spread = arrays["token_surface_temporal_spread"]
    if np.any(coordinates[~valid] != 0) or np.any(
        np.abs(coordinates[valid]) > 1 + SURFACE_COORDINATE_TOLERANCE
    ):
        raise ValueError(
            "Invalid surfaces need zero coordinates; valid coordinates must be normalized."
        )
    if np.any(spatial_spread < 0) or np.any(temporal_spread < spatial_spread):
        raise ValueError(
            "Surface temporal spread must contain the nonnegative spatial spread."
        )
    reliable = (
        arrays["token_valid"]
        & ~arrays["token_ambiguous"]
        & (arrays["token_instance"] > 0)
    )
    reliable &= arrays["token_purity"] >= manifest["purity_threshold"]
    reliable &= arrays["token_temporal_purity"] >= manifest["purity_threshold"]
    if np.any(valid & (~reliable | (temporal_spread > maximum_spread))):
        raise ValueError(
            "Valid surfaces must pass instance purity and surface spread checks."
        )
    if np.any(
        arrays["object_extents"][arrays["token_instance"][valid]].max(axis=1) <= 0
    ):
        raise ValueError("Valid surfaces need a positive object normalization extent.")
    present = faces >= 0
    if np.any(faces < -1) or np.any(pixels[~present] != -1) or np.any(valid & ~present):
        raise ValueError("Surface representative face and pixel provenance disagree.")
    if (
        np.any(pixels[present] < 0)
        or np.any(pixels[present, 0] >= manifest["width"])
        or np.any(pixels[present, 1] >= manifest["height"])
    ):
        raise ValueError("Surface representative pixels are outside the canvas.")
    rows = manifest["latent_height"] // manifest["patch_size"][1]
    columns = manifest["latent_width"] // manifest["patch_size"][2]
    token_indices = np.flatnonzero(present) % (rows * columns)
    if np.any(
        pixels[present, 0] // (manifest["width"] // columns) != token_indices % columns
    ) or np.any(
        pixels[present, 1] // (manifest["height"] // rows) != token_indices // columns
    ):
        raise ValueError(
            "Surface representative pixels must belong to their token footprint."
        )
