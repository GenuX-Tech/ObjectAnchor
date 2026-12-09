"""Instance identity and BBox PRoPE: replacement operators over complete native rotary pairs that leave values
unchanged, and the parallel branch's transforms of queries, keys, values and the attention output."""

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .prope_kernels import BRANCH_GEOMETRY_DIM, prope_branch_transform


class PropeMetadata(NamedTuple):
    """Gathered geometry [B,N,4,4], phases [B,N,J,2], and eligibility [B,N].

    Floating tensors are FP32; geo_indices lists complete native rotary pairs.
    """

    geometry: torch.Tensor
    geometry_inverse: torch.Tensor
    cosine: torch.Tensor
    sine: torch.Tensor
    use_geometry: torch.Tensor
    geo_indices: torch.Tensor


class SurfacePropeMetadata(NamedTuple):
    """Disjoint camera, surface and ID operators over complete spatial rotary pairs.

    Floating tensors are FP32; masks and indices remain tensors for compiled blocks.
    """

    camera_geometry: torch.Tensor
    camera_geometry_inverse: torch.Tensor
    surface_cosine: torch.Tensor
    surface_sine: torch.Tensor
    identity_cosine: torch.Tensor
    identity_sine: torch.Tensor
    use_geometry: torch.Tensor
    use_surface: torch.Tensor
    geo_indices: torch.Tensor


class DisjointPropeMetadata(NamedTuple):
    """Geometry, optional surface pairs, and eight independent positive ID rotations.

    Surface tables may have zero width; identity eligibility follows use_geometry.
    """

    geometry: torch.Tensor
    geometry_inverse: torch.Tensor
    surface_cosine: torch.Tensor
    surface_sine: torch.Tensor
    identity_cosine: torch.Tensor
    identity_sine: torch.Tensor
    use_geometry: torch.Tensor
    use_surface: torch.Tensor
    geo_indices: torch.Tensor


class ParallelPropeMetadata(NamedTuple):
    """Per-row geometry and its inverse [B,N,4,4] and identity phases [B,N,P] of the parallel PRoPE branch.

    Floating tensors are FP32. Rows outside the video carry G = I and phase 0, which the branch passes unchanged.
    """

    geometry: torch.Tensor
    geometry_inverse: torch.Tensor
    identity_cosine: torch.Tensor
    identity_sine: torch.Tensor


def validate_geo_indices(
    geo_indices: Sequence[int], rope_freq_dim: int, head_dim: int
) -> None:
    """Validate channel configuration on the host before copying it to the accelerator."""
    rotary_half = 3 * rope_freq_dim
    if rope_freq_dim < 1 or head_dim < 2 * rotary_half:
        raise ValueError("The head must contain all three native rotary axes.")
    if not geo_indices or len(geo_indices) % 4:
        raise ValueError("Geometry dimensions must be positive and divisible by four.")
    if any(type(index) is not int for index in geo_indices):
        raise TypeError("Geometry indices must be host integers.")
    if len(set(geo_indices)) != len(geo_indices):
        raise ValueError("Geometry indices must be unique.")
    for first, second in zip(geo_indices[::2], geo_indices[1::2], strict=True):
        if not 0 <= first < rotary_half or second != first + rotary_half:
            raise ValueError(
                "Geometry indices must contain ordered, complete split-half rotary pairs."
            )


def select_geo_indices(
    geometry_dim: int, rope_freq_dim: int, head_dim: int
) -> tuple[int, ...]:
    """Balance complete pairs over time/height/width and each axis's frequency range."""
    if geometry_dim <= 0 or geometry_dim % 4 or geometry_dim > 6 * rope_freq_dim:
        raise ValueError(
            "Geometry dimensions must be a positive multiple of four within the native rotary width."
        )
    indices = []
    pairs_per_axis, extra_pairs = divmod(geometry_dim // 2, 3)
    for axis in range(3):
        pair_count = pairs_per_axis + (axis < extra_pairs)
        for pair in range(pair_count):
            frequency = (
                round(pair * (rope_freq_dim - 1) / (pair_count - 1))
                if pair_count > 1
                else rope_freq_dim // 2
            )
            first = axis * rope_freq_dim + frequency
            indices.extend((first, first + 3 * rope_freq_dim))
    validate_geo_indices(indices, rope_freq_dim, head_dim)
    return tuple(indices)


def select_surface_geo_indices(
    geometry_dim: int, rope_freq_dim: int, head_dim: int
) -> tuple[int, ...]:
    """Replace every spatial pair, preserving all native time and unrotated channels."""
    if geometry_dim != 4 * rope_freq_dim:
        raise ValueError(
            "Surface PRoPE requires the full native spatial channel budget."
        )
    indices = tuple(
        channel
        for first in range(rope_freq_dim, 3 * rope_freq_dim)
        for channel in (first, first + 3 * rope_freq_dim)
    )
    validate_geo_indices(indices, rope_freq_dim, head_dim)
    return indices


def _phase_transpose(
    features: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> torch.Tensor:
    first, second = features.unflatten(-1, (2, 2)).unbind(-1)
    return torch.stack(
        (cosine * first + sine * second, -sine * first + cosine * second), dim=-1
    ).flatten(-3)


def _blend_native(
    native: torch.Tensor,
    replaced: torch.Tensor,
    enabled: torch.Tensor,
    strength: float | torch.Tensor,
) -> torch.Tensor:
    """Eligible rows move from native toward replaced; a host 1.0 replaces outright."""
    if isinstance(strength, torch.Tensor) or strength < 1:
        replaced = torch.lerp(native, replaced, strength)
    return torch.where(enabled, replaced, native)


def apply_id_bbox_qk(
    query_raw: torch.Tensor,
    key_raw: torch.Tensor,
    query_base: torch.Tensor,
    key_base: torch.Tensor,
    metadata: PropeMetadata,
    strength: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace selected channels of [B,N,H,D] Q/K with D=GS, preserving native exclusions.

    Inputs are post-QK-norm; base tensors already carry the unchanged native RoPE.
    """
    if not isinstance(strength, torch.Tensor):
        if not 0 <= strength <= 1:
            raise ValueError("PRoPE strength must be within [0, 1].")
        if strength == 0:
            return query_base, key_base
    elif strength.ndim != 0 or strength.dtype != torch.float32:
        raise ValueError("Active PRoPE strength must be a scalar FP32 tensor.")

    batch_size, sequence_length, heads, _ = query_raw.shape
    if not (query_raw.shape == key_raw.shape == query_base.shape == key_base.shape):
        raise ValueError("PRoPE requires matching Q/K head counts and row layouts.")
    geometry_dim = metadata.geo_indices.numel()
    if geometry_dim == 0 or geometry_dim % 4:
        raise ValueError("Geometry dimensions must be positive and divisible by four.")
    if metadata.geometry.shape != (batch_size, sequence_length, 4, 4):
        raise ValueError("PRoPE geometry must match the batch and packed sequence.")
    if metadata.geometry_inverse.shape != metadata.geometry.shape:
        raise ValueError("PRoPE inverse geometry must match geometry.")
    if metadata.cosine.shape != (batch_size, sequence_length, geometry_dim // 4, 2):
        raise ValueError(
            "PRoPE phases must match the geometry blocks and packed sequence."
        )
    if metadata.sine.shape != metadata.cosine.shape:
        raise ValueError("PRoPE sine and cosine tables must match.")
    if metadata.use_geometry.shape != (batch_size, sequence_length):
        raise ValueError("PRoPE eligibility must match the packed sequence.")

    with torch.autocast(device_type=query_raw.device.type, enabled=False):
        query = (
            query_raw.index_select(-1, metadata.geo_indices)
            .float()
            .reshape(batch_size, sequence_length, heads, geometry_dim // 4, 4)
        )
        key = (
            key_raw.index_select(-1, metadata.geo_indices)
            .float()
            .reshape(batch_size, sequence_length, heads, geometry_dim // 4, 4)
        )
        # Column-vector Q uses G transpose; K uses its inverse, then both use S transpose.
        query = torch.einsum("bnji,bnhgj->bnhgi", metadata.geometry.float(), query)
        key = torch.einsum("bnij,bnhgj->bnhgi", metadata.geometry_inverse.float(), key)
        cosine, sine = (
            metadata.cosine[:, :, None].float(),
            metadata.sine[:, :, None].float(),
        )
        query = _phase_transpose(query, cosine, sine)
        key = _phase_transpose(key, cosine, sine)
        query_native = query_base.index_select(-1, metadata.geo_indices).float()
        key_native = key_base.index_select(-1, metadata.geo_indices).float()
        enabled = metadata.use_geometry[:, :, None, None]
        query = _blend_native(query_native, query, enabled, strength)
        key = _blend_native(key_native, key, enabled, strength)
    return (
        query_base.index_copy(-1, metadata.geo_indices, query.to(query_base.dtype)),
        key_base.index_copy(-1, metadata.geo_indices, key.to(key_base.dtype)),
    )


def _rotate_pairs(
    features: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor
) -> torch.Tensor:
    first, second = features.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack(
        (cosine * first - sine * second, sine * first + cosine * second), dim=-1
    ).flatten(-2)


def apply_surface_id_qk(
    query_raw: torch.Tensor,
    key_raw: torch.Tensor,
    query_base: torch.Tensor,
    key_base: torch.Tensor,
    metadata: SurfacePropeMetadata,
    strength: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply independent camera, local-surface and identity operators to [B,N,H,D].

    Unreliable surface rows retain native surface/ID channels and camera-only geometry.
    """
    if not isinstance(strength, torch.Tensor) and strength == 0:
        return query_base, key_base
    surface_dim = metadata.surface_cosine.shape[-1] * 2
    identity_dim = metadata.identity_cosine.shape[-1] * 2
    camera_dim = metadata.geo_indices.numel() - surface_dim - identity_dim
    if camera_dim <= 0 or camera_dim % 4 or surface_dim <= 0 or surface_dim % 6:
        raise ValueError(
            "Surface PRoPE requires camera 4-D blocks and three surface axes."
        )
    if identity_dim <= 0:
        raise ValueError("Surface PRoPE requires independent identity pairs.")
    enabled = torch.cat(
        (
            metadata.use_geometry[..., None].expand(-1, -1, camera_dim),
            (metadata.use_geometry & metadata.use_surface)[..., None].expand(
                -1, -1, surface_dim + identity_dim
            ),
        ),
        dim=-1,
    )[:, :, None]
    return _apply_partitioned_qk(
        query_raw,
        key_raw,
        query_base,
        key_base,
        DisjointPropeMetadata(
            metadata.camera_geometry,
            metadata.camera_geometry_inverse,
            metadata.surface_cosine,
            metadata.surface_sine,
            metadata.identity_cosine,
            -metadata.identity_sine,
            metadata.use_geometry,
            metadata.use_surface,
            metadata.geo_indices,
        ),
        enabled,
        strength,
    )


def apply_disjoint_id_qk(
    query_raw: torch.Tensor,
    key_raw: torch.Tensor,
    query_base: torch.Tensor,
    key_base: torch.Tensor,
    metadata: DisjointPropeMetadata,
    strength: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply geometry and optional surface transforms beside sixteen positive ID channels.

    ID rotation uses raw post-normalization Q/K, even when surface coordinates are invalid.
    """
    if not isinstance(strength, torch.Tensor) and strength == 0:
        return query_base, key_base
    surface_dim = metadata.surface_cosine.shape[-1] * 2
    identity_dim = metadata.identity_cosine.shape[-1] * 2
    if metadata.geo_indices.numel() != 64 or identity_dim != 16:
        raise ValueError("Disjoint PRoPE requires 64 replacement and 16 ID channels.")
    if surface_dim not in (0, 36):
        raise ValueError("Disjoint PRoPE requires zero or 36 surface channels.")
    geometry_dim = metadata.geo_indices.numel() - surface_dim - identity_dim
    enabled = torch.cat(
        (
            metadata.use_geometry[..., None].expand(-1, -1, geometry_dim),
            (metadata.use_geometry & metadata.use_surface)[..., None].expand(
                -1, -1, surface_dim
            ),
            metadata.use_geometry[..., None].expand(-1, -1, identity_dim),
        ),
        dim=-1,
    )[:, :, None]
    return _apply_partitioned_qk(
        query_raw, key_raw, query_base, key_base, metadata, enabled, strength
    )


def _apply_partitioned_qk(
    query_raw: torch.Tensor,
    key_raw: torch.Tensor,
    query_base: torch.Tensor,
    key_base: torch.Tensor,
    metadata: DisjointPropeMetadata,
    enabled: torch.Tensor,
    strength: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(strength, torch.Tensor):
        if not 0 <= strength <= 1:
            raise ValueError("PRoPE strength must be within [0, 1].")
    elif strength.ndim != 0 or strength.dtype != torch.float32:
        raise ValueError("Active PRoPE strength must be a scalar FP32 tensor.")

    batch_size, sequence_length, heads, _ = query_raw.shape
    if not (query_raw.shape == key_raw.shape == query_base.shape == key_base.shape):
        raise ValueError(
            "Partitioned PRoPE requires matching Q/K head counts and row layouts."
        )
    surface_dim = metadata.surface_cosine.shape[-1] * 2
    identity_dim = metadata.identity_cosine.shape[-1] * 2
    camera_dim = metadata.geo_indices.numel() - surface_dim - identity_dim
    shapes = (
        (metadata.geometry, (batch_size, sequence_length, 4, 4)),
        (metadata.geometry_inverse, (batch_size, sequence_length, 4, 4)),
        (metadata.surface_cosine, (batch_size, sequence_length, surface_dim // 2)),
        (metadata.surface_sine, (batch_size, sequence_length, surface_dim // 2)),
        (metadata.identity_cosine, (batch_size, sequence_length, identity_dim // 2)),
        (metadata.identity_sine, (batch_size, sequence_length, identity_dim // 2)),
        (metadata.use_geometry, (batch_size, sequence_length)),
        (metadata.use_surface, (batch_size, sequence_length)),
    )
    for tensor, shape in shapes:
        if tensor.shape != shape:
            raise ValueError(
                "Partitioned PRoPE metadata does not match the packed sequence."
            )

    with torch.autocast(device_type=query_raw.device.type, enabled=False):
        query = query_raw.index_select(-1, metadata.geo_indices).float()
        key = key_raw.index_select(-1, metadata.geo_indices).float()
        query_camera = query[..., :camera_dim].reshape(
            batch_size, sequence_length, heads, camera_dim // 4, 4
        )
        key_camera = key[..., :camera_dim].reshape_as(query_camera)
        query_camera = torch.einsum(
            "bnji,bnhgj->bnhgi", metadata.geometry.float(), query_camera
        ).flatten(-2)
        key_camera = torch.einsum(
            "bnij,bnhgj->bnhgi", metadata.geometry_inverse.float(), key_camera
        ).flatten(-2)
        surface_stop = camera_dim + surface_dim
        surface_cosine = metadata.surface_cosine[:, :, None].float()
        surface_sine = metadata.surface_sine[:, :, None].float()
        identity_cosine = metadata.identity_cosine[:, :, None].float()
        identity_sine = metadata.identity_sine[:, :, None].float()
        query = torch.cat(
            (
                query_camera,
                _rotate_pairs(
                    query[..., camera_dim:surface_stop], surface_cosine, surface_sine
                ),
                _rotate_pairs(
                    query[..., surface_stop:], identity_cosine, identity_sine
                ),
            ),
            dim=-1,
        )
        key = torch.cat(
            (
                key_camera,
                _rotate_pairs(
                    key[..., camera_dim:surface_stop], surface_cosine, surface_sine
                ),
                _rotate_pairs(key[..., surface_stop:], identity_cosine, identity_sine),
            ),
            dim=-1,
        )
        query_native = query_base.index_select(-1, metadata.geo_indices).float()
        key_native = key_base.index_select(-1, metadata.geo_indices).float()
        query = _blend_native(query_native, query, enabled, strength)
        key = _blend_native(key_native, key, enabled, strength)
    return (
        query_base.index_copy(-1, metadata.geo_indices, query.to(query_base.dtype)),
        key_base.index_copy(-1, metadata.geo_indices, key.to(key_base.dtype)),
    )


def prope_branch_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: ParallelPropeMetadata,
    values: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The parallel branch's Q, K and V from normalized, unrotated [B,N,H,D] queries and keys and projected values.

    Camera: Q takes Gᵀ, K and V take G⁻¹, so a branch logit sees G_i G_j⁻¹. Identity: Q, K and V all turn by
    R(+φ), the native RoPE's direction, so a logit sees R(φ_j − φ_i). With `values` off, V passes as it is.
    """
    if not (query.shape == key.shape == value.shape):
        raise ValueError("The PRoPE branch requires matching Q/K/V head counts and row layouts.")
    return (
        _branch_transform(
            query, metadata.geometry.transpose(-1, -2), metadata.identity_cosine, metadata.identity_sine, 1.0
        ),
        _branch_transform(key, metadata.geometry_inverse, metadata.identity_cosine, metadata.identity_sine, 1.0),
        _branch_transform(value, metadata.geometry_inverse, metadata.identity_cosine, metadata.identity_sine, 1.0)
        if values
        else value,
    )


def prope_branch_output(output: torch.Tensor, metadata: ParallelPropeMetadata, values: bool = True) -> torch.Tensor:
    """The branch's [B,N,H,D] attention output carried back into each row's own frame: G, and R(−φ) for identity.

    With `values` off, V never left its frame, so the output passes as it is."""
    if not values:
        return output
    return _branch_transform(output, metadata.geometry, metadata.identity_cosine, metadata.identity_sine, -1.0)


def _branch_transform(
    features: torch.Tensor, matrix: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, sine_sign: float
) -> torch.Tensor:
    """Each row's `matrix` on every four channels below 96, R(sine_sign · θ) on the pairs (96 + p, 96 + P + p), the
    rest unchanged, in FP32 and cast back to the input dtype: on CUDA the `prope_kernels` pass, elsewhere torch."""
    batch_size, sequence_length, _, head_dim = features.shape
    pair_count = cosine.shape[-1]
    if matrix.shape != (batch_size, sequence_length, 4, 4):
        raise ValueError("PRoPE branch geometry must be one 4 x 4 matrix per packed row.")
    if cosine.shape != (batch_size, sequence_length, pair_count) or sine.shape != cosine.shape:
        raise ValueError("PRoPE branch phases must be one table per packed row.")
    if pair_count == 0 or BRANCH_GEOMETRY_DIM + 2 * pair_count > head_dim:
        raise ValueError("The PRoPE branch needs identity pairs that fit the head after its geometry channels.")
    # The tables are the loader's per-row data, and the kernel's backward gives them no gradient.
    assert not matrix.requires_grad, "the branch geometry is data, not a parameter"
    assert not cosine.requires_grad, "the branch phases are data, not parameters"
    assert not sine.requires_grad, "the branch phases are data, not parameters"
    if features.is_cuda:
        return prope_branch_transform(features, matrix, cosine, sine, sine_sign)
    return branch_transform_torch(features, matrix, cosine, sine, sine_sign)


def branch_transform_torch(
    features: torch.Tensor, matrix: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, sine_sign: float
) -> torch.Tensor:
    """`prope_kernels.prope_branch_transform` in torch, FP32 with autocast off: the branch off CUDA, and the kernel's
    reference."""
    pair_count = cosine.shape[-1]
    identity_stop = BRANCH_GEOMETRY_DIM + 2 * pair_count
    with torch.autocast(device_type=features.device.type, enabled=False):
        upcast = features.float()
        groups = upcast[..., :BRANCH_GEOMETRY_DIM].unflatten(-1, (BRANCH_GEOMETRY_DIM // 4, 4))
        geometry = torch.einsum("bnij,bnhgj->bnhgi", matrix.float(), groups).flatten(-2)
        first = upcast[..., BRANCH_GEOMETRY_DIM : BRANCH_GEOMETRY_DIM + pair_count]
        second = upcast[..., BRANCH_GEOMETRY_DIM + pair_count : identity_stop]
        cosine, sine = cosine[:, :, None].float(), sine_sign * sine[:, :, None].float()
        transformed = torch.cat(
            (
                geometry,
                cosine * first - sine * second,
                sine * first + cosine * second,
                upcast[..., identity_stop:],
            ),
            dim=-1,
        )
    return transformed.to(features.dtype)
