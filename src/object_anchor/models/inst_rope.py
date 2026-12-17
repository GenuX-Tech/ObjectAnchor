"""Object Anchor's InstRoPE branch transform: per-row camera/object geometry on the first 96 channels of each head and
instance identity rotation on the pairs after them, applied to attention queries and keys."""

from typing import NamedTuple

import torch

INST_ROPE_GEOMETRY_DIM = 96


class InstRoPEMetadata(NamedTuple):
    """Per-row geometry [1,N,4,4], its inverse, and identity phase cos/sin [1,N,8]."""

    geometry: torch.Tensor
    geometry_inverse: torch.Tensor
    identity_cosine: torch.Tensor
    identity_sine: torch.Tensor


def inst_rope_transform(
    features: torch.Tensor, matrix: torch.Tensor, identity_cosine: torch.Tensor, identity_sine: torch.Tensor
) -> torch.Tensor:
    pairs = identity_cosine.shape[-1]
    identity_stop = INST_ROPE_GEOMETRY_DIM + 2 * pairs
    upcast = features.float()
    groups = upcast[..., :INST_ROPE_GEOMETRY_DIM].unflatten(-1, (INST_ROPE_GEOMETRY_DIM // 4, 4))
    geometry = torch.einsum("bnij,bnhgj->bnhgi", matrix.float(), groups).flatten(-2)
    first = upcast[..., INST_ROPE_GEOMETRY_DIM : INST_ROPE_GEOMETRY_DIM + pairs]
    second = upcast[..., INST_ROPE_GEOMETRY_DIM + pairs : identity_stop]
    cosine, sine = identity_cosine[:, :, None].float(), identity_sine[:, :, None].float()
    transformed = torch.cat(
        (geometry, cosine * first - sine * second, sine * first + cosine * second, upcast[..., identity_stop:]),
        dim=-1,
    )
    return transformed.to(features.dtype)
