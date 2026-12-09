"""The parallel PRoPE branch's per-row transforms as one Triton pass per tensor.

Compiled, torch puts each row's 4 x 4 matrix through a batched float32 GEMM on CUDA cores. Here a program owns one row,
all heads: it reads the row once and applies the row's matrix and identity phases in float32 from the input dtype, one
rounding at the store. `prope_branch_transform` is that pass alone, with a backward, and is what `prope` runs on CUDA.
`prope_branch_stack` also normalizes each head once and rotates the query and key, where compiled elementwise kernels
recompute each head's norm for every channel they gather, and writes the native and the branch version side by side, as
the stacked attention call reads them, normalized values kept in float32 as the compiled path keeps them. It has no
backward, so it serves inference.
"""

import torch
import triton
import triton.language as tl

# The parallel branch's geometry spans each head's channels [0, 96) in groups of four; its identity pairs follow.
BRANCH_GEOMETRY_DIM = 96


@triton.jit
def _gathered(x_row, weight_ptr, channels, live, rstd, NORM: tl.constexpr):
    """Channels `channels` of every head of the row in float32, normalized as the compiled `nn.RMSNorm` leaves them."""
    values = tl.load(x_row + channels, mask=live, other=0.0).to(tl.float32)
    if NORM:
        values = values * rstd * tl.load(weight_ptr + channels).to(tl.float32)
    return values


@triton.jit
def _branch_kernel(
    x_ptr,
    x_row_stride,
    x_head_stride,
    weight_ptr,
    eps,
    rotary_cos_ptr,
    rotary_sin_ptr,
    matrix_ptr,
    matrix_row_stride,
    matrix_i_stride,
    matrix_j_stride,
    identity_cos_ptr,
    identity_sin_ptr,
    identity_row_stride,
    sine_sign,
    out_ptr,
    branch_offset,
    HEADS: tl.constexpr,
    HEADS_P2: tl.constexpr,
    D: tl.constexpr,
    ROTARY: tl.constexpr,
    GEOMETRY: tl.constexpr,
    PAIRS: tl.constexpr,
    NORM: tl.constexpr,
    NATIVE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    heads = tl.arange(0, HEADS_P2)[:, None]
    channels = tl.arange(0, D)[None, :]
    live = heads < HEADS
    x_row = x_ptr + row * x_row_stride + heads * x_head_stride
    rstd = 0.0
    if NORM:
        own = tl.load(x_row + channels, mask=live, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(own * own, axis=1)[:, None] / D + eps)
    features = _gathered(x_row, weight_ptr, channels, live, rstd, NORM)
    out_row = out_ptr + row * HEADS * D + heads * D + channels
    if NATIVE:
        native = features
        if NORM:
            # `apply_rotary_emb`: rotate_half over the leading ROTARY channels; past them the tables hold cos 1, sin 0.
            half = ROTARY // 2
            partner = tl.where(channels < half, channels + half, tl.where(channels < ROTARY, channels - half, channels))
            partner_values = _gathered(x_row, weight_ptr, partner, live, rstd, NORM)
            rotated = tl.where(channels < half, -partner_values, partner_values)
            cosine = tl.load(rotary_cos_ptr + row * D + channels)
            sine = tl.load(rotary_sin_ptr + row * D + channels)
            native = features * cosine + rotated * sine
        tl.store(out_row, native.to(out_ptr.dtype.element_ty), mask=live)

    # Each four channels below GEOMETRY take the row's 4 x 4 matrix, its columns summed in order.
    group = (channels // 4) * 4
    matrix_row = matrix_ptr + row * matrix_row_stride + (channels % 4) * matrix_i_stride
    geometry = tl.load(matrix_row) * _gathered(x_row, weight_ptr, group, live, rstd, NORM)
    for column in tl.static_range(1, 4):
        entry = tl.load(matrix_row + column * matrix_j_stride)
        geometry = geometry + entry * _gathered(x_row, weight_ptr, group + column, live, rstd, NORM)
    # The pairs (GEOMETRY + p, GEOMETRY + PAIRS + p) turn by the row's phase p; the channels past them pass unchanged.
    in_pairs = (channels >= GEOMETRY) & (channels < GEOMETRY + 2 * PAIRS)
    leading = channels < GEOMETRY + PAIRS
    pair = tl.where(in_pairs, tl.where(leading, channels - GEOMETRY, channels - GEOMETRY - PAIRS), 0)
    cosine = tl.load(identity_cos_ptr + row * identity_row_stride + pair)
    sine = tl.load(identity_sin_ptr + row * identity_row_stride + pair) * sine_sign
    first = _gathered(x_row, weight_ptr, GEOMETRY + pair, live, rstd, NORM)
    second = _gathered(x_row, weight_ptr, GEOMETRY + PAIRS + pair, live, rstd, NORM)
    identity = tl.where(leading, cosine * first - sine * second, sine * first + cosine * second)
    branch = tl.where(channels < GEOMETRY, geometry, tl.where(in_pairs, identity, features))
    tl.store(out_row + branch_offset, branch.to(out_ptr.dtype.element_ty), mask=live)


def _launch(features, matrix, identity_cosine, identity_sine, sine_sign, stack, norm=None, rotary=None):
    """One tensor through the kernel into a new `(2 if stack else 1, rows, heads, dim)`; `norm` is `(weight, eps)` and
    `rotary` `(cos, sin, rotary_dim)`, both or neither."""
    _, rows, heads, dim = features.shape
    assert features.shape[0] == 1, features.shape
    assert features.stride(3) == 1, features.stride()
    assert dim == triton.next_power_of_2(dim), f"a head of {dim} channels is not one Triton block"
    assert (norm is None) == (rotary is None), "a normalized query or key is also rotated"
    output = features.new_empty((2 if stack else 1, rows, heads, dim))
    weight, eps = norm if norm is not None else (features, 0.0)
    cosine, sine, rotary_dim = rotary if rotary is not None else (features, features, dim)
    if rotary is not None:
        assert cosine.shape == (rows, dim), cosine.shape
        assert cosine.is_contiguous(), cosine.stride()
        assert sine.is_contiguous(), sine.stride()
        assert rotary_dim % 2 == 0, rotary_dim
        assert rotary_dim <= dim, (rotary_dim, dim)
    _branch_kernel[(rows,)](
        features,
        features.stride(1),
        features.stride(2),
        weight,
        eps,
        cosine,
        sine,
        matrix,
        matrix.stride(1),
        matrix.stride(2),
        matrix.stride(3),
        identity_cosine,
        identity_sine,
        identity_cosine.stride(1),
        sine_sign,
        output,
        rows * heads * dim if stack else 0,
        HEADS=heads,
        HEADS_P2=triton.next_power_of_2(heads),
        D=dim,
        ROTARY=rotary_dim,
        GEOMETRY=BRANCH_GEOMETRY_DIM,
        PAIRS=identity_cosine.shape[-1],
        NORM=norm is not None,
        NATIVE=stack,
        num_warps=8,
    )
    return output


def _check_tables(features, geometry, identity_cosine, identity_sine) -> None:
    """The branch tables cover the features' rows, with the identity pairs inside the head past the geometry."""
    _, rows, _, dim = features.shape
    pairs = identity_cosine.shape[-1]
    assert geometry.shape == (1, rows, 4, 4), geometry.shape
    assert geometry.dtype == torch.float32, geometry.dtype
    assert identity_cosine.shape == (1, rows, pairs), identity_cosine.shape
    assert identity_sine.stride() == identity_cosine.stride(), (identity_sine.stride(), identity_cosine.stride())
    assert identity_cosine.stride(-1) == 1, identity_cosine.stride()
    assert pairs > 0, identity_cosine.shape
    assert BRANCH_GEOMETRY_DIM + 2 * pairs <= dim, (pairs, dim)


@torch.library.custom_op("h3_train::prope_branch_stack", mutates_args=(), device_types="cuda")
def prope_branch_stack(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    eps: float,
    rotary_cosine: torch.Tensor,
    rotary_sine: torch.Tensor,
    rotary_dim: int,
    geometry: torch.Tensor,
    geometry_inverse: torch.Tensor,
    identity_cosine: torch.Tensor,
    identity_sine: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The stacked attention inputs from raw `(1, rows, heads, dim)` projections: each `(2, rows, heads, dim)`, the
    native row then the branch's, as `Attention.forward` concatenates them. The query and key are RMS-normalized with
    their weights, the native ones rotated by the `(rows, dim)` rotary tables; the branch takes Gᵀ on the query, G⁻¹ on
    the key and value, and R(+φ) on all three (`prope.prope_branch_inputs`)."""
    for features in (query, key, value):
        assert features.shape == query.shape, (features.shape, query.shape)
        _check_tables(features, geometry, identity_cosine, identity_sine)
    rotary = (rotary_cosine, rotary_sine, rotary_dim)
    tables = (identity_cosine, identity_sine, 1.0, True)
    return (
        _launch(query, geometry.transpose(-1, -2), *tables, norm=(query_weight, eps), rotary=rotary),
        _launch(key, geometry_inverse, *tables, norm=(key_weight, eps), rotary=rotary),
        _launch(value, geometry_inverse, *tables),
    )


@prope_branch_stack.register_fake
def _(query, key, value, *args):
    return tuple(features.new_empty((2, *features.shape[1:])) for features in (query, key, value))


@torch.library.custom_op("h3_train::prope_branch_transform", mutates_args=(), device_types="cuda")
def prope_branch_transform(
    features: torch.Tensor,
    matrix: torch.Tensor,
    identity_cosine: torch.Tensor,
    identity_sine: torch.Tensor,
    sine_sign: float,
) -> torch.Tensor:
    """One `(1, rows, heads, dim)` tensor through each row's `matrix` on every four channels below 96 and
    R(sine_sign · φ) on the identity pairs (`prope.prope_branch_inputs`, `prope.prope_branch_output`). The gradient
    reaches `features` alone."""
    _check_tables(features, matrix, identity_cosine, identity_sine)
    return _launch(features, matrix, identity_cosine, identity_sine, sine_sign, False)


@prope_branch_transform.register_fake
def _(features, matrix, identity_cosine, identity_sine, sine_sign):
    return features.new_empty(features.shape)


def _prope_branch_transform_setup_context(ctx, inputs, output):
    _, matrix, identity_cosine, identity_sine, sine_sign = inputs
    ctx.save_for_backward(matrix, identity_cosine, identity_sine)
    ctx.sine_sign = sine_sign


def _prope_branch_transform_backward(ctx, gradient):
    matrix, identity_cosine, identity_sine = ctx.saved_tensors
    # Per row the pass is one block-diagonal linear map of M blocks and R(sine_sign · φ) blocks; its transpose has
    # Mᵀ blocks and R(sine_sign · φ)ᵀ = R(−sine_sign · φ) blocks, so the input gradient is the same pass.
    features_gradient = prope_branch_transform(
        gradient, matrix.transpose(-1, -2), identity_cosine, identity_sine, -ctx.sine_sign
    )
    return features_gradient, None, None, None, None


prope_branch_transform.register_autograd(
    _prope_branch_transform_backward, setup_context=_prope_branch_transform_setup_context
)
