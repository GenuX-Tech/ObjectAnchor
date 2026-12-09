"""Regional compile that survives a sequence length which changes every step.

Without the explicit marks dynamo specializes on the packed length, and a corpus whose prompts
differ in length then recompiles the block on almost every step and never reaches steady state.
"""

import functools

import torch
from torch import Tensor


def compile_dynamic_sequence(function, **compile_kwargs):
    """Mark packed sequence dimensions before regional compilation.

    Wrap `forward` so module hooks finish before marking the actual compiled inputs.
    """
    compiled = torch.compile(function, **compile_kwargs)

    @functools.wraps(function)
    def wrapper(
        hidden_states,
        modulation,
        adaln_indices,
        rotary_emb,
        prope_metadata=None,
        prope_strength=1.0,
        *args,
        **kwargs,
    ):
        # Soft marks let Dynamo unify packed dimensions; hard marks can contradict indexing
        # specializations and raise `ConstraintViolationError`.
        torch._dynamo.maybe_mark_dynamic(hidden_states, 1)
        torch._dynamo.maybe_mark_dynamic(adaln_indices, 0)
        for part in rotary_emb if isinstance(rotary_emb, tuple) else ():
            if isinstance(part, Tensor) and part.ndim >= 1:
                torch._dynamo.maybe_mark_dynamic(part, 0)
        if prope_metadata is not None:
            # Every per-row table, never the 1-D channel indices some metadata types end with.
            for part in prope_metadata:
                if part.ndim >= 2:
                    torch._dynamo.maybe_mark_dynamic(part, 1)
        return compiled(
            hidden_states,
            modulation,
            adaln_indices,
            rotary_emb,
            prope_metadata,
            prope_strength,
            *args,
            **kwargs,
        )

    return wrapper
