"""Deterministic per-draw and persistent instance identity phases."""

import hashlib
import json
from typing import NamedTuple

import numpy as np

IDENTITY_DIM = 16
RANDOM_PHASE_VERSION = "independent-instance-phase-v1"


class DrawIndex(NamedTuple):
    """A sampler position that remains immutable across worker prefetch and resume."""

    index: int
    seed: int
    epoch: int
    ordinal: int


def random_phase_table(
    visible_raw_ids: np.ndarray,
    *,
    scope: str,
    phase_seed: int,
    draw: DrawIndex | None = None,
) -> np.ndarray:
    """Eight independent FP32 phases per object; row zero is the identity rotation."""
    raw_ids = np.asarray(visible_raw_ids)
    if raw_ids.ndim != 1 or raw_ids.dtype != np.dtype("int64"):
        raise ValueError("Instance phase keys must be a one-dimensional int64 array.")
    if len(np.unique(raw_ids)) != len(raw_ids):
        raise ValueError("Instance phase keys must be unique.")
    if not isinstance(scope, str) or not scope or type(phase_seed) is not int:
        raise ValueError("Instance phases require a nonempty scope and integer seed.")
    if draw is not None and (draw.index < 0 or draw.epoch < 0 or draw.ordinal < 0):
        raise ValueError("Instance draw indices and positions must be nonnegative.")
    draw_key = None if draw is None else [draw.seed, draw.epoch, draw.ordinal]
    phases = np.zeros((len(raw_ids) + 1, IDENTITY_DIM // 2), dtype=np.float32)
    for local_id, raw_id in enumerate(raw_ids, start=1):
        payload = json.dumps(
            [RANDOM_PHASE_VERSION, scope, phase_seed, str(int(raw_id)), draw_key],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        uniform = np.frombuffer(hashlib.sha256(payload).digest(), dtype=">u4")
        phases[local_id] = uniform.astype(np.float64) * (2 * np.pi / 2**32) - np.pi
    # Rounding to FP32 must not move either endpoint outside [-pi, pi).
    limit = np.nextafter(np.float32(np.pi), np.float32(0))
    np.clip(phases, -limit, limit, out=phases)
    if len(np.unique(phases, axis=0)) != len(phases):
        raise ValueError("Instance identity phase collision, including background.")
    return phases


# Slot draws seed `[seed, epoch, ordinal, SLOT_STREAM]`: a stream of their own on the draw key.
SLOT_STREAM = 1


def slot_phase_table(instance_count: int, slots: int, draw: DrawIndex | None) -> np.ndarray:
    """`[instance_count + 1, IDENTITY_DIM // 2]` FP32 phases, all pairs at `2*pi*slot/slots`; background is slot 0.

    A training draw gives the instances distinct random slots in `1..slots-1`. Sampling gives instance `i` slot `i`,
    respacing the circle over `instance_count + 1` slots when the instances outnumber `slots - 1`.
    """
    if instance_count < 0 or slots < 2:
        raise ValueError("Slot identity needs a nonnegative instance count and at least two slots.")
    if draw is None:
        period = max(slots, instance_count + 1)
        slot = np.arange(instance_count + 1)
    else:
        if instance_count > slots - 1:
            raise ValueError(f"{instance_count} instances exceed the {slots - 1} identity slots of a training draw.")
        period = slots
        generator = np.random.default_rng([draw.seed, draw.epoch, draw.ordinal, SLOT_STREAM])
        slot = np.concatenate([[0], generator.choice(np.arange(1, slots), size=instance_count, replace=False)])
    angles = (2 * np.pi * slot / period).astype(np.float32)
    return np.repeat(angles[:, None], IDENTITY_DIM // 2, axis=1)
