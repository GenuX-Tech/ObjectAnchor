"""MiniMax-H3 model code.

The training half — `dit`, `packing`, `lora`, `attention`, `layers`, `loading`, `utix` — is plain torch; the
diffusers-backed VAEs and pipeline load lazily, so a process that never names them never imports diffusers."""

import importlib

from .dit import DiTOutput, MiniMaxH3DiT
from .loading import load_sharded, load_unsharded, read_config

# `modular_model_index.json` in the converted checkpoint names this package as the library of
# every component, so these must resolve by `getattr` even though they pull diffusers in.
_LAZY = {
    "AutoencoderKLMiniMaxH3": ".models.autoencoder_kl_minimax_h3",
    "AutoencoderKLMiniMaxH3Audio": ".models.autoencoder_kl_minimax_h3_audio",
    "MiniMaxH3Transformer3DModel": ".models.transformer_minimax_h3",
    "MiniMaxH3Scheduler": ".schedulers.scheduling_minimax_h3",
    "MiniMaxH3Blocks": ".pipeline.modular_blocks_minimax_h3",
    "MiniMaxH3ModularPipeline": ".pipeline.modular_pipeline",
}

__all__ = [
    "DiTOutput",
    "MiniMaxH3DiT",
    "load_sharded",
    "load_unsharded",
    "read_config",
    *_LAZY,
]


def __getattr__(name: str):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_LAZY[name], __name__), name)
