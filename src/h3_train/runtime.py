"""Process-wide dynamo and inductor settings that make regional compile worth its cost.

Every value but the autotune patch is blueberry's, from `MeshyLearning/nn/triton/runtime_setup.py`
and `MeshyLearning/utils/pytorch_patch.py`. Call `setup_runtime()` before building the model.
"""

import torch


def _configure_dynamo() -> None:
    """Raise the recompile budgets and compile the backward as well.

    `cache_size_limit` defaults to 8; under a sequence length that moves per clip that is spent
    almost immediately, and dynamo then falls back to eager for the rest of the run.
    """
    torch._dynamo.config.accumulated_cache_size_limit = 1024
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.compiled_autograd = True
    torch._dynamo.config.automatic_dynamic_shapes = True
    torch._dynamo.config.dynamic_shapes = True


def _patch_inductor() -> None:
    """Inductor defaults that are wrong for this hardware and this kernel mix."""
    import torch._inductor.config as inductor_config
    import torch._inductor.utils as inductor_utils
    from torch._inductor.runtime import triton_heuristics
    from torch.utils._python_dispatch import _disable_current_modes

    # The `is_big_gpu` heuristic gates GEMM autotune; on H100 it should always be on.
    inductor_utils.is_big_gpu = lambda index_or_device=0: True
    # Inductor passes Python floats to Triton kernels as fp64 while eager passes fp32, which
    # promotes every tile op touching one and doubles register use.
    inductor_config._use_fp64_for_unbacked_floats = False
    # There is no redis here, and the remote cache raises once per graph per rank before falling
    # back to the local one.
    inductor_config.fx_graph_remote_cache = False
    inductor_config.autotune_remote_cache = False
    # A Triton kernel with several configs benchmarks them on its first execution, cloning and
    # zeroing its arguments. Selective checkpointing replays a recorded op list, so a first execution
    # inside a recompute aborts the replay; the benchmark runs outside every dispatch mode instead.
    # `triton.autotune_at_compile_time` would move it to compile time, but only the C++ wrapper reads it.
    autotuner = triton_heuristics.CachingAutotuner
    if not getattr(autotuner.autotune_to_one_config, "outside_dispatch_modes", False):
        autotune_to_one_config = autotuner.autotune_to_one_config

        def autotune_outside_dispatch_modes(self, *args, **kwargs):
            with _disable_current_modes():
                return autotune_to_one_config(self, *args, **kwargs)

        autotune_outside_dispatch_modes.outside_dispatch_modes = True
        autotuner.autotune_to_one_config = autotune_outside_dispatch_modes


def setup_runtime() -> None:
    """Apply every process-wide setting compile depends on. Idempotent."""
    _configure_dynamo()
    _patch_inductor()
