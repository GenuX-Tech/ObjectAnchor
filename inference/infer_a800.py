"""Ref2VA inference on A800 (80 GB, sm80): one worker per GPU pair, base model or a PRoPE LoRA checkpoint.

The B200 path (`generate_ref2va.py`) keeps the 63 GB Qwen3-VL conditioner and the 62 GB DiT on one card. On A800 neither
fits beside the other, so each worker runs two phases over its share of the jobs:

  A. the conditioner spread over both cards encodes every job's presentation (prompt + references); the embeddings go
     to host memory and the conditioner is freed;
  B. the DiT split block-wise over the two cards (first half on card 0 with the VAE, second half on card 1) denoises
     every job; the VAE decodes and the clip is written.

A job is one JSONL row: `key`, `prompt`, `reference_video` (the control video, e.g. `normal.mp4`), optionally
`reference_image` (first frame), `num_frames`, `seed`, and, for a PRoPE checkpoint, `coverage` (an `.npz` holding the
per-token arrays of `prow_prepare`: token_time, token_instance, geometry, geometry_inverse, identity_angles). Relative
paths resolve against the jobs file. Jobs whose output already exists are skipped, so a rerun resumes.

Workers: `--worker i --num-workers n` take jobs i, i+n, ...; `launch_a800.sh` starts 4 per 8-GPU node and folds the
node rank of a multi-node job into the worker index.
"""

import argparse
import gc
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch

from h3_train import MiniMaxH3Blocks, MiniMaxH3ModularPipeline
from h3_train.loading import lift_data_limit
from h3_train.instance_geometry import geometry_tables, normalize_intrinsics_by_principal_point
from h3_train.instance_identity import slot_phase_table
from h3_train.packing import video_row_tokens
from h3_train.pipeline import encoders as encoders_module
from h3_train.pipeline.decoders import MiniMaxH3VideoDecodeStep

WORKSPACE = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "inference"))
from components import (
    PropeConfig, dominant_instances, drop_far_coverage,
    PipelineDiT, read_references, build_transformer, to_pixels, write_video,
    ADAPTER_FILE, RUN_CONFIG_FILE,
)

PHASE_B_COMPONENTS = ("tokenizer", "processor", "vae", "audio_vae", "scheduler", "audio_scheduler")
TextStep = encoders_module.MiniMaxH3Ref2VATextEncoderStep


class _StopAfterText(Exception):
    pass


# ---------------------------------------------------------------- DiT split over cards


def _move(value, device, memo):
    """`value` with every tensor on `device`; each source object is moved once per DiT call (memo holds it alive)."""
    if isinstance(value, torch.Tensor):
        if value.device == device:
            return value
        hit = memo.get(id(value))
        if hit is not None and hit[0] is value:
            return hit[1]
        moved = value.to(device, non_blocking=True)
        memo[id(value)] = (value, moved)
        return moved
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_move(v, device, memo) for v in value))
    if isinstance(value, (tuple, list)):
        return type(value)(_move(v, device, memo) for v in value)
    if isinstance(value, dict):
        return {k: _move(v, device, memo) for k, v in value.items()}
    return value


class DeviceBlock(torch.nn.Module):
    """A transformer block pinned to `device`: inputs moved there, the CUDA current device set (the Triton PRoPE
    kernels launch on the current device and produce NaN otherwise), the output moved to `return_device` if set."""

    def __init__(self, block, device, memo, return_device=None):
        super().__init__()
        self.block, self.device, self.memo, self.return_device = block, device, memo, return_device

    def forward(self, *args, **kwargs):
        memo = self.memo.setdefault(self.device, {})
        args, kwargs = _move(args, self.device, memo), _move(kwargs, self.device, memo)
        with torch.cuda.device(self.device):
            out = self.block(*args, **kwargs)
        return out if self.return_device is None else out.to(self.return_device)


def split_dit(dit, devices):
    """Place `dit` (built on the host) over `devices`: everything but the blocks, plus the first blocks, on
    `devices[0]`; the blocks in contiguous equal runs over the cards; the output returns to `devices[0]`."""
    first = devices[0]
    for name, child in dit.named_children():
        if name != "transformer_blocks":
            child.to(first)
    for name, param in list(dit.named_parameters(recurse=False)):
        param.data = param.data.to(first)
    blocks = dit.transformer_blocks
    count, memo = len(blocks), {}
    per = -(-count // len(devices))
    for index in range(count):
        device = devices[index // per]
        blocks[index].to(device)
        last = index == count - 1
        blocks[index] = DeviceBlock(blocks[index], device, memo, first if last and device != first else None)

    linears = [p.linear for p in dit.modulation_projections()]

    def unit_modulations(temb, dtype):
        activated = torch.nn.functional.silu(temb).to(dtype)
        moved = {}
        out = []
        for linear in linears:
            dev = linear.weight.device
            if dev not in moved:
                moved[dev] = activated.to(dev)
            out.append(linear(moved[dev]).to(temb.device))
        return torch.stack(out).split([1] * len(out))

    dit.unit_modulations = unit_modulations
    # Moved copies live for one DiT call only.
    dit.register_forward_pre_hook(lambda module, args, kwargs: memo.clear(), with_kwargs=True)
    return dit


# ---------------------------------------------------------------- jobs


def read_jobs(path: pathlib.Path, output_dir: pathlib.Path, num_frames: int, seed: int) -> list[dict]:
    base = path.resolve().parent
    jobs = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        job = json.loads(line)
        for name in ("reference_image", "reference_video", "coverage"):
            if name in job:
                job[name] = base / job[name]
        job.setdefault("num_frames", num_frames)
        job.setdefault("seed", seed)
        job["output"] = output_dir / f"{job['key']}.mp4"
        jobs.append(job)
    assert len({j["key"] for j in jobs}) == len(jobs), "a key repeats"
    return jobs


def _snap_rigid(poses: np.ndarray) -> np.ndarray:
    """Re-orthonormalize near-rigid poses (bbox fits land ~2e-7 off; geometry_tables requires 1e-8)."""
    m = np.array(poses, np.float64, copy=True)
    u, _, vt = np.linalg.svd(m[..., :3, :3])
    r = u @ vt
    u[..., :, 2] = np.where((np.linalg.det(r) < 0)[..., None], -u[..., :, 2], u[..., :, 2])
    m[..., :3, :3] = u @ vt
    m[..., 3, :] = [0, 0, 0, 1]
    return m


def coverage_arrays(job: dict, prope: PropeConfig, patch_size, latent_geometry, length_scale: float = 1.0) -> dict:
    """The per-token PRoPE arrays of one case, from its `coverage.npz` (one row of `prepare_rel_rope.py`'s coverage
    file: coverage_entries/instance/pixels, visible_raw_ids, object_poses, camera_extrinsics, intrinsics), computed
    exactly as `RelCamRoPEDataset.load_sample_geometry` does at sampling time (no training draw)."""
    data = np.load(job["coverage"])
    entries = data["coverage_entries"]
    instances = data["coverage_instance"].astype(np.int64)
    pixels = data["coverage_pixels"].astype(np.int64)
    raw_ids = data["visible_raw_ids"]
    objects = np.moveaxis(data["object_poses"], 0, -3)
    extrinsics = data["camera_extrinsics"]
    objects, extrinsics = _snap_rigid(objects), _snap_rigid(extrinsics)
    if int(entries.sum(dtype=np.int64)) != len(instances) or np.any(instances > len(raw_ids)):
        raise ValueError(f"{job['coverage']}: coverage entries disagree with its registry")
    rows = len(entries)
    num_latent, height, width = latent_geometry
    expected = num_latent * (height // patch_size[1]) * (width // patch_size[2])
    if rows != expected:
        raise ValueError(f"{job['coverage']}: {rows} coverage tokens, the layout has {expected}")
    if prope.mode != "rel_prope_wp":
        raise NotImplementedError(prope.mode)
    geometry, inverse = geometry_tables(
        normalize_intrinsics_by_principal_point(data["intrinsics"]),
        extrinsics,
        np.concatenate([np.broadcast_to(np.eye(4), (*objects.shape[:-3], 1, 4, 4)), objects], axis=-3),
        length_scale,
    )
    token_time = np.arange(rows) // (rows // len(extrinsics))
    if prope.max_object_distance is not None:
        entries, instances, pixels = drop_far_coverage(
            entries, instances, pixels, token_time, extrinsics, objects, prope.max_object_distance
        )
    arrays = {
        "token_time": token_time,
        "token_instance": dominant_instances(entries, instances, pixels),
        "geometry": geometry,
        "geometry_inverse": inverse,
        "row_tokens": video_row_tokens(latent_geometry, tuple(patch_size), picture="reference_image" in job).numpy(),
    }
    if prope.identity_encoding != "uniform_slots":
        raise NotImplementedError(prope.identity_encoding)
    arrays["identity_angles"] = slot_phase_table(len(raw_ids), prope.identity_slots, None)
    return arrays


# ---------------------------------------------------------------- main


def main(args):
    lift_data_limit()
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    assert len(devices) >= args.cards >= 2, f"a worker needs {args.cards} visible cards"
    devices = devices[:args.cards]
    torch.cuda.set_device(devices[0])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = read_jobs(args.jobs, args.output_dir, args.num_frames, args.seed)
    jobs = [j for j in jobs[args.worker :: args.num_workers] if not j["output"].exists()]
    tag = f"[worker {args.worker}/{args.num_workers}]"
    print(f"{tag} {len(jobs)} jobs to run", flush=True)
    if not jobs:
        return

    run_config = None
    if args.checkpoint is not None:
        run_config = json.loads((args.checkpoint / RUN_CONFIG_FILE).read_text())
    short_edge = min(args.height, args.width)

    # ---- phase A: the conditioner over both cards.
    started = time.perf_counter()
    from transformers import Qwen3VLForConditionalGeneration

    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        os.path.join(args.weights, "text_encoder"),
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={0: "72GiB", 1: "72GiB"},
    ).eval()
    blocks = MiniMaxH3Blocks()
    blocks.sub_blocks.pop("decode")
    pipeline = MiniMaxH3ModularPipeline(blocks=blocks, pretrained_model_name_or_path=args.weights)
    pipeline.load_components(names=["tokenizer", "processor"])
    pipeline.update_components(
        text_encoder=text_encoder, canvas_short_edge=short_edge, reference_image_short_edge=short_edge
    )
    original_call = TextStep.__call__
    cache = {}
    current = {}

    def encode_and_stop(self, components, state):
        components, state = original_call(self, components, state)
        cache[current["key"]] = (
            state.get("prompt_embeds").to("cpu"),
            state.get("text_token_tags").to("cpu"),
        )
        print(f"{tag} {current['key']}: encoded {tuple(cache[current['key']][0].shape)}", flush=True)
        raise _StopAfterText

    TextStep.__call__ = encode_and_stop
    for job in jobs:
        current["key"] = job["key"]
        try:
            pipeline(
                prompt=job["prompt"],
                references=read_references(job),
                height=args.height,
                width=args.width,
                num_frames=job["num_frames"],
                output="latents",
            )
        except _StopAfterText:
            pass
    print(f"{tag} encoded {len(cache)} prompts in {time.perf_counter() - started:.0f} s", flush=True)
    del pipeline, text_encoder
    gc.collect()
    torch.cuda.empty_cache()

    # ---- phase B: the DiT split over both cards.
    started = time.perf_counter()

    def replay(self, components, state):
        block_state = self.get_block_state(state)
        embeds, tags = cache[current["key"]]
        block_state.prompt_embeds = embeds.to(components._execution_device)
        block_state.text_token_tags = tags
        self.set_block_state(state, block_state)
        return components, state

    TextStep.__call__ = replay

    if run_config is None:
        dit_config = {
            "weights": args.weights,
            "dit_subfolder": "transformer_ref",
            "lora_rank": 0,
            "lora_power": 1.0,
            "attention_backend": "sdpa",
            "mxfp8": False,
            "fsdp_group_size": 1,
        }
        adapter = None
    else:
        dit_config = dict(run_config, weights=args.weights, attention_backend="sdpa", mxfp8=False, fsdp_group_size=1)
        adapter = args.checkpoint / ADAPTER_FILE.format(adapter=args.adapter)
    dit = build_transformer(dit_config, adapter, torch.device("cpu"))
    dit = split_dit(dit, devices)
    control_time = (run_config or {}).get("control_time", "own_span")
    prope_mode = (run_config or {}).get("prope", {}).get("mode", "none") if adapter is not None else "none"
    if prope_mode != "none":
        prope = PropeConfig(**run_config["prope"])
        geo_indices = torch.tensor(
            prope.select_channels(dit.config.rope_freq_dim, dit.config.attention_head_dim), dtype=torch.long
        )
        wrapped = PipelineDiT(dit, (prope, geo_indices), 1.0, control_time)
    else:
        prope = None
        wrapped = PipelineDiT(dit, control_time=control_time)
    print(f"{tag} DiT ({prope_mode}) loaded in {time.perf_counter() - started:.0f} s", flush=True)

    blocks = MiniMaxH3Blocks()
    blocks.sub_blocks.pop("decode")
    pipeline = MiniMaxH3ModularPipeline(blocks=blocks, pretrained_model_name_or_path=args.weights)
    pipeline.load_components(
        names=list(PHASE_B_COMPONENTS),
        dtype={"vae": torch.float32, "default": torch.bfloat16},
        device_map={name: str(devices[0]) for name in ("vae", "audio_vae")},
    )
    decoder = MiniMaxH3ModularPipeline(blocks=MiniMaxH3VideoDecodeStep())
    decoder.update_components(vae=pipeline.vae)
    pipeline.update_components(
        canvas_short_edge=short_edge, reference_image_short_edge=short_edge, transformer_ref=wrapped
    )
    vae_s = 16  # MiniMax-H3 video VAE spatial stride
    for job in jobs:
        started = time.perf_counter()
        current["key"] = job["key"]
        wrapped.start_job()
        if prope is not None:
            # One camera per latent frame in the coverage file.
            with np.load(job["coverage"]) as data:
                num_latent = len(data["camera_extrinsics"])
            latent_geometry = (num_latent, args.height // vae_s, args.width // vae_s)
            wrapped.prope_arrays = coverage_arrays(job, prope, dit.config.patch_size, latent_geometry)
        with torch.cuda.device(devices[0]):
            latents = pipeline(
                prompt=job["prompt"],
                references=read_references(job),
                height=args.height,
                width=args.width,
                num_frames=job["num_frames"],
                generator=torch.Generator().manual_seed(job["seed"]),
                output="latents",
                **({"num_inference_steps": args.num_inference_steps} if args.num_inference_steps else {}),
            )
            pixels = to_pixels(decoder(latents=latents, output_type="pt", output="videos")[0])
        tmp = job["output"].with_suffix(".tmp.mkv")
        write_video(pixels, pipeline.fps, tmp)
        os.system(f"ffmpeg -loglevel error -y -i '{tmp}' -c:v libx264 -crf 16 -pix_fmt yuv420p '{job['output']}'")
        if job["output"].exists():
            tmp.unlink()
        else:
            tmp.rename(job["output"].with_suffix(".mkv"))
        peaks = " / ".join(f"{torch.cuda.max_memory_allocated(d) / 2**30:.1f}" for d in devices)
        print(f"{tag} {job['key']}: {time.perf_counter() - started:.0f} s, peak {peaks} GiB -> {job['output']}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--weights", default=os.environ.get("H3_DIFFUSERS_WEIGHTS"))
    parser.add_argument("--checkpoint", type=pathlib.Path, help="A trainer ckpt_<samples> dir; unset is the base.")
    parser.add_argument("--adapter", choices=("ema", "lora"), default="ema")
    parser.add_argument("--cards", type=int, default=2, help="cards per worker the DiT is split over (2 or 4)")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--num-inference-steps", type=int)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.weights:
        parser.error("Pass --weights or set H3_DIFFUSERS_WEIGHTS.")
    return args


if __name__ == "__main__":
    main(parse_args())
