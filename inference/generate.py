"""Generate one MiniMax-H3 video with its soundtrack, from the vendored blocks under `src/h3_train`.

Covers the `t2va` and `fl2va` workflows; `--image` / `--last-image` pick the second. `ref2va` needs the
reference dataclasses and a different workflow, and is not wired up here.
"""

import argparse
import os

import torch
from diffusers import ComponentsManager
from diffusers.utils import load_image
from diffusers.utils.export_utils import encode_video

from h3_train import MiniMaxH3Blocks, MiniMaxH3ModularPipeline


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="What to generate, in English.")
    parser.add_argument("--image", default=None, help="Path or URL of the frame the video starts from.")
    parser.add_argument("--last-image", default=None, help="Path or URL of the frame the video ends on.")
    parser.add_argument(
        "--num-frames",
        type=int,
        default=124,
        help="Snapped up to the next 17n+5 the video VAE decodes; 24 fps, so 5 to 15 seconds.",
    )
    parser.add_argument("--height", type=int, default=None, help="Multiple of 32; default follows the aspect.")
    parser.add_argument("--width", type=int, default=None, help="Multiple of 32; default follows the aspect.")
    parser.add_argument("--num-inference-steps", type=int, default=None, help="Sigma grid points, terminal 0 included.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/h3.mp4")
    parser.add_argument(
        "--weights",
        default=os.environ.get("H3_DIFFUSERS_WEIGHTS"),
        help="Converted checkpoint, i.e. what `pixi run convert` wrote. Defaults to $H3_DIFFUSERS_WEIGHTS.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--attention-backend",
        default=None,
        help="A `diffusers` backend name, e.g. `_flash_3_hub` on Hopper. Unset leaves torch SDPA in place.",
    )
    parser.add_argument(
        "--memory-reserve-margin",
        default="12GB",
        help="Headroom the offload manager keeps free for activations on the accelerator.",
    )
    return parser.parse_args()


def main(args):
    if not args.weights:
        raise SystemExit("Pass --weights, or set H3_DIFFUSERS_WEIGHTS to the converted checkpoint.")

    workflow = "fl2va" if (args.image or args.last_image) else "t2va"

    # 61.7 GB of transformer and 62.1 GB of Qwen3-VL do not share one 80 GB card, so each component is moved on
    # and off as the blocks reach it.
    manager = ComponentsManager()
    pipeline = MiniMaxH3ModularPipeline(
        blocks=MiniMaxH3Blocks(),
        pretrained_model_name_or_path=args.weights,
        components_manager=manager,
    )
    pipeline.load_components(workflow=workflow, dtype=torch.bfloat16)
    manager.enable_auto_cpu_offload(device=args.device, memory_reserve_margin=args.memory_reserve_margin)
    if args.attention_backend:
        pipeline.transformer.set_attention_backend(args.attention_backend)

    call_kwargs = {
        "prompt": args.prompt,
        "num_frames": args.num_frames,
        "generator": torch.Generator().manual_seed(args.seed),
        "output": ["videos", "audio", "sampling_rate"],
    }
    if args.image:
        call_kwargs["image"] = load_image(args.image)
    if args.last_image:
        call_kwargs["last_image"] = load_image(args.last_image)
    for name in ("height", "width", "num_inference_steps"):
        value = getattr(args, name)
        if value is not None:
            call_kwargs[name] = value

    results = pipeline(**call_kwargs)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    encode_video(
        results["videos"][0],
        fps=pipeline.fps,
        output_path=args.output,
        audio=results["audio"][0],
        audio_sample_rate=results["sampling_rate"],
    )
    print(f"{workflow}: wrote {args.output}")


if __name__ == "__main__":
    main(parse_args())
