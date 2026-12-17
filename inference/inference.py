"""Command-line entry: encodes the prompt and references, then generates the video on two GPUs."""

import argparse
import gc
import pathlib
import resource

import av
import torch

from object_anchor import ObjectAnchorPipeline, ObjectAnchorTextEncoder, load_references
from object_anchor.layout import FPS, align_num_frames

HEIGHT, WIDTH = 480, 832


def write_video(video: torch.Tensor, path: pathlib.Path) -> None:
    pixels = (video * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=FPS, options={"crf": "16"})
        stream.width, stream.height, stream.pix_fmt = pixels.shape[2], pixels.shape[1], "yuv420p"
        for array in pixels:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")))
        container.mux(stream.encode())


def main(args):
    resource.setrlimit(resource.RLIMIT_DATA, (resource.getrlimit(resource.RLIMIT_DATA)[1],) * 2)
    devices = [torch.device("cuda", index) for index in range(2)]
    torch.cuda.set_device(devices[0])
    picture, frames = load_references(
        args.first_frame, args.control_video, align_num_frames(args.num_frames), HEIGHT, WIDTH
    )

    text_encoder = ObjectAnchorTextEncoder(args.weights, devices)
    prompt_embeds, text_token_tags = text_encoder(args.prompt, picture, frames)
    del text_encoder
    gc.collect()
    torch.cuda.empty_cache()

    pipeline = ObjectAnchorPipeline(args.weights, args.checkpoint, args.run_config, devices)
    video = pipeline(prompt_embeds, text_token_tags, picture, frames, args.coverage, args.seed)
    write_video(video, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--control-video", type=pathlib.Path, required=True)
    parser.add_argument("--coverage", type=pathlib.Path, required=True)
    parser.add_argument("--first-frame", type=pathlib.Path, default=None)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("outputs/output.mp4"))
    parser.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("checkpoints/MiniMax-H3"))
    parser.add_argument(
        "--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoints/object-anchor/normal/ema.safetensors")
    )
    parser.add_argument("--run-config", type=pathlib.Path, default=pathlib.Path("configs/normal/run_config.json"))
    main(parser.parse_args())
