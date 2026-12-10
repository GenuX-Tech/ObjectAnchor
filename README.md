<p align="center"><img src="https://huggingface.co/GenuX-Tech/object-anchor/resolve/main/assets/object-anchor-wordmark.svg" width="640" alt="Object Anchor"></p>

<p align="center"><b>Scaling Instance-Centric Generative Video Rendering</b></p>

<p align="center">Liujia Ma<sup>1,2,*</sup> · Yiming Hao<sup>1,*</sup> · Jiewen Xiao<sup>1</sup> · Yuantao Chen<sup>1</sup> · Mutian Xu<sup>2</sup> · Xiaoguang Han<sup>1,2,3,†</sup><br>
<sup>1</sup> SSE, CUHKSZ &nbsp; <sup>2</sup> GenuX &nbsp; <sup>3</sup> FNii, Shenzhen<br>
<sub>* Equal contribution &nbsp; † Corresponding author</sub></p>

<p align="center"><a href="https://genuxtech.com/research/object-anchor/">Project & Report</a> · <a href="https://huggingface.co/spaces/GenuX-Tech/object-anchor">Interactive Demo</a> · <a href="https://huggingface.co/datasets/GenuX-Tech/hyperscene">HyperScene Dataset</a> · <a href="https://huggingface.co/GenuX-Tech/object-anchor">Weights</a></p>

[![Object Anchor video results](assets/overview.gif)](https://huggingface.co/GenuX-Tech/object-anchor/resolve/main/assets/ours-nine-grid-v3.mp4)

Object Anchor connects observations of the same 3D object across viewpoints and time.
This repository contains the Normal-control inference implementation for MiniMax H3.

## Installation

The tested inference configuration uses Linux, Python 3.12, **two A800 80 GB GPUs**,
and substantial host RAM for the base model. Reserve approximately 200 GB of host RAM.
Keep several hundred GB of storage available if downloading and converting the original
H3 checkpoints. A single consumer GPU / ZeroGPU path is not provided.

```bash
git clone https://github.com/GenuX-Tech/ObjectAnchor.git
cd ObjectAnchor
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
# Install ffmpeg and ffprobe through your OS package manager.
```

The diffusers commit is pinned because its component layout is part of the checkpoint
contract. The inference path uses BF16 on A800; the optional training-only MXFP8
dependencies are not needed.

## Model files

### Object Anchor adapter
```bash
hf download GenuX-Tech/object-anchor --include "normal/*" --local-dir checkpoints/object-anchor
```

### MiniMax H3 base model
The adapter is not a standalone model. Obtain the original model from
[MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), subject to its terms,
then convert it with the bundled converter:

```bash
hf download MiniMaxAI/MiniMax-H3 --include "model_index.json" "FL2VA/*" "Ref2VA/*" --local-dir checkpoints/MiniMax-H3
PYTHONPATH=src python scripts/convert_weights.py \
  --checkpoint_path "$PWD/checkpoints/MiniMax-H3/FL2VA" \
  --ref_checkpoint_path "$PWD/checkpoints/MiniMax-H3/Ref2VA" \
  --output_path "$PWD/checkpoints/MiniMax-H3-diffusers"
```

Keep the original directory: the converter symlinks shared text components.
If you already have a compatible converted model, pass its directory with
`--weights`. It must contain `modular_model_index.json`, `transformer_ref/`,
`text_encoder/`, `vae/` and the associated processors/schedulers. The index must
name the bundled `h3_train` classes. Other quantized or generic diffusers models
are not drop-in replacements.

## Inference

Prepare a JSONL jobs file. Each row contains:
- `key`: output filename without the extension.
- `prompt`: text description.
- `reference_video`: Normal-control video.
- `reference_image`: first-frame image.
- `coverage`: matching instance geometry NPZ.
- `num_frames`: frame count.
- `seed`: random seed.

Relative paths resolve against the jobs file. The control video and instance geometry
must describe the same scene and motion.

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=src \
python inference/infer_a800.py \
  --jobs /path/to/jobs.jsonl \
  --weights "$PWD/checkpoints/MiniMax-H3-diffusers" \
  --checkpoint "$PWD/checkpoints/object-anchor/normal" \
  --output-dir outputs \
  --cards 2 --height 480 --width 832
```

Outputs are saved as `outputs/<key>.mp4`. Existing outputs are skipped.
Omit `--num-inference-steps` to use the default sampling schedule.

## Citation
```bibtex
@misc{ma2026objectanchor,
  title         = {{Object Anchor}: Scaling Instance-Centric Generative Video Rendering},
  author        = {Ma, Liujia and Hao, Yiming and Xiao, Jiewen and Chen, Yuantao
                   and Xu, Mutian and Han, Xiaoguang},
  year          = {2026},
  eprint        = {2612.14777},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.14777}
}
```
