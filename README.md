<p align="center"><img src="assets/teaser.png" width="100%" alt="Object Anchor teaser"></p>

<h1 align="center">Object Anchor: Scaling Instance-Centric Generative Video Rendering</h1>

<p align="center">Liujia Ma<sup>1,2,*</sup> · Yiming Hao<sup>1,*</sup> · Jiewen Xiao<sup>1</sup> · Yuantao Chen<sup>1</sup> · Mutian Xu<sup>2</sup> · Xiaoguang Han<sup>1,2,3,†</sup><br><b><sup>1</sup> SSE, CUHKSZ &nbsp; <sup>2</sup> GenuX &nbsp; <sup>3</sup> FNii, Shenzhen</b><br><sub><sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding author</sub></p>

<p align="center"><img src="assets/genux.png" width="118" alt="GenuX"> &nbsp; &nbsp; <img src="assets/cuhksz.png" width="248" alt="The Chinese University of Hong Kong, Shenzhen"></p>

<p align="center">
  <a href="https://genuxtech.com/research/object-anchor/"><img src="https://img.shields.io/badge/Project-1D4ED8?style=flat&amp;logo=googlechrome&amp;logoColor=white" alt="Project"></a>
  &nbsp;
  <a href="https://arxiv.org/abs/2612.14777"><img src="https://img.shields.io/badge/Paper-B91C1C?style=flat&amp;logo=arxiv&amp;logoColor=white" alt="Paper"></a>
  &nbsp;
  <a href="https://huggingface.co/datasets/GenuX-Tech/hyperscene"><img src="https://img.shields.io/badge/Dataset-0F766E?style=flat&amp;logo=huggingface&amp;logoColor=white" alt="Dataset"></a>
  &nbsp;
  <a href="https://huggingface.co/GenuX-Tech/object-anchor"><img src="https://img.shields.io/badge/Weights-A34E09?style=flat&amp;logo=pytorch&amp;logoColor=white" alt="Weights"></a>
  &nbsp;
  <a href="https://huggingface.co/spaces/GenuX-Tech/object-anchor"><img src="https://img.shields.io/badge/Demo-BE185D?style=flat&amp;logo=gradio&amp;logoColor=white" alt="Demo"></a>
</p>

[![Object Anchor video results](assets/overview.gif)](https://huggingface.co/GenuX-Tech/object-anchor/resolve/main/assets/ours-nine-grid-v3.mp4)

Object Anchor is an instance-centric generative renderer that achieves SOTA object consistency and camera following.
It is achieved by two key contributions:

1. **InstRoPE** extends conventional rotary position embeddings with instance identity and the 6-DoF
   camera-to-anchor transform. By defining a fixed anchor for each object in world coordinates, InstRoPE enables
   attention to reason about observations in consistent object-centric reference coordinates.
2. **HyperScene**, the largest dataset of real artist-modeled indoor scenes with complete instance-level meshes and
   annotations.

## Examples

### Pushed sofa block

<table>
<tr><th width="50%">Surface normal</th><th width="50%">Reference first frame</th></tr>
<tr>
<td><a href="examples/sofa-block/condition.mp4"><img src="examples/sofa-block/condition-loop.webp" alt="Looping surface normal"></a></td>
<td><img src="examples/sofa-block/first_frame.png" alt="Reference first frame"></td>
</tr>
</table>

<details>
<summary>Example prompt</summary>

A photorealistic video of a contemporary living area with dark shelving, a desk, and gray seating. Follow the camera and furniture motion shown in the Normal control. The pushed sofa section moves as a rigid piece and retains its shape and upholstery.

</details>

[![Pushed sofa block: six-panel comparison](examples/sofa-block/comparison-loop.webp)](examples/sofa-block/comparison.mp4)

[Watch full comparison (MP4)](examples/sofa-block/comparison.mp4)

### Brick-wall revisit

<table>
<tr><th width="50%">Surface normal</th><th width="50%">Reference first frame</th></tr>
<tr>
<td><a href="examples/brick-wall-revisit/condition.mp4"><img src="examples/brick-wall-revisit/condition-loop.webp" alt="Looping surface normal"></a></td>
<td><img src="examples/brick-wall-revisit/first_frame.png" alt="Reference first frame"></td>
</tr>
</table>

<details>
<summary>Example prompt</summary>

A camera walkthrough of an indoor exhibit with gray brickwork, display panels, and a red freestanding sign. Follow the route in the Normal control. When the camera returns, keep the brick wall gray and preserve the colors and position of the existing displays.

</details>

[![Brick-wall revisit: six-panel comparison](examples/brick-wall-revisit/comparison-loop.webp)](examples/brick-wall-revisit/comparison.mp4)

[Watch full comparison (MP4)](examples/brick-wall-revisit/comparison.mp4)

### Return to the living room

<table>
<tr><th width="50%">Surface normal</th><th width="50%">Reference first frame</th></tr>
<tr>
<td><a href="examples/living-room-revisit/condition.mp4"><img src="examples/living-room-revisit/condition-loop.webp" alt="Looping surface normal"></a></td>
<td><img src="examples/living-room-revisit/first_frame.png" alt="Reference first frame"></td>
</tr>
</table>

<details>
<summary>Example prompt</summary>

A photorealistic walkthrough of a softly lit living room with a cream sofa, armchair, stools, and a low wooden table. Follow the camera out of the room and back again. Preserve the identity, placement, and upholstery of the furniture when it reappears.

</details>

[![Return to the living room: six-panel comparison](examples/living-room-revisit/comparison-loop.webp)](examples/living-room-revisit/comparison.mp4)

[Watch full comparison (MP4)](examples/living-room-revisit/comparison.mp4)

### Forest racing road

<table>
<tr><th width="50%">Surface normal</th><th width="50%">Reference first frame</th></tr>
<tr>
<td><a href="examples/racing-road/condition.mp4"><img src="examples/racing-road/condition-loop.webp" alt="Looping surface normal"></a></td>
<td><img src="examples/racing-road/first_frame.png" alt="Reference first frame"></td>
</tr>
</table>

<details>
<summary>Example prompt</summary>

A cinematic chase-camera shot behind a dark car on a wooded race road. Follow the camera and cars through the gate along the route shown in the Normal control. Keep the road geometry, barriers, and surrounding forest consistent.

</details>

[![Forest racing road: six-panel comparison](examples/racing-road/comparison-loop.webp)](examples/racing-road/comparison.mp4)

[Watch full comparison (MP4)](examples/racing-road/comparison.mp4)

## TODO

- [x] Release the normal conditioning model.
- [ ] Release models that support untextured mesh, semantic map and bbox conditioning.
- [x] Release a 1387-scene subset of [HyperScene](https://huggingface.co/datasets/GenuX-Tech/hyperscene).
- [ ] Release the full dataset.
- [ ] Release the training code.
- [ ] Faster inference.

## Installation

Tested on Linux, Python 3.12, PyTorch 2.14 (CUDA 12.6) and 2× A800 80 GB.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
bash install.sh
```

## Weights

```bash
bash download.sh
```

The current checkpoint is trained with normal conditioning only, but it can also be used with other conditions.

## Inference

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=src python inference/inference.py \
  --prompt "A description of the video." \
  --control-video path/to/control.mp4 \
  --coverage path/to/coverage.npz \
  --first-frame path/to/first_frame.png \
  --output outputs/output.mp4
```

- `--control-video`: conditioning video, e.g. surface normals.
- `--coverage`: instance geometry NPZ of the same scene and camera motion.
- `--first-frame`: optional first-frame image.
- `--num-frames` (default 124), `--seed` (default 0).
- `--weights`, `--checkpoint`, `--run-config`: override the default paths from `download.sh` and `configs/`.

The output video is 832 × 480.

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
