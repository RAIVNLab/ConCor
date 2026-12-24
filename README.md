<div align="center">

# ConCor

### ConCor-2: Bidirectional Concept Correspondence Across Space and Time

[Ziqi Gao](https://uwgzq.github.io)\*, [Jieyu Zhang](https://jieyuz2.github.io)\*, Weiyang Huang, Surya Duraivenkatesh, Nathan Wei, Rick Zhou, Kaitlyn Chen, Jason Ren, [Luke Zettlemoyer](https://homes.cs.washington.edu/~lsz/), [Ranjay Krishna](https://www.ranjaykrishna.com)

### ConCor-1: Vision-Language Grounding as Bidirectional Concept Correspondence (NeurIPS 2026)

[Jieyu Zhang](https://jieyuz2.github.io)\*, [Ziqi Gao](https://uwgzq.github.io)\*, [Luke Zettlemoyer](https://homes.cs.washington.edu/~lsz/), [Ranjay Krishna](https://www.ranjaykrishna.com)

\*Equal contribution

[![ConCor-1 paper](https://img.shields.io/badge/ConCor--1-arXiv-b31b1b)](https://arxiv.org/abs/2608.07886)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb)](https://uwgzq.github.io/papers/ConCor-1/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-UWGZQ-ffcc4d)](https://huggingface.co/UWGZQ)
[![Data](https://img.shields.io/badge/%F0%9F%A4%97%20Data-ConCor--2--Data-ffcc4d)](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data)
[![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-Spaces-ffcc4d)](https://huggingface.co/spaces/UWGZQ/ConCor-1-demo)
[![License](https://img.shields.io/badge/Code-Apache%202.0-green)](LICENSE)

<img src="assets/task.jpg" width="100%" alt="Bidirectional concept correspondence: a caption, a referring expression and a category list all produce the same output, a set of text-span and mask correspondences.">

</div>

ConCor formulates vision-language grounding as **bidirectional concept correspondence**. Given visual input and paired text, it predicts the complete set of correspondences between text spans and what they refer to, without assuming that the relevant text spans are provided.

* **ConCor-1** grounds an image-text pair. Each correspondence contains a text mask, an image mask, and a presence score.
* **ConCor-2** extends the formulation to videos and actions. An object correspondence carries an instance mask on every frame; an action correspondence carries a temporal mask over the frames.

This repository holds the training, evaluation and inference code of both models. Every entry point takes `--model concor1` or `--model concor2`, and both models share one Python API.

## News

* **2026-12** — Release of **ConCor-2**: [models](#models), [data](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data), and the training and evaluation code of ConCor-1 and ConCor-2.
* **2026** — ConCor-1 is accepted to **NeurIPS 2026**.
* **2026-08-08** — Release of ConCor-1: [model weights](https://huggingface.co/UWGZQ/ConCor-1), [data](https://huggingface.co/datasets/UWGZQ/ConCor-1-Data) and inference code.

## Contents

| | |
|---|---|
| [Installation](#installation) | environment setup |
| [Models](#models) | released checkpoints |
| [Quick start](#quick-start) | Python API and command line |
| [Demo](#demo) | the hosted Space, and running it locally |
| [Data](#data) | released annotations and where the media comes from |
| [Training](#training) | reproducing ConCor-1 and ConCor-2 |
| [Evaluation](#evaluation) | reproducing the reported results |
| [Results](#results) | ConCor-2 and ConCor-1 on the correspondence benchmarks |
| [`docs/`](docs) | [INFERENCE](docs/INFERENCE.md) · [DATA](docs/DATA.md) · [TRAINING](docs/TRAINING.md) · [EVALUATION](docs/EVALUATION.md) |

## Installation

ConCor needs a CUDA GPU, PyTorch ≥ 2.8 and **transformers 5.3.0 exactly**.

```bash
git clone https://github.com/RAIVNLab/ConCor.git
cd ConCor

conda create -n concor python=3.11 -y
conda activate concor

# Pick the CUDA build you need; cu128 is what the checkpoints were trained and evaluated with.
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

pip install -e .                  # inference
pip install -e ".[train]"         # + data loading, training and evaluation
pip install -e ".[demo]"          # + gradio, for the local demo
pip install -e ".[frames]"        # + PyAV and OpenCV, for extracting video frames (docs/DATA.md)
```

**Attention kernels.** Both need a CUDA compiler. Inference runs without them (`attn_implementation="sdpa"`); training with sequence packing needs both.

```bash
pip install 'flash-attn==2.8.3.post1+cu.12.8.torch.2.8' --extra-index-url https://wheels.astral.sh/simple/cu128/
pip install "causal-conv1d>=1.4.0" --no-build-isolation
```

FlashAttention-2 is the default kernel of the recipes. On H100-class GPUs FlashAttention-3 can be used instead (`pip install kernels`, then `model.attn_implementation=kernels-community/flash-attn3@e29f138fc363b396e5d2706c8a5f6fa7d36f41e0`); the released ConCor-2 checkpoints were trained with it. See [`docs/TRAINING.md`](docs/TRAINING.md#attention-kernels).

**Notes.** The weights download from the Hub on first use; set `HF_HOME` to relocate the cache. `flash-linear-attention` compiles Triton kernels at runtime; set `TRITON_CACHE_DIR` to a private writable path if `~/.triton` is shared or read-only. Reading video files needs `decord` (`pip install -e ".[video]"`).

## Models

| Model | Backbone | Input | Checkpoint |
|---|---|---|---|
| ConCor-1 | Qwen3.5-0.8B | image + text | [`UWGZQ/ConCor-1`](https://huggingface.co/UWGZQ/ConCor-1) |
| ConCor-2-0.8B | Qwen3.5-0.8B | image or video + text | [`UWGZQ/ConCor-2-0.8B`](https://huggingface.co/UWGZQ/ConCor-2-0.8B) |
| ConCor-2-2B | Qwen3.5-2B | image or video + text | [`UWGZQ/ConCor-2-2B`](https://huggingface.co/UWGZQ/ConCor-2-2B) |
| ConCor-2-4B | Qwen3.5-4B | image or video + text | [`UWGZQ/ConCor-2-4B`](https://huggingface.co/UWGZQ/ConCor-2-4B) |

The weights are released under the Apache 2.0 License. Every checkpoint stores its inference thresholds and the code of the model, so it also loads through `transformers` without this repository (see below).

## Quick start

```python
from PIL import Image
from concor import ConCorModel, ConCorProcessor

checkpoint = "UWGZQ/ConCor-2-0.8B"                              # or "UWGZQ/ConCor-1", or a local checkpoint
model = ConCorModel.from_pretrained(checkpoint).to("cuda").eval()
processor = ConCorProcessor.from_pretrained(checkpoint)

# An image and its text: a caption, a referring expression or a category list.
result = model.predict(processor, image=Image.open("examples/bear.jpg"),
                       text="A brown bear sits in lush green grass.")
for obj in result["objects"]:
    print(f"{obj['score']:.3f}", obj["text_phrases"], obj["text_spans"], obj["mask"].shape)   # mask: (H, W)

# A video and its text (ConCor-2). The clip is read at 1 fps.
result = model.predict(processor, video="examples/handstand.mp4",
                       text="A man tries to handstand on a rock. But he flips forward and he struggles "
                            "to climb up to the rock and then walks to the right.")
for obj in result["objects"]:
    print(obj["text_phrases"], obj["mask"].shape)             # mask: (T, H, W)
for action in result["actions"]:
    print(action["text_phrases"], action["segments"])         # [(start_s, end_s), ...]
```

Without cloning this repository, the same model and processor load through `transformers`, from the code stored with the checkpoint:

```python
from transformers import AutoModel, AutoProcessor

model = AutoModel.from_pretrained("UWGZQ/ConCor-2-0.8B", trust_remote_code=True).to("cuda").eval()
processor = AutoProcessor.from_pretrained("UWGZQ/ConCor-2-0.8B", trust_remote_code=True)
result = model.predict(processor, image=Image.open("examples/bear.jpg"), text="A brown bear sits in lush green grass.")
```

Command line:

```bash
# an image and a caption, with a rendered figure
python predict.py --model concor2 --image examples/bear.jpg --text "a brown bear" --output_dir outputs/

# a category list
python predict.py --model concor1 --image examples/bear.jpg --text "bear . grass . tree . person"

# a video
python predict.py --model concor2 --video examples/handstand.mp4 --output_dir outputs/ \
    --text "A man tries to handstand on a rock. But he flips forward and he struggles to climb up to the rock and then walks to the right."
```

Check [`docs/INFERENCE.md`](docs/INFERENCE.md) for thresholds, video input and output fields.

## Demo

The hosted ConCor-1 demo is at [**UWGZQ/ConCor-1-demo**](https://huggingface.co/spaces/UWGZQ/ConCor-1-demo). The demo of both models runs locally:

```bash
pip install -e ".[demo]"
python demo/app.py --checkpoint UWGZQ/ConCor-2-0.8B      # http://localhost:7860
```

Upload an image or a video, type its text, and the demo shows each correspondence's mask and its underlined text span in the same colour. The threshold sliders re-render from cached logits.

## Data

[**`UWGZQ/ConCor-2-Data`**](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data) holds the training and evaluation annotations of both models in one correspondence format: a **text mask** (a set of character spans) paired with an **instance mask** (one per frame for a video) or, for an action, with **temporal segments**.

Images and videos are **not** redistributed. [`docs/DATA.md`](docs/DATA.md) lists every source, where to download its media, and the folder layout the loaders expect.

```bash
hf download UWGZQ/ConCor-2-Data --repo-type dataset --local-dir /data/ConCor-2-Data
```

Then set the annotation folder and the media folders in [`configs/data/paths.yaml`](configs/data/paths.yaml).

## Training

Each model has its own recipes under [`configs/`](configs).

```bash
# ConCor-2 (8 GPUs)
torchrun --nproc-per-node 8 train.py --model concor2 --config configs/concor2/train_0.8b.yaml

# ConCor-1 (8 GPUs)
torchrun --nproc-per-node 8 train.py --model concor1 --config configs/concor1/train.yaml
```

Any setting can be overridden on the command line (`optim.max_steps=1000`), and a run resumes from the newest checkpoint in its output folder. The ConCor-2 recipes follow a 50,000-step learning-rate schedule and stop at step 40,000, which is the released checkpoint. See [`docs/TRAINING.md`](docs/TRAINING.md).

## Evaluation

```bash
python evaluate.py --model concor2 --config configs/concor2/eval_0.8b.yaml --checkpoint UWGZQ/ConCor-2-0.8B
python evaluate.py --model concor1 --config configs/concor1/eval.yaml --checkpoint UWGZQ/ConCor-1
```

The evaluation files hold the inference thresholds of each released checkpoint. Videos are evaluated at 1 fps over the whole clip. See [`docs/EVALUATION.md`](docs/EVALUATION.md) for the protocol and the metrics.

## Results

### ConCor-2

JointF1 (%) on the validation sets. Each ConCor-2 checkpoint is evaluated with the thresholds stored in its configuration; the rows of the other methods are those of the ConCor-2 paper. [`docs/EVALUATION.md`](docs/EVALUATION.md) gives all six metrics of every checkpoint and the commands that reproduce them.

**Images: object correspondences**

| Method | COCONut-PanCap | GroundedRef | Flickr30k | COCO | LVIS-minival | EntitySeg |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.1 Terra | 83.8 | 76.7 | 87.9 | 70.2 | 30.2 | 34.1 |
| Gemini 3.8 Flash | 38.8 | 53.9 | 76.6 | 31.2 | 1.9 | 8.3 |
| Qwen3.5-0.8B+SAM3 | 0.1 | 8.2 | 7.2 | 0.0 | 0.0 | 0.0 |
| Qwen3.5-2B+SAM3 | 0.2 | 2.9 | 1.5 | 0.6 | 0.0 | 0.0 |
| Qwen3.5-4B+SAM3 | 1.9 | 14.2 | 16.5 | 1.4 | 0.0 | 0.1 |
| GDINO+SAM3 | 34.1 | 45.0 | 81.6 | 63.0 | 15.3 | 21.5 |
| MM-GDINO+SAM3 | 32.2 | 39.8 | 84.6 | 65.7 | 9.4 | 29.4 |
| LLMDet+SAM3 | 31.5 | 54.6 | 76.7 | 62.4 | 4.3 | 22.2 |
| Florence-2 | 36.7 | 52.6 | 68.7 | 9.8 | 6.2 | 11.8 |
| VideoGLaMM | 2.9 | 8.1 | 12.6 | 8.7 | 0.1 | 3.7 |
| LocateAnything-3B+SAM3 | – | – | – | 62.6 | 15.1 | 23.8 |
| MM-GDINO-FT+SAM3 | 82.6 | 71.5 | 87.6 | 67.7 | 12.8 | 26.9 |
| Qwen3.5-0.8B-FT | 59.2 | 53.4 | 69.6 | 38.4 | 3.3 | 22.9 |
| **ConCor-2-0.8B** | 88.0 | 74.5 | 90.3 | 69.3 | 28.6 | 38.1 |
| **ConCor-2-2B** | **89.7** | **77.4** | 91.7 | 73.1 | 31.7 | **44.5** |
| **ConCor-2-4B** | **89.7** | 76.2 | **92.3** | **73.3** | **31.8** | 44.3 |

**Videos: object correspondences**

| Method | ViCaS | VIPOSeg-Cap | GroundedRef-Video | YT-VIS | LV-VIS | SA-FARI |
|---|---:|---:|---:|---:|---:|---:|
| GPT-6.1 Terra | 78.8 | 72.0 | 71.7 | 80.6 | 36.7 | 38.0 |
| Gemini 3.8 Flash | 37.7 | 45.1 | 46.1 | 61.7 | 7.7 | 29.2 |
| Qwen3.5-0.8B+SAM3 | 0.0 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| Qwen3.5-2B+SAM3 | 0.0 | 0.1 | 10.3 | 0.1 | 0.0 | 0.0 |
| Qwen3.5-4B+SAM3 | 7.9 | 13.6 | 23.2 | 1.4 | 0.0 | 0.1 |
| GDINO+SAM3 | 21.9 | 25.9 | 38.7 | 56.6 | 8.0 | 0.4 |
| MM-GDINO+SAM3 | 30.0 | 30.1 | 44.8 | 71.1 | 21.2 | 5.0 |
| LLMDet+SAM3 | 34.1 | 41.2 | 48.5 | 58.0 | 9.3 | 5.9 |
| Florence-2+SAM3 | 46.7 | 57.7 | 49.3 | 24.0 | 6.8 | 0.6 |
| VideoGLaMM | 7.1 | 5.5 | 12.7 | 30.3 | 8.2 | 2.5 |
| LocateAnything-3B+SAM3 | – | – | – | 76.8 | 30.5 | 8.2 |
| MM-GDINO-FT+SAM3 | 61.9 | 70.3 | 61.6 | 79.3 | 36.5 | 36.0 |
| Qwen3.5-0.8B-FT+SAM3 | 68.7 | 63.6 | 59.7 | 76.7 | 13.4 | 32.9 |
| **ConCor-2-0.8B** | 75.6 | 73.9 | 66.3 | 80.9 | 40.9 | 39.1 |
| **ConCor-2-2B** | 78.7 | 76.4 | 69.5 | 84.3 | **52.2** | **53.2** |
| **ConCor-2-4B** | **80.7** | **79.2** | **71.8** | **85.9** | 51.1 | 52.6 |

**Videos: action correspondences**

| Method | ViCaS | VIPOSeg-Cap |
|---|---:|---:|
| GPT-6.1 Terra | **81.5** | 88.3 |
| Gemini 3.8 Flash | 66.7 | 73.7 |
| Qwen3.5-0.8B | 1.0 | 0.6 |
| Qwen3.5-2B | 1.2 | 0.9 |
| Qwen3.5-4B | 10.1 | 13.1 |
| Qwen3.5-0.8B-FT | 48.5 | 64.5 |
| **ConCor-2-0.8B** | 67.4 | 84.0 |
| **ConCor-2-2B** | 69.4 | 85.5 |
| **ConCor-2-4B** | 72.0 | **88.9** |

### ConCor-1

| Setting | Benchmark | JointF1 | mJS |
|---|---|---:|---:|
| Image-caption | COCONut-PanCap | **88.8** | **89.5** |
| Image-caption | GroundedRef | **70.3** | **69.6** |
| Image-caption | Flickr30k | **91.4** | **91.8** |
| Image-category | COCO | **72.4** | **79.8** |
| Image-category | LVIS-minival | **29.9** | **39.8** |
| Image-category | EntitySeg | **49.8** | **48.9** |

See the [paper](https://uwgzq.github.io/papers/ConCor-1/) and [project page](https://uwgzq.github.io/papers/ConCor-1/) for full comparisons and evaluation details.

## Repository structure

```
ConCor/
├── train.py  evaluate.py  predict.py     # entry points; --model concor1 | concor2
├── configs/
│   ├── concor1/  concor2/                # training recipes and evaluation thresholds per model
│   └── data/                             # data paths and training mixtures
├── concor/                               # importable package
│   ├── configuration_concor.py           #   ConCorConfig, ConCor-1 / ConCor-2 presets
│   ├── modeling_concor.py                #   ConCorModel: backbone, prediction heads, predict
│   ├── processing_concor.py              #   ConCorProcessor: model inputs, decoding of correspondences
│   ├── data/                             #   datasets, labels, packing, training stream
│   ├── losses/                           #   training objective
│   ├── engine/                           #   training and evaluation loops, optimizer, checkpoints
│   ├── evaluation/                       #   ground truth and metrics
│   └── visualization.py                  #   mask overlays, grounded-text rendering
├── tools/                                # data visualization, frame extraction
├── tests/                                # unit tests (`pytest tests`)
├── demo/app.py                           # local Gradio demo
├── docs/                                 # INFERENCE, DATA, TRAINING, EVALUATION
├── examples/                             # example images + their paired texts
└── assets/                               # figures
```

## License

The code in this repository and the model weights are released under the [Apache 2.0 License](LICENSE). The annotations of [ConCor-2-Data](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data) that were made for ConCor are released under CC BY-NC 4.0; annotations taken from the source datasets keep the terms of their sources, which the dataset card lists per config.

## Citation

```bibtex
@article{zhang2026concor,
  title   = {Vision-Language Grounding as Bidirectional Concept Correspondence},
  author  = {Zhang, Jieyu and Gao, Ziqi and Zettlemoyer, Luke and Krishna, Ranjay},
  year    = {2026}
}

@article{gao2026concor2,
  title   = {ConCor-2: Bidirectional Concept Correspondence Across Space and Time},
  author  = {Gao, Ziqi and Zhang, Jieyu and Huang, Weiyang and Duraivenkatesh, Surya and Wei, Nathan and Zhou, Rick and Chen, Kaitlyn and Ren, Jason and Zettlemoyer, Luke and Krishna, Ranjay},
  year    = {2026}
}
```

## Acknowledgements

ConCor is built on [Qwen3.5](https://huggingface.co/Qwen) (Apache 2.0).
