<div align="center">
  <br>
  <img src="docs/assets/vlm-grounding-logo.png" width="414" alt="VLM Grounding">

[Model Series](#model-series) · [Quick Start](docs/QUICKSTART.md) · [Datasets](#datasets) · [Predict](#predict) · [Train](#train) · [Evaluate](#evaluate)

</div>

## Overview

This repository brings together ConCor-1, ConCor-2, and GAM-1, a series of projects exploring how pretrained vision-language models (VLMs) can be turned into fast and accurate grounding models.

Our key idea is simple: leverage the rich multimodal representations of pretrained VLMs and formulate grounding as parallel, structured prediction. This enables precise spatial and temporal grounding across images and videos without the overhead of autoregressive decoding.

## News

- **2026-12-24** · [ConCor-2](docs/CONCOR.md#models) segments objects and locates actions in one pass over a video.
- **2026-12-05** · [GAM](https://arxiv.org/abs/2612.09057) finds multiple moments in a video that match a single query.
- **2026-08-08** · [ConCor-1](https://uwgzq.github.io/papers/ConCor-1/) pairs phrases with object masks in images.

## Model Series

### [ConCor-1](docs/CONCOR.md)

ConCor-1 links each phrase to an object mask. In the middle row, “the teddy bear” selects
the bear on the right and “another one in white” selects the bear on the left.

[![ConCor-1 pairs a caption, a referring expression or a category list with masks for the objects in each image.](docs/assets/task.jpg)](docs/assets/task.jpg)

### [GAM](docs/GAM.md)

Ground Any Moment (GAM) ranks video intervals for a query such as “A person drinks from a cup.”
Each prediction includes a start time, an end time and a confidence score.

[![GAM uses start, end and membership heads to predict a time interval and a confidence score for each moment slot.](docs/assets/gam-overview.png)](docs/assets/gam-overview.png)

### [ConCor-2](docs/CONCOR.md#models)

ConCor-2 outlines the man in each sampled frame and maps action phrases to time intervals.
The timeline shows him shoveling twice, before and after the fall.

[![ConCor-2 maps object phrases to masks across video frames and action phrases such as “slips” and “gets up” to time intervals.](docs/assets/concor2-overview.png)](docs/assets/concor2-overview.png)

## Getting Started

Use `--model` to select `concor1`, `gam` or `concor2` for prediction, training and evaluation.
Add `--print-config` to check the settings before loading data or weights.

### Install

Use Python 3.11 with CUDA-enabled PyTorch 2.8 or later and a matching build of torchvision.
Install the package from the repository root.

```bash
pip install -e ".[train,gam]"
```

### Datasets

You can [predict](#predict) on your own files without a dataset. Both ConCor models use the same
[annotation release](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data). Download the
[original images and videos](docs/DATA.md#sources) separately.

| Data guide | Weights | Datasets |
| :--- | :--- | :--- |
| [ConCor-1](docs/DATA.md#images) | [0.8B](https://huggingface.co/UWGZQ/ConCor-1) | [Train](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data/tree/main/train) · [Evaluation](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data/tree/main/validation) |
| [GAM](docs/GAM.md#data) | [High 0.8B](https://huggingface.co/ZhengyuHu/GAM_0.8B_high) | [Train](https://huggingface.co/datasets/ZhengyuHu/GAM_train_dataset) · [Evaluation](https://huggingface.co/datasets/ZhengyuHu/GAM_eval_dataset) |
| [ConCor-2](docs/DATA.md#sources) | [0.8B](https://huggingface.co/UWGZQ/ConCor-2-0.8B) · [2B](https://huggingface.co/UWGZQ/ConCor-2-2B) · [4B](https://huggingface.co/UWGZQ/ConCor-2-4B) | [Train](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data/tree/main/train) · [Evaluation](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data/tree/main/validation) |

### Predict

Try ConCor-2 on the [sample video](examples/handstand.mp4). The first run downloads the 0.8B checkpoint.

```bash
vlm-grounding predict --model concor2 \
  --video examples/handstand.mp4 \
  --text "A man does a handstand and falls into the water." \
  --output-dir outputs/handstand
```

- `--model` selects [`concor1`](docs/QUICKSTART.md#concor-1) for images, [`gam`](docs/QUICKSTART.md#gam) for video moments or [`concor2`](docs/QUICKSTART.md#concor-2) for images and videos.
- `--video` takes a local video file. For a still image, use `--image` with either ConCor model.
- `--text` takes a caption, referring expression or category list for ConCor, or a query for GAM.
- `--output-dir` is where ConCor saves visualizations and `correspondences.json`. GAM writes `prediction.json`.

Open `outputs/handstand/000_handstand.png` to see the masks and action timeline.

### Train

Set the data paths for [ConCor](configs/data/paths.yaml) or [GAM](configs/data/gam.yaml).
The ConCor training and evaluation configs use [FlashAttention-2](docs/TRAINING.md#attention-kernels) by default.

```bash
vlm-grounding train --model concor2
```

- `--model concor2` loads [`train_0.8b.yaml`](configs/concor2/train_0.8b.yaml). Use `--variant 2b` or `--variant 4b` for larger models.
- `--config` selects a [training YAML](configs/README.md) directly.

[ConCor training](docs/TRAINING.md) · [GAM training](docs/GAM.md#training)

### Evaluate

Evaluation uses the checkpoint and benchmarks in the model's [evaluation YAML](configs/README.md).

```bash
vlm-grounding evaluate --model concor2
```

- `--model concor2` loads [`eval_0.8b.yaml`](configs/concor2/eval_0.8b.yaml) and evaluates the released `UWGZQ/ConCor-2-0.8B` checkpoint.
- `--checkpoint` selects your own weights. `--datasets` limits evaluation to selected benchmarks.

[ConCor evaluation](docs/EVALUATION.md) · [GAM evaluation](docs/GAM.md#evaluation)

## Acknowledgment

The models use [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-0.8B) as their backbone.
The code is licensed under [Apache 2.0](LICENSE). Weights and datasets have their own terms.

## Citation

```bibtex
@article{Zhang2026VisionLanguageGA,
  title={Vision-Language Grounding as Bidirectional Concept Correspondence},
  author={Jie-Yu Zhang and Ziqi Gao and Luke S. Zettlemoyer and Ranjay Krishna},
  journal={ArXiv},
  year={2026},
  volume={abs/2608.07886},
  url={https://api.semanticscholar.org/CorpusID:290984783}
}

@inproceedings{Hu2026NowYS,
  title={Now You See It, Now you Ground It: Temporal Grounding with Vision-Language Models},
  author={Zhengyu Hu and Jie-Yu Zhang and Zi-Qi Gao and Ranjay Krishna and Radha Poovendran},
  year={2026},
  url={https://api.semanticscholar.org/CorpusID:297356003}
}
```
