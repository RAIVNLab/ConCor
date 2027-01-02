<div align="center">

# Ground Any Moment

**Now You See It, Now You Ground It: Temporal Grounding with Vision–Language Models**

Zhengyu Hu · Jieyu Zhang · Ziqi Gao · Ranjay Krishna · Radha Poovendran

[Paper](https://arxiv.org/abs/2612.09057) · [Project](https://groundanymoment.github.io/) · [Checkpoints](https://huggingface.co/ZhengyuHu/GAM_0.8B_high) · [Configurations](../configs/README.md)

<img src="assets/gam.gif" width="100%" alt="The GAM model scores start, end and membership for each moment slot.">

</div>

GAM locates one or more time intervals matching a query. The [prediction](../configs/gam/predict.yaml),
[training](../configs/gam/train.yaml) and [evaluation](../configs/gam/eval.yaml) files target GAM-High 0.8B.

## Installation

For CUDA 12.8, the [environment script](../tools/gam/setup_env.sh) uses `uv` to install Python 3.11, PyTorch 2.8
and Transformers 5.6.2. It requires `nvcc` and a compatible host compiler for `causal-conv1d`.
Run it from the checkout, choosing an unused environment directory. The script installs the package in
editable mode, so both `vlm-grounding` and `python -m vlm_grounding` work.

Some linear attention kernels compile on the first batch of a new shape. If `nvcc` reports
`unsupported GNU version`, select a host compiler supported by the local CUDA toolkit before setup
and again in the training shell. For example, with CUDA 12.0 and GCC 12 installed, use
`export CC=gcc-12 CXX=g++-12`. Check one batch on a single GPU before launching multiple workers.

```bash
bash tools/gam/setup_env.sh env
source env/bin/activate
python -m vlm_grounding --list
```

Alternatively, install the [joint development environment](ARCHITECTURE.md#development-setup). Configure the base model,
data root and output root in [configs/data/gam.yaml](../configs/data/gam.yaml). The paths in this file are
relative to its directory. To use a local copy, pass `--paths configs/data/gam.local.yaml` to both the download
and training or evaluation commands. The default template in a wheel places downloads and outputs in the current
working directory. A custom YAML always resolves relative paths from its own directory.

## Prediction

Sign in with an account that has access to the weights. Prediction only needs the Qwen backbone, a trained
checkpoint, a video and a query. The default settings below assume the checkout's directory layout.

```bash
hf auth login
python -m vlm_grounding.tools.gam.download base-model
python -m vlm_grounding.tools.gam.download checkpoints --epochs 3
python -m vlm_grounding predict --model gam --video examples/handstand.mp4 \
    --text "a man doing a handstand" --output-dir outputs/moment
```

Use `--pretrained-model` and `--checkpoint` for existing weights. The CLI prints the result and optionally saves
`prediction.json`. The `top1` field gives the best interval and `actions` lists the selected intervals.
The default decoder is `linear_weight_loo`. Select `--decoder nms_score02` for temporal NMS.

## Data

The [training](https://huggingface.co/datasets/ZhengyuHu/GAM_train_dataset) and
[evaluation](https://huggingface.co/datasets/ZhengyuHu/GAM_eval_dataset) datasets require Hub access.
The training media are large. You can select one evaluation set or preview the requested training files first.

```bash
python -m vlm_grounding.tools.gam.download eval --datasets st_evidence_gen
python -m vlm_grounding.tools.gam.download train --dry-run
```

Use `python -m vlm_grounding.tools.gam.download train` for the full training set. Omit `--datasets` when
downloading evaluation data to obtain all sets. The launcher builds manifests on first use. If media move,
choose a new `--manifest` name so the stored paths are regenerated.

### Small training set

The [two-step example](QUICKSTART.md#gam) uses 128 queries, enough for two updates at 64 queries per step.
With access to the [training set](https://huggingface.co/datasets/ZhengyuHu/GAM_train_dataset), download the
index and just the videos for that range. The second command builds a separate manifest under
`outputs/manifests/quickstart/` with the [default paths](../configs/data/gam.yaml).

```bash
python -m vlm_grounding.tools.gam.download train --train-range 0 128
python -m vlm_grounding.tools.gam.prepare_data \
    --name quickstart --scopes train --train-range 0 128
```

If the videos are already present, run only the second command. Use `--manifest quickstart` for both
the data check and the short training run. Finish downloading the full dataset before building the
default `train` manifest for a longer run.

## Training

```bash
python -m vlm_grounding train --model gam check
python -m vlm_grounding train --model gam --name gam_check --gpus 1 --smoke-steps 2
python -m vlm_grounding train --config configs/gam/train.yaml --name gam_train --gpus 8 --auto-resume
```

A short check writes `checkpoint_smoke.pt`. A full run writes `checkpoint_epoch<N>.pt` under
`<output_root>/gam_train/runs/`. Keep each run in its own folder.

Training defaults to `--attention auto`. The launcher selects one backend for the job. It prefers a
cached FlashAttention-3 build on H100/H200 and an installed FlashAttention-2 on A100. If the selected
GPUs need different backends or the kernel is unavailable, training uses SDPA. Pass `--attention sdpa`
to reproduce the original training path. Evaluation and prediction still default to SDPA.

To cache the pinned FA3 build and require it for a run, use the commands below.
Packing and frame loss are independent options.

```bash
python -m vlm_grounding.tools.gam.prepare_fa3 --download
python -m vlm_grounding train --model gam --name gam_fa3 --attention fa3 \
    data.packing=true loss.frame_bce_backend=concor2
```

## Evaluation

```bash
python -m vlm_grounding evaluate --config configs/gam/eval.yaml --gpus 1 \
    --checkpoint checkpoints/checkpoint_epoch3.pt --datasets st_evidence_gen --smoke-limit 1
```

The smoke command checks decoding and writes `results_smoke/`. Remove `--smoke-limit` to score the full
selected dataset. Use a manifest covering all nine sets and omit `--datasets` for the ten-setting report.
The full run writes `results/paper_protocol_metrics.json` and `.csv` in the evaluation directory.

Pass the [dataset keys](../vlm_grounding/evaluation/gam/__init__.py) to `--datasets`. Each query asks for
matching moments in the video. The evaluator selects the scoring rule from the dataset.

| Protocol | Dataset keys |
| --- | --- |
| Single moment | `activitynet`, `qvhighlights`, `longvale`, `coin` |
| Multiple moments | `omtg_bench`, `soccer`, `st_evidence_gen`, `eg_vqa` |
| Split into single and multiple moments | `procobject` |

The [paper scorer](../vlm_grounding/evaluation/gam/score_paper.py) checks annotation and prediction coverage.
Single-moment tasks score the highest-ranked interval. Multi-moment tasks compare the union of predicted and
reference intervals. Soccer-GMR queries with no target are counted separately.

## Results

The GAM release reports the following percentages for the `linear_weight_loo` decoder, averaged over ten settings.
The figures describe the released checkpoints and their full benchmarks. A smoke run only checks execution.

| Epoch | mIoU | R1@0.3 | R1@0.5 | R1@0.7 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 45.23 | 60.51 | 44.96 | 30.60 |
| 2 | 47.67 | 64.59 | 47.79 | 32.14 |
| 3 | 47.81 | 64.52 | 47.93 | 32.43 |

[Project results](https://groundanymoment.github.io/) · [GAM-High 0.8B checkpoint card](https://huggingface.co/ZhengyuHu/GAM_0.8B_high)

## Citation

```bibtex
@inproceedings{Hu2026NowYS,
  title={Now You See It, Now you Ground It: Temporal Grounding with Vision-Language Models},
  author={Zhengyu Hu and Jie-Yu Zhang and Zi-Qi Gao and Ranjay Krishna and Radha Poovendran},
  year={2026},
  url={https://api.semanticscholar.org/CorpusID:297356003}
}
```
