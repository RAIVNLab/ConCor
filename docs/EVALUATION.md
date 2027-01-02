# ConCor evaluation

`vlm-grounding evaluate` runs the benchmarks in the selected [evaluation recipe](../configs/README.md).
For a first run, [train and evaluate on six ViCaS clips](QUICKSTART.md#train-and-evaluate-on-vicas).
For query-based temporal grounding, see the [GAM evaluation protocol](GAM.md#evaluation).

```bash
# Preview the 4B thresholds and both ViCaS groups without loading the model
vlm-grounding evaluate --model concor2 --checkpoint UWGZQ/ConCor-2-4B --datasets vicas --print-config

# Evaluate your own checkpoint on a single GPU
vlm-grounding evaluate --model concor2 --variant 0.8b --checkpoint outputs/train-concor2/step2 \
    --datasets vicas model.attn_implementation=sdpa data.paths=datasets/vicas/paths.yaml \
    --output-dir outputs/eval-concor2-step2

# Released checkpoints
vlm-grounding evaluate --model concor2 --config configs/concor2/eval_0.8b.yaml --checkpoint UWGZQ/ConCor-2-0.8B
vlm-grounding evaluate --model concor1 --config configs/concor1/eval.yaml --checkpoint UWGZQ/ConCor-1

# your own checkpoint, selected benchmarks, four GPUs
torchrun --nproc-per-node 4 --module vlm_grounding evaluate --model concor2 --config configs/concor2/eval_0.8b.yaml \
    --checkpoint outputs/concor2_0.8b/step40000 --datasets vicas coco/vocabulary
```

`--datasets` selects a subset of the benchmarks enabled in the resolved `image`, `video` and `action` groups.
If any name is missing, the command fails before loading weights, including with `--print-config`.
For example, `--datasets vicas` selects both video objects and actions in the default ConCor-2 recipes.
Both groups use the same forward pass. To evaluate only the object group, add `action.datasets=[]`.

Results in `output_dir` include one `metrics.json` per benchmark and a `summary.md` with all tables.
Set the folders for the released validation data in [`configs/data/paths.yaml`](../configs/data/paths.yaml)
using the [data guide](DATA.md).

## Benchmarks

| Section | Benchmark (`datasets` entry) | Text | Samples |
|---|---|---|---|
| `image` | COCONut-PanCap (`coconut_pancap`) | caption | 2,213 |
| `image` | GroundedRef (`groundedref`) | referring expressions | 2,025 |
| `image` | Flickr30k (`flickr30k`) | caption | 2,002 |
| `image` | COCO (`coco/vocabulary`) | category list | 4,952 |
| `image` | LVIS minival (`lvis_minival/vocabulary`) | category list | 4,726 |
| `image` | EntitySeg (`entityseg/vocabulary`; ConCor-1: `entityseg_160/vocabulary`) | category list | 1,324 (ConCor-1: 1,190) |
| `video`, `action` | ViCaS (`vicas`) | caption | 704 |
| `video`, `action` | VIPOSeg-Cap (`viposeg_cap`) | caption | 344 |
| `video` | GroundedRef-Video = ReVOS (`revos`) + Ref-YT-VOS (`ref_ytvos`) | referring expressions | 558 + 372 |
| `video` | YT-VIS (`ytvis/vocabulary`) | category list | 421 |
| `video` | LV-VIS (`lvvis/vocabulary`) | category list | 836 |
| `video` | SA-FARI (`sa_fari/vocabulary`) | category list | 832 |

A category-list benchmark uses the whole vocabulary of the dataset, in alphabetical order, as the text of every sample.
ConCor-1 is evaluated on the image benchmarks, with the 160-category version of EntitySeg that it was trained on.
Its evaluation file sets `image.mask_upsampling: probabilities`, the rule of the ConCor-1 paper evaluation: the sigmoid is
applied to the mask cells before they are interpolated to the image size. Everything else (ConCor-2, `vlm-grounding predict`, the
demo) interpolates the mask logits and applies the sigmoid afterwards; for ConCor-1 the two rules differ by up to 0.35
points in mMaskIoU.

## Protocol

* **Inputs.** Images are resized to about 1 megapixel. Videos are sampled at 1 fps over the whole clip, each frame at
  about 0.26 megapixels. Evaluation never caps the number of frames.
* **Predictions.** One forward pass per sample. A bridge token is kept when its score reaches the score threshold; its
  text mask and its visual mask are thresholded; duplicates are removed (an object when both its mask IoU and its
  text-span IoU with a higher-scoring one reach the NMS threshold, an action when its text-span IoU does).
* **Ground truth.** Every annotated instance is one correspondence: its mask (its masks on the evaluated frames) and
  its text spans. Every annotated action is one correspondence: its text spans and the evaluated frames that lie inside
  its annotated segments. Objects without any pixel on the evaluated frames and actions without any evaluated frame are
  left out, and a sample without ground truth is not scored.
* **Metrics.** Predictions and ground truth are matched one-to-one per sample with the Hungarian algorithm, three
  times: on the text-span IoU, on the mask IoU, and on the joint score sqrt(text-span IoU x mask IoU).

| Metric | Meaning |
|---|---|
| `TextF1` | F1 of the text matching; a pair is correct when its text-span IoU reaches 0.5 |
| `MaskF1` (`TemporalF1` for actions) | F1 of the mask matching; a pair is correct when its mask IoU (temporal IoU) reaches 0.5 |
| `JointF1` | F1 of the joint matching; a pair is correct when both IoUs reach 0.5 |
| `mSpanIoU`, `mMaskIoU` (`mTemporalIoU`), `mJS` | sum of the matched text-span IoUs / mask IoUs / joint scores, divided by the number of ground-truth correspondences |

Every metric is computed per sample and averaged over the scored samples. For videos the mask IoU is the IoU of the mask
tubes over all evaluated frames. For actions the temporal IoU is the IoU of the temporal masks over the evaluated frames.

## Thresholds

With `--model concor2`, a released checkpoint ID or a local checkpoint's `config.json` can select
the matching 0.8B, 2B or 4B recipe. For other checkpoints, specify `--variant` explicitly.
If the size is unknown and you omit both `--variant` and `--config`, the CLI warns and uses 0.8B.
If the detected size conflicts with a bundled recipe, evaluation stops before loading weights.
Custom YAML files keep their own thresholds. Explicit threshold overrides take precedence.

The thresholds of each released checkpoint were selected once, on the validation sets, and are the defaults of its
evaluation file and of its `config.json`. The mask and text thresholds of the object correspondences are 0.45 and the
NMS threshold is 0.5 for every checkpoint; the others are:

| Checkpoint | Evaluation file | `image.score_threshold` | `video.score_threshold` | `action.score_threshold` | `action.temporal_threshold` | `action.text_threshold` |
|---|---|---:|---:|---:|---:|---:|
| ConCor-1 | [`configs/concor1/eval.yaml`](../configs/concor1/eval.yaml) | 0.1 | - | - | - | - |
| ConCor-2-0.8B | [`configs/concor2/eval_0.8b.yaml`](../configs/concor2/eval_0.8b.yaml) | 0.2 | 0.2 | 0.01 | 0.05 | 0.2 |
| ConCor-2-2B | [`configs/concor2/eval_2b.yaml`](../configs/concor2/eval_2b.yaml) | 0.2 | 0.15 | 0.01 | 0.05 | 0.35 |
| ConCor-2-4B | [`configs/concor2/eval_4b.yaml`](../configs/concor2/eval_4b.yaml) | 0.2 | 0.15 | 0.01 | 0.1 | 0.1 |

The score of a ConCor-2 correspondence is sqrt(presence x alignment), the geometric mean of its presence and its
alignment probability; the score of ConCor-1 is its presence probability. To evaluate with other values, override
them on the command line, e.g. `image.score_threshold=0.1`.

## Results of the released checkpoints

The original ConCor release reports the following results with each checkpoint’s evaluation file (in percent; one A100,
`flash_attention_2`). GroundedRef-Video is the union of ReVOS and Ref-YT-VOS.
The [ConCor results](CONCOR.md#results) report the original evaluation on other machines, including the
ConCor-1 paper results. The two evaluations agree within the tolerance given under [Reproducibility](#reproducibility).

### ConCor-2-0.8B

| Images | Samples | JointF1 | MaskF1 | TextF1 | mJS | mMaskIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| COCONut-PanCap | 2,213 | 88.0 | 90.8 | 92.7 | 89.4 | 86.2 | 96.2 |
| GroundedRef | 2,025 | 74.6 | 79.3 | 81.4 | 76.2 | 74.3 | 85.1 |
| Flickr30k | 2,002 | 90.3 | 91.2 | 94.1 | 92.0 | 88.5 | 98.1 |
| COCO | 4,952 | 69.3 | 71.8 | 80.2 | 75.2 | 69.9 | 88.7 |
| LVIS-minival | 4,726 | 28.6 | 42.1 | 32.5 | 37.5 | 51.2 | 41.9 |
| EntitySeg | 1,324 | 38.0 | 56.5 | 44.2 | 37.6 | 50.4 | 43.1 |

| Videos | Samples | JointF1 | MaskF1 | TextF1 | mJS | mMaskIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViCaS | 704 | 75.5 | 77.3 | 91.5 | 77.8 | 70.1 | 94.6 |
| VIPOSeg-Cap | 344 | 74.0 | 75.2 | 90.3 | 78.4 | 70.7 | 94.4 |
| GroundedRef-Video | 930 | 66.4 | 69.1 | 80.3 | 72.2 | 68.1 | 87.4 |
| YT-VIS | 421 | 81.2 | 85.5 | 86.3 | 81.8 | 78.9 | 91.7 |
| LV-VIS | 836 | 40.9 | 70.4 | 42.8 | 38.0 | 61.2 | 40.3 |
| SA-FARI | 832 | 39.0 | 77.9 | 40.9 | 37.8 | 67.9 | 41.7 |

| Actions | Samples | JointF1 | TemporalF1 | TextF1 | mJS | mTemporalIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViCaS | 701 | 67.3 | 75.1 | 83.1 | 63.1 | 62.6 | 78.2 |
| VIPOSeg-Cap | 309 | 84.0 | 87.2 | 92.8 | 82.7 | 81.9 | 92.5 |

### ConCor-2-2B

| Images | Samples | JointF1 | MaskF1 | TextF1 | mJS | mMaskIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| COCONut-PanCap | 2,213 | 89.6 | 92.5 | 93.5 | 90.4 | 87.7 | 96.4 |
| GroundedRef | 2,025 | 77.3 | 81.1 | 83.3 | 79.1 | 76.7 | 87.3 |
| Flickr30k | 2,002 | 91.7 | 92.6 | 94.7 | 93.5 | 90.3 | 98.5 |
| COCO | 4,952 | 73.1 | 74.8 | 82.5 | 78.4 | 72.5 | 91.3 |
| LVIS-minival | 4,726 | 31.7 | 44.7 | 35.7 | 42.5 | 55.1 | 47.5 |
| EntitySeg | 1,324 | 44.6 | 62.1 | 51.1 | 44.9 | 56.8 | 50.6 |

| Videos | Samples | JointF1 | MaskF1 | TextF1 | mJS | mMaskIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViCaS | 704 | 78.6 | 80.1 | 91.7 | 81.9 | 74.4 | 96.6 |
| VIPOSeg-Cap | 344 | 76.3 | 77.5 | 90.9 | 81.6 | 74.2 | 96.1 |
| GroundedRef-Video | 930 | 69.7 | 72.0 | 81.3 | 75.5 | 71.5 | 89.0 |
| YT-VIS | 421 | 84.3 | 86.5 | 88.9 | 85.4 | 80.6 | 94.6 |
| LV-VIS | 836 | 52.1 | 78.1 | 54.1 | 51.7 | 71.6 | 54.3 |
| SA-FARI | 832 | 53.1 | 83.1 | 56.0 | 50.8 | 73.5 | 56.6 |

| Actions | Samples | JointF1 | TemporalF1 | TextF1 | mJS | mTemporalIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViCaS | 701 | 69.4 | 75.9 | 83.6 | 64.7 | 64.0 | 78.9 |
| VIPOSeg-Cap | 309 | 85.6 | 87.8 | 92.9 | 84.3 | 83.2 | 92.4 |

### ConCor-2-4B

| Images | Samples | JointF1 | MaskF1 | TextF1 | mJS | mMaskIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| COCONut-PanCap | 2,213 | 89.7 | 92.5 | 93.4 | 90.8 | 88.0 | 96.5 |
| GroundedRef | 2,025 | 76.2 | 81.3 | 81.5 | 77.0 | 75.2 | 84.0 |
| Flickr30k | 2,002 | 92.4 | 93.1 | 94.9 | 93.8 | 90.7 | 98.6 |
| COCO | 4,952 | 73.3 | 75.0 | 82.5 | 79.1 | 73.1 | 91.9 |
| LVIS-minival | 4,726 | 31.9 | 44.7 | 35.7 | 42.2 | 54.9 | 47.3 |
| EntitySeg | 1,324 | 44.3 | 62.4 | 51.4 | 45.5 | 57.7 | 51.6 |

| Videos | Samples | JointF1 | MaskF1 | TextF1 | mJS | mMaskIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViCaS | 704 | 80.7 | 82.1 | 93.1 | 82.8 | 75.5 | 97.5 |
| VIPOSeg-Cap | 344 | 79.2 | 80.0 | 93.3 | 81.8 | 74.4 | 95.8 |
| GroundedRef-Video | 930 | 71.8 | 74.3 | 83.3 | 77.2 | 73.3 | 90.1 |
| YT-VIS | 421 | 85.8 | 88.6 | 89.4 | 84.9 | 81.1 | 93.4 |
| LV-VIS | 836 | 51.1 | 77.8 | 53.2 | 50.0 | 70.7 | 53.2 |
| SA-FARI | 832 | 52.6 | 83.1 | 55.8 | 50.9 | 73.6 | 56.4 |

| Actions | Samples | JointF1 | TemporalF1 | TextF1 | mJS | mTemporalIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| ViCaS | 701 | 72.0 | 77.1 | 86.0 | 67.0 | 65.0 | 81.3 |
| VIPOSeg-Cap | 309 | 88.9 | 90.4 | 94.5 | 87.4 | 85.6 | 95.5 |

### ConCor-1

| Images | Samples | JointF1 | MaskF1 | TextF1 | mJS | mMaskIoU | mSpanIoU |
|---|---:|---:|---:|---:|---:|---:|---:|
| COCONut-PanCap | 2,213 | 88.8 | 91.9 | 93.3 | 89.5 | 87.0 | 95.7 |
| GroundedRef | 2,025 | 70.3 | 76.4 | 78.9 | 69.5 | 68.7 | 78.8 |
| Flickr30k | 2,002 | 91.4 | 92.4 | 95.1 | 91.6 | 88.5 | 97.2 |
| COCO | 4,952 | 72.4 | 74.3 | 81.0 | 79.8 | 74.2 | 92.7 |
| LVIS-minival | 4,726 | 29.9 | 41.3 | 33.8 | 39.8 | 51.4 | 45.0 |
| EntitySeg | 1,190 | 49.8 | 59.9 | 59.2 | 49.1 | 53.7 | 57.6 |

## Reproducibility

The metrics are deterministic for a given machine, batch size and Triton cache directory, and they do not depend on the
number of processes. Two things change the rounding of the bfloat16 forward pass:

* the GPU model and the attention backend;
* the kernels of `flash-linear-attention`. Triton tunes each of them by timing at its first use and keeps the choice in
  its cache directory (`~/.triton`, or `TRITON_CACHE_DIR`), so two machines, or two cache directories on one machine, can
  run differently tuned kernels.

Together they move a metric by about 0.1 points and by up to about 0.35 on the smaller benchmarks. The evaluation files
select `flash_attention_2`; `model.attn_implementation=sdpa` needs no extra dependency.
