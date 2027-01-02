# Quick start

[ConCor-1](#concor-1) · [ConCor-2](#concor-2) · [GAM](#gam) · [ViCaS walkthrough](#train-and-evaluate-on-vicas)

Run inference on the [bear photo](../examples/bear.jpg) or [handstand video](../examples/handstand.mp4)
included here. Each training example uses labeled data and stops after two optimizer steps on one GPU.

## Install

Use Python 3.11 with PyTorch 2.8 or newer and a matching CUDA build of torchvision.
From the repository root, install the [shared environment](ARCHITECTURE.md#development-setup).

```bash
pip install -e ".[train,gam]"
```

Add `--print-config` to `predict`, `train` or `evaluate` to see the settings before loading weights or data.
Use a fresh output directory for each training run.

## ConCor-1

**Inference** · Find the bear in the image. ConCor downloads its weights on first use.
For local weights, pass the model directory with `--checkpoint`.

```bash
vlm-grounding predict --model concor1 \
  --image examples/bear.jpg \
  --text "A brown bear in the grass." \
  --output-dir outputs/bear
```

Open `outputs/bear/000_bear.png` for the masks and `correspondences.json` in the same folder for phrases and scores.

**Training** · Set the image and annotation paths in [paths.yaml](../configs/data/paths.yaml).
Use the [ConCor-1 mixture](../configs/data/mixtures/concor1.yaml) or [start with one dataset](DATA.md#train-on-one-dataset).

```bash
vlm-grounding train --model concor1 \
  model.attn_implementation=sdpa \
  optim.batch_size=1 optim.stop_step=2 \
  run.output_dir=outputs/train-concor1
```

The checkpoint is in `outputs/train-concor1/step2/`.

## ConCor-2

**Inference** · Track the man across frames and locate the handstand with [ConCor-2-0.8B](https://huggingface.co/UWGZQ/ConCor-2-0.8B).

```bash
vlm-grounding predict --model concor2 \
  --video examples/handstand.mp4 \
  --text "A man does a handstand and falls into the water." \
  --output-dir outputs/handstand
```

Open `outputs/handstand/000_handstand.png` for the masks and action timeline. In `correspondences.json`,
`actions` gives the intervals and `frame_times` gives the sampled timestamps in seconds.
The [Python API](INFERENCE.md#result) also returns mask arrays.

**Training** · [Run two steps on ViCaS](#train-and-evaluate-on-vicas) or use the
[full training recipe](TRAINING.md) with the [image and video mixture](../configs/data/mixtures/concor2.yaml).

## GAM

Download the Qwen backbone once for both examples. If the Hub requests authentication for
[GAM weights](https://huggingface.co/ZhengyuHu/GAM_0.8B_high) or training data, run `hf auth login`.

```bash
hf download Qwen/Qwen3.5-0.8B \
  --local-dir weights/Qwen3.5-0.8B
```

**Inference** · Download the [epoch 3 checkpoint](GAM.md#prediction) and locate the handstand in the same clip.

```bash
hf download ZhengyuHu/GAM_0.8B_high \
  checkpoint_epoch3.pt \
  --local-dir checkpoints

vlm-grounding predict --model gam \
  --video examples/handstand.mp4 \
  --text "A man does a handstand and falls into the water." \
  --output-dir outputs/moment
```

In `outputs/moment/prediction.json`, `top1.segments` gives the best interval in seconds.
`actions` lists all selected intervals.

The [sample output](assets/handstand-results.png) shows the person mask on eight sampled frames and
the two action intervals from ConCor-2. The last row shows GAM's highest-ranked interval for the full
query. The models use different sampling grids, so their time boundaries can differ.

**Training** · [Prepare 128 training queries](GAM.md#small-training-set) first. The data check runs before
training. This example sets `--token-budget` explicitly because automatic selection starts at 40 GB of GPU memory.

```bash
vlm-grounding train --model gam check \
  --manifest quickstart &&
vlm-grounding train --model gam \
  --manifest quickstart \
  --gpus 1 --smoke-steps 2 \
  --token-budget 8192 \
  --name train-gam
```

With the default paths, the checkpoint is `outputs/train-gam/runs/checkpoint_smoke.pt`.
See [GAM training](GAM.md#training) for a full run.

## Train and evaluate on ViCaS

This single-GPU example uses ConCor-2 0.8B with SDPA. It checks the pipeline on four training rows
and two validation rows. Use the [full validation split](EVALUATION.md) for benchmark results.

### Prepare the clips

Install the `ffmpeg` executable and check that `ffmpeg -version` works. If you use NumPy 1.x,
`pip install pyarrow==19.0.1` matches the [tested environment](../tools/gam/requirements.txt). Download the ViCaS
annotations, then select six rows and fetch only their [videos](https://huggingface.co/datasets/kumuji/ViCaS)
from the mirror linked by [ViCaS](https://github.com/Ali2500/ViCaS#-dataset-download).

```bash
hf download UWGZQ/ConCor-2-Data --repo-type dataset \
  train/vicas.parquet validation/vicas.parquet --local-dir datasets/vicas/release

python - <<'PY'
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

root = Path("datasets/vicas")
clips = []
for split, count in [("train", 4), ("validation", 2)]:
    source = pq.ParquetFile(root / "release" / split / "vicas.parquet")
    rows = pa.Table.from_batches([next(source.iter_batches(batch_size=count))])
    target = root / "annotations" / split
    target.mkdir(parents=True, exist_ok=True)
    pq.write_table(rows, target / "vicas.parquet")
    clips.extend(f"videos*/{video_id}_*.mp4" for video_id in rows["video_id"].to_pylist())

snapshot_download("kumuji/ViCaS", repo_type="dataset", allow_patterns=clips, local_dir=root / "media")
PY
```

Extract the training frames and write the [data paths and mixture](DATA.md#train-on-one-dataset)
for this run. The original annotations stay in `datasets/vicas/release/`.

```bash
python tools/extract_frames.py --source vicas --splits train \
  --annotations datasets/vicas/annotations --videos datasets/vicas/media \
  --output datasets/vicas/frames

cat > datasets/vicas/paths.yaml <<'YAML'
annotations: datasets/vicas/annotations
media:
  vicas: datasets/vicas/frames
YAML

cat > datasets/vicas/mixture.yaml <<'YAML'
groups:
  clips:
    weight: 1.0
    datasets:
      vicas: 1.0
YAML
```

### Train for two steps

```bash
vlm-grounding train --model concor2 --variant 0.8b \
  data.paths=datasets/vicas/paths.yaml data.mixture=datasets/vicas/mixture.yaml \
  model.attn_implementation=sdpa data.packing=false data.num_workers=0 \
  optim.stop_step=2 run.output_dir=outputs/train-concor2
```

### Evaluate the saved checkpoint

Extract the validation frames, then pass the new `step2` directory explicitly. Use the same
[`--variant`](EVALUATION.md#thresholds) as in training.

```bash
python tools/extract_frames.py --source vicas --splits validation \
  --annotations datasets/vicas/annotations --videos datasets/vicas/media \
  --output datasets/vicas/frames

vlm-grounding evaluate --model concor2 --variant 0.8b \
  --checkpoint outputs/train-concor2/step2 --datasets vicas \
  data.paths=datasets/vicas/paths.yaml model.attn_implementation=sdpa data.num_workers=0 \
  --output-dir outputs/eval-concor2-step2
```

Open `outputs/eval-concor2-step2/summary.md` for the object and action scores. Each group also saves
its checkpoint path and thresholds in `video/vicas/metrics.json` or `action/vicas/metrics.json`.

[All configurations](../configs/README.md) · [Project overview](../README.md)
