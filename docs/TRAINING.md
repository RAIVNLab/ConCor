# ConCor training

Choose a ConCor model with `--model` or point `--config` to its [training recipe](../configs/README.md).
ConCor-2 has a separate file for each backbone. Using `--model concor2` alone selects `train_0.8b.yaml`.
For query-based temporal grounding, see [GAM training](GAM.md#training).

```bash
# ConCor-2, Qwen3.5-0.8B, 8 GPUs
torchrun --nproc-per-node 8 --module vlm_grounding train --model concor2 --config configs/concor2/train_0.8b.yaml

# ConCor-1, 8 GPUs
torchrun --nproc-per-node 8 --module vlm_grounding train --model concor1 --config configs/concor1/train.yaml

# one GPU, a few steps, to check the setup
vlm-grounding train --model concor2 --config configs/concor2/train_0.8b.yaml optim.max_steps=20 run.output_dir=outputs/debug
```

Before the first run, download the annotations and the source media and fill in
[`configs/data/paths.yaml`](../configs/data/paths.yaml) ([DATA.md](DATA.md)).

## Recipes

| Recipe | Model | Schedule | Stops at | Samples per step | GPUs (80 GB) |
|---|---|---|---|---|---|
| [`configs/concor1/train.yaml`](../configs/concor1/train.yaml) | ConCor-1 | 100K steps | 100K | 96 image-text pairs (8 GPUs x 3 x 4 accumulation steps) | 8 |
| [`configs/concor2/train_0.8b.yaml`](../configs/concor2/train_0.8b.yaml) | ConCor-2-0.8B | 50K steps | 40K | 16 packed rows of 16,384 tokens (8 GPUs x 2) | 8 |
| [`configs/concor2/train_2b.yaml`](../configs/concor2/train_2b.yaml) | ConCor-2-2B | 50K steps | 40K | same | 8 |
| [`configs/concor2/train_4b.yaml`](../configs/concor2/train_4b.yaml) | ConCor-2-4B | 50K steps | 40K | same | 8 |

All ConCor recipes use AdamW (betas 0.9 / 0.95, no weight decay), a peak learning rate of 4e-4 for the heads and 5e-5 for the
backbone, 200 warmup steps, a cosine decay to 5 % of the peak, and gradient clipping at 1.0. The backbone runs in bfloat16
and the prediction heads in float32.

### Schedule length and stopping step

The learning-rate schedule and the end of training are two separate settings:

* `optim.max_steps` is the length of the learning-rate schedule: the cosine decay reaches its final value at this step.
* `optim.stop_step` is the step at which training stops. It does not change the schedule.

The released ConCor-2 checkpoints are the **step-40,000 checkpoints of a 50,000-step schedule**: the runs were scheduled
for 50,000 steps and stopped at 40,000. The recipes therefore set `max_steps: 50000` and `stop_step: 40000`, and the
learning rate at step 40,000 is still about 14 % of its peak instead of the 5 % of the end of the schedule. To train the
whole schedule, set `optim.stop_step=null`; `optim.max_steps=40000` would instead compress the cosine decay into 40,000
steps, which is a different run. Training never goes beyond `max_steps`, so a short test run only needs
`optim.max_steps=20`.

The ConCor-1 recipe trains its whole 100,000-step schedule. Unlike the ConCor-2 recipes, it trains the whole token
embedding table (`run.freeze_pretrained_embeddings: false`), as the released ConCor-1 checkpoint was trained; the
ConCor-2 recipes keep the pretrained rows frozen and train only the rows of the bridge tokens (`true`).

## Settings

A recipe has five sections. Every value can be overridden on the command line as `section.key=value`; unknown keys are
errors.

**`model`**

| Key | Meaning |
|---|---|
| `name` | `concor1` or `concor2`: the architecture preset |
| `backbone` | Qwen3.5 checkpoint (Hub id or local folder): `Qwen/Qwen3.5-0.8B`, `-2B`, `-4B` |
| `attn_implementation` | attention kernel of the backbone's full-attention layers: `flash_attention_2` (default), a FlashAttention-3 kernel from the Hub, or `sdpa` (see [Attention kernels](#attention-kernels)) |
| `pretrained_backbone` | `false` trains the backbone from random initialization |
| `architecture` | `ConCorConfig` fields that differ from the preset (see below) |

Architecture fields that the papers vary:

| Field | Values | Default (ConCor-1 / ConCor-2) |
|---|---|---|
| `bridge_grid_levels` | multi-scale grid of the object bridge tokens | 1-10 (385 tokens) / 1-6, 8, 15 (380 tokens) |
| `presence_head_type` | `presence`, `presence_iou`, `presence_alignment` | `presence` / `presence_alignment` |
| `action_temporal_levels`, `action_level_copies` | temporal layout of the action bridge tokens | none / 1-6, 8 with 3, 2, 1, 1, 1, 1, 1 copies (33 tokens) |
| `action_presence_head_type` | `presence`, `presence_alignment` | - / `presence_alignment` |
| `frame_pooling` | `mean`, `attention`, `mean_attention` | - / `mean` |
| `action_token_unit` | `action` (one token per action), `segment` (one per contiguous segment) | - / `action` |
| `fuse_vision_encoder_features` | add pre-merger ViT features in the mask decoder | `true` |
| `num_mask_upsample_blocks` | 2x upsampling blocks of the mask decoder | 2 (4-pixel mask cells) |
| `bidirectional_full_attention` | bidirectional mask on the backbone's full-attention layers | `true` |

**`data`**

| Key | Meaning |
|---|---|
| `paths` | YAML file with the annotation folder and the media folders |
| `mixture` | YAML file with the datasets and their sampling weights ([`configs/data/mixtures/`](../configs/data/mixtures)) |
| `packing` | pack several samples into one sequence of `pack_max_tokens` tokens (at most `pack_max_visual_tokens` visual tokens); `false` uses padded batches of `optim.batch_size` samples |
| `long_video_fps`, `long_video_min_duration` | clips longer than the duration are sampled at this rate instead of the model's 1 fps |
| `video_max_frames` | memory cap on the frames of a training clip (a random window is taken). Evaluation and inference never cap |
| `action_assignment` | `temporal_multiscale` (default) or `chronological` assignment of actions to action tokens |
| `num_workers`, `shared_tables` | loader workers per GPU; share the annotation tables between the processes of a node |

**`optim`**: `max_steps` (length of the learning-rate schedule), `stop_step` (where training stops; `null` = at
`max_steps`), `batch_size`, `grad_accum_steps`, `head_lr`, `presence_lr`, `backbone_lr`, `warmup_steps`,
`lr_final_ratio`, `max_grad_norm`, `fused_adamw`. A step is one optimizer update.

**`loss`**: the weights `text`, `mask_bce`, `mask_dice`, `presence`, `action_presence`, `action_text`, `action_temporal`,
and `normalization`. With `sample` (ConCor-2) every loss term is averaged over the samples of the optimizer step that carry
it, across all GPUs, so that images, videos and action-only clips can share a packed row. With `instance` (ConCor-1) the
terms are averaged over the instances of a micro-batch.

**`run`**

| Key | Meaning |
|---|---|
| `output_dir` | checkpoints are written to `output_dir/step<N>/` |
| `tune_vision_encoder` | train the vision encoder (default) or keep it frozen |
| `freeze_pretrained_embeddings` | train only the bridge-token rows of the token embedding table |
| `init_checkpoint` | folder of a ConCor checkpoint to start from: its weights are loaded, and parameters it does not have keep their fresh initialization |
| `activation_checkpointing` | `none`, `llm`, `vit`, `all`: recompute backbone blocks in the backward pass to save memory |
| `ddp_gradient_as_bucket_view` | store gradients once in multi-GPU training (saves memory for 2B / 4B) |
| `save_interval`, `save_latest_interval` | permanent checkpoints, and rolling checkpoints kept only for resuming |
| `wandb` | `enabled`, `project`, `entity`, `name`; the API key is read from `WANDB_API_KEY` or `wandb login` |

## Sequence packing

ConCor-2 packs several samples into one sequence of `data.pack_max_tokens` tokens: an image of 1 megapixel takes about
1,400 tokens and a 30-frame clip about 8,000, so padded batches of mixed samples would be mostly padding. Samples of one
row are kept apart by segment-restricted attention and per-sample positions, so a sample's features do not depend on its
neighbours. A packed row holds a varying number of samples, which is why packing goes with `loss.normalization: sample`.

ConCor-1 was trained on padded batches (`data.packing: false`), which is the default of its recipe. Packing can be
turned on for it as well:

```bash
torchrun --nproc-per-node 8 --module vlm_grounding train --model concor1 --config configs/concor1/train.yaml \
    data.packing=true loss.normalization=sample optim.grad_accum_steps=2
```

With packing, `optim.batch_size` is not used: one micro-batch is one row, and `optim.grad_accum_steps` rows per GPU form
one optimizer step.

## Checkpoints and resuming

A complete `step<N>/` folder contains model weights, configuration, tokenizer, processors, optimizer state
and one data-stream state per rank. New checkpoints bundle `configuration_concor.py`, `modeling_concor.py`,
`qwen.py` and `processing_concor.py`. Older ConCor releases include their own three-file implementation.
Load either format with `ConCorModel.from_pretrained` and `ConCorProcessor.from_pretrained`, pass the folder to
`vlm-grounding evaluate` or `vlm-grounding predict`, or use the [Transformers Auto API](INFERENCE.md#without-this-repository).
A training mixture without video data produces an image-only processor.

Starting `vlm-grounding train` again with the same `run.output_dir` resumes from the newest complete checkpoint and continues the
same data stream, provided the number of GPUs and loader workers is unchanged.

To fine-tune a released checkpoint, download it and start a new run from its weights with `run.init_checkpoint`:

```bash
hf download UWGZQ/ConCor-2-0.8B --local-dir checkpoints/ConCor-2-0.8B
vlm-grounding train --model concor2 --config configs/concor2/train_0.8b.yaml \
    run.init_checkpoint=checkpoints/ConCor-2-0.8B run.output_dir=outputs/finetune
```

## Attention kernels

`model.attn_implementation` selects the kernel of the backbone's full-attention layers:

| Value | Needs | Use |
|---|---|---|
| `flash_attention_2` | `flash-attn` | default for ConCor train and eval on supported hardware |
| `kernels-community/flash-attn3@e29f138fc363b396e5d2706c8a5f6fa7d36f41e0` | `pip install kernels` (the kernel is downloaded from the Hub), an H100-class GPU | FlashAttention-3 |
| `sdpa` | nothing | evaluation and inference without extra packages |

The released ConCor-2 checkpoints were trained on H100 GPUs with the FlashAttention-3 kernel above, and evaluated with
FlashAttention-2. The two are implementations of the same attention, and both separate the samples of a packed row
through their variable-length interface.

```bash
pip install kernels
torchrun --nproc-per-node 8 --module vlm_grounding train --model concor2 --config configs/concor2/train_0.8b.yaml \
    model.attn_implementation=kernels-community/flash-attn3@e29f138fc363b396e5d2706c8a5f6fa7d36f41e0
```

The same value works for `vlm-grounding evaluate` (`model.attn_implementation=...`) and for `from_pretrained(...,
attn_implementation=...)`.

## Memory

The 0.8B recipe fits 80 GB GPUs as is. The 2B and 4B recipes enable `activation_checkpointing: all`,
`ddp_gradient_as_bucket_view` and `fused_adamw`. To train on smaller GPUs, lower `data.pack_max_tokens` and
`data.pack_max_visual_tokens` (and raise `optim.grad_accum_steps` to keep the number of samples per step).
