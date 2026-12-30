# Checkpoints and configurations

Each YAML file is a complete configuration for one command. Pick the row that matches your checkpoint.
Run commands from the repository root.

| Checkpoint | Predict | Train | Evaluate |
| --- | --- | --- | --- |
| [ConCor-1](https://huggingface.co/UWGZQ/ConCor-1) | [predict.yaml](concor1/predict.yaml) | [train.yaml](concor1/train.yaml) | [eval.yaml](concor1/eval.yaml) |
| [ConCor-2 · 0.8B](https://huggingface.co/UWGZQ/ConCor-2-0.8B) | [predict_0.8b.yaml](concor2/predict_0.8b.yaml) | [train_0.8b.yaml](concor2/train_0.8b.yaml) | [eval_0.8b.yaml](concor2/eval_0.8b.yaml) |
| [ConCor-2 · 2B](https://huggingface.co/UWGZQ/ConCor-2-2B) | [predict_2b.yaml](concor2/predict_2b.yaml) | [train_2b.yaml](concor2/train_2b.yaml) | [eval_2b.yaml](concor2/eval_2b.yaml) |
| [ConCor-2 · 4B](https://huggingface.co/UWGZQ/ConCor-2-4B) | [predict_4b.yaml](concor2/predict_4b.yaml) | [train_4b.yaml](concor2/train_4b.yaml) | [eval_4b.yaml](concor2/eval_4b.yaml) |
| [GAM-High · 0.8B](https://huggingface.co/ZhengyuHu/GAM_0.8B_high) | [predict.yaml](gam/predict.yaml) | [train.yaml](gam/train.yaml) | [eval.yaml](gam/eval.yaml) |

## Selecting a configuration

With Python and PyYAML, you can inspect the bundled files without downloading weights or preparing data.
After installation, `vlm-grounding` and `python -m vlm_grounding` accept the same arguments.

```bash
python -m vlm_grounding --list
python -m vlm_grounding evaluate --model concor2 --variant 2b --print-config
python -m vlm_grounding evaluate --config configs/concor2/eval_2b.yaml --print-config
```

The two evaluation commands print the same settings. ConCor-2 defaults to 0.8B. Evaluation
recognizes released checkpoint IDs and local checkpoint metadata. For other weights, pass
`--variant` to select the correct [thresholds](../docs/EVALUATION.md#thresholds).
For ConCor-1, `--model concor` is an alias for `--model concor1`.

## Finding a model by task

```bash
python -m vlm_grounding predict --list --task spatial
python -m vlm_grounding evaluate --list --task temporal
python -m vlm_grounding predict --list --task spatio-temporal --variant 2b
```

`--task` only filters `--list`. The last column identifies the output each command supports.

| Filter | Output | Models |
| --- | --- | --- |
| `spatial` | `image_phrase_mask` matches text spans to image masks | ConCor-1, ConCor-2 |
| `temporal` | `video_action_segments` locates individual action phrases in a caption | ConCor-2 |
| `temporal` | `video_query_moments` ranks intervals for the full query | GAM |
| `spatio-temporal` | `video_phrase_mask` follows the same object across sampled frames | ConCor-2 |

For the [handstand clip](../examples/handstand.mp4), ConCor-2 returns the person's masks and the
handstand intervals [separately](../docs/INFERENCE.md#result). It does not pair each action with a particular
person. GAM ranks intervals for a query such as “a man doing a handstand”.

## Local data and overrides

Prediction takes media and text directly. Training and evaluation also need annotations.
For [ConCor](../docs/DATA.md), copy [paths.yaml](data/paths.yaml) to `configs/data/paths.local.yaml`
and edit the copy. The [training mixtures](data/mixtures/) control sampling. For [GAM](../docs/GAM.md#data),
copy [gam.yaml](data/gam.yaml) to `configs/data/gam.local.yaml`. GAM resolves relative paths from that file.
Git ignores both local copies.

```bash
vlm-grounding evaluate --model concor2 --datasets vicas data.paths=configs/data/paths.local.yaml
vlm-grounding train --model gam check --paths configs/data/gam.local.yaml
```

The CLI applies `section.key=value` overrides after loading YAML. Explicit flags take precedence.
Add `--print-config` to inspect the resolved settings before launching a run.
