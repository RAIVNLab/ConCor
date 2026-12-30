# Model plugins

The [catalog](../vlm_grounding/catalog.py) registers a [`ModelPlugin`](../vlm_grounding/engine/registry.py)
for each model. A plugin can implement any subset of `predict`, `train` and `evaluate`. Each operation
has a `Command` with a settings dataclass and a function to run it.

## Code map

Start at [`catalog.py`](../vlm_grounding/catalog.py) to find a model. Follow the operation you want to change.
Both families use the same [training loop](../vlm_grounding/engine/trainer.py) and
[evaluation loop](../vlm_grounding/evaluation/runner.py).

| Responsibility | ConCor-1 and ConCor-2 | GAM |
| --- | --- | --- |
| Registration | [ConCor-1](../vlm_grounding/models/concor/__init__.py) and [ConCor-2](../vlm_grounding/models/concor2/__init__.py) → [shared factory](../vlm_grounding/models/shared/concor/plugin.py) | [Plugin](../vlm_grounding/models/gam/__init__.py) |
| Network | [ConCorModel](../vlm_grounding/models/shared/hf/modeling_concor.py) | [Qwen35MomentGrounder](../vlm_grounding/models/gam/vtg/model.py) |
| Training | [Training task](../vlm_grounding/models/shared/concor/train.py) | [Online training](../vlm_grounding/models/gam/train_online.py) |
| Evaluation | [Benchmarks](../vlm_grounding/models/shared/concor/evaluate.py) | [Online evaluation](../vlm_grounding/models/gam/evaluate_online.py) |
| Prediction | [Masks and actions](../vlm_grounding/models/shared/concor/predict.py) | [Ranked intervals](../vlm_grounding/models/gam/predict.py) |

## Adding a model

Suppose `predict_one(checkpoint, image, text)` returns a bounding box for a phrase in an image.
Create `vlm_grounding/models/my_model/`. Put the function in `inference.py` and the plugin below in
`__init__.py`. Import the inference code inside the handler so users can list configurations without
installing your model's runtime dependencies.

```python
from dataclasses import dataclass, field

from vlm_grounding.engine.registry import Capability, Command, ModelPlugin


@dataclass
class Model:
    name: str = "my_model"
    checkpoint: str = ""


@dataclass
class Request:
    model: Model = field(default_factory=Model)
    image: str = ""
    text: str = ""


def predict(request, args):
    from .inference import predict_one

    print(predict_one(request.model.checkpoint, request.image, request.text))


plugin = ModelPlugin(
    "my_model",
    predict=Command(Request, predict, capabilities=(Capability("spatial", "image_phrase_box"),)),
)
```

Set the defaults in `configs/my_model/predict.yaml`.

```yaml
model:
  name: my_model
  checkpoint: weights/my_model
image: examples/bear.jpg
text: "a brown bear"
```

In [`catalog.py`](../vlm_grounding/catalog.py), add `my_model` to the import from `vlm_grounding.models`
and pass `my_model.plugin` to `Registry` alongside `gam.plugin`. Check the declaration and settings,
then run the prediction with a different phrase.

```bash
python -m vlm_grounding predict --list --task spatial --model my_model
python -m vlm_grounding predict --model my_model --print-config
python -m vlm_grounding predict --model my_model text="the bear in the grass"
```

This plugin supports prediction only. It needs no dataset reader. The `text=...` override works directly
from the schema. To accept `--text`, register the option through `Command.add_options`.
The [registry tests](../tests/test_registry.py) also show a plugin that trains, evaluates and predicts.

## Capabilities

Each `Command` declares the outputs it supports. `Capability.family` groups related commands for
[task discovery](../configs/README.md#finding-a-model-by-task). `Capability.name` identifies the specific
input and output. For example, ConCor-2 locates individual action phrases (`video_action_segments`)
and GAM ranks intervals for a whole query (`video_query_moments`). Both appear under `temporal`
and each keeps its own decoder and metrics.

Declare a capability only on the commands that implement it. The registry derives the task names
from these declarations. Commands without capabilities still appear in an unfiltered `--list`.
For multiple checkpoint sizes, set `ModelPlugin.variants` and provide a YAML file per operation
and size, as in [ConCor-2](../configs/concor2/). The first variant is the default. A command can
specify `checkpoint_variant` to map a checkpoint ID or local metadata to a registered size.
The [ConCor-2 plugin](../vlm_grounding/models/concor2/__init__.py) uses this for evaluation thresholds.

## Command dispatch

1. [The CLI](../vlm_grounding/engine/cli.py) resolves `--model` or the YAML field `model.name`
   against the catalog. It rejects unsupported operations before loading weights.
2. [The settings loader](../vlm_grounding/engine/settings.py) applies dotted overrides and named flags
   to the selected YAML. A plugin can add flags with `Command.add_options` and check them against the
   resolved settings with `Command.check_options`. ConCor validates `--datasets` and filters each
   group here so the preview and the evaluator use the same selection.
3. After `validate_launch`, `--print-config` prints the resolved settings and exits. Otherwise the
   handler runs. Prediction calls the model directly. Training and evaluation construct the tasks below.

## Training

[ConCor](../vlm_grounding/models/shared/concor/train.py) and [GAM](../vlm_grounding/models/gam/train_online.py)
build a [`TrainingTask`](../vlm_grounding/engine/trainer.py) and call `Trainer(task).train()`.
The plugin owns the model, optimizer, data stream and checkpoint format. ConCor resumes from a
`stepN/` directory. GAM restores a `.pt` file and maintains its query order and logical batches.

For each update, `task.prepare(step)` returns a `Step` with the number of microbatches and a
`compute_loss(index)` function. The plugin can count valid targets across the entire logical batch
before scaling each loss. The trainer runs backward and synchronizes gradients on the final microbatch.

[`finish_update`](../vlm_grounding/engine/update.py) clips gradients and skips the optimizer step
if the norm is nonfinite. ConCor sets the learning rate before the step. GAM advances its scheduler
afterwards. The trainer processes the checkpoint and completion hooks in `StepEnd` before stopping.

## Evaluation

[`Evaluation(context, task).run()`](../vlm_grounding/evaluation/runner.py) assigns shards to ranks and
calls the model once per batch. The dataset adapter consumes predictions in `update`. Each rank calls
`save_rank`, then the main rank calls `merge_rank` for each rank and `compute` for the benchmark.

- [ConCor](../vlm_grounding/models/shared/concor/evaluate.py) scores video objects and action phrases
  from one forward pass when both groups use the same benchmark. See the [matching rules](EVALUATION.md#protocol).
- [GAM](../vlm_grounding/models/gam/evaluate_online.py) reconstructs the time grid and decodes query intervals.
  Its [paper scorer](../vlm_grounding/evaluation/gam/score_paper.py) checks the expected sample counts.
  Report new benchmarks separately until their annotation units, coverage and metrics are defined.

## Shared components

The [ConCor](../vlm_grounding/data/concor/) and [GAM](../vlm_grounding/data/gam/) readers handle different
annotation formats. Both can use [sequence packing](../vlm_grounding/data/packing.py) and the
[segmented Qwen backbone](../vlm_grounding/models/shared/hf/qwen.py). GAM can select the
[shared frame loss](../vlm_grounding/models/shared/temporal.py) with `loss.frame_bce_backend=concor2`.

The [ConCor checkpoint modules](../vlm_grounding/models/shared/hf/) live alongside `qwen.py` so
Transformers can copy the required code when saving a model. The [checkpoint tests](../tests/test_remote_code.py)
compare the exported model against the package implementation.

## Development setup

In a fresh Python 3.11 environment with PyTorch and torchvision installed, run the following from the
repository root. The joint environment uses Transformers 5.6.0. The [ConCor reference setup](CONCOR.md#installation)
pins 5.3.0 separately.

```bash
python -m pip install -e ".[train,gam,dev]"
python -m pytest -q
```
