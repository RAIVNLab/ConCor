"""ConCor-1 and ConCor-2 implement the same three commands with different presets."""

from vlm_grounding.engine.registry import Capability, Command, ModelPlugin

from .predict import PredictSettings, add_predict_options, predict
from .settings import EvalSettings, TrainSettings

IMAGE_MASK = Capability("spatial", "image_phrase_mask")


def train(settings, args):
    from vlm_grounding.engine.distributed import distributed_session
    from vlm_grounding.engine.trainer import Trainer

    from .train import ConCorTask

    with distributed_session() as context:
        return Trainer(ConCorTask(settings, context).setup()).train()


def evaluate(settings, args):
    from vlm_grounding.engine.distributed import distributed_session
    from vlm_grounding.evaluation.runner import Evaluation

    from .evaluate import ConCorEvaluation

    with distributed_session() as context:
        task = ConCorEvaluation(settings, context).task()
        return Evaluation(context, task).run()


def add_eval_options(parser):
    parser.add_argument("--datasets", nargs="+", help="evaluate only these benchmarks")


def check_eval_options(settings: EvalSettings, args) -> None:
    """Resolve the subset once for both the preview and the joint evaluation."""
    selected = set(getattr(args, "datasets", ()))
    enabled = set()
    for group in ("image", "video", "action"):
        benchmarks = getattr(settings, group)
        names = benchmarks.datasets
        if not isinstance(names, list) or not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError(f"{group}.datasets must be a list of benchmark names, use [] to disable the group")
        enabled.update(names)
        if selected:
            benchmarks.datasets = [name for name in names if name in selected]
    missing = selected - enabled
    if missing:
        raise ValueError(
            f"{settings.model.name}: {sorted(missing)} are absent from this recipe, choose from {sorted(enabled)}"
        )


def build_plugin(name: str, *, capabilities: tuple[Capability, ...], checkpoint_variant=None, **kwargs) -> ModelPlugin:
    return ModelPlugin(
        name=name,
        train=Command(TrainSettings, train, capabilities=capabilities),
        evaluate=Command(
            EvalSettings,
            evaluate,
            add_eval_options,
            capabilities=capabilities,
            check_options=check_eval_options,
            checkpoint_variant=checkpoint_variant,
        ),
        predict=Command(PredictSettings, predict, add_predict_options, capabilities=capabilities),
        **kwargs,
    )
