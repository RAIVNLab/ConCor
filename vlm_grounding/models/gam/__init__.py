"""Online Ground Any Moment localization."""

from vlm_grounding.engine.registry import Capability, Command, ModelPlugin

from .predict import PredictSettings, add_predict_options, run_prediction
from .recipe import add_options
from .settings import GAMEvalSettings, GAMTrainSettings


class MomentPlugin(ModelPlugin):
    def legacy_recipe(self, tree, path):
        if "pretrained_path" in tree.get("model", {}) and {"training", "evaluation"} <= tree.keys():
            return {"model": {"name": self.name, "config": str(path.resolve())}}
        return None

    def overrides(self, args, assignments, operation):
        if operation == "predict" and hasattr(args, "paths"):
            import json

            from vlm_grounding.data.gam.manifest import load_paths

            weights = load_paths(args.paths, keys=("pretrained_model",))["pretrained_model"]
            assignments.append(f"model.pretrained_model={json.dumps(weights)}")
        if operation == "train" and "data.pack_max_tokens" not in args.overrides:
            packing = [item.partition("=")[2] for item in assignments if item.startswith("data.packing=")]
            if packing and packing[-1].lower() == "false":
                assignments.append("data.pack_max_tokens=null")

    def validate_launch(self, settings, operation):
        if operation == "predict":
            return
        from .launch import torchrun_size

        world = torchrun_size(settings.run)
        if world is not None:
            settings.run.gpus = world
            settings.run.validate()
        if operation == "evaluate" and settings.grounding.datasets is not None:
            from vlm_grounding.evaluation.gam import EVAL_SCOPES

            unknown = set(settings.grounding.datasets) - set(EVAL_SCOPES)
            if unknown:
                raise ValueError(f"Unknown GAM datasets: {sorted(unknown)}")


def _train(settings, args):
    from .launch import train

    return train(settings, args)


def _check_train_options(settings, args):
    """Keep the implicit training backend out of the legacy eval and train-eval modes."""
    args.eval_attention = settings.model.attn_implementation
    if args.eval_attention == "auto" and "model.attn_implementation" not in args.overrides:
        args.eval_attention = "sdpa"
    if args.mode == "eval":
        settings.model.attn_implementation = args.eval_attention


def _evaluate(settings, args):
    from .launch import evaluate

    return evaluate(settings, args)


def _eval_options(parser):
    parser.add_argument("--datasets", nargs="+", dest="grounding.datasets", help="benchmarks to evaluate")
    add_options(parser, train=False)


MOMENTS = (Capability("temporal", "video_query_moments"),)

plugin = MomentPlugin(
    name="gam",
    train=Command(
        GAMTrainSettings,
        _train,
        lambda parser: add_options(parser, train=True),
        capabilities=MOMENTS,
        check_options=_check_train_options,
    ),
    evaluate=Command(GAMEvalSettings, _evaluate, _eval_options, capabilities=MOMENTS),
    predict=Command(PredictSettings, run_prediction, add_predict_options, capabilities=MOMENTS),
)
