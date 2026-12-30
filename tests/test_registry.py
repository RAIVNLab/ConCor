"""A fourth plugin exercises the public entry points without editing the production catalog."""

import ast
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

from vlm_grounding import main, registry
from vlm_grounding.engine import cli
from vlm_grounding.engine.registry import RECIPES, Capability, Command, ModelPlugin, Registry
from vlm_grounding.engine.trainer import Step, StepEnd, Trainer, TrainingTask
from vlm_grounding.evaluation.runner import Evaluation, EvaluationTask


@dataclass
class Model:
    name: str = "tiny"


@dataclass
class Recipe:
    model: Model = field(default_factory=Model)
    lr: float = 0.25


def test_fourth_model(tmp_path):
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1.0)
    batch = torch.ones(1, 1)

    def train(settings, args):
        def prepare(step):
            return Step(1, lambda i: model(batch).square().mean(), lambda result: StepEnd())

        task = TrainingTask(
            settings.model.name,
            model,
            torch.optim.SGD(model.parameters(), lr=settings.lr),
            None,
            10.0,
            0,
            1,
            prepare,
        )
        return Trainer(task).train()

    def evaluate(settings, args):
        predictions = []
        dataset = SimpleNamespace(
            name="one",
            units=None,
            batches=lambda unit: [batch],
            update=lambda inputs, outputs: predictions.append(outputs.item()),
            save_rank=lambda: None,
            merge_rank=lambda rank: None,
            compute=lambda: {"value": {"mean": sum(predictions) / len(predictions)}},
        )
        task = EvaluationTask(model, lambda x, device: {"input": x}, lambda only: [dataset], lambda _: None)
        context = SimpleNamespace(rank=0, world_size=1, device=batch.device, is_main=True, is_distributed=False)
        return Evaluation(context, task).run()

    def predict(settings, args):
        return model(batch).item()

    directory = tmp_path / "configs/tiny"
    directory.mkdir(parents=True)
    for filename in RECIPES.values():
        (directory / filename).write_text("model: {name: tiny}\nlr: 0.1\n")
    path = directory / "train.yaml"
    extra = ModelPlugin(
        name="tiny",
        aliases=("alias",),
        train=Command(Recipe, train),
        evaluate=Command(Recipe, evaluate),
        predict=Command(Recipe, predict),
    )
    catalog = Registry(*registry.plugins, extra, default="tiny", root=tmp_path)
    assert cli.run(catalog, "train", "", ["--config", str(path), "lr=0.25"]).step == 1
    report = cli.run(catalog, "evaluate", "", ["--model", "alias"])
    assert report["value"]["one"]["mean"] == 0.5
    assert cli.run(catalog, "predict", "", ["--model", "tiny"]) == 0.5
    with pytest.raises(ValueError, match="Duplicate"):
        Registry(extra, extra, default="tiny", root=tmp_path)


def _imports(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            yield node.module.removeprefix("vlm_grounding.")
            if node.module == "vlm_grounding.models":
                yield from ("models." + a.name for a in node.names)
        elif isinstance(node, ast.Import):
            yield from (a.name.removeprefix("vlm_grounding.") for a in node.names)


def test_shared_loops_do_not_import_plugins():
    root = registry.root / "vlm_grounding"
    for path in [*(root / "engine").glob("*.py"), root / "evaluation/runner.py"]:
        for name in _imports(path):
            assert name.split(".")[0] not in {"concor", "models", "data", "catalog", "tools"}, (path, name)
            assert not name.startswith("evaluation.") or name == "evaluation.runner", (path, name)


@pytest.mark.parametrize(
    "name,operation",
    [(name, op) for op in RECIPES for name in registry.configs(op)],
)
def test_recipe_selects_its_own_plugin(name, operation):
    path = registry.root / registry.get(name).config(operation)
    args, settings = cli.parse_recipe(registry, operation, "", ["--config", str(path)])
    assert args.model == settings.model.name == name


def test_predict_only_plugin_needs_no_training_or_eval_code(tmp_path, capsys):
    directory = tmp_path / "configs/tiny"
    directory.mkdir(parents=True)
    (directory / "predict.yaml").write_text("model: {name: tiny}\nlr: 0.2\n")
    tiny = ModelPlugin("tiny", predict=Command(Recipe, lambda settings, args: settings.lr))
    catalog = Registry(tiny, root=tmp_path, default="tiny")
    cli.list_models(catalog)
    assert capsys.readouterr().out.split() == ["tiny", "predict", "configs/tiny/predict.yaml"]
    assert cli.run(catalog, "predict", "", ["--model", "tiny"]) == 0.2
    for operation in ("train", "evaluate"):
        with pytest.raises(SystemExit) as exc:
            cli.run(catalog, operation, "", ["--model", "tiny"])
        assert exc.value.code == 2
        assert "does not support" in capsys.readouterr().err


def test_independent_model_packages():
    """Models can use their own modules or shared code, with no sibling plugin imports."""
    folder = registry.root / "vlm_grounding/models"
    for path in folder.glob("*/**/*.py"):
        owner = path.relative_to(folder).parts[0]
        for module in _imports(path):
            if module.startswith("models."):
                assert module.split(".")[1] in {owner, "shared"}, (path, module)


def test_list_is_read_only_even_with_a_model_selected(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as result:
        cli.run(registry, "train", "", ["--model", "gam", "--list"])
    assert result.value.code == 0
    assert capsys.readouterr().out.split() == ["gam", "train", "configs/gam/train.yaml"]
    assert not list(tmp_path.iterdir())


def test_catalog_lists_all_physical_recipes(capsys):
    cli.list_models(registry)
    lines = capsys.readouterr().out.splitlines()
    shown = {line.split()[2] for line in lines}
    assert len(lines) == len(shown) == sum(
        len(plugin.variants or (None,)) for plugin in registry.plugins for op in RECIPES if getattr(plugin, op)
    )
    assert all((registry.root / path).is_file() for path in shown)


def test_task_filter_preserves_distinct_semantics_and_size_recipes(capsys):
    with pytest.raises(SystemExit) as result:
        main(["evaluate", "--list", "--task", "temporal"])
    assert result.value.code == 0
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert {(row[2], row[-1]) for row in rows} >= {
        ("configs/concor2/eval_0.8b.yaml", "video_action_segments"),
        ("configs/concor2/eval_2b.yaml", "video_action_segments"),
        ("configs/concor2/eval_4b.yaml", "video_action_segments"),
        ("configs/gam/eval.yaml", "video_query_moments"),
    }
    main(["--list", "--task", "spatio-temporal"])
    models = {r.split()[0] for r in capsys.readouterr().out.splitlines()}
    assert "concor2" in models and models.isdisjoint({"concor1", "gam"})
    with pytest.raises(SystemExit) as result:
        main(["predict", "--list", "--task", "spatial", "--model", "concor"])
    assert result.value.code == 0
    assert capsys.readouterr().out.split() == [
        "concor1",
        "predict",
        "configs/concor1/predict.yaml",
        "image_phrase_mask",
    ]


def test_capabilities_belong_to_operations(capsys):
    command = Command(Recipe, lambda *_: pytest.fail("listing ran code"))
    predict = Command(
        Recipe, command.run, capabilities=(Capability("pointing", "image_point"), Capability("pointing", "video_point"))
    )
    tiny = ModelPlugin("tiny", train=command, predict=predict)
    catalog = Registry(tiny, default="tiny")
    assert catalog.task_families == ["pointing"]
    with pytest.raises(SystemExit) as result:
        cli.run(catalog, "predict", "", ["--list", "--task", "pointing"])
    assert result.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].endswith("configs/tiny/predict.yaml  image_point, video_point")
    with pytest.raises(ValueError, match="No matching recipe"):
        cli.list_models(catalog, "train", task="pointing")


def test_catalog_combines_task_model_and_size(capsys):
    filters = ["--list", "--task", "temporal", "--variant", "4b"]
    main(filters)
    rows = capsys.readouterr().out.splitlines()
    assert [row.split()[2] for row in rows] == [
        f"configs/concor2/{name}_4b.yaml" for name in ("train", "eval", "predict")
    ]
    with pytest.raises(SystemExit) as result:
        main(["evaluate", "--model", "concor2", *filters])
    assert result.value.code == 0
    assert capsys.readouterr().out.splitlines() == [rows[1]]


@pytest.mark.parametrize(
    "argv",
    [
        ["--task", "temporal", "predict", "--model", "gam"],
        ["train", "--model", "concor2", "--task", "temporal"],
        ["evaluate", "--list", "--model", "gam", "--task", "spatial"],
        ["--list", "--task", "unknown"],
        ["--list", "--model", "gam", "--variant", "4b"],
        ["--list", "--task", "temporal", "--variant", "unknown"],
        ["predict", "--list", "--task", "temporal", "--typo"],
    ],
)
def test_task_filter_never_selects_an_execution_mode(argv):
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2


def test_module_entrypoint_is_lightweight_and_uses_package_help():
    import subprocess
    import sys

    script = """
import runpy, sys
sys.argv = ['vlm_grounding', '--list', '--task', 'temporal']
runpy.run_module('vlm_grounding', run_name='__main__')
assert not {'torch', 'transformers'} & sys.modules.keys()
"""
    output = subprocess.check_output([sys.executable, "-c", script], cwd=registry.root, text=True)
    assert "configs/concor2/predict_4b.yaml" in output
    help_text = subprocess.check_output(
        [sys.executable, "-m", "vlm_grounding", "train", "--help"], cwd=registry.root, text=True
    )
    assert "vlm-grounding train" in help_text
