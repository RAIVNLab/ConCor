"""Public recipe loading, command-line precedence and GAM worker compatibility."""

from pathlib import Path

import pytest
import yaml

from vlm_grounding import EVAL_CONFIGS, TRAIN_CONFIGS, load_eval_settings, load_train_settings, parse_recipe
from vlm_grounding.engine.settings import to_dict
from vlm_grounding.models.gam.recipe import eval_datasets, paths_file, run_folder, save_recipe, worker_config
from vlm_grounding.models.gam.settings import GAMEvalSettings, GAMTrainSettings
from vlm_grounding.models.gam.vtg.config import online_defaults

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / TRAIN_CONFIGS["gam"]
EVAL = ROOT / EVAL_CONFIGS["gam"]


def test_gam_shares_the_concor_loaders_and_keeps_the_worker_contract():
    from vlm_grounding.models.gam.vtg.config import omit_execution_defaults

    train, evaluation = load_train_settings(TRAIN), load_eval_settings(EVAL)
    assert isinstance(train, GAMTrainSettings)
    assert isinstance(evaluation, GAMEvalSettings)
    assert train.model.name == evaluation.model.name == "gam"
    assert not train.data.packing
    assert train.loss.frame_bce_backend == "gam"
    assert train.model.attn_implementation == GAMTrainSettings().model.attn_implementation == "auto"
    assert evaluation.model.attn_implementation == GAMEvalSettings().model.attn_implementation == "sdpa"
    assert train.optim.epochs == 3
    assert evaluation.model.checkpoint == "checkpoints/checkpoint_epoch3.pt"
    assert evaluation.grounding.datasets is None
    for recipe in (train, evaluation):
        assert recipe.model.config is None
        worker = omit_execution_defaults(worker_config(recipe))
        assert worker == online_defaults().to_dict()
        assert worker["model"]["num_slots"] == 32
        assert worker["model"]["spatial_pooler_position"] == "post_backbone"
        assert worker["loss"]["boundary_loss_type"] == "one_hot_bce"
        assert worker["training"]["batch_size"] == 16


def test_train_auto_default_does_not_change_evaluation():
    args, recipe = parse_recipe("train", "", ["--model", "gam", "train-eval"])
    assert (recipe.model.attn_implementation, args.eval_attention) == ("auto", "sdpa")
    _, recipe = parse_recipe("train", "", ["--model", "gam", "eval"])
    assert recipe.model.attn_implementation == "sdpa"
    for value in ("auto", "sdpa", "fa2", "fa3"):
        args, recipe = parse_recipe("train", "", ["--model", "gam", "train-eval", "--attention", value])
        assert recipe.model.attn_implementation == args.eval_attention == value


def test_saved_recipe_uses_the_same_checkpoint_contract(tmp_path):
    from vlm_grounding.models.gam.resume_contract import training_contract

    annotation = tmp_path / "train.jsonl"
    annotation.write_text("fixture")
    current = worker_config(load_train_settings(TRAIN))
    saved = load_train_settings(TRAIN, ["model.config=configs/gam/model.yaml", "data.paths=configs/paths.yaml"])
    assert paths_file(saved.data) == ROOT / "configs/paths.yaml"
    old = worker_config(saved)
    # JSON serialization distinguishes 1 from 1.0 in the original resume digest.
    old["loss"]["lambda_presence"] = 1
    assert training_contract(old, annotation, "order", 8, 480)["sha256"] == training_contract(
        current, annotation, "order", 8, 480
    )["sha256"]


def test_config_only_launch_and_snapshot_roundtrip(tmp_path):
    values = yaml.safe_load(TRAIN.read_text())
    values["model"].update(attn_implementation="fa3", spatial_pooler_num_queries=8)
    values["run"].update(gpus=2, name="yaml_only", seed=92, save_interval=48, checkpoint_seconds=150)
    values["optim"].update(epochs=4, head_lr=0.0003, weight_decay=0.03)
    values["data"].update(packing=True, pack_max_tokens=8192, token_budget=32768)
    values["loss"]["frame_bce_backend"] = "concor2"
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump(values))
    args, recipe = parse_recipe("train", "", ["--model", "gam", "--config", str(path)])
    assert args.mode == "train" and not args.overrides
    assert recipe.run.gpus == 2 and recipe.model.attn_implementation == "fa3"
    assert run_folder(recipe, {"output_root": tmp_path}) == tmp_path / "yaml_only"
    worker = worker_config(recipe)
    assert worker["model"]["spatial_pooler_num_queries"] == 8
    assert "name" not in worker["model"]
    assert worker["loss"]["frame_bce_backend"] == "concor2"
    assert (
        worker["training"].items()
        >= dict(
            epochs=4,
            seed=92,
            head_lr=0.0003,
            weight_decay=0.03,
            checkpoint_every=48,
            checkpoint_max_seconds=150,
            packing=True,
            packing_row_tokens=8192,
        ).items()
    )
    (tmp_path / "config").mkdir()
    save_recipe(recipe, tmp_path, "train")
    assert load_train_settings(tmp_path / "config/train_recipe.yaml") == recipe


def test_named_flags_take_precedence_and_can_disable_packing():
    args, recipe = parse_recipe(
        "train",
        "",
        [
            "--model",
            "gam",
            "train",
            "--epochs",
            "2",
            "optim.epochs=5",
            "--gpus",
            "1",
            "--no-packing",
            "data.packing=true",
            "run.name=unchanged",
            "--name",
            "001",
            "run.auto_resume=true",
            "--attention",
            "fa3",
            "model.attn_implementation=sdpa",
            "loss.frame_bce_backend=concor2",
        ],
    )
    assert args.mode == "train"
    assert recipe.optim.epochs == 2
    assert recipe.run.gpus == 1 and recipe.run.name == "001" and recipe.run.auto_resume
    assert recipe.data.packing is False and recipe.model.attn_implementation == "fa3"
    assert worker_config(recipe)["loss"]["frame_bce_backend"] == "concor2"


def test_eval_datasets_and_extras_do_not_swallow_overrides(tmp_path):
    args, recipe = parse_recipe(
        "evaluate",
        "",
        [
            "--model",
            "gam",
            "--checkpoint",
            "final.pt",
            "--datasets",
            "st_evidence_gen",
            "soccer",
            "run.gpus=2",
            "data.token_budget=51200",
            "--output_dir",
            str(tmp_path),
            "model.checkpoint=other.pt",
            "--extra",
            "--microbatch",
            "4",
            "other.key=leave_me_alone",
        ],
    )
    assert recipe.model.checkpoint == "final.pt"
    assert recipe.grounding.datasets == ["st_evidence_gen", "soccer"]
    assert recipe.data.token_budget == 51200 and recipe.run.gpus == 2
    assert run_folder(recipe, {}) == tmp_path
    assert args.extra == ["--microbatch", "4", "other.key=leave_me_alone"]


def test_raw_gam_config_still_works(tmp_path):
    legacy = online_defaults().to_dict()
    legacy["training"].update(epochs=5, packing=True, packing_row_tokens=4096)
    legacy["loss"]["frame_bce_backend"] = "concor2"
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(legacy))
    _, recipe = parse_recipe("train", "", ["--model", "gam", "--config", str(path), "--name", "old"])
    assert worker_config(recipe) == legacy
    _, recipe = parse_recipe("train", "", ["--model", "gam", "--config", str(path), "--no-packing"])
    worker = worker_config(recipe)
    assert worker["training"]["packing"] is False and "packing_row_tokens" not in worker["training"]
    assert worker_config(load_eval_settings(path)) == legacy


def test_custom_template_and_paths_from_other_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    original = yaml.safe_dump(online_defaults().to_dict())
    Path("my_model.yaml").write_text(original)
    legacy = load_train_settings("my_model.yaml", ["data.paths=local.yaml"])
    assert worker_config(legacy) == yaml.safe_load(original)
    assert paths_file(legacy.data) == tmp_path / "local.yaml"
    assert paths_file(load_eval_settings(EVAL).data) == ROOT / "configs/data/gam.yaml"


def test_native_defaults_and_family_overrides_still_work(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("# inherit defaults\n")
    assert load_eval_settings(path).model.name == "concor2"
    assert load_train_settings(path, ["model.name=concor1"]).model.name == "concor1"
    with pytest.raises(ValueError, match="model.name"):
        load_train_settings(path, ["model.name=gam"])


def test_manifest_selection_for_check_eval_and_train_eval(tmp_path):
    (tmp_path / "train.objects.jsonl").touch()
    assert eval_datasets(tmp_path, None, scoring=False, allow_empty=True) == []
    with pytest.raises(ValueError, match="evaluation sets"):
        eval_datasets(tmp_path, None)
    for name in ("st_evidence_gen", "soccer"):
        (tmp_path / (name + ".objects.jsonl")).touch()
    assert eval_datasets(tmp_path, None) == ["soccer", "st_evidence_gen"]
    assert eval_datasets(tmp_path, ["st_evidence_gen"]) == ["st_evidence_gen"]
    with pytest.raises(ValueError, match="only once"):
        eval_datasets(tmp_path, ["soccer", "soccer"])
    with pytest.raises(ValueError, match="Missing"):
        eval_datasets(tmp_path, ["activitynet"])
    (tmp_path / "custom.objects.jsonl").touch()
    with pytest.raises(ValueError, match="Unsupported GAM scoring datasets"):
        eval_datasets(tmp_path, None)


def test_attention_alias_and_shared_gam_paths(tmp_path, monkeypatch):
    from vlm_grounding.data.gam.manifest import GAM_PATHS, load_paths

    monkeypatch.chdir(tmp_path)
    for recipe, load in [(TRAIN, load_train_settings), (EVAL, load_eval_settings)]:
        settings = load(recipe, ["model.attn_implementation=flash_attention_3"])
        assert settings.model.attn_implementation == "fa3"
        assert paths_file(settings.data) == GAM_PATHS
        assert load_paths(GAM_PATHS) == {
            "data_root": str(ROOT / "datasets/gam"),
            "output_root": str(ROOT / "outputs"),
            "pretrained_model": str(ROOT / "weights/Qwen3.5-0.8B"),
        }


def test_torchrun_checks_offload_before_data_access(monkeypatch, capsys):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    with pytest.raises(SystemExit) as result:
        parse_recipe("train", "", ["--model", "gam", "run.offload_optimizer=true", "--print-config"])
    assert result.value.code == 2
    assert "single GPU" in capsys.readouterr().err


def test_resume_inherits_saved_fields_or_rejects_explicit_drift(tmp_path):
    path = tmp_path / "train.yaml"
    old = worker_config(load_train_settings(TRAIN, ["optim.epochs=6", "data.packing=true"]))
    path.write_text(yaml.safe_dump(old))
    default = load_train_settings(TRAIN)
    assert worker_config(default, saved=path, overrides=set()) == old
    for key in ("optim.epochs", "data.packing"):
        with pytest.raises(ValueError, match=key):
            worker_config(default, saved=path, overrides={key})
    with pytest.raises(ValueError, match="optim.epochs"):
        worker_config(default, saved=path)
    assert yaml.safe_load(path.read_text()) == old


@pytest.mark.parametrize(
    "change",
    [
        "data.pakcing=true",
        "optim.epochs=1.5",
        "optim.epochs=true",
        "optim.head_lr=-1",
        "run.gpus=3",
        "run.name=../bad",
        "run.seed=oops",
        "data.packing='false'",
        "loss.frame_bce_backend=invalid",
        "data.pack_max_tokens=4000",
        "model.name=concor1",
        "model.attn_implementation=missing",
        "run=[]",
    ],
)
def test_reject_bad_train_setting(change):
    with pytest.raises(ValueError):
        load_train_settings(TRAIN, [change])


@pytest.mark.parametrize(
    "change",
    [
        "grounding.datasets=st_evidence_gen",
        "grounding.datasets=[soccer,soccer]",
        "grounding.datasets=[]",
        "model.checkpoint=null",
        "run.smoke_limit=0",
        "data.prefetch_batches=0",
        "data.token_budget=null",
    ],
)
def test_reject_bad_eval_setting(change):
    with pytest.raises(ValueError):
        load_eval_settings(EVAL, [change])


def test_wrong_stage_and_duplicate_keys(tmp_path):
    with pytest.raises(ValueError, match="unknown key"):
        load_train_settings(EVAL)
    with pytest.raises(ValueError, match="unknown key"):
        load_eval_settings(TRAIN)
    p = tmp_path / "bad.yaml"
    p.write_text("model:\n  name: gam\nrun:\n  gpus: 2\n  gpus: 8\n")
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        load_train_settings(p)


@pytest.mark.parametrize(
    "recipes,model",
    [
        ("train", "gam"),
        ("evaluate", "gam"),
        ("train", "concor2"),
        ("evaluate", "concor1"),
    ],
)
def test_print_config_is_read_only_without_data_or_cuda(recipes, model, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as result:
        parse_recipe(recipes, "", ["--model", model, "--print-config"])
    assert result.value.code == 0
    settings = yaml.safe_load(capsys.readouterr().out)
    assert settings["model"]["name"] == model
    assert not list(tmp_path.iterdir())


def test_model_mismatch_and_native_eval_overrides(capsys):
    with pytest.raises(SystemExit) as result:
        parse_recipe("train", "", ["--model", "gam", "--config", str(ROOT / TRAIN_CONFIGS["concor1"])])
    assert result.value.code == 2
    assert "does not match" in capsys.readouterr().err
    args, settings = parse_recipe(
        "evaluate",
        "",
        [
            "--model",
            "concor2",
            "--datasets",
            "vicas",
            "action.score_threshold=0.1",
            "--checkpoint",
            "mine",
            "--output_dir",
            "outputs/test",
        ],
    )
    assert args.datasets == ["vicas"]
    assert settings.model.checkpoint == "mine" and settings.output_dir == "outputs/test"
    assert to_dict(settings)["action"]["score_threshold"] == 0.1


def test_wheel_paths_keep_data_outside_the_package(tmp_path, monkeypatch):
    from vlm_grounding.data.gam import manifest

    install = tmp_path / "site-packages"
    template = install / manifest.DEFAULT_PATHS
    template.parent.mkdir(parents=True)
    template.write_bytes(manifest.GAM_PATHS.read_bytes())
    monkeypatch.setattr(manifest, "ROOT", install)
    monkeypatch.setattr(manifest, "GAM_PATHS", template)
    monkeypatch.chdir(tmp_path)
    defaults = manifest.load_paths(template)
    assert defaults["output_root"] == str(tmp_path / "outputs")
    assert defaults["data_root"] == str(tmp_path / "datasets/gam")
    local = tmp_path / "configs/local.yaml"
    local.parent.mkdir()
    local.write_text("data_root: media\n")
    assert manifest.load_paths(local, keys=("data_root",))["data_root"] == str(local.parent / "media")
