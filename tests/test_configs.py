"""The YAML files shipped in `configs/` load, and their dataset names exist."""

import json
from pathlib import Path

import pytest
import yaml

from vlm_grounding import load_eval_settings, load_train_settings
from vlm_grounding.data.concor.datasets import parse_dataset_name
from vlm_grounding.data.concor.mixture import load_mixture, mixture_dataset_names, sampling_probabilities
from vlm_grounding.models.shared.hf.configuration_concor import ConCorConfig, model_preset

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
TRAIN_FILES = sorted(CONFIGS.glob("concor*/train*.yaml"))
EVAL_FILES = sorted(CONFIGS.glob("concor*/eval*.yaml"))
MIXTURE_FILES = sorted((CONFIGS / "data/mixtures").glob("*.yaml"))


@pytest.mark.parametrize("path", TRAIN_FILES, ids=lambda path: path.name)
def test_training_files(path):
    settings = load_train_settings(str(path))
    assert settings.model.name == path.parent.name
    arguments = model_preset(settings.model.name)
    arguments.update(settings.model.architecture)
    config = ConCorConfig(model_name=settings.model.name, **arguments)
    assert config.num_bridge_tokens > 0
    assert (CONFIGS.parent / settings.data.mixture).is_file()
    # Packed rows hold a varying number of samples and need the per-sample normalization.
    assert not settings.data.packing or settings.loss.normalization == "sample"


@pytest.mark.parametrize("path", EVAL_FILES, ids=lambda path: path.name)
def test_evaluation_files(path):
    settings = load_eval_settings(str(path))
    assert settings.model.name == path.parent.name
    for name in settings.image.datasets + settings.video.datasets + settings.action.datasets:
        parse_dataset_name(name)


@pytest.mark.parametrize("path", MIXTURE_FILES, ids=lambda path: path.name)
def test_mixture_files(path):
    groups = load_mixture(path)
    names = mixture_dataset_names(groups)
    assert names
    for name in names:
        parse_dataset_name(name)
    probabilities = sampling_probabilities(groups, [1000] * len(names))
    assert abs(sum(probability for probability in probabilities if probability is not None) - 1.0) < 1e-9


@pytest.mark.parametrize(
    ("model", "names"),
    [("concor1", ["vicas"]), ("concor2", ["activitynet"]), ("concor2", ["vicas", "misspelled"])],
)
def test_benchmark_subset_fails_before_loading_weights(model, names, capsys):
    from vlm_grounding import parse_recipe

    with pytest.raises(SystemExit) as exc:
        parse_recipe("evaluate", "", ["--model", model, "--print-config", "--datasets", *names])
    assert exc.value.code == 2
    assert "absent from this recipe" in capsys.readouterr().err


@pytest.mark.parametrize("override", ["video.datasets=null", "action.datasets=vicas", "image.datasets=[42]"])
def test_malformed_benchmark_group_has_a_config_error(override, capsys):
    from vlm_grounding import parse_recipe

    with pytest.raises(SystemExit) as exc:
        parse_recipe("evaluate", "", ["--model", "concor2", "--print-config", "--datasets", "vicas", override])
    assert exc.value.code == 2
    assert f"{override.split('=')[0]} must be a list" in capsys.readouterr().err


def test_benchmark_subset_uses_resolved_recipe_and_keeps_both_video_groups(capsys):
    from vlm_grounding import parse_recipe

    request = ["--model", "concor2", "--datasets", "vicas"]
    args, settings = parse_recipe("evaluate", "", request)
    assert args.datasets == ["vicas"]
    assert not settings.image.datasets
    assert settings.action.datasets == settings.video.datasets == ["vicas"]
    _, objects = parse_recipe("evaluate", "", [*request, "action.datasets=[]"])
    assert objects.action.datasets == [] and "vicas" in objects.video.datasets
    with pytest.raises(SystemExit) as exc:
        parse_recipe("evaluate", "", [*request, "action.datasets=[]", "video.datasets=[]"])
    assert exc.value.code == 2
    assert "absent from this recipe" in capsys.readouterr().err


@pytest.mark.parametrize("size,width,layers", [("0.8b", 1024, 24), ("2b", 2048, 24), ("4b", 2560, 32)])
def test_eval_checkpoint_selects_full_recipe_without_weights(tmp_path, size, width, layers):
    from vlm_grounding import parse_recipe

    text = {"hidden_size": width, "num_hidden_layers": layers}
    config = {"model_name": "concor2", "backbone_config": {"text_config": text}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    path = CONFIGS / "concor2" / f"eval_{size}.yaml"
    for checkpoint in (str(tmp_path), f"UWGZQ/ConCor-2-{size.upper()}"):
        override = f"model.checkpoint={checkpoint}"
        args, settings = parse_recipe("evaluate", "", ["--model", "concor2", override])
        assert Path(args.config) == path
        assert settings == load_eval_settings(path, [override])


def test_eval_preview_matches_execution_and_named_flags_win(capsys):
    from vlm_grounding import parse_recipe
    from vlm_grounding.engine.settings import to_dict

    request = [
        "--model",
        "concor2",
        "model.checkpoint=UWGZQ/ConCor-2-2B",
        "--checkpoint",
        "UWGZQ/ConCor-2-4B",
        "--datasets",
        "vicas",
        "action.text_threshold=0.3",
    ]
    with pytest.raises(SystemExit) as exc:
        parse_recipe("evaluate", "", [*request, "--print-config"])
    assert exc.value.code == 0
    preview = yaml.safe_load(capsys.readouterr().out)
    assert preview == to_dict(parse_recipe("evaluate", "", request)[1])
    assert set(preview["model"]) == {"name", "checkpoint", "attn_implementation"}
    assert preview["output_dir"] == "outputs/eval/concor2_4b"
    assert preview["image"]["datasets"] == []
    assert preview["video"]["datasets"] == preview["action"]["datasets"] == ["vicas"]
    assert preview["video"]["score_threshold"] == 0.15
    assert preview["action"]["temporal_threshold"] == 0.1
    assert preview["action"]["text_threshold"] == 0.3


@pytest.mark.parametrize("selection", [["--variant", "2b"], ["--config", "configs/concor2/eval_0.8b.yaml"]])
def test_wrong_eval_recipe_fails_before_loading_weights(selection, capsys):
    from vlm_grounding import parse_recipe

    with pytest.raises(SystemExit) as exc:
        parse_recipe("evaluate", "", ["--model", "concor2", *selection, "--checkpoint", "UWGZQ/ConCor-2-4B"])
    assert exc.value.code == 2
    assert "--variant 4b" in capsys.readouterr().err


def test_explicit_custom_eval_thresholds_are_preserved(tmp_path):
    from vlm_grounding import parse_recipe

    path = tmp_path / "custom.yaml"
    path.write_text("model: {name: concor2}\naction: {temporal_threshold: 0.42}\n")
    _, settings = parse_recipe("evaluate", "", ["--config", str(path), "--checkpoint", "UWGZQ/ConCor-2-4B"])
    assert settings.action.temporal_threshold == 0.42


def test_unrecognized_eval_checkpoint_discloses_default_and_allows_explicit_size(caplog):
    from vlm_grounding import parse_recipe

    request = ["--model", "concor2", "--checkpoint", "org/custom"]
    args, _ = parse_recipe("evaluate", "", request)
    assert "eval_0.8b.yaml" in args.config and "eval_0.8b.yaml" in caplog.text
    caplog.clear()
    _, settings = parse_recipe("evaluate", "", [*request, "--variant", "4b"])
    assert settings.action.temporal_threshold == 0.1 and not caplog.records


def test_eval_rejects_incompatible_local_checkpoint(tmp_path):
    path = tmp_path / "config.json"
    overrides = [f"model.checkpoint={tmp_path}"]
    for metadata, message in [
        ({"model_name": "concor1"}, "--model concor1"),
        ({"backbone_config": None}, "backbone_config"),
    ]:
        path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match=message):
            load_eval_settings(CONFIGS / "concor2/eval_2b.yaml", overrides)


def test_concor1_rejects_direct_and_batched_video_before_loading(tmp_path, capsys):
    from vlm_grounding import run

    with pytest.raises(SystemExit) as exc:
        run("predict", argv=["--model", "concor", "--video", "clip.mp4", "--text", "bear", "--print-config"])
    assert exc.value.code == 2
    assert "--model concor2" in capsys.readouterr().err
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"image": "bear.jpg", "text": "bear"}, {"video": "clip.mp4", "text": "man"}]))
    with pytest.raises(SystemExit, match="--model concor2"):
        run("predict", argv=["--model", "concor1", "--input-json", str(requests)])
    assert "Loading" not in capsys.readouterr().out


def test_overrides_and_unknown_keys():
    path = str(CONFIGS / "concor2" / "train_0.8b.yaml")
    settings = load_train_settings(path, ["optim.max_steps=7", "data.packing=false"])
    assert settings.optim.max_steps == 7 and settings.data.packing is False
    with pytest.raises(ValueError):
        load_train_settings(path, ["optim.max_step=7"])


@pytest.mark.parametrize("size", ["0.8b", "2b", "4b"])
def test_concor2_schedule_and_stopping_step(size):
    """The released ConCor-2 checkpoints are step 40,000 of a 50,000-step learning-rate schedule."""
    path = CONFIGS / f"concor2/train_{size}.yaml"
    optim = load_train_settings(path).optim
    assert (optim.max_steps, optim.stop_step, optim.last_step) == (50000, 40000, 40000)
    # Without a stopping step the whole schedule is trained; a shorter schedule ends the run earlier.
    assert load_train_settings(path, ["optim.stop_step=null"]).optim.last_step == 50000
    assert load_train_settings(path, ["optim.max_steps=20"]).optim.last_step == 20


def test_concor1_recipe():
    """The released ConCor-1 checkpoint: the whole schedule, padded batches, the whole embedding table trained."""
    settings = load_train_settings(str(CONFIGS / "concor1" / "train.yaml"))
    assert settings.optim.last_step == settings.optim.max_steps == 100000
    assert not settings.run.freeze_pretrained_embeddings and not settings.data.packing


def test_installed_config_paths_and_old_concor1_commands(tmp_path, monkeypatch):
    from vlm_grounding.data.concor.paths import load_data_paths

    monkeypatch.chdir(tmp_path)
    old = load_train_settings("configs/concor1/train.yaml")
    assert old == load_train_settings("configs/concor/train.yaml")
    assert load_eval_settings("configs/concor1/eval.yaml") == load_eval_settings("configs/concor/eval.yaml")
    assert load_mixture(old.data.mixture)
    assert "coco" in load_data_paths(old.data.paths).media
    local = tmp_path / "configs/concor1/train.yaml"
    local.parent.mkdir(parents=True)
    local.write_text("model: {name: concor1}\noptim: {max_steps: 7}\n")
    assert load_train_settings("configs/concor1/train.yaml").optim.max_steps == 7


@pytest.mark.parametrize(
    "size,video_score,temporal,text",
    [("0.8b", 0.2, 0.05, 0.2), ("2b", 0.15, 0.05, 0.35), ("4b", 0.15, 0.1, 0.1)],
)
def test_concor2_presets_and_old_paths(size, video_score, temporal, text):
    from vlm_grounding import load_predict_settings

    folder = CONFIGS / "concor2"
    train = load_train_settings(folder / "train.yaml", variant=size)
    evaluation = load_eval_settings(folder / "eval.yaml", variant=size)
    predict = load_predict_settings(folder / "predict.yaml", variant=size)
    assert train == load_train_settings(folder / f"train_{size}.yaml")
    assert predict == load_predict_settings(folder / f"predict_{size}.yaml")
    assert evaluation == load_eval_settings(folder / f"eval_{size}.yaml")
    assert train.model.backbone == f"Qwen/Qwen3.5-{size.upper()}"
    assert predict.model.checkpoint == evaluation.model.checkpoint == f"UWGZQ/ConCor-2-{size.upper()}"
    assert train.run.output_dir == f"outputs/concor2_{size}"
    assert evaluation.output_dir == f"outputs/eval/concor2_{size}"
    assert train.optim.fused_adamw == train.run.ddp_gradient_as_bucket_view == (size != "0.8b")
    assert train.run.activation_checkpointing == ("none" if size == "0.8b" else "all")
    assert evaluation.video.score_threshold == video_score
    assert evaluation.action.temporal_threshold == temporal
    assert evaluation.action.text_threshold == text


def test_variant_precedence_and_rejection(tmp_path):
    from vlm_grounding import parse_recipe

    _, settings = parse_recipe(
        "evaluate",
        "",
        [
            "--model",
            "concor2",
            "--variant",
            "4b",
            "action.text_threshold=0.25",
            "model.checkpoint=second",
            "--checkpoint",
            "first",
        ],
    )
    assert settings.model.checkpoint == "first"
    assert settings.action.text_threshold == 0.25 and settings.video.score_threshold == 0.15
    for recipe in ["concor2", "concor", "gam"]:
        with pytest.raises(ValueError, match="variant"):
            load_train_settings(CONFIGS / recipe / "train.yaml", variant="unknown")
    invalid = tmp_path / "variant.yaml"
    invalid.write_text("model: {name: concor2}\nvariant: v\nvariants: {v: {model.name: gam}}\n")
    with pytest.raises(ValueError, match="variant"):
        load_train_settings(invalid)


def test_legacy_data_paths_outside_checkout(tmp_path, monkeypatch):
    from vlm_grounding.data.concor.paths import load_data_paths
    from vlm_grounding.data.gam.manifest import load_paths

    monkeypatch.chdir(tmp_path)
    assert load_data_paths("configs/data/paths.yaml").media == load_data_paths("data/concor/paths.yaml").media
    for family in ("concor1", "concor2"):
        assert load_mixture(f"configs/data/mixtures/{family}.yaml") == load_mixture(
            f"data/concor/mixtures/{family}.yaml"
        )
    assert load_paths("configs/data/gam.yaml") == load_paths("data/gam/paths.yaml")


@pytest.mark.parametrize("model", ["concor", "concor2", "gam"])
def test_prediction_yaml_without_datasets(model, tmp_path, monkeypatch):
    from vlm_grounding import parse_recipe

    monkeypatch.chdir(tmp_path)
    media = "image" if model == "concor" else "video"
    path = tmp_path / "request.yaml"
    path.write_text(f"model: {{name: {model}, checkpoint: ckpt}}\ninput: {{{media}: example, text: original}}\n")
    _, settings = parse_recipe(
        "predict",
        "",
        [
            "--config",
            str(path),
            "input.text=override",
            "--text",
            "x=y",
            "--device",
            "cpu",
            "--output-dir",
            "result",
        ],
    )
    assert not hasattr(settings, "data")
    assert settings.input.text == "x=y" and getattr(settings.input, media) == "example"
    assert settings.model.checkpoint == "ckpt" and settings.model.device == "cpu"
    assert settings.output_dir == "result"
    assert list(tmp_path.iterdir()) == [path]


def test_gam_prediction_without_training_manifest(tmp_path, monkeypatch):
    from vlm_grounding import run
    from vlm_grounding.models.gam import predict

    monkeypatch.chdir(tmp_path)
    paths = tmp_path / "weights.yaml"
    paths.write_text("pretrained_model: local-weights\n")
    clip = tmp_path / "clip.mp4"
    clip.touch()
    request = {}

    def predict_one(video, text, checkpoint, pretrained, decoder, cap, device):
        request.update(text=text, weights=pretrained, cap=cap, video=video, checkpoint=checkpoint)
        return {"text": text}

    monkeypatch.setattr(predict, "predict", predict_one)
    run(
        "predict",
        argv=[
            "--config",
            "configs/gam/predict.yaml",
            "--video",
            str(clip),
            "--text",
            "jump",
            "--paths",
            str(paths),
            "--checkpoint",
            "run.pt",
            "--max-visual-tokens",
            "1024",
            "--output-dir",
            "result",
        ],
    )
    assert request == dict(
        text="jump", weights=str(tmp_path / "local-weights"), cap=1024, video=clip, checkpoint=Path("run.pt")
    )
    assert (tmp_path / "result/prediction.json").is_file()


def test_predictions_reject_bad_options_before_loading_weights():
    from vlm_grounding import load_predict_settings

    path = "configs/concor2/predict_0.8b.yaml"
    with pytest.raises(ValueError, match="threshold"):
        load_predict_settings(path, ["thresholds.mask_threshold=5"])
    with pytest.raises(ValueError, match="image"):
        load_predict_settings(path, ["input.image=a", "input.video=b"])
    with pytest.raises(ValueError, match="decoder"):
        load_predict_settings("configs/gam/predict.yaml", ["model.decoder=unknown"])


def test_prediction_overrides_and_variant_do_not_leak():
    from vlm_grounding import registry

    path = registry.recipe_path("configs/concor2/predict.yaml", "2b")
    tree = registry.read(path)
    first = registry.resolve("predict", tree, path, ["model.checkpoint=test"], variant="2b")
    second = registry.resolve("predict", tree, path)
    assert first.model.checkpoint == "test" and second.model.checkpoint == "UWGZQ/ConCor-2-2B"
    assert registry.load("predict", "configs/concor2/predict.yaml").model.checkpoint == "UWGZQ/ConCor-2-0.8B"


@pytest.mark.parametrize("operation,stem", [("train", "train"), ("evaluate", "eval"), ("predict", "predict")])
@pytest.mark.parametrize("size", ["0.8b", "2b", "4b"])
def test_concor2_files_and_shortcuts_select_the_same_settings(operation, stem, size, monkeypatch, tmp_path):
    from vlm_grounding import parse_recipe
    from vlm_grounding.engine.settings import read_yaml

    monkeypatch.chdir(tmp_path)
    path = CONFIGS / "concor2" / f"{stem}_{size}.yaml"
    raw = read_yaml(path)
    assert raw["model"]["name"] == "concor2"
    assert "variant" not in raw and "variants" not in raw
    explicit = parse_recipe(operation, "", ["--config", str(path)])[1]
    args, short = parse_recipe(operation, "", ["--model", "concor2", "--variant", size])
    assert Path(args.config) == path and explicit == short
    alias = f"configs/concor2/{stem}.yaml"
    args, legacy = parse_recipe(operation, "", ["--config", alias, "--variant", size])
    assert Path(args.config) == path and legacy == explicit
    assert parse_recipe(operation, "", ["--config", str(path), "--variant", size])[1] == explicit
    if size == "0.8b":
        assert parse_recipe(operation, "", ["--model", "concor2"])[1] == explicit
    with pytest.raises(SystemExit):
        parse_recipe(operation, "", ["--config", str(path), "--variant", "2b" if size == "4b" else "4b"])


def test_custom_inline_recipe_stays_local(tmp_path):
    from vlm_grounding import parse_recipe

    recipe = tmp_path / "custom.yaml"
    recipe.write_text("model: {name: concor2}\nvariant: small\nvariants: {small: {optim.max_steps: 7}}\n")
    assert parse_recipe("train", "", ["--config", str(recipe), "--variant", "small"])[1].optim.max_steps == 7
