"""The YAML files shipped in `configs/` load, and their dataset names exist."""

from pathlib import Path

import pytest

from concor.configuration_concor import ConCorConfig, model_preset
from concor.data.datasets import parse_dataset_name
from concor.data.mixture import load_mixture, mixture_dataset_names, sampling_probabilities
from concor.engine.settings import load_eval_settings, load_train_settings

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
TRAIN_FILES = sorted(CONFIGS.glob("concor*/train*.yaml"))
EVAL_FILES = sorted(CONFIGS.glob("concor*/eval*.yaml"))
MIXTURE_FILES = sorted((CONFIGS / "data" / "mixtures").glob("*.yaml"))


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


def test_overrides_and_unknown_keys():
    path = str(CONFIGS / "concor2" / "train_0.8b.yaml")
    settings = load_train_settings(path, ["optim.max_steps=7", "data.packing=false"])
    assert settings.optim.max_steps == 7 and settings.data.packing is False
    with pytest.raises(ValueError):
        load_train_settings(path, ["optim.max_step=7"])


@pytest.mark.parametrize("size", ["0.8b", "2b", "4b"])
def test_concor2_schedule_and_stopping_step(size):
    """The released ConCor-2 checkpoints are step 40,000 of a 50,000-step learning-rate schedule."""
    path = str(CONFIGS / "concor2" / f"train_{size}.yaml")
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
