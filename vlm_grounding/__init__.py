"""VLM Grounding. Importing a library module does not initialize the model catalog."""

__all__ = [
    "EVAL_CONFIGS",
    "PREDICT_CONFIGS",
    "TRAIN_CONFIGS",
    "load_eval_settings",
    "load_predict_settings",
    "load_train_settings",
    "main",
    "parse_recipe",
    "registry",
    "run",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    from . import catalog

    return getattr(catalog, name)
