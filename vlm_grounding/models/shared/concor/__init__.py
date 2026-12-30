"""Training, evaluation and prediction adapters shared by ConCor-1 and ConCor-2."""


def inference_export(name: str):
    """Load the public Transformers API only when importing an inference class."""
    if name.startswith("_") and name not in ("__all__", "__version__"):
        raise AttributeError(name)
    from . import api

    if name not in ("__all__", "__version__") and name not in api.__all__:
        raise AttributeError(name)
    return getattr(api, name)
