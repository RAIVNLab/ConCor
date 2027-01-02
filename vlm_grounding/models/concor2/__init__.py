"""ConCor-2. The recipe selects the backbone size and evaluation thresholds."""

import json
from pathlib import Path

from vlm_grounding.engine.registry import Capability
from vlm_grounding.models.shared.concor import inference_export
from vlm_grounding.models.shared.concor.plugin import IMAGE_MASK, build_plugin

__getattr__ = inference_export

# Local training checkpoints retain the Qwen text dimensions even when renamed.
_SIZES = {(1024, 24): "0.8b", (2048, 24): "2b", (2560, 32): "4b"}


def checkpoint_variant(checkpoint: str) -> str | None:
    """Recognize released IDs and local ConCor-2 metadata without loading weights."""
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError("model.checkpoint must be a directory or Hub ID")
    path = Path(checkpoint).expanduser() / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected a checkpoint configuration object")
    if checkpoint.lower() == "uwgzq/concor-1" or config.get("model_name") == "concor1":
        raise ValueError(f"{checkpoint} is a ConCor-1 checkpoint, use --model concor1")
    if config:
        try:
            text = config["backbone_config"]["text_config"]
            return _SIZES.get((text["hidden_size"], text["num_hidden_layers"]))
        except KeyError:
            return None
        except TypeError as exc:
            raise ValueError(f"{path}: invalid backbone_config.text_config") from exc
    released = {f"uwgzq/concor-2-{size}": size for size in _SIZES.values()}
    return released.get(checkpoint.lower())


plugin = build_plugin(
    "concor2",
    variants=tuple(_SIZES.values()),
    checkpoint_variant=checkpoint_variant,
    capabilities=(
        IMAGE_MASK,
        Capability("temporal", "video_action_segments"),
        Capability("spatio-temporal", "video_phrase_mask"),
    ),
)
