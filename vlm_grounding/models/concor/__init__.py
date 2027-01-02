"""ConCor-1. Checkpoints store the original identifier concor1."""

from vlm_grounding.models.shared.concor import inference_export
from vlm_grounding.models.shared.concor.plugin import IMAGE_MASK, build_plugin

__getattr__ = inference_export

plugin = build_plugin("concor1", aliases=("concor",), capabilities=(IMAGE_MASK,))
