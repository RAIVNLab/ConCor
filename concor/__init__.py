"""ConCor: vision-language grounding as bidirectional concept correspondence.

    from concor import ConCorModel, ConCorProcessor

    model = ConCorModel.from_pretrained("UWGZQ/ConCor-2-0.8B").to("cuda").eval()
    processor = ConCorProcessor.from_pretrained("UWGZQ/ConCor-2-0.8B")
    result = model.predict(processor, image=image, text="A brown bear sits in lush green grass.")

The model, its configuration and its processor live in three files that are also stored with
every checkpoint, so that a checkpoint loads through `transformers` alone
(`AutoModel` / `AutoProcessor` with `trust_remote_code=True`):

    configuration_concor   `ConCorConfig`, the ConCor-1 / ConCor-2 presets
    modeling_concor        `ConCorModel`: backbone, prediction heads, forward pass, `predict`
    processing_concor      `ConCorProcessor`: model inputs, decoding of correspondences

The rest of the package is what training and evaluation add: `concor.data` (datasets, labels,
training stream), `concor.losses` (training objective), `concor.engine` (training and
evaluation loops) and `concor.evaluation` (ground truth and metrics).
"""

from transformers import AutoConfig, AutoModel

from concor.configuration_concor import ConCorConfig, model_preset
from concor.modeling_concor import ConCorModel, ConCorOutput, PackedConCorOutput
from concor.processing_concor import ConCorProcessor

# With the package imported, the Auto classes resolve a ConCor checkpoint to the classes of
# the package instead of the copy of the code that the checkpoint stores.
AutoConfig.register(ConCorConfig.model_type, ConCorConfig, exist_ok=True)
AutoModel.register(ConCorConfig, ConCorModel, exist_ok=True)

__all__ = [
    "ConCorConfig",
    "ConCorModel",
    "ConCorOutput",
    "ConCorProcessor",
    "PackedConCorOutput",
    "model_preset",
]

__version__ = "2.0.0"
