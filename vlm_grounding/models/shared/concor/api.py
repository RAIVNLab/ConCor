"""ConCor public inference classes and Hugging Face Auto class registration."""

from transformers import AutoConfig, AutoModel

from vlm_grounding.models.shared.hf.configuration_concor import ConCorConfig, model_preset
from vlm_grounding.models.shared.hf.modeling_concor import ConCorModel, ConCorOutput, PackedConCorOutput
from vlm_grounding.models.shared.hf.processing_concor import ConCorProcessor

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
