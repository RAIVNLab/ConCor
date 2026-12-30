"""The model, its configuration and its processor are stored with every checkpoint as remote code."""
# Modified for GAM's Transformers 5.6 environment and CPU tests on CUDA hosts.

import ast
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModel, dynamic_module_utils
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

from vlm_grounding.models.concor import ConCorConfig, ConCorModel

PACKAGE = Path(__file__).resolve().parent.parent / "vlm_grounding" / "models" / "shared" / "hf"
CORE_FILES = ("configuration_concor.py", "modeling_concor.py", "processing_concor.py", "qwen.py")
ALLOWED_PACKAGES = {"numpy", "torch", "PIL", "transformers"}


@pytest.fixture(autouse=True)
def cpu_tiny_model(monkeypatch):
    # These tiny inputs are on CPU. Transformers selects fused kernels based on
    # their availability at import time even if the model is constructed on CPU.
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    for name in ("FusedRMSNormGated", "causal_conv1d_fn", "chunk_gated_delta_rule"):
        monkeypatch.setattr(qwen, name, None)


def imported_modules(path):
    """Top-level names of the absolute imports and names of the relative imports, as transformers reads a file."""
    absolute, relative = set(), set()

    def visit(node):
        if isinstance(node, ast.Try):
            return  # optional dependencies are imported inside try blocks
        if isinstance(node, ast.Import):
            absolute.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            (relative if node.level else absolute).add(node.module if node.level else node.module.split(".")[0])
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(ast.parse(path.read_text()))
    return absolute, relative


@pytest.mark.parametrize("name", CORE_FILES)
def test_core_files_are_self_contained(name):
    absolute, relative = imported_modules(PACKAGE / name)
    third_party = {module for module in absolute if module not in sys.stdlib_module_names}
    assert third_party <= ALLOWED_PACKAGES
    # Only sibling files: transformers copies a remote-code file together with its direct relative imports.
    assert relative <= {Path(core).stem for core in CORE_FILES}


def tiny_model():
    backbone = Qwen3_5Config(
        text_config=dict(
            vocab_size=512,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
            max_position_embeddings=1024,
        ),
        vision_config=dict(
            depth=2, hidden_size=32, intermediate_size=64, num_heads=4, out_hidden_size=64, num_position_embeddings=64
        ),
        image_token_id=300,
        video_token_id=301,
        vision_start_token_id=302,
        vision_end_token_id=303,
    )
    config = ConCorConfig(
        backbone_config=backbone,
        model_name="concor2",
        bridge_grid_levels=(1, 2),
        bridge_token_id_start=400,
        action_temporal_levels=(1, 2),
        action_level_copies=(2, 1),
        presence_head_type="presence_alignment",
        correspondence_dim=16,
        presence_hidden_dim=16,
    )
    torch.manual_seed(0)
    return ConCorModel(config).eval()


def tiny_inputs(config):
    """One 64 x 64 image (4 x 4 patches, 2 x 2 visual tokens) and three text tokens."""
    grid = torch.tensor([[1, 4, 4]])
    text = [5, 6, 7]
    ids = [302] + [300] * 4 + [303] + text + config.bridge_token_ids + config.action_token_ids

    def mask(values):
        return torch.tensor([[token in values for token in ids]])

    return dict(
        input_ids=torch.tensor([ids]),
        attention_mask=torch.ones((1, len(ids)), dtype=torch.long),
        bridge_token_mask=mask(config.bridge_token_ids),
        text_token_mask=mask(text),
        visual_token_mask=mask([300]),
        action_token_mask=mask(config.action_token_ids),
        visual_grid_thw=grid,
        pixel_values=torch.randn(16, 3 * 2 * 16 * 16),
        image_grid_thw=grid,
    )


def test_forward_shapes():
    model = tiny_model()
    config = model.config
    with torch.no_grad():
        output = model(**tiny_inputs(config))
    num_cells = 4 * (config.merged_token_size // config.mask_cell_size) ** 2
    assert output.presence_logits.shape == (1, config.num_bridge_tokens)
    assert output.text_mask_logits.shape == (1, config.num_bridge_tokens, 3)
    assert output.mask_logits.shape == (1, config.num_bridge_tokens, num_cells)
    assert output.action_presence_logits.shape == (1, config.num_action_tokens)
    assert output.action_temporal_mask_logits.shape == (1, config.num_action_tokens, 1)


def test_saved_checkpoint_loads_as_remote_code(tmp_path, monkeypatch):
    """`save_pretrained` stores the code; the Auto classes load it and give the same model."""
    modules_cache = tmp_path / "modules"
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(modules_cache))
    monkeypatch.setattr(sys, "path", list(sys.path))
    checkpoint = tmp_path / "checkpoint"

    model = tiny_model()
    model.save_pretrained(checkpoint)
    for name in ("configuration_concor.py", "modeling_concor.py", "qwen.py"):
        assert (checkpoint / name).read_bytes() == (PACKAGE / name).read_bytes()

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    assert config.auto_map == {
        "AutoConfig": "configuration_concor.ConCorConfig",
        "AutoModel": "modeling_concor.ConCorModel",
    }
    # Reproduce a consumer without the package registered. In 5.6, an explicit
    # local AutoModel registration takes priority over remote code.
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    with monkeypatch.context() as isolated:
        isolated.delitem(CONFIG_MAPPING._extra_content, ConCorConfig.model_type)
        isolated.delitem(AutoModel._model_mapping._extra_content, ConCorConfig)
        remote = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).eval()
    assert type(remote).__module__.startswith("transformers_modules.") and type(remote).__name__ == "ConCorModel"
    local = ConCorModel.from_pretrained(checkpoint).eval()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, remote.state_dict()[name]) and torch.equal(tensor, local.state_dict()[name])

    # The stored code and the package compute the same outputs from the same checkpoint.
    inputs = tiny_inputs(model.config)
    with torch.no_grad():
        expected, actual = local(**inputs), remote(**inputs)
    for field in ("presence_logits", "text_mask_logits", "mask_logits", "action_temporal_mask_logits"):
        assert torch.equal(getattr(expected, field), getattr(actual, field))
