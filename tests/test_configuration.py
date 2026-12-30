"""Model configuration and presets."""

import pytest

from vlm_grounding.models.shared.hf.configuration_concor import ConCorConfig, model_preset


def test_concor1_is_the_default():
    config = ConCorConfig(**model_preset("concor1"))
    assert config.num_bridge_tokens == 385  # 1^2 + 2^2 + ... + 10^2
    assert not config.has_action_tokens and config.num_action_tokens == 0
    assert config.presence_head_type == "presence"
    assert config.mask_cell_size == 4


def test_concor2_preset():
    config = ConCorConfig(model_name="concor2", **model_preset("concor2"))
    assert config.num_bridge_tokens == 380
    assert config.num_action_tokens == 33  # 3 + 2 * 2 + 3 + 4 + 5 + 6 + 8
    assert config.presence_head_type == config.action_presence_head_type == "presence_alignment"
    # The action bridge tokens follow the object bridge tokens in the vocabulary.
    assert config.action_token_ids[0] == config.bridge_token_ids[-1] + 1
    assert config.num_new_tokens == 413


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        ConCorConfig(bridge_grid_levels=(1, 2), num_bridge_tokens=7)
    with pytest.raises(ValueError):
        ConCorConfig(presence_head_type="unknown")
    with pytest.raises(ValueError):
        ConCorConfig(action_temporal_levels=(1, 2), action_level_copies=(1,))
    with pytest.raises(ValueError):
        model_preset("concor3")


def test_configuration_round_trip(tmp_path):
    config = ConCorConfig(model_name="concor2", **model_preset("concor2"))
    config.save_pretrained(tmp_path)
    loaded = ConCorConfig.from_pretrained(tmp_path)
    assert loaded.bridge_grid_levels == config.bridge_grid_levels
    assert loaded.action_level_copies == config.action_level_copies
    assert loaded.presence_threshold == config.presence_threshold
