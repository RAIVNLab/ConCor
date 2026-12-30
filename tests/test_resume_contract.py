import copy

import pytest

from vlm_grounding.models.gam.resume_contract import training_contract, validate_resume


def test_resume_requires_same_data_objective_order_and_schedule(tmp_path):
    ann = tmp_path / "train.jsonl"
    ann.write_text("data-v1")
    cfg = {
        "model": {"post_pooling": True},
        "loss": {"boundary": 1},
        "training": {"lr": 1e-5, "output_dir": str(tmp_path)},
    }
    c = training_contract(cfg, ann, "order", 8, 100)
    ck = {"training_contract": c, "step": 30}
    validate_resume(ck, c, tmp_path / "checkpoint.pt", tmp_path)
    changed = copy.deepcopy(cfg)
    changed["loss"]["boundary"] = 2
    for other in [
        training_contract(changed, ann, "order", 8, 100),
        training_contract(cfg, ann, "reordered", 8, 100),
        training_contract(cfg, ann, "order", 8, 120),
    ]:
        with pytest.raises(ValueError, match="differs"):
            validate_resume(ck, other, tmp_path / "checkpoint.pt", tmp_path)
    ann.write_text("data-v2")
    with pytest.raises(ValueError, match="differs"):
        validate_resume(ck, training_contract(cfg, ann, "order", 8, 100), tmp_path / "checkpoint.pt", tmp_path)
    with pytest.raises(ValueError, match="exact output"):
        validate_resume(ck, c, tmp_path / "other/checkpoint.pt", tmp_path)
