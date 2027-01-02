"""Offline CPU pipeline checks with real, tiny Qwen weights and local annotations."""

import json

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

from vlm_grounding import run
from vlm_grounding.engine import distributed


@pytest.fixture
def cpu(monkeypatch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    # The optional fused implementations require a CUDA device.
    for name in ("FusedRMSNormGated", "causal_conv1d_fn", "chunk_gated_delta_rule"):
        monkeypatch.setattr(qwen, name, None)
    monkeypatch.setattr(distributed.DistributedContext, "device", property(lambda _: torch.device("cpu")))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch.manual_seed(1)


def tiny_backbone(folder):
    """Save a minimal local checkpoint, including the four Qwen visual boundary tokens."""
    vocab = [
        "[PAD]",
        "[UNK]",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "red",
        "box",
        "moves",
        "blue",
        "square",
    ]
    backend = Tokenizer(models.WordLevel({s: i for i, s in enumerate(vocab)}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    tokenizer.save_pretrained(folder)
    for part, kind in [("", "Qwen2VLImageProcessorFast"), ("video_", "Qwen3VLVideoProcessor")]:
        cfg = {
            "size": {"shortest_edge": 4096, "longest_edge": 4096},
            "patch_size": 16,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "image_mean": [0.5] * 3,
            "image_std": [0.5] * 3,
            "processor_class": "Qwen3VLProcessor",
            ("video" if part else "image") + "_processor_type": kind,
        }
        (folder / f"{part}preprocessor_config.json").write_text(json.dumps(cfg))

    config = Qwen3_5Config(
        text_config=dict(
            vocab_size=256,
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
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=64,
            num_position_embeddings=64,
        ),
        image_token_id=2,
        video_token_id=3,
        vision_start_token_id=4,
        vision_end_token_id=5,
    )
    Qwen3_5ForConditionalGeneration(config).save_pretrained(folder)
    return folder


def write_correspondence_data(folder, video):
    """One labeled image or one clip with object masks and temporal action supervision."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pycocotools.mask import encode

    frames, masks = [], []
    for i in range(4 if video else 1):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 8 + 6 * i : 40 + 6 * i] = 1
        name = f"{i}.jpg"
        Image.fromarray(mask[:, :, None] * np.array([255, 0, 0], dtype=np.uint8)).save(folder / name)
        frames.append(name)
        rle = encode(np.asfortranarray(mask))
        masks.append({"size": rle["size"], "counts": rle["counts"].decode("ascii")})
    row = {
        "height": 64,
        "width": 64,
        "caption": "red box moves" if video else "red box",
        "groups_json": json.dumps([{"char_spans": [[0, 7]], "instance_ids": ["1"]}]),
    }
    if video:
        dataset = "vicas"
        row.update(
            video_key=".",
            video_id="clip",
            fps=1.0,
            num_frames=len(frames),
            frame_names_json=json.dumps([str(i) for i in range(len(frames))]),
            masklets_json=json.dumps({"1": masks}),
            actions_json=json.dumps([{"char_spans": [[8, 13]], "frame_spans": [[0, 3]]}]),
        )
    else:
        dataset = "coconut_pancap"
        row.update(image_key=frames[0], image_id="box", masks_json=json.dumps({"1": masks[0]}))
    for split in ("train", "validation"):
        (folder / split).mkdir()
        pq.write_table(pa.Table.from_pylist([row]), folder / split / f"{dataset}.parquet")
    paths = {"annotations": str(folder), "media": {"coco": str(folder), "vicas": str(folder)}}
    (folder / "paths.yaml").write_text(yaml.safe_dump(paths))
    mixture = {"groups": {"tiny": {"weight": 1.0, "datasets": {dataset: 1.0}}}}
    (folder / "mix.yaml").write_text(yaml.safe_dump(mixture))
    return dataset


@pytest.mark.parametrize("family", ["concor", "concor2"])
def test_correspondence_pipeline(cpu, tmp_path, family):
    video = family == "concor2"
    dataset = write_correspondence_data(tmp_path, video)
    backbone = tiny_backbone(tmp_path / "backbone")
    arch = dict(
        bridge_grid_levels=[1, 2],
        bridge_token_id_start=128,
        correspondence_dim=16,
        presence_hidden_dim=16,
        image_min_pixels=4096,
        image_max_pixels=4096,
        video_min_pixels=4096,
        video_max_pixels=4096,
    )
    if video:
        arch.update(action_temporal_levels=[1, 2], action_level_copies=[2, 1])
    common = [
        "--model",
        family,
        f"data.paths={tmp_path}/paths.yaml",
        "data.num_workers=0",
        "model.attn_implementation=sdpa",
    ]
    result = run(
        "train",
        argv=common
        + [
            f"model.backbone={backbone}",
            f"model.architecture={json.dumps(arch)}",
            f"data.mixture={tmp_path}/mix.yaml",
            "data.shared_tables=false",
            "data.packing=false",
            "optim.batch_size=1",
            "optim.grad_accum_steps=1",
            "optim.max_steps=1",
            "optim.warmup_steps=0",
            "optim.fused_adamw=false",
            "run.save_interval=1",
            "run.log_interval=1",
            "run.wandb.enabled=false",
            f"run.output_dir={tmp_path}/train_run",
        ],
    )
    assert result.step == 1
    saved = tmp_path / "train_run/step1"
    state = torch.load(saved / "optimizer.pt", map_location="cpu", weights_only=True)["state"]
    assert state and all(torch.isfinite(s["exp_avg"]).all() for s in state.values())
    assert any(s["exp_avg"].count_nonzero() for s in state.values())
    report = run(
        "evaluate",
        argv=common
        + [
            "--checkpoint",
            str(saved),
            "--datasets",
            dataset,
            "--output-dir",
            str(tmp_path / "report"),
        ],
    )
    for group in ("video", "action") if video else ("image",):
        assert report[group][dataset]["num_samples"] == 1
        assert (tmp_path / "report" / group / dataset / "metrics.json").exists()
    assert (tmp_path / "report/summary.md").exists()
    media = ["--video", str(tmp_path), "--source_fps", "1"] if video else ["--image", str(tmp_path / "0.jpg")]
    run(
        "predict",
        argv=[
            "--model",
            family,
            "--device",
            "cpu",
            "--attn_implementation",
            "sdpa",
            "--checkpoint",
            str(saved),
            "--text",
            "red box moves",
            "--output-dir",
            str(tmp_path / "prediction"),
            *media,
        ],
    )
    assert len(json.loads((tmp_path / "prediction/correspondences.json").read_text())) == 1


def test_gam_pipeline(cpu, tmp_path):
    """Exercise the optimizer, checkpoint, temporal decoder and scorer below the CUDA video launcher."""
    from types import SimpleNamespace

    from vlm_grounding import parse_recipe
    from vlm_grounding.engine.trainer import Step, StepEnd, Trainer, TrainingTask
    from vlm_grounding.evaluation.gam.frame_eval import score_frame_file
    from vlm_grounding.evaluation.gam.predictions import PredictionCollector, move_model_inputs, save_frame_predictions
    from vlm_grounding.evaluation.runner import Evaluation, EvaluationTask
    from vlm_grounding.models.gam.common import load_gam_checkpoint
    from vlm_grounding.models.gam.multigpu_common import TrainingObjective
    from vlm_grounding.models.gam.recipe import worker_config
    from vlm_grounding.models.gam.vtg.config import LossConfig, ModelConfig
    from vlm_grounding.models.gam.vtg.loss import HungarianIntervalCriterion
    from vlm_grounding.models.gam.vtg.model import Qwen35MomentGrounder

    _, recipe = parse_recipe("train", "", ["--model", "gam", "loss.frame_bce_backend=concor2"])
    cfg = worker_config(recipe)
    cfg["model"].update(
        pretrained_path=str(tiny_backbone(tmp_path / "backbone")),
        head_dim=16,
        spatial_pooler_num_queries=4,
        spatial_pooler_num_heads=4,
        spatial_pooler_ffn_dim=64,
    )
    model = Qwen35MomentGrounder(ModelConfig(**cfg["model"])).train()
    criterion = HungarianIntervalCriterion(LossConfig(**cfg["loss"]))
    objective = TrainingObjective(model, criterion)
    # One video, four temporal steps, four spatial tokens per step, one text query.
    with torch.no_grad():
        hidden = model.backbone.model.visual(
            torch.randn(64, 3 * 2 * 16 * 16, dtype=torch.bfloat16),
            grid_thw=torch.tensor([[4, 4, 4]]),
            return_dict=True,
        ).pooler_output
    batch = {
        "input_ids": torch.cat([torch.tensor([[6, 7, 8]]), torch.zeros(1, 32, dtype=torch.long)], 1),
        "attention_mask": torch.ones(1, 35, dtype=torch.long),
        "moment_mask": torch.arange(35)[None] >= 3,
        "spatial_video_tokens": [hidden.reshape(4, 4, 64)],
        "spatial_video_lengths": torch.tensor([4]),
        "spatial_video_index": torch.tensor([0]),
        "spatial_pad_steps": 4,
        "spatial_pad_tokens": 16,
        "targets": [torch.tensor([[0.25, 0.75]])],
        "annotation_scope": ["complete_set"],
        "sample_id": ["one"],
        "video_id": ["clip"],
        "query": ["red box moves"],
        "durations": [4.0],
        "source_split": ["test"],
        "quality_flags": [[]],
    }
    checkpoint = tmp_path / "checkpoint_epoch1.pt"
    before = model.moment_tokens.detach().clone()

    def report(result):
        assert not result.skipped
        return StepEnd(save=lambda: torch.save({"model": model.state_dict(), "config": cfg}, checkpoint))

    def prepare(step):
        return Step(1, lambda _: objective(batch, 1, 1, 1.0)[0], report)

    task = TrainingTask("gam", model, torch.optim.AdamW(model.parameters(), lr=1e-4), None, 1.0, 0, 1, prepare)
    assert Trainer(task).train().step == 1
    saved = load_gam_checkpoint(checkpoint)
    restored = Qwen35MomentGrounder(ModelConfig(**saved["config"]["model"]))
    restored.load_state_dict(saved["model"])
    assert not torch.equal(restored.moment_tokens, before)
    context = distributed.DistributedContext(0, 0, 1)
    collector = PredictionCollector(criterion, context.device)

    def compute():
        path = tmp_path / "frame_predictions.jsonl"
        save_frame_predictions(path, collector.predictions)
        return {"gam": score_frame_file(path, tmp_path / "frame_metrics.json", dataset="clip")}

    dataset = SimpleNamespace(
        name="clip",
        units=None,
        batches=lambda _: [batch],
        update=collector.update,
        save_rank=lambda: None,
        merge_rank=lambda _: None,
        compute=compute,
    )
    evaluation = EvaluationTask(restored, move_model_inputs, lambda _: [dataset], lambda _: None)
    result = Evaluation(context, evaluation).run()
    assert result["gam"]["clip"]["n_queries"] == 1
