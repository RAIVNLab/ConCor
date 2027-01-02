"""Ground one query in a local video using GAM's frame-v1 grid and decoder."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from vlm_grounding.models.gam.settings import check_types


def predict(video, text, checkpoint, pretrained, decoder, cap, device=None):
    import torch
    from transformers import AutoProcessor, AutoTokenizer

    from vlm_grounding.data.gam.online_video import (
        REFERENCE,
        OnlinePlan,
        OnlineVideoCollator,
        OnlineVisionEncoder,
        apply_token_cap,
    )
    from vlm_grounding.evaluation.gam.slot_postprocess import decode_slots
    from vlm_grounding.models.gam.common import load_gam_checkpoint
    from vlm_grounding.models.gam.vtg.config import ModelConfig
    from vlm_grounding.models.gam.vtg.model import Qwen35MomentGrounder

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = load_gam_checkpoint(checkpoint)
    config = ModelConfig(**dict(ck["config"]["model"], pretrained_path=pretrained))
    limit = ck["config"]["data"]["max_query_tokens"]
    model = Qwen35MomentGrounder(config)
    model.load_state_dict(ck["model"])
    del ck
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(pretrained, local_files_only=True)
    processor = AutoProcessor.from_pretrained(pretrained, local_files_only=True).video_processor

    meta = REFERENCE.probe_source(video, frame_fps=0.0)
    duration = meta["decoded_duration"]
    steps = min(512, REFERENCE.expected_tokens(duration))
    h, w, _ = REFERENCE.smart_resize_hw(steps * 2, meta["native_height"], meta["native_width"])
    plan = OnlinePlan(
        object_id="clip",
        path=str(video),
        source="local",
        source_kind="video",
        T=steps,
        resized_height=h,
        resized_width=w,
        native_height=meta["native_height"],
        native_width=meta["native_width"],
        native_total_frames=meta["total_frames"],
        native_fps=meta["fps"],
        frame_fps=0.0,
        frame_start=0,
        frame_end_exclusive=meta["total_frames"],
        mode="replanned",
    )
    plan = apply_token_cap(plan, cap)
    reader = OnlineVideoCollator(
        tokenizer.pad_token_id,
        config.num_slots,
        {"clip": plan},
        processor,
        chunk_frames=8,
        evict_page_cache=False,
    )
    encoder = OnlineVisionEncoder(model.backbone.model.visual, processor, device, chunk_frames=8)
    query = tokenizer(text, add_special_tokens=True, truncation=True, max_length=limit, return_tensors="pt")
    slots = torch.arange(config.num_slots)[None, :] + len(tokenizer)
    ids = torch.cat((query.input_ids, slots), dim=1).to(device)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    mask[:, -config.num_slots :] = True
    with torch.no_grad():
        tokens = encoder.encode(reader.decode("clip"), (steps, plan.grid_h, plan.grid_w))
        out = model(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            moment_mask=mask,
            spatial_video_tokens=[tokens],
            spatial_video_index=torch.tensor([0], device=device),
            spatial_video_lengths=torch.tensor([plan.S], device=device),
        )
    raw = [
        dict(start_idx=s, end_idx=e, score=p)
        for s, e, p in zip(
            out.pred_start_idx[0].tolist(),
            out.pred_end_idx[0].tolist(),
            out.presence_logits[0].float().sigmoid().tolist(),
        )
    ]
    raw.sort(key=lambda item: -item["score"])
    decoded = decode_slots(raw, steps, decoder)

    def interval(i):
        item = raw[i]
        return dict(
            **item,
            segments=[[duration * item["start_idx"] / steps, duration * (item["end_idx"] + 1) / steps]],
        )

    return dict(
        model="gam",
        text=text,
        duration=duration,
        valid_length=steps,
        decoder=decoder,
        visual_tokens=plan.visual_tokens,
        token_capped=plan.token_capped,
        top1=interval(decoded["top1_idx"]),
        actions=[interval(i) for i in decoded["committed_idx"]],
    )


@dataclass
class PredictionModel:
    name: str = "gam"
    checkpoint: str = "checkpoints/checkpoint_epoch3.pt"
    pretrained_model: str = "weights/Qwen3.5-0.8B"
    device: str | None = None
    decoder: str = "linear_weight_loo"
    max_visual_tokens: int | None = None

    def validate(self):
        check_types(self)
        if self.decoder not in ("linear_weight_loo", "nms_score02"):
            raise ValueError("model.decoder must be linear_weight_loo or nms_score02")
        if self.max_visual_tokens is not None and self.max_visual_tokens <= 0:
            raise ValueError("model.max_visual_tokens must be positive")


@dataclass
class PredictionInput:
    video: str | None = None
    text: str | None = None

    def validate(self):
        check_types(self)


@dataclass
class PredictSettings:
    model: PredictionModel = field(default_factory=PredictionModel)
    input: PredictionInput = field(default_factory=PredictionInput)
    output_dir: str | None = None


def add_predict_options(parser):
    parser.add_argument("--video", dest="input.video")
    parser.add_argument("--text", dest="input.text")
    parser.add_argument("--device", dest="model.device", help="default: cuda when available")
    parser.add_argument("--decoder", dest="model.decoder", choices=["linear_weight_loo", "nms_score02"])
    parser.add_argument("--max-visual-tokens", dest="model.max_visual_tokens", type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pretrained-model", dest="model.pretrained_model", help="Qwen weights or Hub id")
    source.add_argument("--paths", help="read pretrained_model from an existing GAM paths file")


def run_prediction(settings: PredictSettings, args):
    request, model = settings.input, settings.model
    if not request.video or not Path(request.video).is_file() or not request.text:
        raise SystemExit("provide a video file and nonempty query with --video and --text")
    os.environ.setdefault("VTG_BROADCAST_MASK", "1")
    os.environ.setdefault("VTG_EFFICIENT_SDPA", "1")
    result = predict(
        Path(request.video).resolve(),
        request.text,
        Path(model.checkpoint),
        model.pretrained_model,
        model.decoder,
        model.max_visual_tokens,
        model.device,
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if settings.output_dir:
        output = Path(settings.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "prediction.json").write_text(payload + "\n")
    print(payload)
