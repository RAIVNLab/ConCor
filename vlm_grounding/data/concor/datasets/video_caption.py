# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Caption-style video datasets: a caption grounded to object masklets and to actions.

One annotation row is one video-text pair: a clip, given as an ordered list of frames, and
a caption. Objects are annotated as *groups*, a masklet together with the character spans
of all phrases of the caption that refer to it, and actions as character spans together
with the frames on which the action happens.

    video_key          frames folder relative to the media root, or a video file
    video_id           id of the video in the source annotation
    height, width      size of the masks
    fps                frame rate of the listed frames
    num_frames         number of listed frames
    frame_names_json   ["<name>", ...]; frame i is the file <video_key>/<name>.jpg. Absent
                       for clips stored as a video file: frame i is frame i of the file.
    sample_id          id of the row in the source annotation, for sets whose rows are
                       captions, queries or referring expressions of a video
    caption            the text
    groups_json        [{"char_spans": [[start, end], ...], "text": ["<phrase>", ...],
                         "instance_ids": ["<id>"]}, ...]
    masklets_json      {"<id>": [COCO RLE or null, one per listed frame]}
    actions_json       [{"char_spans": [[start, end], ...], "text": ["<phrase>", ...],
                         "frame_spans": [[first, last], ...]}, ...], or `null` when the
                       row carries no action annotation

Every group of a released file names exactly one masklet, so a phrase that refers to
several objects ("two dogs") is listed by the group of each of them. Character spans are
end-exclusive. Frame spans are inclusive positions in the frame list; an action that stops
and resumes has several. An empty action list means that the clip is annotated and shows
no action of the caption. The file of a set without object annotation has no `groups_json`
and `masklets_json`, and the file of a set without action annotation has no `actions_json`.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

from vlm_grounding.data.concor.datasets.base import GroundingDataset, read_annotation_rows, resolve_media_path

Span = Tuple[int, int]

CLIP_COLUMNS = ("video_key", "video_id", "height", "width", "fps", "num_frames", "caption")


def _read_rows(annotation_file: str, required: Sequence[str], optional: Sequence[str] = ()) -> List[dict]:
    """Rows of an annotation file with the required columns and the optional ones it has."""
    stored = pq.read_schema(annotation_file).names if os.path.isfile(annotation_file) else ()
    missing = [column for column in required if stored and column not in stored]
    if missing:
        raise ValueError(f"{annotation_file} has no column {missing}.")
    return read_annotation_rows(
        annotation_file, columns=tuple(required) + tuple(column for column in optional if column in stored)
    )


def _to_spans(pairs) -> List[Span]:
    return [(int(first), int(second)) for first, second in pairs]


def describe_clip(row: dict, media_root: str) -> dict:
    """The `video` entry of a sample: where the frames of the clip are, and its timing.

    Args:
        row: an annotation row (see the module docstring).
        media_root: folder that the `video_key` of the row is relative to.

    Returns:
        `{"frames_dir", "frame_names", "num_frames", "fps", "height", "width"}` for a
        folder of frames. A clip stored as a video file has `video_path` in place of
        `frame_names`, and `frames_dir` is the folder of the file.
    """
    path = resolve_media_path(media_root, row["video_key"])
    clip = {
        "num_frames": int(row["num_frames"]),
        "fps": float(row["fps"]),
        "height": int(row["height"]),
        "width": int(row["width"]),
    }
    if row.get("frame_names_json") is None:
        clip.update(video_path=path, frames_dir=os.path.dirname(path))
    else:
        clip.update(frames_dir=path, frame_names=json.loads(row["frame_names_json"]))
    return clip


def parse_actions(actions_json: str) -> Optional[List[dict]]:
    """Actions of an annotation row.

    Args:
        actions_json: the `actions_json` entry of the row.

    Returns:
        `[{"text_spans": [(start, end), ...], "frame_spans": [(first, last), ...]}, ...]`
        in annotation order, or `None` when the row carries no action annotation.
    """
    actions = json.loads(actions_json)
    if actions is None:
        return None
    return [
        {"text_spans": _to_spans(action["char_spans"]), "frame_spans": _to_spans(action["frame_spans"])}
        for action in actions
    ]


def _identity(row: dict) -> dict:
    """Identifiers of a row for the sample metadata."""
    metadata = {"video_id": row["video_id"], "video_key": row["video_key"]}
    if row.get("sample_id") is not None:
        metadata["sample_id"] = row["sample_id"]
    return metadata


class VideoCaptionDataset(GroundingDataset):
    """A clip and a caption with phrase-to-masklet correspondences and, optionally, actions.

    Used for ViCaS, VIPOSeg-Cap, VidSTG-Cap and SA-V (objects and actions) and for the
    two parts of GroundedRef-Video, ReVOS and Ref-YouTube-VOS (objects only), for
    training and for evaluation.

    A sample has one instance per group, in annotation order. The pair (masklet of
    `instances[i]`, `text_spans[i]`) is one ground-truth correspondence: training
    supervises one object bridge token with it, and evaluation matches the predictions
    against these pairs. Every listed frame is annotated: an instance without a mask on a
    frame is absent from that frame.

    A sample is `{"video", "text", "instances", "text_spans", "actions", "metadata"}` with
    `instances[i] = {"id": str, "segmentations": [COCO RLE or None per listed frame]}`,
    `actions` as returned by `parse_actions` and `metadata = {"video_id", "video_key"}`
    (and `"sample_id"` for files that have one).

    Args:
        annotation_file: released parquet file of the dataset.
        media_root: folder that the `video_key` of a row is relative to.
        split: `"train"` or `"validation"`.
        name: dataset name; defaults to the name of the annotation file without extension.
        has_actions: read the action annotation of the file. A row without action
            annotation then gives `actions=None` and receives no action loss, while an
            annotated row without any action gives `actions=[]`. With `False`, every
            sample has `actions=None`.
        allow_zero_instances: whether a sampled window that shows none of the objects is
            a valid training sample. Set for referring expressions, whose few objects
            can all be out of view for a while; such a window teaches every object bridge
            token to be absent.
    """

    def __init__(
        self,
        annotation_file: str,
        media_root: str,
        split: str = "train",
        name: Optional[str] = None,
        has_actions: bool = False,
        allow_zero_instances: bool = False,
    ):
        super().__init__(name or os.path.splitext(os.path.basename(annotation_file))[0], split)
        self.media_root = media_root
        self.has_actions = has_actions
        self.allow_zero_instances = allow_zero_instances
        required = CLIP_COLUMNS + ("frame_names_json", "groups_json", "masklets_json")
        self.data = _read_rows(
            annotation_file, required + (("actions_json",) if has_actions else ()), optional=("sample_id",)
        )

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The sample of row `index`. The sample is deterministic: `rng` is not used."""
        row = self.data[index]
        masklets = json.loads(row["masklets_json"])

        instances, text_spans = [], []
        for group in json.loads(row["groups_json"]):
            (instance_id,) = group["instance_ids"]
            instances.append({"id": instance_id, "segmentations": masklets[instance_id]})
            text_spans.append(_to_spans(group["char_spans"]))

        return {
            "video": describe_clip(row, self.media_root),
            "text": row["caption"],
            "instances": instances,
            "text_spans": text_spans,
            "actions": parse_actions(row["actions_json"]) if self.has_actions else None,
            "metadata": _identity(row),
        }


class VideoActionDataset(GroundingDataset):
    """A clip and a caption whose actions are localized in time, without object annotation.

    Used for OMTG-56K, RDCap, COIN, EventLens, QVHighlights, EG-VQA, VideoLoom and
    LongVALE, for training. The clip of a row is the part of the video that its caption
    describes.

    The samples have no instance and receive no object loss (`has_objects` is False); the
    object bridge tokens stay in the sequence. A caption that describes no action of its
    clip is a negative sample: its action list is empty and every action bridge token
    learns to be absent.

    A sample is `{"video", "text", "instances": [], "text_spans": [], "actions",
    "metadata"}` with `actions` as returned by `parse_actions` and
    `metadata = {"video_id", "video_key", "sample_id"}`. The `video` entry also names the
    source video (`video_name`).

    Args:
        annotation_file: released parquet file of the dataset.
        media_root: folder that the `video_key` of a row is relative to.
        split: `"train"`.
        name: dataset name; defaults to the name of the annotation file without extension.
    """

    has_objects = False
    has_actions = True
    allow_zero_instances = True

    def __init__(self, annotation_file: str, media_root: str, split: str = "train", name: Optional[str] = None):
        super().__init__(name or os.path.splitext(os.path.basename(annotation_file))[0], split)
        self.media_root = media_root
        self.data = _read_rows(
            annotation_file, CLIP_COLUMNS + ("sample_id", "actions_json"), optional=("frame_names_json",)
        )

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The sample of row `index`. The sample is deterministic: `rng` is not used."""
        row = self.data[index]
        clip = describe_clip(row, self.media_root)
        clip["video_name"] = row["video_id"]
        return {
            "video": clip,
            "text": row["caption"],
            "instances": [],
            "text_spans": [],
            "actions": parse_actions(row["actions_json"]),
            "metadata": _identity(row),
        }


__all__ = ["VideoActionDataset", "VideoCaptionDataset", "describe_clip", "parse_actions"]
