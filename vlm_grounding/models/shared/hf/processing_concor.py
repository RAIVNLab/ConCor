# coding=utf-8
# Copyright 2026 The ConCor authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Processor of ConCor: from an image or a video and its text to model inputs, and from logits
to correspondences.

    processor = ConCorProcessor.from_pretrained("UWGZQ/ConCor-2-0.8B")
    batch = processor(text="A brown bear sits in lush green grass.", image=image)
    output = model(**processor.model_inputs(batch, model.device))
    result = processor.decode(output, batch)[0]

`ConCorModel.predict(processor, text=..., image=... | video=...)` runs these three steps.

One forward pass over `[visual tokens, text tokens, bridge tokens]` yields, for every bridge
token, a correspondence score, a mask over the text tokens and a visual mask. Decoding keeps
the correspondences whose score reaches the threshold:

    {"text": str,
     "objects": [{"score", "text_spans", "text_phrases", "mask", "bridge_index"}, ...],
     "actions": [{"score", "text_spans", "text_phrases", "frames", "segments", "action_index"}, ...],
     "frame_indices": [...], "frame_times": [...]}          # videos only

`mask` is a boolean `(H, W)` array for an image and `(T, H, W)` for a video, at the original
resolution, with one slice per input frame. `frames` is a boolean `(T,)` array over the input
frames and `segments` lists the selected runs of frames in seconds. Text spans are
`[start, end)` character offsets into the text.

The file is organized bottom-up: token sequences, frames, the model inputs of one example,
batches, thresholds, overlaps of masks, decoding, and the processor. Training reuses the
first four parts and adds the labels (`vlm_grounding.data.concor`); evaluation reuses all of them.

This file, `configuration_concor.py`, `qwen.py` and `modeling_concor.py` are stored with every checkpoint
(`trust_remote_code=True`); they import nothing but each other, PyTorch, NumPy, Pillow and
transformers. Reading video files additionally needs `decord`.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import string
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, AutoVideoProcessor

from .configuration_concor import ConCorConfig

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Token sequences
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# A sample is one flat sequence without chat turns:
#
#     image   <|vision_start|> <|image_pad|> x N <|vision_end|>  text  bridge tokens  [action tokens]
#     video   (<|vision_start|> <|video_pad|> x N <|vision_end|>) per frame  text  bridge tokens  [action tokens]
#
# `N` is the number of visual tokens of the image or of one frame. The pad tokens are
# replaced by visual features inside the backbone. The object bridge tokens follow the text,
# and models with action bridge tokens append them last. Four boolean masks mark the token
# types that the prediction heads read: visual, text, bridge and action tokens.

VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
IMAGE_PAD_TOKEN = "<|image_pad|>"
VIDEO_PAD_TOKEN = "<|video_pad|>"


def tokenize_text(tokenizer, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Tokenize the text of a sample.

    Returns:
        `token_ids`: ids of the text tokens (no special tokens).
        `char_offsets`: character span `(start, end)`, end exclusive, of every token.
    """
    if not text:
        return [], []
    encoding = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    return list(encoding["input_ids"]), list(encoding["offset_mapping"])


def _build_sequence(
    tokenizer,
    visual_pad_token: str,
    visual_block_sizes: Sequence[int],
    text_token_ids: Sequence[int],
    bridge_token_ids: Sequence[int],
    action_token_ids: Optional[Sequence[int]],
) -> Dict[str, np.ndarray]:
    """Lay out one sequence: a vision block per entry of `visual_block_sizes`, text, bridge and action tokens."""
    vision_start_id = tokenizer.convert_tokens_to_ids(VISION_START_TOKEN)
    vision_end_id = tokenizer.convert_tokens_to_ids(VISION_END_TOKEN)
    visual_pad_id = tokenizer.convert_tokens_to_ids(visual_pad_token)

    token_ids: List[int] = []
    token_types: List[str] = []

    def append(ids: Sequence[int], token_type: str) -> None:
        token_ids.extend(ids)
        token_types.extend([token_type] * len(ids))

    for block_size in visual_block_sizes:
        append([vision_start_id], "special")
        append([visual_pad_id] * block_size, "visual")
        append([vision_end_id], "special")
    append(text_token_ids, "text")
    append(bridge_token_ids, "bridge")
    if action_token_ids is not None:
        append(action_token_ids, "action")

    token_types_array = np.array(token_types)
    sequence = {
        "input_ids": np.array(token_ids, dtype=np.int64),
        "visual_token_mask": token_types_array == "visual",
        "bridge_token_mask": token_types_array == "bridge",
        "text_token_mask": token_types_array == "text",
    }
    if action_token_ids is not None:
        sequence["action_token_mask"] = token_types_array == "action"
    return sequence


def build_image_sequence(
    tokenizer,
    text_token_ids: Sequence[int],
    num_visual_tokens: int,
    bridge_token_ids: Sequence[int],
    action_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    """Token sequence of an image sample.

    Args:
        tokenizer: the Qwen3.5 tokenizer.
        text_token_ids: ids of the text tokens (`tokenize_text`).
        num_visual_tokens: number of visual tokens of the image.
        bridge_token_ids: ids of the object bridge tokens.
        action_token_ids: ids of the action bridge tokens, or `None` for a model without them.

    Returns:
        `input_ids` `(S,)` int64 and the bool masks `visual_token_mask`,
        `bridge_token_mask`, `text_token_mask`, and `action_token_mask` when
        `action_token_ids` is given, each `(S,)`.
    """
    return _build_sequence(
        tokenizer, IMAGE_PAD_TOKEN, [num_visual_tokens], text_token_ids, bridge_token_ids, action_token_ids
    )


def build_video_sequence(
    tokenizer,
    text_token_ids: Sequence[int],
    num_frames: int,
    num_visual_tokens_per_frame: int,
    bridge_token_ids: Sequence[int],
    action_token_ids: Optional[Sequence[int]] = None,
) -> Dict[str, np.ndarray]:
    """Token sequence of a video sample: one vision block per frame.

    The visual tokens are ordered frame by frame and row-major inside a frame, the order
    of the backbone's visual features. Arguments and returns as in `build_image_sequence`.
    """
    return _build_sequence(
        tokenizer,
        VIDEO_PAD_TOKEN,
        [num_visual_tokens_per_frame] * num_frames,
        text_token_ids,
        bridge_token_ids,
        action_token_ids,
    )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Frames
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# A clip is described by a `video` dict with `num_frames`, `fps`, `height`, `width` and one
# frame source:
#
# * `frames_dir` and `frame_names`: a folder of JPEG files, `<frames_dir>/<frame_name>.jpg`
#   for every entry of `frame_names`;
# * `video_path`: a video file, read by frame index with decord;
# * `frames`: the frames in memory, an `(N, H, W, 3)` uint8 RGB array.
#
# Only the requested frames are read.

# Frames are read and decoded on a small thread pool: a read from network storage mostly
# waits, and PIL releases the interpreter lock while decoding and resizing.
NUM_FRAME_THREADS = 8

VideoInput = Union[str, os.PathLike, Sequence[Any], np.ndarray]


def _read_rgb(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def read_image_frames(paths: Sequence[str]) -> List[np.ndarray]:
    """Read image files as `(H, W, 3)` uint8 RGB arrays, in the given order."""
    if len(paths) < 2:
        return [_read_rgb(path) for path in paths]
    with ThreadPoolExecutor(min(NUM_FRAME_THREADS, len(paths))) as pool:
        return list(pool.map(_read_rgb, paths))


def open_video_file(video_path: str):
    """A `decord.VideoReader` of a video file; decord is needed for video files only."""
    try:
        import decord
    except ImportError as error:
        raise ImportError("Reading a video file needs the `decord` package: pip install decord") from error
    return decord.VideoReader(video_path)


def read_video_frames(video_path: str, positions: Sequence[int]) -> np.ndarray:
    """Read frames of a video file by index.

    Returns:
        `(len(positions), H, W, 3)` uint8 RGB array.
    """
    return open_video_file(video_path).get_batch([int(position) for position in positions]).asnumpy()


def frame_file_paths(video: dict, positions: Sequence[int]) -> List[str]:
    """Files of the frames at `positions` of a clip that is a folder of JPEG files."""
    if video.get("frames_dir") is None or video.get("frame_names") is None:
        raise ValueError("A video needs a frame source: `frames_dir` with `frame_names`, `video_path` or `frames`.")
    frame_names = video["frame_names"]
    return [f"{video['frames_dir']}/{frame_names[int(position)]}.jpg" for position in positions]


def load_frames(video: dict, positions: Sequence[int]) -> np.ndarray:
    """Read the frames of a clip at the given positions of its frame list.

    Returns:
        `(len(positions), H, W, 3)` uint8 RGB array.
    """
    if video.get("composite") is not None:
        raise ValueError("An augmented training clip (`composite`) needs the frame loader of the training code.")
    if video.get("frames") is not None:
        return np.asarray(video["frames"])[[int(position) for position in positions]]
    if video.get("video_path"):
        return read_video_frames(video["video_path"], positions)
    return np.stack(read_image_frames(frame_file_paths(video, positions)))


def describe_video(video: VideoInput, source_fps: Optional[float], default_fps: float) -> dict:
    """The `video` dict of a video file or of frames that are passed directly.

    Args:
        video: a video file, or the frames of a clip in order: an `(N, H, W, 3)` uint8
            array, or a list of image files, PIL images or arrays.
        source_fps: frame rate of the given frames; a video file reports its own.
        default_fps: frame rate assumed for frames without `source_fps`.
    """
    if isinstance(video, (str, os.PathLike)):
        path = os.fspath(video)
        reader = open_video_file(path)
        height, width = reader[0].shape[:2]
        return {
            "video_path": path,
            "num_frames": len(reader),
            "fps": float(source_fps or reader.get_avg_fps()),
            "height": int(height),
            "width": int(width),
        }
    frames = video
    if not isinstance(frames, np.ndarray):
        frames = np.stack(
            [
                np.asarray(Image.open(frame).convert("RGB"))
                if isinstance(frame, (str, os.PathLike))
                else np.asarray(frame.convert("RGB"))
                if isinstance(frame, Image.Image)
                else np.asarray(frame)
                for frame in frames
            ]
        )
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError(f"Frames must form an (N, H, W, 3) uint8 array, got {frames.dtype} {frames.shape}.")
    return {
        "frames": frames,
        "num_frames": int(frames.shape[0]),
        "fps": float(source_fps or default_fps),
        "height": int(frames.shape[1]),
        "width": int(frames.shape[2]),
    }


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Model inputs of one example
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# What happens to a clip that needs more than `max_frames` frames at the target frame rate.
#   random_window  training: a random temporal window of the clip at the target rate.
#   uniform        `max_frames` frames spread evenly over the whole clip (a lower rate).
FRAME_SAMPLING_MODES: Tuple[str, ...] = ("random_window", "uniform")


class ImageInputProcessor:
    """Turns an image and its text into the model inputs of one example.

    Args:
        tokenizer: the Qwen3.5 tokenizer.
        image_processor: the Qwen3.5 image processor. Its resize defines the processed
            resolution and the number of visual tokens.
        bridge_token_ids: ids of the object bridge tokens, in order.
        action_token_ids: ids of the action bridge tokens, or `None` for a model without
            them. Images carry no action; the tokens are appended all the same.
        min_pixels, max_pixels: pixel budget of the resized image.
        uint8_pixels: keep the resized patches as uint8 instead of the processor's
            normalized float32 (training normalizes them on the device).
        patch_size, merge_size: patch size of the vision encoder and its spatial merge
            factor; one visual token covers `patch_size * merge_size` pixels per side.

    The example is a dict of numpy arrays and plain values (`S` = sequence length):

        input_ids                              (S,) int64
        visual_token_mask, bridge_token_mask,
        text_token_mask                        (S,) bool token types
        action_token_mask                      (S,) bool; models with action bridge tokens
        pixel_values, image_grid_thw           pixel patches and (3,) patch grid of an image; None for a video
        pixel_values_videos, video_grid_thw    the same for a video; None for an image
        text, text_token_char_offsets          the text and the character span of every text token
        original_size                          (height, width) of the image or of the clip
        sampled_frame_indices                  (T,) int64 positions of the input frames; videos only
        clip_fps, clip_duration                frame rate and seconds of the clip; videos only
    """

    def __init__(
        self,
        tokenizer,
        image_processor,
        bridge_token_ids: Sequence[int],
        action_token_ids: Optional[Sequence[int]] = None,
        min_pixels: int = 1003520,
        max_pixels: int = 1003520,
        uint8_pixels: bool = False,
        patch_size: int = 16,
        merge_size: int = 2,
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.bridge_token_ids = list(bridge_token_ids)
        self.action_token_ids = list(action_token_ids) if action_token_ids else None
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.uint8_pixels = bool(uint8_pixels)
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)

    def __call__(self, image: Union[str, os.PathLike, Image.Image], text: str) -> dict:
        pil_image = image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
        original_width, original_height = pil_image.size

        # The processor's resize is the reference for the token count and the mask resolution.
        processed = self.image_processor(
            images=[pil_image],
            return_tensors="pt",
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            **({"do_rescale": False, "do_normalize": False} if self.uint8_pixels else {}),
        )
        pixel_values = processed["pixel_values"].numpy()
        image_grid_thw = processed["image_grid_thw"][0].numpy()
        num_visual_tokens = int(np.prod(image_grid_thw)) // (self.merge_size**2)

        text_token_ids, text_token_char_offsets = tokenize_text(self.tokenizer, text)
        example = build_image_sequence(
            self.tokenizer, text_token_ids, num_visual_tokens, self.bridge_token_ids, self.action_token_ids
        )
        example.update(
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=None,
            video_grid_thw=None,
            text=text,
            text_token_char_offsets=text_token_char_offsets,
            original_size=(original_height, original_width),
        )
        return example


class VideoInputProcessor:
    """Turns a clip and its text into the model inputs of one example.

    Frames are sampled at a fixed frame rate over the whole clip, so the temporal density
    that the model sees does not depend on the clip length. Every sampled frame becomes one
    block of visual tokens.

    Args:
        tokenizer: the Qwen3.5 tokenizer.
        video_processor: the Qwen3.5 video processor. Its resize defines the processed
            resolution and the number of visual tokens per frame.
        bridge_token_ids: ids of the object bridge tokens, in order.
        action_token_ids: ids of the action bridge tokens, or `None` for a model without them.
        fps: frame rate at which clips are sampled.
        long_video_fps: frame rate of clips longer than `long_video_min_duration` seconds;
            `None` samples every clip at `fps`.
        long_video_min_duration: see `long_video_fps`.
        min_frames: fewest frames of a clip (bounded by the frames the clip has).
        max_frames: memory cap on the frames of a clip for training. `None` (evaluation
            and inference) never caps: the whole clip is sampled at the target frame rate.
        frame_sampling: how a clip above `max_frames` is reduced, see `FRAME_SAMPLING_MODES`.
        min_pixels, max_pixels: pixel budget of one resized frame.
        uint8_pixels: keep the resized patches as uint8 instead of the processor's
            normalized float32 (training normalizes them on the device).
        patch_size, merge_size: patch size of the vision encoder and its spatial merge
            factor; one visual token covers `patch_size * merge_size` pixels per side.
        temporal_patch_size: frames that the vision encoder merges into one temporal cell.
        frame_loader: `(video, positions) -> (T, H, W, 3)` uint8 frames (`load_frames`).

    The example has the entries listed in `ImageInputProcessor`.
    """

    def __init__(
        self,
        tokenizer,
        video_processor,
        bridge_token_ids: Sequence[int],
        action_token_ids: Optional[Sequence[int]] = None,
        fps: float = 1.0,
        long_video_fps: Optional[float] = None,
        long_video_min_duration: float = 60.0,
        min_frames: int = 2,
        max_frames: Optional[int] = None,
        frame_sampling: str = "uniform",
        min_pixels: int = 262144,
        max_pixels: int = 262144,
        uint8_pixels: bool = False,
        patch_size: int = 16,
        merge_size: int = 2,
        temporal_patch_size: int = 2,
        frame_loader: Callable[[dict, Sequence[int]], np.ndarray] = load_frames,
    ):
        if frame_sampling not in FRAME_SAMPLING_MODES:
            raise ValueError(f"frame_sampling must be one of {FRAME_SAMPLING_MODES}, got {frame_sampling!r}")
        if long_video_fps is not None and not (float(long_video_fps) > 0 and float(long_video_min_duration) > 0):
            raise ValueError(
                f"long_video_fps={long_video_fps} and long_video_min_duration={long_video_min_duration} must be > 0"
            )
        if max_frames is not None and int(max_frames) < 1:
            raise ValueError(f"max_frames must be a positive integer or None, got {max_frames}")
        self.tokenizer = tokenizer
        self.video_processor = video_processor
        self.bridge_token_ids = list(bridge_token_ids)
        self.action_token_ids = list(action_token_ids) if action_token_ids else None
        self.fps = float(fps)
        self.long_video_fps = None if long_video_fps is None else float(long_video_fps)
        self.long_video_min_duration = float(long_video_min_duration)
        self.min_frames = int(min_frames)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.frame_sampling = frame_sampling
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        self.uint8_pixels = bool(uint8_pixels)
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.frame_loader = frame_loader

    # ── frame sampling ───────────────────────────────────────────────────────

    def target_fps(self, num_frames: int, clip_fps: float) -> float:
        """Frame rate at which a clip of `num_frames` frames at `clip_fps` is sampled."""
        if self.long_video_fps is not None and num_frames / clip_fps > self.long_video_min_duration:
            return self.long_video_fps
        return self.fps

    def sample_frame_positions(
        self, num_frames: int, clip_fps: float, rng: Optional[np.random.RandomState] = None
    ) -> np.ndarray:
        """Positions of the sampled frames in the frame list of a clip.

        `round(duration * target_fps)` frames, at least `min_frames`, spread evenly over
        the clip. A frame list is never upsampled: the positions are distinct, so a clip
        that lists fewer frames than requested yields fewer. Above `max_frames` the clip
        is reduced as `frame_sampling` says; `random_window` without `rng` falls back to
        `uniform`.

        Args:
            num_frames: length of the frame list.
            clip_fps: frame rate of the frame list.
            rng: random state of the sample; drawn from only for a random window.

        Returns:
            Sorted `(T,)` int64 positions.
        """
        target_fps = self.target_fps(num_frames, clip_fps)
        count = int(round(num_frames / clip_fps * target_fps))
        count = min(max(count, self.min_frames, 1), num_frames)
        if self.max_frames is None or count <= self.max_frames:
            positions = np.linspace(0, num_frames - 1, count).round().astype(int)
        elif self.frame_sampling == "random_window" and rng is not None:
            # `max_frames` frames at the target rate; at least `max_frames` listed frames.
            window = min(num_frames, max(self.max_frames, int(round(self.max_frames * clip_fps / target_fps))))
            start = int(rng.randint(0, num_frames - window + 1)) if num_frames > window else 0
            positions = np.linspace(start, start + window - 1, self.max_frames).round().astype(int)
        else:
            positions = np.linspace(0, num_frames - 1, self.max_frames).round().astype(int)
        return np.unique(positions)

    # ── inputs ───────────────────────────────────────────────────────────────

    def __call__(self, video: dict, text: str, rng: Optional[np.random.RandomState] = None) -> dict:
        """Inputs of one clip.

        Args:
            video: the `video` dict of the clip: `num_frames`, `fps`, `height`, `width` and
                a frame source (`load_frames`, `describe_video`).
            text: the text to ground.
            rng: random state of the sample (random temporal window in training).
        """
        num_frames = int(video["num_frames"])
        clip_fps = float(video["fps"])
        frame_positions = self.sample_frame_positions(num_frames, clip_fps, rng)
        num_sampled_frames = len(frame_positions)

        # Pixels. The vision encoder merges `temporal_patch_size` consecutive frames into one
        # temporal cell; every frame is repeated so that a cell holds exactly one frame.
        frames = torch.from_numpy(self.frame_loader(video, frame_positions)).permute(0, 3, 1, 2).contiguous()
        frames = frames.repeat_interleave(self.temporal_patch_size, dim=0)
        processed = self.video_processor(
            videos=[frames],
            do_sample_frames=False,
            size={
                "shortest_edge": self.min_pixels * frames.shape[0],
                "longest_edge": self.max_pixels * frames.shape[0],
            },
            return_tensors="pt",
            **({"do_rescale": False, "do_normalize": False} if self.uint8_pixels else {}),
        )
        pixel_values_videos = processed["pixel_values_videos"].numpy()
        video_grid_thw = processed["video_grid_thw"][0].numpy().astype(np.int64)
        grid_frames, grid_height, grid_width = (int(size) for size in video_grid_thw)
        if grid_frames != num_sampled_frames:
            raise ValueError(f"The video processor returned {grid_frames} frames for {num_sampled_frames} sampled.")
        num_visual_tokens_per_frame = (grid_height // self.merge_size) * (grid_width // self.merge_size)

        text_token_ids, text_token_char_offsets = tokenize_text(self.tokenizer, text)
        example = build_video_sequence(
            self.tokenizer,
            text_token_ids,
            num_sampled_frames,
            num_visual_tokens_per_frame,
            self.bridge_token_ids,
            self.action_token_ids,
        )
        example.update(
            pixel_values=None,
            image_grid_thw=None,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            text=text,
            text_token_char_offsets=text_token_char_offsets,
            original_size=(int(video["height"]), int(video["width"])),
            sampled_frame_indices=np.asarray(frame_positions, dtype=np.int64),
            clip_fps=clip_fps,
            clip_duration=num_frames / clip_fps,
        )
        return example


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Batches
# ══════════════════════════════════════════════════════════════════════════════════════════════════

# Token-type masks of every example, and the one that models with action tokens add.
TOKEN_MASK_KEYS: Tuple[str, ...] = ("visual_token_mask", "bridge_token_mask", "text_token_mask")
ACTION_TOKEN_MASK_KEY = "action_token_mask"

# Example entries that are copied to the batch as plain lists (one item per example).
METADATA_KEYS: Tuple[str, ...] = ("text", "original_size", "sampled_frame_indices", "clip_fps", "clip_duration")


class InputCollator:
    """Pads the model inputs of several examples into one batch.

    A batch has two kinds of entries: *sequence tensors* with one row per example, padded to
    the longest sequence, and *per-sample entries* with leading dimension `N` (the number of
    examples). Training extends the per-sample entries with the labels
    (`vlm_grounding.data.concor.collator.PaddedCollator`).

    Args:
        pad_token_id: id that pads `input_ids`.
        action_tokens: whether the model has action bridge tokens; the examples then carry
            `action_token_mask`.
        metadata_keys: example entries copied to the batch as lists.

    Batch (`N` examples, `S` = longest sequence):

        input_ids, attention_mask              (N, S) int64
        visual_token_mask, bridge_token_mask,
        text_token_mask, action_token_mask     (N, S) bool
        pixel_values, image_grid_thw           patches of all images, (num_images, 3); None without images
        pixel_values_videos, video_grid_thw    patches of all videos, (num_videos, 3); None without videos
        visual_grid_thw                        (N, 3) frames and patch-grid height / width per example
        text_token_char_offsets                list of N lists of (start, end)

    followed by one list per metadata key that an example carries.
    """

    def __init__(self, pad_token_id: int, action_tokens: bool = False, metadata_keys: Sequence[str] = METADATA_KEYS):
        self.pad_token_id = int(pad_token_id)
        self.action_tokens = bool(action_tokens)
        self.metadata_keys = tuple(metadata_keys)

    @property
    def token_mask_keys(self) -> Tuple[str, ...]:
        """Names of the token-type masks of an example."""
        return TOKEN_MASK_KEYS + ((ACTION_TOKEN_MASK_KEY,) if self.action_tokens else ())

    def __call__(self, examples: Sequence[dict]) -> dict:
        batch = self.collate_sequences(examples)
        batch.update(self.collate_samples(examples))
        return batch

    def collate_sequences(self, examples: Sequence[dict]) -> Dict[str, torch.Tensor]:
        """`input_ids`, `attention_mask` and the token-type masks, one padded row per example."""
        batch_size = len(examples)
        max_length = max(len(example["input_ids"]) for example in examples)
        input_ids = np.full((batch_size, max_length), self.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((batch_size, max_length), dtype=np.int64)
        masks = {key: np.zeros((batch_size, max_length), dtype=bool) for key in self.token_mask_keys}
        for index, example in enumerate(examples):
            length = len(example["input_ids"])
            input_ids[index, :length] = example["input_ids"]
            attention_mask[index, :length] = 1
            for key, mask in masks.items():
                mask[index, :length] = example[key]
        batch = {"input_ids": torch.from_numpy(input_ids), "attention_mask": torch.from_numpy(attention_mask)}
        batch.update({key: torch.from_numpy(mask) for key, mask in masks.items()})
        return batch

    def collate_samples(self, examples: Sequence[dict]) -> dict:
        """Pixel patches, grids and metadata, with leading dimension `N`."""
        visual_grid_thw = np.zeros((len(examples), 3), dtype=np.int64)
        image_patches, image_grids, video_patches, video_grids = [], [], [], []
        for index, example in enumerate(examples):
            if example.get("pixel_values") is not None:
                image_patches.append(example["pixel_values"])
                image_grids.append(example["image_grid_thw"])
                visual_grid_thw[index] = example["image_grid_thw"]
            else:
                video_patches.append(example["pixel_values_videos"])
                video_grids.append(example["video_grid_thw"])
                visual_grid_thw[index] = example["video_grid_thw"]

        batch = {
            "pixel_values": None,
            "image_grid_thw": None,
            "pixel_values_videos": None,
            "video_grid_thw": None,
            "visual_grid_thw": torch.from_numpy(visual_grid_thw),
            "text_token_char_offsets": [example["text_token_char_offsets"] for example in examples],
        }
        if image_patches:
            batch["pixel_values"] = self._collate_patches(image_patches, "image")
            batch["image_grid_thw"] = torch.from_numpy(np.stack(image_grids, axis=0))
        if video_patches:
            batch["pixel_values_videos"] = self._collate_patches(video_patches, "video")
            batch["video_grid_thw"] = torch.from_numpy(np.stack(video_grids, axis=0))
        for key in self.metadata_keys:
            if any(key in example for example in examples):
                batch[key] = [example.get(key) for example in examples]
        return batch

    @staticmethod
    def _collate_patches(patches: List[np.ndarray], modality: str) -> torch.Tensor:
        """Concatenate the patches of all examples of one modality.

        uint8 patches stay uint8 (they are normalized on the device); normalized patches
        become float32.
        """
        dtypes = {array.dtype for array in patches}
        if np.dtype(np.uint8) in dtypes:
            if len(dtypes) > 1:
                raise ValueError(f"Mixed pixel dtypes {dtypes} in one batch ({modality}).")
            return torch.from_numpy(np.ascontiguousarray(np.concatenate(patches, axis=0)))
        return torch.from_numpy(np.concatenate(patches, axis=0)).to(torch.float32)


# Batch entries that `ConCorModel.forward` takes for a padded batch.
MODEL_INPUT_KEYS: Tuple[str, ...] = (
    "input_ids",
    "attention_mask",
    "bridge_token_mask",
    "text_token_mask",
    "visual_token_mask",
    "action_token_mask",
    "visual_grid_thw",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
)


def model_inputs(batch: Mapping[str, Any], device: Union[str, torch.device]) -> Dict[str, Any]:
    """Arguments of `ConCorModel.forward` for a padded batch, with the tensors moved to `device`."""

    def on_device(key: str):
        value = batch.get(key)
        return value.to(device, non_blocking=True) if torch.is_tensor(value) else value

    return {key: on_device(key) for key in MODEL_INPUT_KEYS}


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Thresholds
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# Thresholds that turn the logits of the bridge tokens into correspondences.

MASK_UPSAMPLING_MODES = ("logits", "probabilities")


@dataclass(frozen=True)
class ObjectThresholds:
    """Thresholds of the object correspondences of one evaluation.

    Args:
        score: lowest correspondence score of a kept bridge token (`correspondence_scores`).
        mask: a pixel belongs to the instance mask when its probability reaches this value.
        text: a text token belongs to the text mask when its probability reaches this value.
        nms_iou: a correspondence is a duplicate of a higher-scoring one when both their
            mask IoU and their text-span IoU reach this value; 0 disables the suppression.
        mask_upsampling: what is interpolated to the image size before the mask threshold
            is applied: the mask `logits` (default) or, as in the ConCor-1 paper evaluation,
            their `probabilities`. Images only.
    """

    score: float
    mask: float = 0.45
    text: float = 0.45
    nms_iou: float = 0.5
    mask_upsampling: str = "logits"

    def __post_init__(self) -> None:
        if self.mask_upsampling not in MASK_UPSAMPLING_MODES:
            raise ValueError(f"mask_upsampling must be one of {MASK_UPSAMPLING_MODES}, got {self.mask_upsampling!r}")

    @classmethod
    def from_config(cls, config, video: bool = False) -> "ObjectThresholds":
        """The inference thresholds stored in a `ConCorConfig`, for images or for videos."""
        score = config.presence_threshold
        if video and config.video_presence_threshold is not None:
            score = config.video_presence_threshold
        return cls(
            score=score, mask=config.mask_threshold, text=config.text_threshold, nms_iou=config.nms_iou_threshold
        )


@dataclass(frozen=True)
class ActionThresholds:
    """Thresholds of the action correspondences of one evaluation.

    Args:
        score: lowest correspondence score of a kept action bridge token.
        temporal: a frame belongs to the temporal mask when its probability reaches this value.
        text: a text token belongs to the text mask when its probability reaches this value.
        nms_iou: an action is a duplicate of a higher-scoring one when their text-span IoU
            reaches this value, whatever their frames; 0 disables the suppression.
    """

    score: float
    temporal: float
    text: float
    nms_iou: float = 0.5

    @classmethod
    def from_config(cls, config) -> "ActionThresholds":
        """The inference thresholds stored in a `ConCorConfig`."""
        return cls(
            score=config.action_presence_threshold,
            temporal=config.action_temporal_threshold,
            text=config.action_text_threshold,
            nms_iou=config.nms_iou_threshold,
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Overlap of text masks and of visual masks
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# A text mask is a set of `[start, end)` character spans of the input text; a visual mask is an
# instance mask, a mask tube over the frames of a video, or a temporal mask (a set of frames).
# The duplicate suppression of the decoding and the correspondence metrics
# (`vlm_grounding.evaluation.concor.metrics`) both compare masks with the IoUs below. All counts are exact
# integers and all IoUs are float64, so they do not depend on the device that holds the masks.

Span = Sequence[int]
Masks = Union[torch.Tensor, np.ndarray, Sequence[np.ndarray], Sequence[torch.Tensor]]
# Characters removed from both ends of a text span, together with whitespace.
TRIMMED_CHARACTERS = frozenset(string.punctuation)
# Mask elements per matrix product. With at most 2**20 elements every partial sum of the
# 0/1 products is an integer below 2**24, which float32 represents exactly.
_COUNT_CHUNK_SIZE = 1 << 20


def trim_text_spans(spans: Sequence[Span], text: str) -> List[List[int]]:
    """Remove whitespace and punctuation from both ends of every `[start, end)` span.

    Tokens carry their leading space and neighbouring separators, so a span decoded from
    token offsets is trimmed before it is compared; ground-truth spans are trimmed the same
    way. Spans are clipped to the text and spans left empty are dropped.
    """
    trimmed = []
    for start, end in spans:
        start = max(0, int(start))
        end = min(len(text), int(end))
        while start < end and (text[start].isspace() or text[start] in TRIMMED_CHARACTERS):
            start += 1
        while end > start and (text[end - 1].isspace() or text[end - 1] in TRIMMED_CHARACTERS):
            end -= 1
        if start < end:
            trimmed.append([start, end])
    return trimmed


def span_iou(spans_a: Sequence[Span], spans_b: Sequence[Span]) -> float:
    """IoU of two text masks, each the union of its `[start, end)` character spans."""
    characters_a = {position for start, end in spans_a for position in range(start, end)}
    characters_b = {position for start, end in spans_b for position in range(start, end)}
    union = len(characters_a | characters_b)
    if union == 0:
        return 0.0
    return len(characters_a & characters_b) / union


def span_iou_matrix(row_spans: Sequence[Sequence[Span]], column_spans: Sequence[Sequence[Span]]) -> np.ndarray:
    """`(len(row_spans), len(column_spans))` float64 IoU between text masks.

    Every entry of the two arguments is one text mask: a list of non-negative
    `[start, end)` character spans. Empty text masks have IoU 0 with everything.
    """
    iou = np.zeros((len(row_spans), len(column_spans)), dtype=np.float64)
    if iou.size == 0:
        return iou
    length = max((int(end) for spans in (*row_spans, *column_spans) for _, end in spans), default=0)
    if length == 0:
        return iou
    rows = _character_indicators(row_spans, length)
    columns = _character_indicators(column_spans, length)
    intersections = rows @ columns.T
    unions = rows.sum(axis=1, keepdims=True) + columns.sum(axis=1, keepdims=True).T - intersections
    np.divide(intersections, unions, out=iou, where=unions > 0)
    return iou


def _character_indicators(text_masks: Sequence[Sequence[Span]], length: int) -> np.ndarray:
    indicators = np.zeros((len(text_masks), length), dtype=np.float64)
    for row, spans in zip(indicators, text_masks):
        for start, end in spans:
            row[int(start) : int(end)] = 1.0
    return indicators


def _flatten_masks(masks: Masks) -> torch.Tensor:
    """Boolean `(n, P)` tensor view of `n` masks of any common shape."""
    if not torch.is_tensor(masks):
        if len(masks) == 0:
            return torch.zeros((0, 0), dtype=torch.bool)
        if torch.is_tensor(masks[0]):
            masks = torch.stack(list(masks))
        else:
            masks = torch.from_numpy(np.ascontiguousarray(np.asarray(masks)))
    if masks.dtype != torch.bool:
        masks = masks != 0
    return masks.reshape(masks.shape[0], -1)


def mask_areas(masks: Masks) -> np.ndarray:
    """`(n,)` int64 number of True elements of each mask."""
    flat = _flatten_masks(masks)
    areas = torch.zeros(flat.shape[0], dtype=torch.int64, device=flat.device)
    # Summed in chunks: summing a whole boolean tensor first widens it to int64.
    for start in range(0, flat.shape[1], _COUNT_CHUNK_SIZE):
        areas += flat[:, start : start + _COUNT_CHUNK_SIZE].sum(dim=1)
    return areas.cpu().numpy()


def mask_intersections(masks_a: Masks, masks_b: Masks) -> np.ndarray:
    """`(n, m)` int64 number of elements shared by every pair of masks.

    `masks_a` holds `n` and `masks_b` holds `m` boolean masks of one common shape (image
    masks, mask tubes or temporal masks), as tensors on any device or as arrays. The counts
    are exact on every device: they are accumulated from matrix products of 0/1 values over
    chunks small enough for the floating-point sums to be integers.
    """
    flat_a = _flatten_masks(masks_a)
    flat_b = flat_a if masks_b is masks_a else _flatten_masks(masks_b)
    num_a, num_b = flat_a.shape[0], flat_b.shape[0]
    if num_a == 0 or num_b == 0:
        return np.zeros((num_a, num_b), dtype=np.int64)
    if flat_b.device != flat_a.device:
        flat_b = flat_b.to(flat_a.device)
    if flat_a.shape[1] != flat_b.shape[1]:
        raise ValueError(f"Masks have {flat_a.shape[1]} and {flat_b.shape[1]} elements")
    device = flat_a.device
    # TensorFloat-32 rounds the operands of float32 products, so it cannot be used for exact counts.
    reduced_precision = device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32
    dtype = torch.float64 if reduced_precision else torch.float32
    counts = torch.zeros((num_a, num_b), dtype=torch.float64, device=device)
    with torch.autocast(device.type, enabled=False):
        for start in range(0, flat_a.shape[1], _COUNT_CHUNK_SIZE):
            chunk_a = flat_a[:, start : start + _COUNT_CHUNK_SIZE].to(dtype)
            chunk_b = chunk_a if flat_b is flat_a else flat_b[:, start : start + _COUNT_CHUNK_SIZE].to(dtype)
            counts += (chunk_a @ chunk_b.T).double()
    return counts.round().to(torch.int64).cpu().numpy()


def iou_from_intersections(intersections: np.ndarray, areas_a: np.ndarray, areas_b: np.ndarray) -> np.ndarray:
    """`(n, m)` float64 IoU from exact intersection counts and areas; 0 where the union is empty."""
    unions = areas_a[:, None] + areas_b[None, :] - intersections
    iou = np.zeros(intersections.shape, dtype=np.float64)
    np.divide(intersections, unions, out=iou, where=unions > 0)
    return iou


def mask_iou_matrix(masks_a: Masks, masks_b: Masks) -> np.ndarray:
    """`(n, m)` float64 IoU between two sets of boolean masks of one common shape.

    The masks may be image masks `(H, W)`, mask tubes `(T, H, W)` (IoU over all pixels of
    all frames) or temporal masks `(T,)` (IoU over frames).
    """
    intersections = mask_intersections(masks_a, masks_b)
    areas_a = mask_areas(masks_a)
    areas_b = areas_a if masks_b is masks_a else mask_areas(masks_b)
    return iou_from_intersections(intersections, areas_a, areas_b)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Decoding: from the logits of the bridge tokens to correspondences
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# Every bridge token predicts a correspondence score, a text mask over the text tokens and a
# visual mask. The three entry points decode the logits of ONE sample:
#
# * `image_correspondences`  object bridge tokens of an image;
# * `video_correspondences`  object bridge tokens of a video (one mask tube each);
# * `action_correspondences` action bridge tokens of a video (one temporal mask each).
#
# Each of them keeps the tokens whose score reaches the score threshold, decodes their text
# spans and masks, and removes duplicates with a greedy non-maximum suppression. The module
# only needs tensors, so inference and evaluation share it.
#
# The score comes from the `presence_logits` of the model (`correspondence_scores`): the
# presence probability for the plain presence head of ConCor-1, and the geometric mean of
# the presence and the alignment probability, sqrt(presence x alignment), for ConCor-2.
#
# Image masks are decoded at the original image size: the mask logits are upsampled
# bilinearly, and the suppression compares masks at that size. Video masks are decoded at
# the size of the processed frames, compared there, and the kept ones are resized to the
# original size with nearest-neighbour sampling.

ArrayLike = Union[torch.Tensor, np.ndarray]

# Action tokens that stand for the segments of one action (token unit `segment`) are merged
# when the IoU of their text spans reaches this value.
SEGMENT_MERGE_IOU = 0.5

# Upper bound on the mask values upsampled by one interpolation call.
_MAX_UPSAMPLED_VALUES = 64 << 20


# ── text masks ───────────────────────────────────────────────────────────────


def decode_text_spans(
    text_mask_logits: ArrayLike,
    token_char_offsets: Sequence[Tuple[int, int]],
    text: str,
    threshold: float,
) -> List[List[List[int]]]:
    """Text spans selected by each row of text-mask logits.

    A token is selected when `sigmoid(logit) >= threshold`. The characters of the selected
    tokens are merged into maximal contiguous runs and every run is trimmed (see
    `trim_text_spans`).

    Args:
        text_mask_logits: `(n, N_text)`; columns beyond `len(token_char_offsets)` are padding.
        token_char_offsets: `(start, end)` character offsets of every text token in `text`.
        text: the input text.
        threshold: text-mask threshold.

    Returns:
        One list of `[start, end)` spans per row.
    """
    logits = _to_numpy(text_mask_logits)
    num_tokens = len(token_char_offsets)
    text_spans = []
    for row in logits:
        with np.errstate(over="ignore"):
            probabilities = 1.0 / (1.0 + np.exp(-row.astype(np.float64)))
        selected = np.flatnonzero(probabilities >= threshold)
        characters = set()
        for token in selected[selected < num_tokens].tolist():
            start, end = token_char_offsets[token]
            characters.update(range(start, end))
        text_spans.append(trim_text_spans(_contiguous_runs(sorted(characters)), text))
    return text_spans


def _contiguous_runs(positions: Sequence[int]) -> List[List[int]]:
    """Maximal runs of consecutive integers of a sorted list, as `[start, end)` spans."""
    runs: List[List[int]] = []
    for position in positions:
        if runs and position == runs[-1][1]:
            runs[-1][1] += 1
        else:
            runs.append([position, position + 1])
    return runs


# ── visual masks ─────────────────────────────────────────────────────────────


def decode_image_masks(
    mask_logits: torch.Tensor,
    grid_size: Tuple[int, int],
    image_size: Tuple[int, int],
    threshold: float,
    upsampling: str = "logits",
) -> torch.Tensor:
    """Instance masks of an image at its original size.

    With `upsampling="logits"` the logits are upsampled bilinearly to `image_size` and a
    pixel is in the mask when its sigmoid reaches `threshold`. With `"probabilities"` the
    sigmoid is applied to the mask cells first and the probabilities are upsampled.

    Args:
        mask_logits: `(n, N_cells)`; the first `grid_h * grid_w` cells of a row are the
            mask cells of the image in row-major order, the rest is padding.
        grid_size: `(grid_h, grid_w)` of the mask cells.
        image_size: `(height, width)` of the original image.

    Returns:
        `(n, height, width)` boolean tensor on the device of the logits.
    """
    grid_h, grid_w = (int(size) for size in grid_size)
    height, width = (int(size) for size in image_size)
    values = mask_logits[:, : grid_h * grid_w].float().reshape(mask_logits.shape[0], 1, grid_h, grid_w)
    masks = torch.empty((values.shape[0], height, width), dtype=torch.bool, device=values.device)
    step = max(1, _MAX_UPSAMPLED_VALUES // (height * width))
    with torch.autocast(values.device.type, enabled=False):
        if upsampling == "probabilities":
            values = torch.sigmoid(values)
        for start in range(0, values.shape[0], step):
            upsampled = F.interpolate(
                values[start : start + step], size=(height, width), mode="bilinear", align_corners=False
            )[:, 0]
            if upsampling == "logits":
                upsampled = torch.sigmoid(upsampled)
            masks[start : start + step] = upsampled >= threshold
    return masks


def decode_video_masks(
    mask_logits: torch.Tensor,
    num_frames: int,
    grid_size: Tuple[int, int],
    frame_size: Tuple[int, int],
    threshold: float,
) -> torch.Tensor:
    """Mask tubes of a video at the size of the processed frames.

    Every frame's logits are upsampled bilinearly to `frame_size`; a pixel is in the mask
    when its sigmoid reaches `threshold`.

    Args:
        mask_logits: `(n, N_cells)`; the first `num_frames * grid_h * grid_w` cells of a row
            are the mask cells of the video, frame after frame, each in row-major order.
        num_frames: number of input frames `T`.
        grid_size: `(grid_h, grid_w)` of the mask cells of one frame.
        frame_size: `(height, width)` of the processed (resized) frames.

    Returns:
        `(n, T, height, width)` boolean tensor on the device of the logits.
    """
    grid_h, grid_w = (int(size) for size in grid_size)
    height, width = (int(size) for size in frame_size)
    num_tubes = mask_logits.shape[0]
    logits = mask_logits[:, : num_frames * grid_h * grid_w].float()
    logits = logits.reshape(num_tubes * num_frames, 1, grid_h, grid_w)
    masks = torch.empty((logits.shape[0], height, width), dtype=torch.bool, device=logits.device)
    step = max(1, _MAX_UPSAMPLED_VALUES // (height * width))
    with torch.autocast(logits.device.type, enabled=False):
        for start in range(0, logits.shape[0], step):
            upsampled = F.interpolate(
                logits[start : start + step], size=(height, width), mode="bilinear", align_corners=False
            )
            masks[start : start + step] = torch.sigmoid(upsampled[:, 0]) >= threshold
    return masks.reshape(num_tubes, num_frames, height, width)


@functools.lru_cache(maxsize=4096)
def _nearest_source_index(input_length: int, output_length: int) -> np.ndarray:
    """Input position that PIL's nearest-neighbour resize reads for every output position."""
    ramp = Image.fromarray(np.arange(input_length, dtype=np.int32)[None, :])
    index = np.asarray(ramp.resize((output_length, 1), Image.Resampling.NEAREST), dtype=np.int64)[0]
    index.setflags(write=False)
    return index


def resize_masks_nearest(masks: ArrayLike, size: Tuple[int, int]) -> ArrayLike:
    """Resize boolean masks `(..., h, w)` to `size = (height, width)` by nearest-neighbour sampling.

    Gives exactly the masks of `PIL.Image.resize(..., NEAREST)` applied to every mask, for
    tensors on any device and for arrays. Masks that already have the size are returned as is.
    """
    height, width = (int(length) for length in size)
    if tuple(masks.shape[-2:]) == (height, width):
        return masks
    rows = _nearest_source_index(int(masks.shape[-2]), height)
    columns = _nearest_source_index(int(masks.shape[-1]), width)
    if torch.is_tensor(masks):
        rows = torch.tensor(rows, device=masks.device)
        columns = torch.tensor(columns, device=masks.device)
        return masks.index_select(-2, rows).index_select(-1, columns)
    return np.asarray(masks)[..., rows[:, None], columns[None, :]]


def select_frames(frame_probabilities: np.ndarray, threshold: float, single_segment: bool = False) -> np.ndarray:
    """Temporal masks from per-frame probabilities.

    Args:
        frame_probabilities: `(n, T)` probability of every input frame.
        threshold: a frame is selected when its probability reaches this value.
        single_segment: keep, for every row, only the run of consecutive selected frames
            with the largest summed probability (the earliest one on ties). Used when an
            action token stands for one contiguous segment.

    Returns:
        `(n, T)` boolean array.
    """
    probabilities = np.asarray(frame_probabilities)
    frames = probabilities >= np.asarray(threshold, dtype=probabilities.dtype)
    if single_segment and len(frames):
        frames = np.stack([_best_run(row, values) for row, values in zip(frames, probabilities)])
    return frames


def decode_temporal_masks(
    temporal_mask_logits: torch.Tensor,
    num_frames: int,
    threshold: float,
    single_segment: bool = False,
) -> np.ndarray:
    """Temporal masks of action bridge tokens.

    Args:
        temporal_mask_logits: `(n, T_padded)` logits over the frames; the first `num_frames`
            columns are the input frames.
        num_frames: number of input frames `T`.
        threshold / single_segment: see `select_frames`.

    Returns:
        `(n, T)` boolean array: the frames in which each action takes place.
    """
    probabilities = _sigmoid(temporal_mask_logits)[:, :num_frames]
    return select_frames(probabilities, threshold, single_segment)


def _best_run(selected: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    """The run of consecutive selected frames with the largest summed probability."""
    values = np.asarray(probabilities, dtype=np.float64)
    best_run, best_mass = None, -1.0
    start = None
    for frame, is_selected in enumerate(selected.tolist() + [False]):
        if is_selected and start is None:
            start = frame
        elif not is_selected and start is not None:
            mass = float(values[start:frame].sum())
            if mass > best_mass:
                best_run, best_mass = (start, frame), mass
            start = None
    kept = np.zeros(len(selected), dtype=bool)
    if best_run is not None:
        kept[best_run[0] : best_run[1]] = True
    return kept


# ── duplicate suppression ────────────────────────────────────────────────────


def suppress_duplicates(
    scores: np.ndarray,
    span_iou: np.ndarray,
    mask_iou: Optional[np.ndarray] = None,
    iou_threshold: float = 0.5,
) -> List[int]:
    """Greedy non-maximum suppression of duplicate correspondences.

    Candidates are visited by decreasing score. A candidate is dropped when, with an already
    kept one, its text-span IoU reaches `iou_threshold` and (when `mask_iou` is given) so
    does its mask IoU. The three uses are:

    * image objects: `mask_iou` of the instance masks at the original image size;
    * video objects: `mask_iou` of the mask tubes at the processed frame size;
    * actions: `mask_iou=None`, the text decides alone.

    Args:
        scores: `(n,)` correspondence scores. Equal scores are visited in the order of
            NumPy's default `argsort` for the dtype of `scores`.
        span_iou: `(n, n)` text-span IoU between the candidates.
        mask_iou: `(n, n)` IoU between the visual masks of the candidates, or None.
        iou_threshold: 0 or less keeps every candidate.

    Returns:
        Indices of the kept candidates, ascending.
    """
    scores = np.asarray(scores)
    num_candidates = len(scores)
    if iou_threshold <= 0.0 or num_candidates <= 1:
        return list(range(num_candidates))
    kept: List[int] = []
    for index in np.argsort(-scores):
        duplicate = False
        for kept_index in kept:
            if mask_iou is not None and mask_iou[index, kept_index] < iou_threshold:
                continue
            if span_iou[index, kept_index] >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(int(index))
    return sorted(kept)


def _pairwise_mask_iou(masks: torch.Tensor) -> np.ndarray:
    areas = mask_areas(masks)
    return iou_from_intersections(mask_intersections(masks, masks), areas, areas)


# ── objects ─────────────────────────────────────────────────────────────────


@torch.no_grad()
def image_correspondences(
    presence_logits: torch.Tensor,
    text_mask_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    *,
    grid_size: Tuple[int, int],
    image_size: Tuple[int, int],
    text: str,
    token_char_offsets: Sequence[Tuple[int, int]],
    thresholds: ObjectThresholds,
    to_numpy: bool = True,
    quality_head: bool = False,
) -> List[Dict]:
    """Object correspondences of one image.

    The three logit tensors are first rounded to bfloat16, the precision in which the
    reference evaluation stored image logits, and decoded in float32.

    Args:
        presence_logits: `(Q,)` presence logits of the bridge tokens (`ConCorOutput`).
        text_mask_logits: `(Q, N_text)` logits over the text tokens.
        mask_logits: `(Q, N_cells)` logits over the mask cells (see `decode_image_masks`).
        grid_size: `(grid_h, grid_w)` of the mask cells of the image.
        image_size: `(height, width)` of the original image.
        text: the input text.
        token_char_offsets: `(start, end)` character offsets of every text token in `text`.
        thresholds: score, mask, text and suppression thresholds.
        to_numpy: return the masks as arrays; False keeps them as tensors on the device of
            the logits, which is faster when they are scored right away.
        quality_head: the presence head of the model also predicts a quality, so that the
            score is a geometric mean (`correspondence_scores`).

    Returns:
        One dict per kept bridge token, by increasing bridge index:
        `score` (float), `bridge_index` (int), `text_spans` (list of `[start, end)`),
        `text_phrases` (the spans' text) and `mask` (bool `(height, width)`).
    """
    probabilities = _sigmoid(presence_logits.to(torch.bfloat16))
    active = np.flatnonzero(probabilities >= _probability_at_score(thresholds.score, quality_head))
    if len(active) == 0:
        return []
    rows = torch.as_tensor(active, device=mask_logits.device)
    masks = decode_image_masks(
        mask_logits[rows].to(torch.bfloat16), grid_size, image_size, thresholds.mask, thresholds.mask_upsampling
    )
    text_spans = decode_text_spans(
        text_mask_logits[rows.to(text_mask_logits.device)].to(torch.bfloat16),
        token_char_offsets,
        text,
        thresholds.text,
    )
    kept = list(range(len(active)))
    if thresholds.nms_iou > 0.0 and len(active) > 1:
        kept = suppress_duplicates(
            probabilities[active].astype(np.float64),
            span_iou_matrix(text_spans, text_spans),
            _pairwise_mask_iou(masks),
            thresholds.nms_iou,
        )
    masks = masks[torch.as_tensor(kept, device=masks.device)]
    scores = correspondence_scores(probabilities, quality_head)
    return _object_records(scores, active, kept, text_spans, masks, text, to_numpy)


@torch.no_grad()
def video_correspondences(
    presence_logits: torch.Tensor,
    text_mask_logits: torch.Tensor,
    mask_logits: torch.Tensor,
    *,
    num_frames: int,
    grid_size: Tuple[int, int],
    frame_size: Tuple[int, int],
    video_size: Tuple[int, int],
    text: str,
    token_char_offsets: Sequence[Tuple[int, int]],
    thresholds: ObjectThresholds,
    to_numpy: bool = True,
    quality_head: bool = False,
) -> List[Dict]:
    """Object correspondences of one video: one mask tube over the input frames per object.

    Args:
        presence_logits: `(Q,)` presence logits of the bridge tokens (`ConCorOutput`).
        text_mask_logits: `(Q, N_text)` logits over the text tokens.
        mask_logits: `(Q, N_cells)` logits over the mask cells (see `decode_video_masks`).
        num_frames: number of input frames `T`.
        grid_size: `(grid_h, grid_w)` of the mask cells of one frame.
        frame_size: `(height, width)` of the processed frames.
        video_size: `(height, width)` of the original video.
        text, token_char_offsets, thresholds, to_numpy, quality_head: as in `image_correspondences`.

    Returns:
        One dict per kept bridge token, by increasing bridge index, with the keys of
        `image_correspondences`; `mask` is bool `(T, height, width)` at the original size.
    """
    probabilities = _sigmoid(presence_logits)
    active = np.flatnonzero(probabilities >= _probability_at_score(thresholds.score, quality_head))
    if len(active) == 0:
        return []
    rows = torch.as_tensor(active, device=mask_logits.device)
    tubes = decode_video_masks(mask_logits[rows], num_frames, grid_size, frame_size, thresholds.mask)
    text_spans = decode_text_spans(
        text_mask_logits[rows.to(text_mask_logits.device)], token_char_offsets, text, thresholds.text
    )
    kept = list(range(len(active)))
    if thresholds.nms_iou > 0.0 and len(active) > 1:
        # The candidates are ranked in float32 here and in float64 for images. The dtype only
        # decides the order of exactly equal values; it is fixed so that results are reproducible.
        kept = suppress_duplicates(
            probabilities[active],
            span_iou_matrix(text_spans, text_spans),
            _pairwise_mask_iou(tubes),
            thresholds.nms_iou,
        )
    tubes = resize_masks_nearest(tubes[torch.as_tensor(kept, device=tubes.device)], video_size)
    scores = correspondence_scores(probabilities, quality_head)
    return _object_records(scores, active, kept, text_spans, tubes, text, to_numpy)


def _object_records(scores, active, kept, text_spans, masks, text, to_numpy) -> List[Dict]:
    if to_numpy:
        masks = masks.cpu().numpy()
    return [
        {
            "score": float(scores[active[index]]),
            "bridge_index": int(active[index]),
            "text_spans": text_spans[index],
            "text_phrases": [text[start:end] for start, end in text_spans[index]],
            "mask": masks[position],
        }
        for position, index in enumerate(kept)
    ]


# ── actions ──────────────────────────────────────────────────────────────────


@torch.no_grad()
def action_correspondences(
    presence_logits: torch.Tensor,
    text_mask_logits: torch.Tensor,
    temporal_mask_logits: torch.Tensor,
    *,
    num_frames: int,
    text: str,
    token_char_offsets: Sequence[Tuple[int, int]],
    thresholds: ActionThresholds,
    token_unit: str = "action",
    quality_head: bool = False,
) -> List[Dict]:
    """Action correspondences of one video.

    Args:
        presence_logits: `(A,)` presence logits of the action tokens (`ConCorOutput`).
        text_mask_logits: `(A, N_text)` logits over the text tokens.
        temporal_mask_logits: `(A, T_padded)` logits over the frames; the first
            `num_frames` columns are the input frames.
        num_frames: number of input frames `T`.
        text: the input text.
        token_char_offsets: `(start, end)` character offsets of every text token in `text`.
        thresholds: score, temporal, text and suppression thresholds.
        token_unit: what an action token stands for, `"action"` or `"segment"` (the
            `action_token_unit` of the model).
        quality_head: as in `image_correspondences`.

    Returns:
        One dict per action, by decreasing score: `score` (float), `action_index` (index
        of the action token; the highest-scoring one of a merged action), `text_spans`,
        `text_phrases` and `frames` (bool `(T,)` over the input frames).
    """
    return decode_action_correspondences(
        _sigmoid(presence_logits),
        _sigmoid(temporal_mask_logits)[:, :num_frames],
        text_mask_logits,
        text=text,
        token_char_offsets=token_char_offsets,
        thresholds=thresholds,
        token_unit=token_unit,
        quality_head=quality_head,
    )


def decode_action_correspondences(
    probabilities: np.ndarray,
    frame_probabilities: np.ndarray,
    text_mask_logits: ArrayLike,
    *,
    text: str,
    token_char_offsets: Sequence[Tuple[int, int]],
    thresholds: ActionThresholds,
    token_unit: str = "action",
    quality_head: bool = False,
) -> List[Dict]:
    """`action_correspondences` from probabilities: `probabilities` `(A,)` and
    `frame_probabilities` `(A, T)` are the float32 sigmoids of the presence and temporal-mask
    logits.

    With token unit `action`, duplicates are suppressed among the action tokens. With token
    unit `segment`, every token keeps one contiguous run of frames, tokens whose text-span
    IoU reaches `SEGMENT_MERGE_IOU` are merged into one action (union of the frames, text
    spans of the highest-scoring token), and duplicates are suppressed among the merged actions.
    """
    if token_unit not in ("action", "segment"):
        raise ValueError(f"token_unit must be 'action' or 'segment', got {token_unit!r}")
    probabilities = np.asarray(probabilities)
    threshold = _probability_at_score(thresholds.score, quality_head, probabilities.dtype)
    active = np.flatnonzero(probabilities >= threshold)
    if len(active) == 0:
        return []
    frames = select_frames(
        np.asarray(frame_probabilities)[active], thresholds.temporal, single_segment=token_unit == "segment"
    )
    text_spans = decode_text_spans(_to_numpy(text_mask_logits)[active], token_char_offsets, text, thresholds.text)
    # Merging, suppression and ranking use the probabilities; the scores replace them at the end.
    actions = [
        {"score": float(probabilities[token]), "action_index": int(token), "text_spans": spans, "frames": token_frames}
        for token, spans, token_frames in zip(active, text_spans, frames)
    ]
    if token_unit == "segment":
        actions = _merge_segments(actions)
    if thresholds.nms_iou > 0.0 and len(actions) > 1:
        action_spans = [action["text_spans"] for action in actions]
        kept = suppress_duplicates(
            np.array([action["score"] for action in actions], dtype=np.float64),
            span_iou_matrix(action_spans, action_spans),
            None,
            thresholds.nms_iou,
        )
        actions = [actions[index] for index in kept]
    actions.sort(key=lambda action: -action["score"])
    for action in actions:
        action["score"] = float(correspondence_scores(np.float64(action["score"]), quality_head))
        action["text_phrases"] = [text[start:end] for start, end in action["text_spans"]]
    return actions


def _merge_segments(segments: List[Dict]) -> List[Dict]:
    """Merge the action tokens that carry the same text into one action each.

    Tokens are linked when both have text spans and their span IoU reaches
    `SEGMENT_MERGE_IOU`; every connected group becomes one action with the union of the
    frames, the highest score and the text spans of its highest-scoring token.
    Returns the actions by decreasing score.
    """
    parents = list(range(len(segments)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for first in range(len(segments)):
        for second in range(first + 1, len(segments)):
            spans_first, spans_second = segments[first]["text_spans"], segments[second]["text_spans"]
            if spans_first and spans_second and span_iou(spans_first, spans_second) >= SEGMENT_MERGE_IOU:
                root_first, root_second = find(first), find(second)
                if root_first != root_second:
                    parents[root_second] = root_first
    groups: Dict[int, List[int]] = {}
    for index in range(len(segments)):
        groups.setdefault(find(index), []).append(index)
    actions = []
    for members in groups.values():
        members.sort(key=lambda index: -segments[index]["score"])
        head = segments[members[0]]
        frames = np.zeros_like(head["frames"], dtype=bool)
        for index in members:
            frames |= segments[index]["frames"]
        actions.append(
            {
                "score": head["score"],
                "action_index": head["action_index"],
                "text_spans": head["text_spans"],
                "frames": frames,
            }
        )
    actions.sort(key=lambda action: -action["score"])
    return actions


# ── helpers ──────────────────────────────────────────────────────────────────


def _to_numpy(values: ArrayLike) -> np.ndarray:
    """float32 array of a tensor (any device or floating dtype) or of an array."""
    if torch.is_tensor(values):
        return values.detach().float().cpu().numpy()
    return np.asarray(values)


def _sigmoid(logits: torch.Tensor) -> np.ndarray:
    """float32 sigmoid of logits, computed on their device."""
    return torch.sigmoid(logits.detach().float()).cpu().numpy()


def correspondence_scores(probabilities, quality_head: bool) -> np.ndarray:
    """Correspondence scores of bridge tokens from the sigmoid of their presence logits.

    The plain presence head (ConCor-1) returns the presence logit: its probability is the
    score. A presence head with quality outputs (ConCor-2: presence and alignment) returns
    the logit of presence x quality, and the score is the geometric mean of the two
    probabilities, `sqrt(presence * quality)`, which is on the scale of one probability.

    Args:
        probabilities: sigmoid of the `presence_logits` of the model, any shape.
        quality_head: the presence head has quality outputs (every head type but `presence`).

    Returns:
        float64 scores of the same shape.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return np.sqrt(probabilities) if quality_head else probabilities


def _probability_at_score(score: float, quality_head: bool, dtype=np.float32) -> np.ndarray:
    """The probability at which `correspondence_scores` equals `score`.

    A score threshold is applied to the probabilities themselves, in their own precision:
    `sqrt(p) >= score` is the same test as `p >= score * score`.
    """
    score = max(float(score), 0.0)
    return np.asarray(score * score if quality_head else score, dtype=dtype)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Processor
# ══════════════════════════════════════════════════════════════════════════════════════════════════


def frame_segments(frames: np.ndarray, frame_times: Sequence[float], duration: float) -> List[Tuple[float, float]]:
    """Runs of consecutive selected frames as `(start, end)` in seconds.

    An input frame stands for the time from its own timestamp to that of the next input
    frame (the last one to the end of the clip): a run starts at the time of its first
    frame and ends where the frame after its last one starts.
    """
    boundaries = list(frame_times[1:]) + [max(float(duration), float(frame_times[-1]))] if len(frame_times) else []
    segments = []
    start = None
    for position, selected in enumerate(list(frames) + [False]):
        if selected and start is None:
            start = position
        elif not selected and start is not None:
            segments.append((float(frame_times[start]), float(boundaries[position - 1])))
            start = None
    return segments


def decode_sample(
    config: ConCorConfig,
    output,
    batch: Mapping[str, Any],
    index: int,
    object_thresholds: Optional[ObjectThresholds] = None,
    action_thresholds: Optional[ActionThresholds] = None,
    to_numpy: bool = True,
    objects: bool = True,
    actions: bool = True,
) -> Dict:
    """Correspondences of sample `index` of a padded batch.

    Args:
        config: configuration of the model.
        output: the `ConCorOutput` of the batch.
        batch: the batch (`InputCollator`).
        object_thresholds, action_thresholds: default to those of the model configuration.
        to_numpy: return masks as arrays; False keeps them as tensors on the device.
        objects, actions: which correspondences to decode.

    Returns `{"text", "objects", "actions"}`. A video sample also has `frame_indices`, the
    positions of its input frames in the frame list of the clip, and, when the batch carries
    the frame rate of the clip, `frame_times` (seconds) and the `segments` of every action.
    Objects are in bridge-token order, actions by decreasing score.
    """
    frame_indices = batch.get("sampled_frame_indices")
    frame_indices = None if frame_indices is None else frame_indices[index]
    is_video = frame_indices is not None
    if object_thresholds is None:
        object_thresholds = ObjectThresholds.from_config(config, video=is_video)

    num_frames, grid_height, grid_width = (int(size) for size in batch["visual_grid_thw"][index])
    cells_per_patch = config.patch_size // config.mask_cell_size
    text = batch["text"][index]
    shared = dict(
        grid_size=(grid_height * cells_per_patch, grid_width * cells_per_patch),
        text=text,
        token_char_offsets=batch["text_token_char_offsets"][index],
        thresholds=object_thresholds,
        to_numpy=to_numpy,
        quality_head=config.presence_head_type != "presence",
    )
    logits = (output.presence_logits[index], output.text_mask_logits[index], output.mask_logits[index])
    original_size = tuple(int(size) for size in batch["original_size"][index])

    result: Dict[str, Any] = {"text": text, "objects": [], "actions": []}
    if not is_video:
        if objects:
            result["objects"] = image_correspondences(*logits, image_size=original_size, **shared)
        return result

    result["frame_indices"] = [int(position) for position in frame_indices]
    if objects:
        result["objects"] = video_correspondences(
            *logits,
            num_frames=num_frames,
            frame_size=(grid_height * config.patch_size, grid_width * config.patch_size),
            video_size=original_size,
            **shared,
        )
    if actions and config.has_action_tokens:
        if action_thresholds is None:
            action_thresholds = ActionThresholds.from_config(config)
        result["actions"] = action_correspondences(
            output.action_presence_logits[index],
            output.action_text_mask_logits[index],
            output.action_temporal_mask_logits[index],
            num_frames=num_frames,
            text=text,
            token_char_offsets=batch["text_token_char_offsets"][index],
            thresholds=action_thresholds,
            token_unit=config.action_token_unit,
            quality_head=config.action_presence_head_type != "presence",
        )
    clip_fps = batch.get("clip_fps")
    if clip_fps is not None and clip_fps[index]:
        frame_times = [position / clip_fps[index] for position in result["frame_indices"]]
        result["frame_times"] = frame_times
        for action in result["actions"]:
            action["segments"] = frame_segments(action["frames"], frame_times, batch["clip_duration"][index])
    return result


PROCESSOR_CONFIG_NAME = "processor_config.json"


class ConCorProcessor:
    """Turns an image or a video and its text into model inputs, and logits into correspondences.

    Args:
        config: configuration of the model: bridge tokens, pixel budgets, frame rate and
            the default inference thresholds.
        tokenizer: the Qwen3.5 tokenizer.
        image_processor: the Qwen3.5 image processor.
        video_processor: the Qwen3.5 video processor; `None` for a checkpoint that stores
            none (a model trained on images only), which then takes images only.
    """

    def __init__(self, config: ConCorConfig, tokenizer, image_processor, video_processor=None):
        self.config = config
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.video_processor = video_processor
        self.image_inputs, self.video_inputs = self.input_processors()
        self.collator = InputCollator(pad_token_id=tokenizer.pad_token_id, action_tokens=config.has_action_tokens)

    # ── loading and saving ───────────────────────────────────────────────────

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: Union[str, os.PathLike], config: Optional[ConCorConfig] = None, **kwargs
    ) -> "ConCorProcessor":
        """Load the processor of a ConCor checkpoint: a folder or a Hub id.

        `kwargs` may carry the usual Hub arguments (`cache_dir`, `revision`, `token`, ...).
        """
        hub_kwargs = {key: kwargs[key] for key in _HUB_ARGUMENTS if key in kwargs}
        if not isinstance(config, ConCorConfig):
            config = ConCorConfig.from_pretrained(pretrained_model_name_or_path, **hub_kwargs)
        return cls(config, *_load_qwen_processors(pretrained_model_name_or_path, config=config, **hub_kwargs))

    @classmethod
    def from_backbone(cls, backbone_name_or_path: str, config: ConCorConfig, video: bool = True) -> "ConCorProcessor":
        """The processor of a model that starts from pretrained Qwen3.5 weights (training).

        Args:
            backbone_name_or_path: the Qwen3.5 checkpoint that provides the tokenizer and
                the image and video processors.
            config: configuration of the model.
            video: `False` for a model that is trained on images only: its checkpoints
                then store no video processor and take images only.
        """
        return cls(config, *_load_qwen_processors(backbone_name_or_path, video=video))

    def save_pretrained(self, save_directory: Union[str, os.PathLike]) -> None:
        """Store the tokenizer, the image and video processors and the code of this class.

        Together with a saved model the folder is a complete checkpoint, loadable with
        `ConCorProcessor.from_pretrained` or `AutoProcessor.from_pretrained(..., trust_remote_code=True)`.
        """
        os.makedirs(save_directory, exist_ok=True)
        class_name = type(self).__name__
        for part in (self.tokenizer, self.image_processor, self.video_processor):
            if part is None:
                continue
            if hasattr(part, "_set_processor_class"):
                part._set_processor_class(class_name)
            part.save_pretrained(save_directory)
        module_name = type(self).__module__.split(".")[-1]
        processor_config = {"processor_class": class_name, "auto_map": {"AutoProcessor": f"{module_name}.{class_name}"}}
        with open(os.path.join(save_directory, PROCESSOR_CONFIG_NAME), "w", encoding="utf-8") as handle:
            json.dump(processor_config, handle, indent=2)
            handle.write("\n")
        for module in (type(self).__module__, ConCorConfig.__module__):
            source = sys.modules[module].__file__
            target = os.path.join(save_directory, os.path.basename(source))
            if os.path.abspath(source) != os.path.abspath(target):
                shutil.copyfile(source, target)

    @classmethod
    def register_for_auto_class(cls, auto_class: str = "AutoProcessor") -> None:
        """Called by `AutoProcessor` on a class loaded from a checkpoint; `save_pretrained` always stores the code."""

    # ── inputs ───────────────────────────────────────────────────────────────

    def input_processors(
        self,
        *,
        uint8_pixels: bool = False,
        video_fps: Optional[float] = None,
        video_max_frames: Optional[int] = None,
        frame_sampling: str = "uniform",
        long_video_fps: Optional[float] = None,
        long_video_min_duration: float = 60.0,
        frame_loader: Callable[[dict, Sequence[int]], np.ndarray] = load_frames,
    ) -> Tuple[ImageInputProcessor, Optional[VideoInputProcessor]]:
        """The image and the video input processor of this model.

        The defaults are those of inference and evaluation: normalized float32 pixels, the
        frame rate of the model and no cap on the number of frames. Training asks for uint8
        pixels, a frame cap with a random temporal window, and a lower frame rate for long
        clips (`vlm_grounding.data.concor.pipeline.build_preprocessor`).

        Returns `(image_inputs, video_inputs)`; `video_inputs` is `None` for a checkpoint
        without a video processor.
        """
        config = self.config
        shared = dict(
            bridge_token_ids=config.bridge_token_ids,
            action_token_ids=config.action_token_ids if config.has_action_tokens else None,
            uint8_pixels=uint8_pixels,
            patch_size=config.patch_size,
            merge_size=config.merge_size,
        )
        image_inputs = ImageInputProcessor(
            self.tokenizer,
            self.image_processor,
            min_pixels=config.image_min_pixels,
            max_pixels=config.image_max_pixels,
            **shared,
        )
        if self.video_processor is None:
            return image_inputs, None
        video_inputs = VideoInputProcessor(
            self.tokenizer,
            self.video_processor,
            fps=config.video_fps if video_fps is None else video_fps,
            long_video_fps=long_video_fps,
            long_video_min_duration=long_video_min_duration,
            min_frames=config.video_min_frames,
            max_frames=video_max_frames,
            frame_sampling=frame_sampling,
            min_pixels=config.video_min_pixels,
            max_pixels=config.video_max_pixels,
            temporal_patch_size=config.backbone_config.vision_config.temporal_patch_size,
            frame_loader=frame_loader,
            **shared,
        )
        return image_inputs, video_inputs

    def preprocess_image(self, image: Union[str, os.PathLike, Image.Image], text: str) -> dict:
        """The example of an image-text pair."""
        return self.image_inputs(image, text)

    def preprocess_video(self, video: VideoInput, text: str, source_fps: Optional[float] = None) -> dict:
        """The example of a video-text pair.

        Args:
            video: a video file, or the frames of a clip in order: an `(N, H, W, 3)` uint8
                array, or a list of image files, PIL images or arrays.
            text: the text to ground.
            source_fps: frame rate of the given frames. A video file reports its own frame
                rate. Without it, frames that are passed directly are taken to be sampled at
                the model's frame rate already: every frame is used.

        The clip is sampled at the model's frame rate over its whole duration; the number
        of frames is not capped.
        """
        if self.video_inputs is None:
            raise ValueError("This checkpoint stores no video processor: it takes images only.")
        return self.video_inputs(describe_video(video, source_fps, default_fps=self.config.video_fps), text)

    def collate(self, examples: Sequence[dict]) -> dict:
        """The padded batch of several examples."""
        return self.collator(examples)

    def __call__(
        self,
        text: Union[str, Sequence[str]],
        image=None,
        video=None,
        source_fps: Optional[float] = None,
    ) -> dict:
        """The batch of one image-text or video-text pair, or of a list of pairs.

        Args:
            text: the text of the pair, or one text per pair.
            image: an image file or a PIL image, or one per text.
            video: a video (see `preprocess_video`), or one per text.
            source_fps: frame rate of frames that are passed directly.

        Returns:
            The batch: the arguments of the model (`model_inputs`) and what `decode` needs.
        """
        if (image is None) == (video is None):
            raise ValueError("Pass exactly one of `image` and `video`.")
        if isinstance(text, str):
            texts, visuals = [text], [image if image is not None else video]
        else:
            texts, visuals = list(text), list(image if image is not None else video)
            if len(texts) != len(visuals):
                kind = "images" if video is None else "videos"
                raise ValueError(f"Got {len(texts)} texts for {len(visuals)} {kind}.")
        if image is not None:
            examples = [self.preprocess_image(visual, sample_text) for visual, sample_text in zip(visuals, texts)]
        else:
            examples = [
                self.preprocess_video(visual, sample_text, source_fps) for visual, sample_text in zip(visuals, texts)
            ]
        return self.collate(examples)

    @staticmethod
    def model_inputs(batch: Mapping[str, Any], device: Union[str, torch.device]) -> Dict[str, Any]:
        """Arguments of `ConCorModel.forward` for a batch, on `device`."""
        return model_inputs(batch, device)

    # ── outputs ──────────────────────────────────────────────────────────────

    def decode(
        self,
        output,
        batch: Mapping[str, Any],
        *,
        score_threshold: Optional[float] = None,
        mask_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        nms_iou_threshold: Optional[float] = None,
        action_score_threshold: Optional[float] = None,
        action_temporal_threshold: Optional[float] = None,
        action_text_threshold: Optional[float] = None,
        to_numpy: bool = True,
    ) -> List[Dict]:
        """Correspondences of every sample of a batch (see `decode_sample`).

        A threshold left at `None` is the one stored in the model configuration: the one
        selected for the checkpoint (images and videos have their own score threshold).
        """
        config = self.config
        frame_indices = batch.get("sampled_frame_indices")
        action_defaults = ActionThresholds.from_config(config)
        action_thresholds = ActionThresholds(
            score=_default(action_score_threshold, action_defaults.score),
            temporal=_default(action_temporal_threshold, action_defaults.temporal),
            text=_default(action_text_threshold, action_defaults.text),
            nms_iou=_default(nms_iou_threshold, action_defaults.nms_iou),
        )
        results = []
        for index in range(int(batch["input_ids"].shape[0])):
            is_video = frame_indices is not None and frame_indices[index] is not None
            defaults = ObjectThresholds.from_config(config, video=is_video)
            object_thresholds = ObjectThresholds(
                score=_default(score_threshold, defaults.score),
                mask=_default(mask_threshold, defaults.mask),
                text=_default(text_threshold, defaults.text),
                nms_iou=_default(nms_iou_threshold, defaults.nms_iou),
            )
            results.append(decode_sample(config, output, batch, index, object_thresholds, action_thresholds, to_numpy))
        return results


# Hub arguments of `from_pretrained` that are handed on to the tokenizer and the processors.
_HUB_ARGUMENTS = ("cache_dir", "force_download", "local_files_only", "token", "revision", "subfolder", "proxies")


def _default(value, default):
    return default if value is None else value


def _load_qwen_processors(
    name_or_path: Union[str, os.PathLike], video: bool = True, config: Optional[ConCorConfig] = None, **hub_kwargs
) -> tuple:
    """`(tokenizer, image_processor, video_processor)` stored in a Qwen3.5 or a ConCor checkpoint.

    They are the stock Qwen3.5 classes, so no remote code is involved. `video_processor` is
    `None` when `video` is False or the checkpoint stores none. `config` is the configuration
    of a ConCor checkpoint; with it the tokenizer does not look the model type up on its own.
    """
    tokenizer_kwargs = dict(hub_kwargs) if config is None else dict(hub_kwargs, config=config)
    tokenizer = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=False, **tokenizer_kwargs)
    tokenizer.chat_template = None  # a ConCor sequence has no chat turns
    image_processor = AutoImageProcessor.from_pretrained(name_or_path, trust_remote_code=False, **hub_kwargs)
    video_processor = None
    if video:
        try:
            video_processor = AutoVideoProcessor.from_pretrained(name_or_path, trust_remote_code=False, **hub_kwargs)
        except (OSError, ValueError):
            video_processor = None
    return tokenizer, image_processor, video_processor


__all__ = [
    "ACTION_TOKEN_MASK_KEY",
    "FRAME_SAMPLING_MODES",
    "IMAGE_PAD_TOKEN",
    "MASK_UPSAMPLING_MODES",
    "METADATA_KEYS",
    "MODEL_INPUT_KEYS",
    "SEGMENT_MERGE_IOU",
    "TOKEN_MASK_KEYS",
    "VIDEO_PAD_TOKEN",
    "VISION_END_TOKEN",
    "VISION_START_TOKEN",
    "ActionThresholds",
    "ConCorProcessor",
    "ImageInputProcessor",
    "InputCollator",
    "ObjectThresholds",
    "VideoInputProcessor",
    "action_correspondences",
    "build_image_sequence",
    "build_video_sequence",
    "correspondence_scores",
    "decode_action_correspondences",
    "decode_image_masks",
    "decode_sample",
    "decode_temporal_masks",
    "decode_text_spans",
    "decode_video_masks",
    "describe_video",
    "frame_file_paths",
    "frame_segments",
    "image_correspondences",
    "iou_from_intersections",
    "load_frames",
    "mask_areas",
    "mask_intersections",
    "mask_iou_matrix",
    "model_inputs",
    "open_video_file",
    "read_image_frames",
    "read_video_frames",
    "resize_masks_nearest",
    "select_frames",
    "span_iou",
    "span_iou_matrix",
    "suppress_duplicates",
    "tokenize_text",
    "trim_text_spans",
    "video_correspondences",
]
