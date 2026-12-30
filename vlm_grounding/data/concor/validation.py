# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Consistency checks of an example: its model inputs, and the labels of a training example."""

from __future__ import annotations

from typing import Optional

import numpy as np


def validate_inputs(example: dict, merge_size: int = 2) -> Optional[str]:
    """Why the model inputs of an example cannot be used, or `None` when they are consistent.

    Checks that the example has a visual input, that the visual tokens of a video match
    its grid, and that there is text to ground.

    Args:
        example: the example of an input processor (`vlm_grounding.models.shared.hf.processing_concor`).
        merge_size: spatial merge factor of the backbone's patch merger.
    """
    is_video = example.get("pixel_values_videos") is not None
    if example.get("pixel_values") is None and not is_video:
        return "no visual input (pixel_values / pixel_values_videos)"

    if is_video:
        video_grid_thw = example.get("video_grid_thw")
        if video_grid_thw is None:
            return "video example without video_grid_thw"
        num_grid_tokens = int(np.prod(video_grid_thw)) // merge_size**2
        visual_token_mask = example.get("visual_token_mask")
        num_visual_tokens = None if visual_token_mask is None else int(visual_token_mask.sum())
        if num_visual_tokens != num_grid_tokens:
            return f"visual_token_mask selects {num_visual_tokens} tokens, the video grid has {num_grid_tokens}"

    text_token_mask = example.get("text_token_mask")
    if text_token_mask is None or not text_token_mask.any():
        return "text_token_mask selects no token"

    return None


def validate_example(example: dict, merge_size: int = 2) -> Optional[str]:
    """Why a training example cannot be used, or `None` when it is consistent.

    Checks the model inputs (`validate_inputs`), that the text labels exist, and that the
    action labels agree with each other and with the sequence.

    Whether an example without any instance is acceptable depends on the dataset; the
    caller decides it (`vlm_grounding.data.concor.stream.SampleLoader`).

    Args:
        example: a preprocessed training example.
        merge_size: spatial merge factor of the backbone's patch merger.
    """
    error = validate_inputs(example, merge_size)
    if error is not None:
        return error
    is_video = example.get("pixel_values_videos") is not None
    video_grid_thw = example.get("video_grid_thw")

    if example.get("text_mask_labels") is None:
        return "missing text_mask_labels"

    temporal_labels = example.get("action_temporal_labels")
    if temporal_labels is not None:
        num_actions = int(example.get("num_actions", 0))
        text_labels = example.get("action_text_mask_labels")
        assignment = example.get("action_assignment")
        if (
            temporal_labels.shape[0] != num_actions
            or text_labels is None
            or text_labels.shape[0] != num_actions
            or assignment is None
            or len(assignment) != num_actions
        ):
            return (
                f"action labels disagree: {temporal_labels.shape[0]} temporal, "
                f"{None if text_labels is None else text_labels.shape[0]} text, "
                f"{None if assignment is None else len(assignment)} assigned, num_actions={num_actions}"
            )
        if num_actions > 0 and (assignment < 0).any():
            return "an action is left without an action token"
        if is_video and temporal_labels.shape[1] != int(video_grid_thw[0]):
            return f"action labels cover {temporal_labels.shape[1]} frames, the video has {int(video_grid_thw[0])}"
        action_token_mask = example.get("action_token_mask")
        if action_token_mask is None or not action_token_mask.any():
            return "action labels without action tokens in the sequence"

    return None


__all__ = ["validate_example", "validate_inputs"]
