# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Deterministic sequence packing.

A *packed row* is one forward pass that holds several whole, independently preprocessed
examples end to end in one sequence of `max_tokens` tokens:

    [vision, text, bridge tokens, action tokens] [vision, text, ...] ... [padding]

Nothing is inserted between two examples. They are kept apart by segment-restricted
attention (`cu_seqlens`) and by multimodal rotary position ids that restart at 0 in every
example, so the features of an example do not depend on its neighbours in the row.

`SequencePacker` decides which examples share a row. It reads the training stream in
order, keeps a look-ahead buffer and, once the buffer is full, solves an exact 0/1
knapsack over two budgets: the tokens of the row (the sequence length of the language
model) and its visual tokens (the memory of the vision encoder and of the mask decoder).
The packer is a deterministic function of the stream it is fed, and a `PackerState` is all
it takes to continue it after an interruption.

`PackedCollator` turns the examples of a row into the tensors of one forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from concor.data.collator import PaddedCollator

# Sample modality codes of `ConCorModel.forward`.
MODALITY_IMAGE = 1
MODALITY_VIDEO = 2

# Samples of a row whose visual-token counts are within this factor share one pass
# through the prediction heads, so that an image is not padded to the size of a video.
HEAD_GROUP_RATIO = 2.0

# Token types of a head-group plan and the token-type masks that select them, in plan order.
HEAD_TOKEN_MASKS: Dict[str, str] = {
    "bridge": "bridge_token_mask",
    "visual": "visual_token_mask",
    "text": "text_token_mask",
    "action": "action_token_mask",
}

# The knapsack divides every budget into at most this many cells.
NUM_BUDGET_CELLS = 512


# ══════════════════════════════════════════════════════════════════════════════
# Knapsack
# ══════════════════════════════════════════════════════════════════════════════


def select_subset_2d_knapsack(
    first_costs: Sequence[int],
    second_costs: Sequence[int],
    first_capacity: int,
    second_capacity: int,
    values: Sequence[float],
) -> List[int]:
    """Exact 0/1 knapsack with two integer capacities.

    Chooses the items that maximize `sum(values)` subject to `sum(first_costs) <=
    first_capacity` and `sum(second_costs) <= second_capacity`. Between subsets of equal
    value the one of earlier items wins.

    Returns:
        Positions of the chosen items, ascending.
    """
    # Capacity beyond the total cost of all items cannot change the optimum.
    first_capacity = min(first_capacity, sum(first_costs))
    second_capacity = min(second_capacity, sum(second_costs))
    scores = np.zeros((first_capacity + 1, second_capacity + 1), dtype=np.float32)
    decisions = []
    for first_cost, second_cost, value in zip(first_costs, second_costs, values):
        if first_cost > first_capacity or second_cost > second_capacity:
            decisions.append(None)
            continue
        # Build the scores with the item before overwriting the overlapping score table.
        with_item = scores[: first_capacity + 1 - first_cost, : second_capacity + 1 - second_cost] + value
        without_item = scores[first_cost:, second_cost:]
        np.maximum(without_item, with_item, out=with_item)
        with_item = with_item.astype(np.float32, copy=False)
        decisions.append(with_item != without_item)
        without_item[:] = with_item

    selected = []
    first_left, second_left = first_capacity, second_capacity
    for item in range(len(decisions) - 1, -1, -1):
        first_after = first_left - first_costs[item]
        second_after = second_left - second_costs[item]
        if first_after >= 0 and second_after >= 0 and decisions[item][first_after, second_after]:
            selected.append(item)
            first_left, second_left = first_after, second_after
    return selected[::-1]


# ══════════════════════════════════════════════════════════════════════════════
# Packer
# ══════════════════════════════════════════════════════════════════════════════


@dataclass
class PackerState:
    """What it takes to continue a `SequencePacker` after an interruption.

    Attributes:
        last_example_id: stream index of the last example the packer was fed (buffered,
            emitted or skipped). Every earlier example that is not in `buffered_ids` has
            left the packer and must not be fed again.
        buffered_ids: stream indices of the examples still in the buffer, ascending.
        num_rows: rows emitted so far.
        num_skipped: examples skipped because they exceed a budget on their own.
    """

    last_example_id: int = -1
    buffered_ids: List[int] = field(default_factory=list)
    num_rows: int = 0
    num_skipped: int = 0

    def to_dict(self) -> dict:
        return {
            "last_example_id": int(self.last_example_id),
            "buffered_ids": [int(example_id) for example_id in self.buffered_ids],
            "num_rows": int(self.num_rows),
            "num_skipped": int(self.num_skipped),
        }

    @classmethod
    def from_dict(cls, state: Mapping) -> "PackerState":
        return cls(
            last_example_id=int(state.get("last_example_id", -1)),
            buffered_ids=[int(example_id) for example_id in state.get("buffered_ids", [])],
            num_rows=int(state.get("num_rows", 0)),
            num_skipped=int(state.get("num_skipped", 0)),
        )


class _BufferedExample(NamedTuple):
    example_id: int
    token_cells: int  # tokens of the example, in budget cells (rounded up)
    visual_cells: int  # visual tokens of the example, in budget cells (rounded up)
    value: float  # what the knapsack maximizes: tokens + visual tokens
    example: dict


class SequencePacker:
    """Groups the examples of a stream into rows of at most `max_tokens` tokens.

    Feed the examples in stream order with `add`. An example that fills the token budget
    on its own is returned at once. Any other example joins the buffer; once the buffer
    holds `buffer_size` examples, every new example first triggers a knapsack over the
    buffered ones, whose solution is returned as a row, and then takes a free place. An
    example that exceeds a budget on its own is skipped and counted.

    Args:
        max_tokens: token budget of a row.
        max_visual_tokens: visual-token budget of a row (default: `max_tokens`).
        buffer_size: number of buffered examples a row is chosen from.
    """

    def __init__(self, max_tokens: int, max_visual_tokens: Optional[int] = None, buffer_size: int = 32):
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if max_visual_tokens is None or max_visual_tokens <= 0:
            max_visual_tokens = max_tokens
        self.max_tokens = int(max_tokens)
        self.max_visual_tokens = int(max_visual_tokens)
        self.buffer_size = int(buffer_size)
        # The knapsack counts in cells: costs are rounded up to whole cells and budgets
        # down, so a row can never exceed a budget.
        self._token_cell = max(1, self.max_tokens // NUM_BUDGET_CELLS)
        self._visual_cell = max(1, self.max_visual_tokens // NUM_BUDGET_CELLS)
        self._buffer: List[_BufferedExample] = []
        self._state = PackerState()

    def state(self) -> PackerState:
        """A copy of the current state."""
        return PackerState(
            last_example_id=self._state.last_example_id,
            buffered_ids=sorted(item.example_id for item in self._buffer),
            num_rows=self._state.num_rows,
            num_skipped=self._state.num_skipped,
        )

    def restore(self, state: PackerState) -> None:
        """Continue the position and the counters of `state`.

        The buffer is not restored here: feed the examples `state.buffered_ids` again, in
        ascending order, before any newer example.
        """
        self._state.last_example_id = int(state.last_example_id)
        self._state.num_rows = int(state.num_rows)
        self._state.num_skipped = int(state.num_skipped)

    def add(self, example_id: int, example: dict) -> Optional[List[Tuple[int, dict]]]:
        """Feed the next example of the stream.

        Returns:
            `None`, or the `(example_id, example)` pairs of a finished row in stream order.
        """
        # The buffered examples that are fed again after `restore` are older than the
        # restored position, which must not move back.
        self._state.last_example_id = max(int(example_id), self._state.last_example_id)
        num_tokens = int(len(example["input_ids"]))
        num_visual_tokens = int(example["visual_token_mask"].sum())
        if num_tokens > self.max_tokens or num_visual_tokens > self.max_visual_tokens:
            self._state.num_skipped += 1
            return None
        item = _BufferedExample(
            example_id=int(example_id),
            token_cells=(num_tokens + self._token_cell - 1) // self._token_cell,
            visual_cells=(num_visual_tokens + self._visual_cell - 1) // self._visual_cell,
            value=float(num_tokens + num_visual_tokens),
            example=example,
        )
        token_capacity = self.max_tokens // self._token_cell
        if item.token_cells >= token_capacity:
            # The example fills the token budget on its own.
            self._state.num_rows += 1
            return [(item.example_id, item.example)]
        if len(self._buffer) < self.buffer_size:
            self._buffer.append(item)
            return None

        # The buffer is full: choose a row among the buffered examples, then buffer the new one.
        chosen = select_subset_2d_knapsack(
            [buffered.token_cells for buffered in self._buffer],
            [buffered.visual_cells for buffered in self._buffer],
            token_capacity,
            self.max_visual_tokens // self._visual_cell,
            [buffered.value for buffered in self._buffer],
        )
        if len(chosen) == 0:
            raise RuntimeError("The knapsack selected no example.")
        row = [self._buffer[position] for position in chosen]
        for position in sorted(chosen, reverse=True):
            self._buffer.pop(position)
        self._buffer.append(item)
        self._state.num_rows += 1
        return [(buffered.example_id, buffered.example) for buffered in row]


# ══════════════════════════════════════════════════════════════════════════════
# Position ids and head groups
# ══════════════════════════════════════════════════════════════════════════════


def multimodal_position_ids(
    input_ids: np.ndarray,
    image_token_id: int,
    video_token_id: int,
    image_grid_thw: Optional[np.ndarray],
    video_grid_thw: Optional[np.ndarray],
    merge_size: int = 2,
) -> np.ndarray:
    """Multimodal rotary position ids of one example, starting at 0.

    Reproduces the position ids that the Qwen3.5 backbone computes for an unpadded
    sequence. A text token advances the temporal, height and width position by one. A run
    of visual tokens (an image, or one frame of a video) keeps one temporal position and
    spans its grid of merged patches in height and width; the token after the run
    continues at `max(height, width)` further.

    Args:
        input_ids: `(S,)` token ids.
        image_token_id / video_token_id: ids of the image and video placeholder tokens.
        image_grid_thw / video_grid_thw: `(3,)` frames and patch-grid height / width of
            the image or video of the example; `None` for the other modality.
        merge_size: spatial merge factor of the backbone's patch merger.

    Returns:
        `(3, S)` int64 temporal, height and width positions.
    """
    token_ids = np.asarray(input_ids)
    length = len(token_ids)
    token_types = np.zeros(length, dtype=np.int8)
    token_types[token_ids == image_token_id] = MODALITY_IMAGE
    token_types[token_ids == video_token_id] = MODALITY_VIDEO
    position_ids = np.zeros((3, length), dtype=np.int64)

    # One grid per run of visual tokens: an image, or every frame of a video.
    image_grids = [] if image_grid_thw is None else list(np.asarray(image_grid_thw).reshape(-1, 3))
    frame_grids = []
    if video_grid_thw is not None:
        for grid in np.asarray(video_grid_thw).reshape(-1, 3):
            num_frames, grid_height, grid_width = int(grid[0]), int(grid[1]), int(grid[2])
            frame_grids.extend([np.array([1, grid_height, grid_width])] * num_frames)

    num_image_runs = num_frame_runs = 0
    position = 0
    start = 0
    # Ends of the maximal runs of one token type.
    for end in np.flatnonzero(np.diff(token_types, append=-1)) + 1:
        token_type = token_types[start]
        if token_type == 0:
            position_ids[:, start:end] = np.arange(end - start) + position
            position += end - start
        else:
            if token_type == MODALITY_IMAGE:
                grid = image_grids[num_image_runs]
                num_image_runs += 1
            else:
                grid = frame_grids[num_frame_runs]
                num_frame_runs += 1
            frames, height, width = int(grid[0]), int(grid[1]) // merge_size, int(grid[2]) // merge_size
            if frames * height * width != end - start:
                raise ValueError(
                    f"A run of {end - start} visual tokens does not match its grid {frames}x{height}x{width}."
                )
            position_ids[0, start:end] = position
            position_ids[1, start:end] = position + np.repeat(np.arange(height), width * frames)
            position_ids[2, start:end] = position + np.tile(np.arange(width), height * frames)
            position += max(height, width)
        start = end
    if num_image_runs != len(image_grids) or num_frame_runs != len(frame_grids):
        raise ValueError(
            f"Grids without visual tokens: {num_image_runs} of {len(image_grids)} images and "
            f"{num_frame_runs} of {len(frame_grids)} video frames were found in the sequence."
        )
    return position_ids


def group_samples_for_heads(num_visual_tokens: Sequence[int]) -> List[List[int]]:
    """Split the samples of a row into groups that share one pass through the heads.

    The heads pad every sample of a pass to the largest visual-token count of the pass.
    Samples are taken in ascending order of that count, and a group is closed before a
    sample with more than `HEAD_GROUP_RATIO` times the smallest count of the group.

    Returns:
        Lists of sample positions; every position appears exactly once.
    """
    order = sorted(range(len(num_visual_tokens)), key=lambda index: (int(num_visual_tokens[index]), index))
    groups: List[List[int]] = []
    group: List[int] = []
    smallest = 0
    for index in order:
        count = int(num_visual_tokens[index])
        if group and count > HEAD_GROUP_RATIO * smallest:
            groups.append(group)
            group = []
        if not group:
            smallest = count
        group.append(index)
    if group:
        groups.append(group)
    return groups


# ══════════════════════════════════════════════════════════════════════════════
# Collator
# ══════════════════════════════════════════════════════════════════════════════


class PackedCollator:
    """Collates the examples of one packed row.

    The per-sample entries (labels, pixel patches, grids, metadata) are those of
    `PaddedCollator.collate_samples`, with leading dimension `N` = examples of the row; the
    pixel patches are concatenated in row order, which is the order of the visual tokens
    in the sequence. The sequence tensors hold the examples end to end in one row of
    `L = max_tokens` tokens:

        input_ids, attention_mask              (1, L) int64; attention_mask is 0 at the padding tail
        visual_token_mask, bridge_token_mask,
        text_token_mask, action_token_mask     (1, L) bool
        sample_ids                             (1, L) int64 position of the owning example, -1 = padding
        position_ids                           (3, 1, L) int64 multimodal rotary positions per example
        cu_seqlens                             int32 segment boundaries [0, end_0, ..., end_{N-1}, L];
                                               the padding tail is a segment of its own
        max_seqlen                             int, longest segment
        num_visual_tokens                      (N,) int64
        sample_modality                        (N,) int64, 1 = image, 2 = video
        head_groups                            lists of sample positions that share one head pass
        head_token_indices                     {"indices": LongTensor, "groups": {tuple(group):
                                               {token type: (width, start, count)}}}: the gathers of
                                               `concor.modeling_concor.gather_planned_tokens`
        num_samples                            int N
        packed                                 True
        fill_ratio                             float, real tokens / L

    Every other entry of the row (`example_ids`, `packer_state`) is copied to the batch.

    Args:
        collator: collator of the per-sample entries.
        image_token_id / video_token_id: ids of the image and video placeholder tokens.
        max_tokens: length of a row; the token budget of the packer.
        merge_size: spatial merge factor of the backbone's patch merger.
    """

    def __init__(
        self,
        collator: PaddedCollator,
        image_token_id: int,
        video_token_id: int,
        max_tokens: int,
        merge_size: int = 2,
    ):
        self.collator = collator
        self.image_token_id = int(image_token_id)
        self.video_token_id = int(video_token_id)
        self.max_tokens = int(max_tokens)
        self.merge_size = int(merge_size)

    def __call__(self, row: Mapping) -> dict:
        """`row`: `{"examples": [...], ...}` as yielded by `concor.data.stream.MixtureStream`."""
        examples = row["examples"]
        num_samples = len(examples)
        if num_samples == 0:
            raise ValueError("A packed row needs at least one example.")
        batch = self.collator.collate_samples(examples)

        lengths = np.array([len(example["input_ids"]) for example in examples], dtype=np.int64)
        num_tokens = int(lengths.sum())
        row_length = self.max_tokens
        if num_tokens > row_length:
            raise ValueError(f"The examples of the row have {num_tokens} tokens, more than max_tokens={row_length}.")
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)

        input_ids = np.full((1, row_length), self.collator.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((1, row_length), dtype=np.int64)
        sample_ids = np.full((1, row_length), -1, dtype=np.int64)
        position_ids = np.zeros((3, 1, row_length), dtype=np.int64)
        masks = {key: np.zeros((1, row_length), dtype=bool) for key in self.collator.token_mask_keys}
        num_visual_tokens = np.zeros(num_samples, dtype=np.int64)
        sample_modality = np.zeros(num_samples, dtype=np.int64)

        for index, example in enumerate(examples):
            start, end = int(offsets[index]), int(offsets[index] + lengths[index])
            input_ids[0, start:end] = example["input_ids"]
            attention_mask[0, start:end] = 1
            sample_ids[0, start:end] = index
            for key, mask in masks.items():
                mask[0, start:end] = example[key]
            num_visual_tokens[index] = int(example["visual_token_mask"].sum())
            is_video = example.get("pixel_values_videos") is not None
            sample_modality[index] = MODALITY_VIDEO if is_video else MODALITY_IMAGE
            position_ids[:, 0, start:end] = multimodal_position_ids(
                example["input_ids"],
                self.image_token_id,
                self.video_token_id,
                example.get("image_grid_thw"),
                example.get("video_grid_thw"),
                self.merge_size,
            )
        # The padding tail is a segment of its own; its positions are never read.
        if row_length > num_tokens:
            position_ids[:, 0, num_tokens:] = np.arange(row_length - num_tokens)

        cu_seqlens = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        if row_length > num_tokens:
            cu_seqlens = np.concatenate([cu_seqlens, [row_length]]).astype(np.int32)
        head_groups = group_samples_for_heads(num_visual_tokens.tolist())

        batch["input_ids"] = torch.from_numpy(input_ids)
        batch["attention_mask"] = torch.from_numpy(attention_mask)
        batch["sample_ids"] = torch.from_numpy(sample_ids)
        batch["position_ids"] = torch.from_numpy(position_ids)
        batch["cu_seqlens"] = torch.from_numpy(cu_seqlens)
        batch["max_seqlen"] = int(max(int(lengths.max()), row_length - num_tokens))
        for key, mask in masks.items():
            batch[key] = torch.from_numpy(mask)
        batch["num_visual_tokens"] = torch.from_numpy(num_visual_tokens)
        batch["sample_modality"] = torch.from_numpy(sample_modality)
        batch["head_groups"] = head_groups
        batch["head_token_indices"] = self._plan_head_gathers(head_groups, examples, offsets)
        batch["num_samples"] = num_samples
        batch["packed"] = True
        batch["fill_ratio"] = num_tokens / float(row_length)
        for key, value in row.items():
            if key != "examples":
                batch[key] = value
        return batch

    def _plan_head_gathers(self, head_groups: List[List[int]], examples: Sequence[dict], offsets: np.ndarray) -> dict:
        """Precompute, per head group and token type, the row positions of the tokens to gather.

        `indices` concatenates, for every group and token type, the flat source positions
        of the tokens of the group's samples; when the samples have different numbers of
        tokens, they are followed by the flat destination positions in the zero-padded
        `(group size, width)` output. The plan of a token type is `(width, start, count)`.
        """
        pieces = []
        plans = {}
        cursor = 0
        for group in head_groups:
            plan = {}
            for token_type, mask_key in HEAD_TOKEN_MASKS.items():
                if mask_key not in self.collator.token_mask_keys:
                    continue
                positions = [np.flatnonzero(examples[index][mask_key]) + offsets[index] for index in group]
                width = max(1, max(len(sample_positions) for sample_positions in positions))
                source = np.concatenate(positions)
                count = source.size
                pieces.append(source)
                plan[token_type] = (width, cursor, count)
                cursor += count
                if count < len(group) * width:
                    destination = np.concatenate(
                        [
                            np.arange(len(sample_positions), dtype=np.int64) + row * width
                            for row, sample_positions in enumerate(positions)
                        ]
                    )
                    pieces.append(destination)
                    cursor += count
            plans[tuple(group)] = plan
        return {"indices": torch.from_numpy(np.concatenate(pieces)), "groups": plans}


__all__ = [
    "HEAD_GROUP_RATIO",
    "HEAD_TOKEN_MASKS",
    "MODALITY_IMAGE",
    "MODALITY_VIDEO",
    "PackedCollator",
    "PackerState",
    "SequencePacker",
    "group_samples_for_heads",
    "multimodal_position_ids",
    "select_subset_2d_knapsack",
]
