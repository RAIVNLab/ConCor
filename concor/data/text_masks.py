# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Ground-truth text masks: which text tokens the character spans of a correspondence cover."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def build_text_mask_labels(
    token_char_offsets: Sequence[Tuple[int, int]],
    text_spans: Sequence[Sequence[Tuple[int, int]]],
    indices: Sequence[int],
) -> np.ndarray:
    """Text-token labels of a list of correspondences.

    A token is positive for a correspondence iff it overlaps one of its character spans.

    Args:
        token_char_offsets: character span `(start, end)`, end exclusive, of every text token.
        text_spans: per correspondence, its character spans `(start, end)`, end exclusive.
        indices: for every output row, the entry of `text_spans` it describes. An index
            beyond the list gives an all-zero row.

    Returns:
        `(len(indices), num_text_tokens)` float32 of 0 / 1.
    """
    labels = np.zeros((len(indices), len(token_char_offsets)), dtype=np.float32)
    for row, index in enumerate(indices):
        spans = text_spans[index] if index < len(text_spans) else []
        for span_start, span_end in spans:
            for column, (token_start, token_end) in enumerate(token_char_offsets):
                if token_start < span_end and token_end > span_start:
                    labels[row, column] = 1.0
    return labels


__all__ = ["build_text_mask_labels"]
