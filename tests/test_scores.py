"""The correspondence score: the presence probability, or the geometric mean with the alignment probability."""

import numpy as np
import pytest
import torch

from vlm_grounding.models.shared.hf.processing_concor import (
    ActionThresholds,
    action_correspondences,
    correspondence_scores,
    decode_action_correspondences,
)


def test_score_is_the_geometric_mean_for_a_head_with_quality():
    probabilities = np.array([0.04, 0.25, 0.81], dtype=np.float32)
    assert np.allclose(correspondence_scores(probabilities, quality_head=True), [0.2, 0.5, 0.9])
    assert np.array_equal(correspondence_scores(probabilities, quality_head=False), probabilities.astype(np.float64))


@pytest.mark.parametrize("score,probability", [(0.2, 0.04), (0.15, 0.0225), (0.01, 0.0001)])
def test_score_threshold_keeps_the_tokens_of_the_squared_probability_threshold(score, probability):
    """A score threshold `t` keeps exactly the tokens whose presence x alignment reaches `t * t`."""
    rng = np.random.RandomState(0)
    # Probabilities around the threshold, among them the two float32 neighbours of the boundary.
    boundary = np.float32(probability)
    values = np.concatenate(
        [
            rng.uniform(0.5 * probability, 1.5 * probability, 2000).astype(np.float32),
            [np.nextafter(boundary, np.float32(0)), boundary, np.nextafter(boundary, np.float32(1))],
        ]
    ).astype(np.float32)
    num_tokens = len(values)
    arguments = dict(
        text="x",
        token_char_offsets=[(0, 1)],
        token_unit="action",
    )
    frames = np.ones((num_tokens, 2), dtype=np.float32)
    text_logits = np.full((num_tokens, 1), 5.0, dtype=np.float32)
    with_quality = decode_action_correspondences(
        values,
        frames,
        text_logits,
        thresholds=ActionThresholds(score, 0.5, 0.5, nms_iou=0.0),
        quality_head=True,
        **arguments,
    )
    plain = decode_action_correspondences(
        values, frames, text_logits, thresholds=ActionThresholds(probability, 0.5, 0.5, nms_iou=0.0), **arguments
    )
    assert [action["action_index"] for action in with_quality] == [action["action_index"] for action in plain]
    assert len(plain) == int((values >= boundary).sum()) > 0
    for scored, raw in zip(with_quality, plain):
        assert scored["score"] == pytest.approx(np.sqrt(raw["score"]), rel=1e-12)


def test_action_decoding_reports_the_score_and_keeps_the_ranking():
    logits = torch.logit(torch.tensor([0.81, 0.0001, 0.36]))
    temporal = torch.full((3, 4), 3.0)
    text_logits = torch.tensor([[4.0, -4.0, -4.0], [-4.0, 4.0, -4.0], [-4.0, -4.0, 4.0]])
    actions = action_correspondences(
        logits,
        text_logits,
        temporal,
        num_frames=4,
        text="abc",
        token_char_offsets=[(0, 1), (1, 2), (2, 3)],
        thresholds=ActionThresholds(score=0.5, temporal=0.5, text=0.5),
        quality_head=True,
    )
    assert [action["action_index"] for action in actions] == [0, 2]
    assert [round(action["score"], 4) for action in actions] == [0.9, 0.6]
