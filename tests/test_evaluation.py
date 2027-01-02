"""Metrics and post-processing on small hand-made cases."""

import numpy as np
import pytest
import torch

from vlm_grounding.evaluation.concor import ActionEvaluator, ImageEvaluator
from vlm_grounding.evaluation.concor.metrics import correspondence_metrics_from_iou
from vlm_grounding.models.shared.hf.processing_concor import (
    ObjectThresholds,
    decode_image_masks,
    decode_text_spans,
    span_iou,
    suppress_duplicates,
    trim_text_spans,
)


def test_text_spans():
    text = "a dog, and a cat."
    assert trim_text_spans([[1, 6]], text) == [[2, 5]]  # " dog," -> "dog"
    assert span_iou([[0, 4]], [[2, 6]]) == 2 / 6
    assert span_iou([], []) == 0.0


def test_decode_text_spans():
    text = "a dog and a cat"
    offsets = [(0, 1), (1, 5), (5, 9), (9, 11), (11, 15)]
    logits = torch.full((1, 5), -10.0)
    logits[0, 1] = logits[0, 4] = 10.0
    assert decode_text_spans(logits, offsets, text, threshold=0.5) == [[[2, 5], [12, 15]]]


def test_mask_upsampling_modes():
    logits = torch.tensor([[12.0, -2.0, -2.0, -2.0], [3.0, 3.0, 3.0, 3.0]])  # two masks on a 2 x 2 grid
    as_logits = decode_image_masks(logits, (2, 2), (8, 8), threshold=0.45)
    as_probabilities = decode_image_masks(logits, (2, 2), (8, 8), threshold=0.45, upsampling="probabilities")
    assert as_logits.shape == as_probabilities.shape == (2, 8, 8)
    assert as_logits[1].all() and as_probabilities[1].all()  # a constant mask does not depend on the rule
    assert as_logits[0, 0, 0] and as_probabilities[0, 0, 0] and not as_logits[0, -1, -1]
    assert as_logits[0].sum() > as_probabilities[0].sum()  # the boundary of a mask does
    with pytest.raises(ValueError):
        ObjectThresholds(score=0.1, mask_upsampling="pixels")


def test_metrics_of_perfect_and_empty_predictions():
    perfect = correspondence_metrics_from_iou(np.eye(3), np.eye(3))
    assert all(value == 1.0 for value in perfect.values())
    empty = correspondence_metrics_from_iou(np.zeros((3, 0)), np.zeros((3, 0)))
    assert all(value == 0.0 for value in empty.values())
    # One of two predictions is right on both sides: precision 1/2, recall 1/2.
    half = correspondence_metrics_from_iou(np.array([[1.0, 0.0], [0.0, 0.2]]), np.array([[1.0, 0.0], [0.0, 0.9]]))
    assert half["JointF1"] == 0.5 and half["MaskF1"] == 1.0 and half["TextF1"] == 0.5


def test_duplicate_suppression():
    scores = np.array([0.9, 0.8, 0.7])
    span = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mask = np.array([[1.0, 0.1, 0.0], [0.1, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert suppress_duplicates(scores, span, mask, 0.5) == [0, 1, 2]  # same text, different masks: both kept
    assert suppress_duplicates(scores, span, None, 0.5) == [0, 2]  # the text decides alone


def test_evaluators():
    mask = np.zeros((4, 6), dtype=bool)
    mask[:2, :3] = True
    ground_truth = {"text": "a dog", "size": (4, 6), "objects": [{"mask": mask, "text_spans": [[2, 5]]}]}
    evaluator = ImageEvaluator()
    evaluator.update([{"bridge_index": 0, "text_spans": [[2, 5]], "mask": mask}], ground_truth, sample_id=0)
    evaluator.update([], ground_truth, sample_id=1)
    results = evaluator.compute()
    assert results["num_samples"] == 2 and results["JointF1"] == 0.5

    actions = {
        "text": "a dog runs",
        "frame_indices": [0, 1, 2],
        "actions": [{"frames": np.array([True, True, False]), "text_spans": [[6, 10]]}],
    }
    action_evaluator = ActionEvaluator()
    action_evaluator.update([{"text_spans": [[6, 10]], "frames": np.array([True, True, False])}], actions, 0)
    assert action_evaluator.compute()["JointF1"] == 1.0
