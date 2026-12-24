"""Training losses of ConCor-1 and ConCor-2."""

from concor.losses.action import action_presence_loss, action_temporal_mask_loss
from concor.losses.criterion import (
    LOSS_NORMALIZATIONS,
    ConCorCriterion,
    LossOutput,
    LossWeights,
    summarize_diagnostics,
)
from concor.losses.point_mask import point_mask_loss, point_sample, sample_uncertain_points
from concor.losses.presence import (
    action_quality_targets,
    object_quality_targets,
    presence_bce_loss,
    presence_quality_loss,
    quality_owners,
)
from concor.losses.targets import SUPERVISION_TERMS, bridge_owners, supervision_valid_masks
from concor.losses.text import text_mask_loss

__all__ = [
    "LOSS_NORMALIZATIONS",
    "SUPERVISION_TERMS",
    "ConCorCriterion",
    "LossOutput",
    "LossWeights",
    "action_presence_loss",
    "action_quality_targets",
    "action_temporal_mask_loss",
    "bridge_owners",
    "object_quality_targets",
    "point_mask_loss",
    "point_sample",
    "presence_bce_loss",
    "presence_quality_loss",
    "quality_owners",
    "sample_uncertain_points",
    "summarize_diagnostics",
    "supervision_valid_masks",
    "text_mask_loss",
]
