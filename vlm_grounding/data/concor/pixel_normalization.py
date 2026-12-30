# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Rescaling and normalization of pixel patches on the device.

The Qwen3.5 processors resize an image or a video, rescale and normalize it to float32
and cut it into flattened patches. The float32 patches are four times larger than the
resized uint8 pixels, and they are what loader workers buffer and send to the training
process. The training preprocessors therefore run the processors with
`do_rescale=False, do_normalize=False`, which gives uint8 patches, and `GpuPatchNormalizer`
applies the missing step on the device, in the training step.

It calls the processor's own `rescale_and_normalize`. This is an elementwise float32
operation and cutting patches only permutes values, so the result holds the same bits as
the patches the processor returns when it normalizes itself.
"""

from __future__ import annotations

from typing import Dict

import torch


class GpuPatchNormalizer:
    """uint8 patches -> the float32 patches of the processor, on the device of the patches.

    Args:
        processor: the Qwen3.5 image or video processor that produced the patches.
    """

    def __init__(self, processor):
        self.processor = processor
        self.patch_size = int(processor.patch_size)
        self.temporal_patch_size = int(processor.temporal_patch_size)
        # Arguments of `rescale_and_normalize`: do_rescale, rescale_factor, do_normalize, mean, std.
        self._arguments = (
            True,
            processor.rescale_factor,
            True,
            tuple(processor.image_mean),
            tuple(processor.image_std),
        )

    @torch.no_grad()
    def __call__(self, patches: torch.Tensor) -> torch.Tensor:
        """`(N, C * temporal_patch_size * P * P)` uint8 tensor -> float32 tensor of the same shape."""
        num_patches = patches.shape[0]
        # (N, C * temporal_patch_size * P * P) -> (N, C, temporal_patch_size * P, P): channels at dim -3.
        patches = patches.view(num_patches, -1, self.temporal_patch_size * self.patch_size, self.patch_size)
        return self.processor.rescale_and_normalize(patches, *self._arguments).reshape(num_patches, -1)


def pixel_normalizers(processor) -> Dict[str, GpuPatchNormalizer]:
    """The normalizers of the image and video patches of a `ConCorProcessor`, by modality."""
    normalizers = {"image": GpuPatchNormalizer(processor.image_processor)}
    if processor.video_processor is not None:
        normalizers["video"] = GpuPatchNormalizer(processor.video_processor)
    return normalizers


__all__ = ["GpuPatchNormalizer", "pixel_normalizers"]
