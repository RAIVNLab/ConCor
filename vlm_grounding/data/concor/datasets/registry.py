# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Dataset names: what mixture and evaluation files refer to.

A *source* is one released annotation file per split (`train/<source>.parquet`,
`validation/<source>.parquet`) together with the media folder its rows point into. A
dataset name selects a source and how its samples are built:

    <source>                                   caption-style sources: the text is a caption or a
                                               referring expression, e.g. `coconut_pancap`, `vicas`
    <source>/<text mode>                       category-list sources, e.g. `coco/vocabulary`
    <source>/<text mode>/<augmentation>        with an augmentation, e.g. `coco/vocabulary/collage`

Text modes of a category-list source:

    present      the categories of the sample
    vocabulary   the whole vocabulary of the source; absent categories are negatives
    pos_neg      a random subset of the present categories and random absent ones

Augmentations (training only): `collage`, `crop`, `flip`.

    dataset = build_dataset("coco/vocabulary/collage", "train", paths)
    sample = dataset.get(0, rng)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from vlm_grounding.data.concor.datasets.base import GroundingDataset
from vlm_grounding.data.concor.paths import DataPaths

SPLITS: Tuple[str, ...] = ("train", "validation")
TEXT_MODES: Tuple[str, ...] = ("present", "vocabulary", "pos_neg")
AUGMENTATIONS: Tuple[str, ...] = ("collage", "crop", "flip")

# Kinds of sources and the module that implements each.
IMAGE_CAPTION = "image_caption"
IMAGE_CATEGORY = "image_category"
VIDEO_CAPTION = "video_caption"
VIDEO_ACTION = "video_action"
VIDEO_CATEGORY = "video_category"
CATEGORY_KINDS = (IMAGE_CATEGORY, VIDEO_CATEGORY)


@dataclass(frozen=True)
class DatasetSource:
    """One released annotation source.

    Attributes:
        kind: which dataset class reads the source.
        media: key of its media folder in the data-paths file.
        splits: the splits that are released.
        options: arguments of the dataset class that are specific to the source.
        text_modes: text modes of a category-list source. A source whose images are
            labelled with free-form names has no vocabulary and supports `present` only.
        augmentations: augmentations of a category-list source.
        crop_base_text_mode: text mode in which the uncropped sample of a `crop`
            augmentation is built; `None` uses the text mode of the crop itself. It only
            decides the order of the random draws of a cropped sample.
    """

    kind: str
    media: str
    splits: Tuple[str, ...] = ("train",)
    options: Mapping[str, Any] = field(default_factory=dict)
    text_modes: Tuple[str, ...] = TEXT_MODES
    augmentations: Tuple[str, ...] = AUGMENTATIONS
    crop_base_text_mode: Optional[str] = "present"


# Images with few and with many instances are drawn equally often: a sample first draws a
# bucket of the number of instances, then an image of that bucket.
_PIXMO_BUCKETS = (0, 8, 16, 24, 32, 40, 48, 56, 64)  # 0, 1-8, ..., 57-64 instances
_SA1B_BUCKETS = (1, 2, 3, 5, None)  # 1, 2, 3, 4-5, 6 or more instances

SOURCES: Dict[str, DatasetSource] = {
    # ── images with captions or referring expressions ──
    "coconut_pancap": DatasetSource(IMAGE_CAPTION, "coco", SPLITS),
    "groundedref": DatasetSource(IMAGE_CAPTION, "coco", SPLITS),
    "goldg_flickr30k": DatasetSource(IMAGE_CAPTION, "flickr30k"),
    "goldg_gqa": DatasetSource(IMAGE_CAPTION, "gqa"),
    "gpic": DatasetSource(IMAGE_CAPTION, "gpic"),
    "flickr30k": DatasetSource(IMAGE_CAPTION, "flickr30k", ("validation",)),
    # ── images with category lists ──
    "coco": DatasetSource(IMAGE_CATEGORY, "coco", SPLITS),
    "lvis_minival": DatasetSource(IMAGE_CATEGORY, "coco", ("validation",)),
    "coconut": DatasetSource(IMAGE_CATEGORY, "objects365"),
    "ade20k": DatasetSource(IMAGE_CATEGORY, "ade20k", options={"negative_count": "large_vocabulary"}),
    "entityseg": DatasetSource(IMAGE_CATEGORY, "entityseg", SPLITS, crop_base_text_mode=None),
    "entityseg_160": DatasetSource(IMAGE_CATEGORY, "entityseg", SPLITS, crop_base_text_mode=None),
    "pixmo_points": DatasetSource(
        IMAGE_CATEGORY,
        "pixmo",
        options={"draw_separators": True, "bucket_bounds": _PIXMO_BUCKETS, "allow_zero_instances": True},
        text_modes=("present",),
        augmentations=("crop", "flip"),
    ),
    "sa1b": DatasetSource(
        IMAGE_CATEGORY,
        "sa1b",
        options={"draw_separators": True, "bucket_bounds": _SA1B_BUCKETS},
        text_modes=("present",),
        augmentations=("crop", "flip"),
    ),
    "roboflow_vl_100": DatasetSource(
        IMAGE_CATEGORY, "roboflow_vl_100", options={"draw_separators": True}, text_modes=("present",), augmentations=()
    ),
    "fsc147": DatasetSource(IMAGE_CATEGORY, "fsc147", text_modes=("present",), augmentations=("flip",)),
    # ── videos with captions: objects and actions ──
    "vicas": DatasetSource(VIDEO_CAPTION, "vicas", SPLITS, {"has_actions": True}),
    "viposeg_cap": DatasetSource(VIDEO_CAPTION, "viposeg", SPLITS, {"has_actions": True}),
    "vidstg_cap": DatasetSource(VIDEO_CAPTION, "vidstg", options={"has_actions": True}),
    "sav": DatasetSource(VIDEO_CAPTION, "sav", options={"has_actions": True}),
    # ── videos with referring expressions (GroundedRef-Video) ──
    "revos": DatasetSource(VIDEO_CAPTION, "revos", SPLITS, {"allow_zero_instances": True}),
    "ref_ytvos": DatasetSource(VIDEO_CAPTION, "ref_ytvos", SPLITS, {"allow_zero_instances": True}),
    # ── videos with captions: actions only ──
    "omtg": DatasetSource(VIDEO_ACTION, "omtg"),
    "rdcap": DatasetSource(VIDEO_ACTION, "rdcap"),
    "coin": DatasetSource(VIDEO_ACTION, "coin"),
    "eventlens": DatasetSource(VIDEO_ACTION, "eventlens"),
    "qvhighlights": DatasetSource(VIDEO_ACTION, "qvhighlights"),
    "egvqa": DatasetSource(VIDEO_ACTION, "egvqa"),
    "videoloom": DatasetSource(VIDEO_ACTION, "videoloom"),
    "longvale": DatasetSource(VIDEO_ACTION, "longvale"),
    # ── videos with category lists ──
    "sa_fari": DatasetSource(VIDEO_CATEGORY, "sa_fari", SPLITS),
    "ytvis": DatasetSource(VIDEO_CATEGORY, "ytvis", SPLITS),
    "lvvis": DatasetSource(VIDEO_CATEGORY, "lvvis", SPLITS),
    "viposeg": DatasetSource(VIDEO_CATEGORY, "viposeg"),
    "ovis": DatasetSource(VIDEO_CATEGORY, "ovis"),
}


def parse_dataset_name(name: str) -> Tuple[str, str, str]:
    """Split a dataset name into `(source, text mode, augmentation)`; missing parts are `""`."""
    parts = name.split("/")
    source = parts[0]
    if source not in SOURCES:
        raise KeyError(f"Unknown dataset {name!r}: no source {source!r}. Sources: {', '.join(sorted(SOURCES))}.")
    spec = SOURCES[source]
    if spec.kind not in CATEGORY_KINDS:
        if len(parts) != 1:
            raise KeyError(f"Unknown dataset {name!r}: {source!r} is a caption-style source and takes no text mode.")
        return source, "", ""
    text_mode = parts[1] if len(parts) > 1 else ""
    augmentation = parts[2] if len(parts) > 2 else ""
    if len(parts) > 3 or text_mode not in spec.text_modes or (augmentation and augmentation not in spec.augmentations):
        raise KeyError(
            f"Unknown dataset {name!r}: {source} is a category-list source, named "
            f"{source}/<text mode>[/<augmentation>] with a text mode of {spec.text_modes} and an augmentation of "
            f"{spec.augmentations}."
        )
    return source, text_mode, augmentation


def is_video_dataset(name: str) -> bool:
    """Whether the samples of a dataset are videos."""
    return SOURCES[parse_dataset_name(name)[0]].kind in (VIDEO_CAPTION, VIDEO_ACTION, VIDEO_CATEGORY)


def build_dataset(name: str, split: str, paths: DataPaths) -> GroundingDataset:
    """Build the dataset `name` for a split.

    Args:
        name: dataset name (see the module documentation).
        split: `"train"` or `"validation"`.
        paths: locations of the annotation files and of the media (`vlm_grounding.data.concor.paths`).

    The annotation file is `<paths.annotations>/<split>/<source>.parquet`, and a category
    list of a video source reads its vocabulary from `vocabularies/<source>.json`.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    source_name, text_mode, augmentation = parse_dataset_name(name)
    source = SOURCES[source_name]
    if split not in source.splits:
        raise ValueError(f"{source_name} has no {split} split (released: {', '.join(source.splits)}).")
    if split == "validation" and (augmentation or text_mode not in ("", "vocabulary")):
        raise ValueError(f"{name!r}: a validation set is not augmented and lists the whole vocabulary.")

    annotation_file = paths.annotation_file(f"{split}/{source_name}.parquet")
    media_root = paths.media_root(source.media)
    options = dict(source.options)

    if source.kind == IMAGE_CAPTION:
        from vlm_grounding.data.concor.datasets.image_caption import ImageCaptionDataset

        return ImageCaptionDataset(annotation_file, media_root, split, name=name)

    if source.kind == VIDEO_CAPTION:
        from vlm_grounding.data.concor.datasets.video_caption import VideoCaptionDataset

        return VideoCaptionDataset(annotation_file, media_root, split, name=name, **options)

    if source.kind == VIDEO_ACTION:
        from vlm_grounding.data.concor.datasets.video_caption import VideoActionDataset

        return VideoActionDataset(annotation_file, media_root, split, name=name)

    if source.kind == VIDEO_CATEGORY:
        from vlm_grounding.data.concor.datasets import video_augmentation
        from vlm_grounding.data.concor.datasets.video_category import VideoCategoryDataset

        def video_base(base_text_mode: str, base_name=None) -> VideoCategoryDataset:
            return VideoCategoryDataset(
                annotation_file,
                media_root,
                split,
                vocabulary_file=paths.annotation_file(f"vocabularies/{source_name}.json"),
                text_mode=base_text_mode,
                name=base_name,
            )

        if not augmentation:
            return video_base(text_mode, name)
        if augmentation == "flip":
            return video_augmentation.VideoFlipDataset(video_base(text_mode), name=name)
        if augmentation == "crop":
            return video_augmentation.VideoCropDataset(video_base(text_mode), name=name)
        # A collage composes the clips first and writes the text of the whole canvas afterwards.
        return video_augmentation.VideoCollageDataset(video_base("present"), text_mode=text_mode, name=name)

    from vlm_grounding.data.concor.datasets import image_augmentation
    from vlm_grounding.data.concor.datasets.image_category import ImageCategoryDataset

    def base(base_text_mode: str, base_name=None) -> ImageCategoryDataset:
        return ImageCategoryDataset(
            annotation_file, media_root, split, text_mode=base_text_mode, name=base_name, **options
        )

    if not augmentation:
        return base(text_mode, name)
    if augmentation == "flip":
        return image_augmentation.FlipDataset(base(text_mode), name=name)
    if augmentation == "collage":
        # A collage composes the images first and writes the text of the whole canvas afterwards.
        return image_augmentation.CollageDataset(base("present"), text_mode=text_mode, name=name)
    return image_augmentation.CropDataset(base(source.crop_base_text_mode or text_mode), text_mode=text_mode, name=name)


def dataset_names(split: str = "train") -> List[str]:
    """Every dataset name that can be built for a split, without the augmented variants."""
    names = []
    for source_name, source in SOURCES.items():
        if split not in source.splits:
            continue
        if source.kind not in CATEGORY_KINDS:
            names.append(source_name)
        elif split == "validation":
            names.append(f"{source_name}/vocabulary")
        else:
            names.extend(f"{source_name}/{text_mode}" for text_mode in source.text_modes)
    return names


__all__ = [
    "AUGMENTATIONS",
    "SOURCES",
    "SPLITS",
    "TEXT_MODES",
    "DatasetSource",
    "build_dataset",
    "dataset_names",
    "is_video_dataset",
    "parse_dataset_name",
]
