# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Category-list video datasets: a video and a list of category names grounded to masklets.

One annotation row is one video with its masklets (an object mask per frame):

    video_key                  frames folder relative to the media root, or a video file
    video_id                   id of the video in the source annotation
    height, width              size of the annotated frames
    fps                        frame rate of the listed frames
    num_frames                 number of listed frames
    frame_names_json           ["<name>", ...]; frame i is the file <video_key>/<name>.jpg
    frame_indices_json         optional; set for rows read from a video file: the index of
                               every listed frame in the file
    instances_json             [{"id", "category_name", "segmentations": [RLE or null, ...]}]
                               with one COCO RLE per listed frame, null where the object is
                               not visible
    negative_categories_json   optional; sorted categories verified to be absent from the video

The text of a sample is a list of category names (`vlm_grounding.data.concor.datasets.category_text`).
Every masklet whose category is in the text is one instance, grounded to the span of its
category name; a category without masklet is a negative. The category vocabulary of a
dataset is a JSON list of names in a separate file.
"""

from __future__ import annotations

import json
import os
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq

from vlm_grounding.data.concor.datasets.base import GroundingDataset, read_annotation_rows, resolve_media_path
from vlm_grounding.data.concor.datasets.category_text import join_categories

# How the text of a sample is chosen.
#   present     the categories of the video
#   vocabulary  the whole vocabulary of the dataset
#   pos_neg     a random subset of the categories of the video and random absent categories
TEXT_MODES = ("present", "vocabulary", "pos_neg")

REQUIRED_COLUMNS = (
    "video_key",
    "video_id",
    "height",
    "width",
    "fps",
    "num_frames",
    "frame_names_json",
    "instances_json",
)
OPTIONAL_COLUMNS = ("frame_indices_json", "negative_categories_json")


def sample_positive_negative_categories(
    present: Sequence[str], negative_pool: Sequence[str], rng: np.random.RandomState
) -> Tuple[List[str], Set[str]]:
    """Sample present categories and absent categories for the text of a sample.

    Draws 1 to `len(present)` of the present categories and 0 to
    `min(len(present), len(negative_pool))` of the absent ones, and shuffles them.

    Args:
        present: categories of the sample (at least one).
        negative_pool: categories that are absent from the sample.

    Returns:
        `(categories, positives)`: the categories in text order, and the sampled present
        categories.
    """
    num_positives = int(rng.randint(1, len(present) + 1))
    positives = [str(category) for category in rng.choice(present, size=num_positives, replace=False)]
    max_negatives = min(len(present), len(negative_pool))
    num_negatives = int(rng.randint(0, max_negatives + 1)) if max_negatives > 0 else 0
    negatives = (
        [str(category) for category in rng.choice(negative_pool, size=num_negatives, replace=False)]
        if num_negatives > 0
        else []
    )
    categories = positives + negatives
    rng.shuffle(categories)
    return categories, set(positives)


def read_vocabulary(vocabulary_file: str) -> List[str]:
    """Sorted category names of a vocabulary file (a JSON list of strings)."""
    if not os.path.isfile(vocabulary_file):
        raise FileNotFoundError(
            f"Vocabulary file not found: {vocabulary_file}. Download the ConCor data and set "
            "`annotations` in the data paths YAML (see docs/DATA.md)."
        )
    with open(vocabulary_file) as handle:
        return sorted(json.load(handle))


def default_dataset_name(annotation_file: str, *parts: str) -> str:
    """`<annotation file name without extension>/<part>/...`, the naming of category-list datasets."""
    return "/".join((os.path.splitext(os.path.basename(annotation_file))[0],) + parts)


class VideoCategoryDataset(GroundingDataset):
    """A video and a list of category names, with one instance per masklet of a listed category.

    Used for SA-FARI, YouTube-VIS, LV-VIS, VIPOSeg and OVIS.

    The text depends on `text_mode`:

    * `"present"`: the categories of the video.
    * `"vocabulary"`: the whole vocabulary; categories without masklet are negatives.
    * `"pos_neg"`: a random subset of the categories of the video, whose masklets are the
      instances, and random absent categories. Absent categories come from the list of
      verified-absent categories of the video when the annotation has one, and from the
      rest of the vocabulary otherwise.

    For `"present"` and `"vocabulary"` the categories are shuffled on the training split
    and alphabetical on the validation split.

    A sample is `{"video", "text", "instances", "text_spans", "actions", "metadata"}` with
    `instances[i] = {"id", "category_name", "segmentations": [RLE or None per frame]}`,
    `text_spans[i] = [(start, end)]`, the span of the category of instance `i`,
    `actions = None` and `metadata = {"video_id", "video_key"}`.

    Args:
        annotation_file: released parquet file of the dataset.
        media_root: folder that the `video_key` of a row is relative to.
        split: `"train"` or `"validation"`.
        vocabulary_file: JSON file with the category names of the dataset.
        text_mode: one of `TEXT_MODES`.
        name: dataset name; defaults to `<annotation file name>/<text_mode>`.

    Attributes:
        vocabulary: sorted category names.
        has_negative_lists: whether the rows list verified-absent categories.
    """

    def __init__(
        self,
        annotation_file: str,
        media_root: str,
        split: str = "train",
        *,
        vocabulary_file: str,
        text_mode: str = "vocabulary",
        name: Optional[str] = None,
    ):
        if text_mode not in TEXT_MODES:
            raise ValueError(f"Unknown text mode {text_mode!r}; expected one of {TEXT_MODES}.")
        super().__init__(name or default_dataset_name(annotation_file, text_mode), split)
        self.media_root = media_root
        self.text_mode = text_mode
        self.vocabulary = read_vocabulary(vocabulary_file)

        stored_columns = pq.read_schema(annotation_file).names if os.path.isfile(annotation_file) else ()
        optional_columns = tuple(column for column in OPTIONAL_COLUMNS if column in stored_columns)
        self.data = read_annotation_rows(annotation_file, columns=REQUIRED_COLUMNS + optional_columns)
        self.has_negative_lists = "negative_categories_json" in optional_columns

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The sample of row `index`; `rng` orders or samples the categories of the text."""
        row = self.data[index]
        instances = json.loads(row["instances_json"])
        present = sorted({instance["category_name"] for instance in instances})
        categories, grounded = self.select_categories(self.text_mode, present, [row], rng)
        text, spans = join_categories(categories)
        instances = [instance for instance in instances if instance["category_name"] in grounded]
        return {
            "video": self.video(row),
            "text": text,
            "instances": instances,
            "text_spans": [[spans[instance["category_name"]]] for instance in instances],
            "actions": None,
            "metadata": {"video_id": row["video_id"], "video_key": row["video_key"]},
        }

    def select_categories(
        self, text_mode: str, present: Sequence[str], rows: Sequence[dict], rng: np.random.RandomState
    ) -> Tuple[List[str], Set[str]]:
        """Choose the categories of the text of a sample.

        Args:
            text_mode: one of `TEXT_MODES`.
            present: sorted categories of the instances of the sample.
            rows: annotation rows of the clips of the sample (several for a collage).

        Returns:
            `(categories, grounded)`: the categories in text order, and the categories
            whose instances are kept.
        """
        if text_mode == "pos_neg":
            return sample_positive_negative_categories(present, self.negative_pool(present, rows), rng)
        categories = list(present) if text_mode == "present" else list(self.vocabulary)
        if self.split == "train":
            rng.shuffle(categories)
        return categories, set(present)

    def negative_pool(self, present: Sequence[str], rows: Sequence[dict]) -> List[str]:
        """Sorted categories that are absent from a sample made of the clips of `rows`.

        With lists of verified-absent categories, a category must be listed by every clip;
        otherwise every category of the vocabulary that is not present qualifies.
        """
        if self.has_negative_lists:
            absent = set.intersection(*(set(json.loads(row["negative_categories_json"])) for row in rows))
        else:
            absent = set(self.vocabulary)
        return sorted(absent - set(present))

    def video(self, row: dict) -> dict:
        """The `video` entry of a sample: where the frames of the clip of `row` are."""
        frame_names = json.loads(row["frame_names_json"])
        media_path = resolve_media_path(self.media_root, row["video_key"])
        video = {
            "frames_dir": media_path,
            "frame_names": frame_names,
            "num_frames": len(frame_names),
            "fps": float(row["fps"]),
            "height": int(row["height"]),
            "width": int(row["width"]),
        }
        frame_indices = row.get("frame_indices_json")
        if frame_indices is not None:
            # The row is read from a video file that holds exactly the listed frames, in order.
            if json.loads(frame_indices) != list(range(len(frame_names))):
                raise ValueError(f"{row['video_key']}: the listed frames must be the frames 0..n-1 of the video file.")
            video["frames_dir"] = os.path.dirname(media_path)
            video["video_path"] = media_path
        return video


__all__ = [
    "TEXT_MODES",
    "VideoCategoryDataset",
    "default_dataset_name",
    "read_vocabulary",
    "sample_positive_negative_categories",
]
