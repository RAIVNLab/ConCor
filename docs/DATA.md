# ConCor data

For a single [prediction](INFERENCE.md#command-line), you only need an image or video and text.
For GAM, see [data preparation](GAM.md#data) and the [path template](../configs/data/gam.yaml).

The training and evaluation data of ConCor-1 and ConCor-2 has two parts:

* **Annotations**, released as [`UWGZQ/ConCor-2-Data`](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data): one parquet
  file per source and split, with the texts, the text spans, the instance masks (inline COCO RLE) and the action
  segments.
* **Media** (images and videos), which is not redistributed. You download it from the original sources, follow their
  terms, and tell the code where it is.

```bash
hf download UWGZQ/ConCor-2-Data --repo-type dataset --local-dir /data/ConCor-2-Data
```

```
ConCor-2-Data/
├── train/<source>.parquet
├── validation/<source>.parquet
└── vocabularies/<source>.json          # category names of the video category-list sources
```

[`configs/data/paths.yaml`](../configs/data/paths.yaml) names the annotation folder and one folder per media source.
Only the sources of the datasets you use are needed: evaluating on COCO needs `coco`, nothing else.

```bash
python tools/visualize_data.py --list                                             # dataset names
python tools/visualize_data.py --dataset coconut_pancap --split validation --index 0 --output sample.png
```

## Train on one dataset

The [ViCaS walkthrough](QUICKSTART.md#train-and-evaluate-on-vicas) selects six clips, extracts
frames and evaluates a two-step checkpoint. For training alone, use `--source vicas --splits train`
so the extractor only reads `train/vicas.parquet`. ViCaS requires `ffmpeg` on your `PATH`.

For a short run, choose one row and set `annotations` and the corresponding `media` entry in
[paths.yaml](../configs/data/paths.yaml).

| Example | File under `annotations` | Media |
|---|---|---|
| [ConCor-1](QUICKSTART.md#concor-1) | `train/coconut_pancap.parquet` | `coco` · [COCO training images](#media) |
| [ConCor-2](QUICKSTART.md#concor-2) | `train/vicas.parquet` | `vicas` · [ViCaS frames](#videos-whose-frames-are-extracted) |

Save the following as `configs/data/mixtures/quick.local.yaml`. For the video example, replace
`coconut_pancap` with `vicas`.

```yaml
groups:
  example:
    weight: 1.0
    datasets:
      coconut_pancap: 1.0
```

Set `data.mixture=configs/data/mixtures/quick.local.yaml` on the [training command](TRAINING.md).
Omit that override to use the full mixture.

## Dataset names

Mixture files ([`configs/data/mixtures/`](../configs/data/mixtures)) and evaluation files refer to datasets by name:

| Name | Meaning |
|---|---|
| `<source>` | caption-style source: the text is a caption or a referring expression (`coconut_pancap`, `vicas`) |
| `<source>/<text mode>` | category-list source (`coco/vocabulary`) |
| `<source>/<text mode>/<augmentation>` | with `collage`, `crop` or `flip` (training only) |

Text modes of a category-list source: `present` lists the categories of the sample, `vocabulary` the whole vocabulary of
the source (absent categories are negatives), `pos_neg` a random subset of the present categories plus random absent
ones. Category texts join the names with `" . "`.

## Sources

`C1` / `C2`: used to train ConCor-1 / ConCor-2. `Eval`: evaluation benchmark. Rows are train / validation.

### Images

| Source | Rows | Use | Text | Masks | Media key |
|---|---|---|---|---|---|
| `coconut_pancap` | 100,052 / 2,213 | C1 C2 Eval | panoptic captions | COCONut | `coco` |
| `groundedref` | 60,212 / 2,025 | C1 C2 Eval | captions and referring expressions | COCO panoptic; SAM 3 for context objects of the validation set | `coco` |
| `goldg_flickr30k` | 110,105 / - | C1 C2 | GoldG phrase-grounding captions | SAM 3 from the GoldG boxes | `flickr30k` |
| `goldg_gqa` | 382,169 / - | C1 C2 | GoldG phrase-grounding captions | SAM 3 from the GoldG boxes | `gqa` |
| `gpic` | 28,739 / - | C2 | captions | SAM 3 | `gpic` |
| `flickr30k` | - / 2,002 | Eval | Flickr30k Entities captions | SAM 3 from the annotated boxes | `flickr30k` |
| `coco` | 117,266 / 4,952 | C1 C2 Eval | 80 categories | COCO instances | `coco` |
| `lvis_minival` | - / 4,726 | Eval | 802 categories | LVIS v1 | `coco` |
| `coconut` | 345,631 / - | C1 C2 | 133 categories | COCONut (Objects365 images) | `objects365` |
| `ade20k` | 25,574 / - | C1 C2 | 3,490 categories | ADE20K | `ade20k` |
| `entityseg` | 8,982 / 1,324 | C2 Eval | 206 categories | EntitySeg | `entityseg` |
| `entityseg_160` | 8,054 / 1,190 | C1 Eval | 160 categories | EntitySeg | `entityseg` |
| `pixmo_points` | 56,831 / - | C1 C2 | PixMo Points labels | SAM 3 | `pixmo` |
| `sa1b` | 71,077 / - | C1 C2 | concept labels | SAM 3 | `sa1b` |
| `roboflow_vl_100` | 92,919 / - | C1 C2 | Roboflow class names | SAM 3 from the source boxes | `roboflow_vl_100` |
| `fsc147` | 4,430 / - | C2 | one class per image | SAM 3 from the FSC-147 dots | `fsc147` |

`entityseg_160` is the EntitySeg version that ConCor-1 was trained and evaluated on; `entityseg` is the one of ConCor-2.

### Videos

| Source | Rows | Use | Text | Annotation | Media key |
|---|---|---|---|---|---|
| `vicas` | 12,116 / 704 | C2 Eval | captions | objects and actions | `vicas` |
| `viposeg_cap` | 2,729 / 344 | C2 Eval | captions | objects and actions | `viposeg` |
| `vidstg_cap` | 5,080 / - | C2 | captions | objects and actions | `vidstg` |
| `sav` | 49,023 / - | C2 | captions | objects and actions | `sav` |
| `revos` | 23,050 / 558 | C2 Eval | referring expressions | objects | `revos` |
| `ref_ytvos` | 11,760 / 372 | C2 Eval | referring expressions | objects | `ref_ytvos` |
| `omtg`, `rdcap`, `coin`, `eventlens`, `qvhighlights`, `egvqa`, `videoloom`, `longvale` | 32,438, 23,961, 6,660, 167,597, 11,055, 5,402, 8,656, 47,242 / - | C2 | captions | actions only | same as the source |
| `sa_fari` | 10,774 / 832 | C2 Eval | 113 categories | objects | `sa_fari` |
| `ytvis` | 2,985 / 421 | C2 Eval | 40 categories | objects | `ytvis` |
| `lvvis` | 3,054 / 836 | C2 Eval | 1,196 categories | objects | `lvvis` |
| `viposeg` | 2,800 / - | C2 | 90 categories | objects | `viposeg` |
| `ovis` | 607 / - | C2 | 25 categories | objects | `ovis` |

GroundedRef-Video is the union of the `revos` and `ref_ytvos` validation sets.

## Annotation format

Every file starts with the identity columns `dataset`, `split`, the media key of the row (`image_key` or `video_key`,
relative to the media folder), an id, `height` and `width`. JSON-valued columns are strings named `*_json`. Masks are
COCO RLE `{"size": [h, w], "counts": "..."}`, or polygons where the source has polygons. Character spans are
`[start, end)` offsets into the text.

| Kind | Columns |
|---|---|
| image, caption | `caption`; `groups_json` = `[{"char_spans", "text", "instance_ids"}]`; `masks_json` = `{instance id: mask}` |
| image, categories | `instances_json` = `[{"category_name", "segmentation"}]` |
| video, caption | `fps`, `num_frames`, `frame_names_json`; `caption`; `groups_json`; `masklets_json` = `{instance id: [mask or null per frame]}`; `actions_json` = `[{"char_spans", "text", "frame_spans"}]` |
| video, categories | `fps`, `num_frames`, `frame_names_json`; `instances_json` = `[{"id", "category_name", "segmentations": [mask or null per frame]}]`; `negative_categories_json` where the source verifies absent categories |

A video row lists its annotated frames in `frame_names_json`: frame `i` is the file
`<media folder>/<video_key>/<frame_names[i]>.jpg`, and `fps` is the frame rate of that list. `frame_spans` of an action
are inclusive positions in the list. `actions_json` is `null` when a row carries no action annotation and `[]` when it
is annotated and shows no action. A row without `frame_names_json` (or with `frame_indices_json`) reads frames by index
from the video file `video_key`.

## Media

| Media key | Download | Layout under the folder |
|---|---|---|
| `coco` | [COCO](https://cocodataset.org/#download) `train2017.zip`, `val2017.zip`; `train2014.zip` for the GroundedRef validation set | `train2017/`, `val2017/`, `train2014/` |
| `flickr30k` | [Flickr30k](http://shannon.cs.illinois.edu/DenotationGraph/) images | `<image id>.jpg` |
| `gqa` | GQA [`images.zip`](https://nlp.stanford.edu/data/gqa/images.zip) | `<image id>.jpg` |
| `objects365` | [Objects365 v2](https://www.objects365.org) training images, patches 17, 23, 25, 28, 35, 38, 40, 42, 44, 50 | `train/images/v2/patch<NN>/objects365_v2_<id>.jpg` |
| `ade20k` | [ADE20K](https://ade20k.csail.mit.edu) full dataset, training images in one folder | `training/img/<file>.jpg` |
| `entityseg` | [EntitySeg](https://github.com/adobe-research/EntitySeg-Dataset) images, all archives in one folder | `<file>.jpg` |
| `pixmo` | the image URL of every row (column `image_url`; the upstream list is [PixMo Points](https://huggingface.co/datasets/allenai/pixmo-points)), saved under the SHA-256 of the URL | `<sha256(url)>` |
| `sa1b` | [SA-1B](https://ai.meta.com/datasets/segment-anything/), the tars named by the keys | `sa_<tar id>/sa_<image id>.jpg` |
| `roboflow_vl_100` | [Roboflow-VL-100](https://github.com/roboflow/rf100-vl), training split of every sub-dataset | `<sub-dataset>/train/<file>.jpg` |
| `gpic` | [GPIC](https://huggingface.co/datasets/stanford-vision-lab/gpic), the train tars named in column `source_archive` | `train/<image key>.jpg` or `.png` |
| `fsc147` | [FSC-147](https://github.com/cvlab-stonybrook/LearningToCountEverything) `FSC147_384_V2.zip` | `<image id>.jpg` |
| `viposeg` | [VIPOSeg](https://github.com/yoxu515/VIPOSeg-Benchmark) train and valid archives | `{train,valid}/JPEGImages/<video>/<frame>.jpg` |
| `revos` | [ReVOS](https://huggingface.co/datasets/yancl/ReVOS) frames | `<source>/<split>/<video>/<frame>.jpg` |
| `ref_ytvos` | [Ref-YouTube-VOS](https://youtube-vos.org/dataset/rvos/) | `{train,valid,test}/JPEGImages/<video>/<frame>.jpg` |
| `ytvis` | [YouTube-VIS 2021](https://youtube-vos.org/dataset/vis/) | `valid/JPEGImages/<video>/<frame>.jpg`; training: see below |
| `lvvis` | [LV-VIS](https://github.com/haochenheheda/LVVIS) | `{train,val}/JPEGImages/<video>/<frame>.jpg` |
| `ovis` | [OVIS](http://songbai.site/ovis/) training frames | `train/<video>/<frame>.jpg` |
| `sa_fari` | [SA-FARI](https://huggingface.co/datasets/facebook/SA-FARI) 6 fps frames | `sa_fari_{train,test}_tars/JPEGImages_6fps/<video>/<frame>.jpg` |
| `omtg` | [OMTG-56K](https://huggingface.co/datasets/insomnia7/omtg56k) `sft/videos.tar.gz`, `rl/videos.tar.gz` | `{sft,rl}/videos/<video id>.mp4` |

Images are read as they are stored: the EXIF orientation of a file is not applied, and the masks follow the stored
pixel layout (this matters for a few `gpic` images).

### Videos whose frames are extracted

For the sources below the annotation files name frames that you extract from the downloaded videos. A frame name is the
0-based index of the frame in the decoded video. [`tools/extract_frames.py`](../tools/extract_frames.py) reads the rows
of one source, decodes every video once and writes the listed frames to `<output>/<video_key>/<frame name>.jpg`, which
is the folder to set for the media key:

```bash
pip install -e ".[frames]"        # PyAV and OpenCV; `vicas` and `ytvis` also need the ffmpeg program
python tools/extract_frames.py --source sav --annotations /data/ConCor-2-Data \
    --videos /data/SA-V/sav_train --output /data/SA-V/frames_2fps --workers 16
```

`--videos` is searched recursively and a video is found by its file name, so the archives can be unpacked as they are.
A second run writes only what is missing; videos that are not found or end before a listed frame are reported at the
end.

| `--source` | Media key | Videos to download | File name |
|---|---|---|---|
| `vicas` | `vicas` | [ViCaS](https://github.com/Ali2500/ViCaS) videos | `<video id>_<title>.mp4` |
| `vidstg` | `vidstg` | [VidOR](https://xdshang.github.io/docs/vidor.html) training videos | `<video id>.mp4` |
| `sav` | `sav` | [SA-V](https://ai.meta.com/datasets/segment-anything-video/) training videos, `sav_000` to `sav_055` | `<video id>.mp4` |
| `rdcap` | `rdcap` | the same SA-V training videos; use an output folder of its own | `<video id>.mp4` |
| `coin` | `coin` | [COIN](https://coin-dataset.github.io) videos | `<YouTube id>.<ext>` |
| `eventlens` | `eventlens` | [ET-Instruct-164K](https://huggingface.co/datasets/PolyU-ChenLab/ET-Instruct-164K) `videos/<category>.tar.gz` of activitynet, coin, ego_timeqa, hacs, how_to_caption, how_to_step, mr_hisum and vitt | `<video id>.mp4` |
| `qvhighlights` | `qvhighlights` | [QVHighlights](https://github.com/jayleicn/moment_detr) clips | `<YouTube id>_<start>_<end>.mp4` |
| `egvqa` | `egvqa` | [EG-VQA](https://huggingface.co/datasets/lphuang33/EG-VQA) `videos.tar` | `<video id>.<ext>` |
| `longvale` | `longvale` | [LongVALE](https://huggingface.co/datasets/ttgeng233/LongVALE) `raw_videos_train/*.zip` | `<YouTube id>.mp4` |
| `ytvis` | `ytvis` | [YouTube-VIS 2021](https://youtube-vos.org/dataset/vis/) training images (see below) | `train/JPEGImages/<video>/<frame>.jpg` |

* The frame names index the video files that the annotations were made from. Another encoding of a video (another
  frame rate, another cut) holds other frames at these positions, which matters most for videos that are downloaded
  from YouTube (`coin`).
* With PyAV 15, Pillow 11, OpenCV 4.13 and ffmpeg 7.1 the written files are identical, byte for byte, to the frames
  used in the paper (checked on a sample of videos of every source). Two exceptions: the paper's frames of 1,068
  `eventlens` videos come from an earlier export of the same decoded frames (about 1 of 255 per pixel apart), and
  `ytvis` (next point).
* **YouTube-VIS training videos.** The training rows of `ytvis` read one video file per row,
  `train/videos/<video>.mp4`, which holds the annotated frames of the row in order, while YouTube-VIS distributes
  images. `--source ytvis` encodes the released images into these files; give the folder of the YouTube-VIS release as
  both `--videos` and `--output`. The encoder settings of the paper's files are not recorded, so the decoded frames
  differ from them by about 3 of 255 per pixel. The validation rows read the released images directly.
* `videoloom` rows list 1 fps frames `<video id>/<frame index, 8 digits>.jpg` of the videos that its captions describe.
  They are not covered by the tool.

## Licenses

The annotation files combine annotations of the source datasets with annotations made by the authors. The authors'
annotations are licensed under CC BY-NC 4.0. The annotations of a source keep the terms of that source; see the
[dataset card](https://huggingface.co/datasets/UWGZQ/ConCor-2-Data) and its `DATA_LICENSES.md` for the terms of every
file. The annotation release contains no images or videos: the media stays under the terms of the sources listed above.
