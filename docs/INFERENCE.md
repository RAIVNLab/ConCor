# ConCor inference

Choose a prediction file for [ConCor-1](../configs/concor1/predict.yaml) or ConCor-2 ([0.8B](../configs/concor2/predict_0.8b.yaml), [2B](../configs/concor2/predict_2b.yaml), [4B](../configs/concor2/predict_4b.yaml)). See [GAM](GAM.md#prediction) for query-based temporal grounding.

```bash
vlm-grounding predict --model concor1 --image examples/bear.jpg --text "a brown bear"
vlm-grounding predict --config configs/concor2/predict_2b.yaml --video examples/handstand.mp4 --text "a handstand"
```

ConCor takes visual input and its paired text and returns every correspondence between a text span and what it refers to.
One forward pass produces all of them: there is no decoding loop, and `generate()` does not apply.

| Model | Input | Output |
|---|---|---|
| ConCor-1 | image + text | object correspondences: text spans and an instance mask |
| ConCor-2 | image or video + text | object correspondences (a mask on every input frame) and action correspondences (a temporal mask) |

## Python API

Both models expose `ConCorModel`, `ConCorProcessor` and `model.predict`.
After [installation](CONCOR.md#installation) you can keep the original `concor` imports below. When working directly
from source, import the classes from `vlm_grounding.models.concor` and the renderers from
`vlm_grounding.models.concor.visualization`.

```python
from PIL import Image
from concor import ConCorModel, ConCorProcessor

checkpoint = "UWGZQ/ConCor-2-0.8B"        # or "UWGZQ/ConCor-1", "UWGZQ/ConCor-2-2B", ..., or a local checkpoint folder
model = ConCorModel.from_pretrained(checkpoint).to("cuda").eval()
processor = ConCorProcessor.from_pretrained(checkpoint)

image = Image.open("examples/bear.jpg").convert("RGB")
text = "a brown bear in lush green grass"
result = model.predict(processor, image=image, text=text)

# Video input requires a ConCor-2 checkpoint.
result = model.predict(processor, video="examples/handstand.mp4",
                       text="A man tries to handstand on a rock. But he flips forward and he struggles "
                            "to climb up to the rock and then walks to the right.")
```

`from_pretrained` loads the backbone in bfloat16 and the prediction heads in float32, as they are stored. The
full-attention layers of the backbone run with PyTorch SDPA by default; `attn_implementation="flash_attention_2"` is what
the reported results were computed with (it needs `flash-attn`) and gives the same predictions up to bfloat16 rounding.

### Without this repository

A ConCor checkpoint carries the Python code it needs for standalone loading. New checkpoints
include `configuration_concor.py`, `modeling_concor.py`, `qwen.py` and `processing_concor.py`
from [the checkpoint modules](../vlm_grounding/models/shared/hf/). Released checkpoints keep their original
three-file layout. To load a checkpoint from a trusted source, use the Transformers Auto classes.

```python
from transformers import AutoModel, AutoProcessor

model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).to("cuda").eval()
processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
result = model.predict(processor, image=image, text=text)
```

This needs `torch`, `torchvision`, `transformers==5.6.2`, `numpy`, `pillow` and `flash-linear-attention` (and `decord`
to read video files). The model and the processor are the same classes as above, and so are the results.

### Result

`model.predict` returns a dict:

| Key | Meaning |
|---|---|
| `text` | the text you passed |
| `objects` | object correspondences, sorted by decreasing score |
| `actions` | action correspondences (videos, ConCor-2), sorted by decreasing score |
| `frame_indices`, `frame_times` | videos: the input frames as positions in the clip and in seconds |

An object correspondence:

| Key | Type | Meaning |
|---|---|---|
| `score` | `float` | correspondence score |
| `text_spans` | `list[[int, int]]` | character spans into the text, `[start, end)` |
| `text_phrases` | `list[str]` | those spans, sliced out of the text |
| `mask` | `np.ndarray[bool]` | `(H, W)` for an image, `(T, H, W)` for a video (one slice per input frame), at the original size |
| `bridge_index` | `int` | the bridge token that produced it |

An action correspondence has `score`, `text_spans`, `text_phrases`, and

| Key | Type | Meaning |
|---|---|---|
| `frames` | `np.ndarray[bool]` | `(T,)`: the input frames in which the action takes place |
| `segments` | `list[(float, float)]` | the same as `(start, end)` in seconds |
| `action_index` | `int` | the action bridge token that produced it |

A correspondence can have several text spans: repeated and co-referring mentions of one object are grouped into one text
mask.

### Text

A caption, a referring expression and a category list are all just "the text".

```python
model.predict(processor, image=image, text="This image depicts a close-up of a brown bear ...")   # caption
model.predict(processor, image=image, text="a brown bear in lush green grass")                    # referring expression
model.predict(processor, image=image, text="bear . grass . tree . person")                        # category list
#   absent categories produce no correspondence
```

### Video input

```python
model.predict(processor, video="examples/handstand.mp4", text=text)   # a video file (needs `decord`)
model.predict(processor, video=frames, text=text)                     # (N, H, W, 3) uint8 array, or a list of
                                                                      # image files / PIL images
model.predict(processor, video=frames, text=text, source_fps=30)      # frames at 30 fps
```

A clip is sampled at 1 fps over its whole duration, the rate ConCor-2 is trained with; the number of frames is not capped.
A video file reports its own frame rate. Frames that are passed directly are used as they are unless `source_fps` says
that they are denser than 1 fps. Memory grows with the number of frames: a frame of 512 x 512 pixels takes 256 visual
tokens. ConCor-1 is an image model: its checkpoint stores no video processor and `video=` raises an error.

`examples/handstand.mp4` is a validation video of [ViCaS](https://github.com/Ali2500/ViCaS), without its audio track. For
the caption above, ConCor-2 returns two objects, the man and the rock, and four actions with their time segments:
`handstand`, `flips`, `climb` and `walks`.

### Thresholds

Post-processing keeps the bridge tokens whose score reaches the score threshold, thresholds their text and mask
probabilities, and removes duplicates. An object is a duplicate of a higher-scoring one when both its mask IoU and its
text-span IoU with it reach the NMS threshold; an action when its text-span IoU does.

Every checkpoint stores the thresholds selected for it (`model.config`), and `predict` uses them unless told otherwise:

| Argument | Config field | ConCor-1 | ConCor-2-0.8B | ConCor-2-2B | ConCor-2-4B |
|---|---|---|---|---|---|
| `score_threshold`, images | `presence_threshold` | 0.10 | 0.20 | 0.20 | 0.20 |
| `score_threshold`, videos | `video_presence_threshold` | - | 0.20 | 0.15 | 0.15 |
| `mask_threshold` | `mask_threshold` | 0.45 | 0.45 | 0.45 | 0.45 |
| `text_threshold` | `text_threshold` | 0.45 | 0.45 | 0.45 | 0.45 |
| `nms_iou_threshold` | `nms_iou_threshold` | 0.50 | 0.50 | 0.50 | 0.50 |
| `action_score_threshold` | `action_presence_threshold` | - | 0.01 | 0.01 | 0.01 |
| `action_temporal_threshold` | `action_temporal_threshold` | - | 0.05 | 0.05 | 0.10 |
| `action_text_threshold` | `action_text_threshold` | - | 0.20 | 0.35 | 0.10 |

The score of ConCor-1 is its presence probability. The score of ConCor-2 is the geometric mean of a presence probability
and an alignment probability, sqrt(presence x alignment), for objects and for actions.

```python
result = model.predict(processor, image=image, text=text, score_threshold=0.1, mask_threshold=0.5)
```

### Step by step, and batches

`model.predict` runs three steps, which can also be called on their own, for example on a batch of pairs:

```python
import torch

batch = processor(text=[text_1, text_2], image=[image_1, image_2])    # or text=text, image=image / video=video
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    output = model(**processor.model_inputs(batch, model.device))
results = processor.decode(output, batch)                             # one dict per pair; thresholds as keyword arguments
```

The objects of `processor.decode` are in the order of their bridge tokens; `model.predict` sorts them by score.

| Field | Shape | Meaning |
|---|---|---|
| `presence_logits` | `(B, Q)` | logit of the correspondence score of every object bridge token |
| `text_mask_logits` | `(B, Q, N_text)` | mask over the text tokens |
| `mask_logits` | `(B, Q, N_cells)` | mask over the mask cells: frame after frame, each in row-major order |
| `action_presence_logits` | `(B, A)` | logit of the correspondence score of every action bridge token |
| `action_text_mask_logits` | `(B, A, N_text)` | mask over the text tokens |
| `action_temporal_mask_logits` | `(B, A, T)` | mask over the input frames |

One mask cell covers 4 x 4 pixels of the processed input. Masks are produced by upsampling the logits bilinearly, then
applying the sigmoid and the threshold.

### Slow preprocessing

On Linux hosts whose transparent huge pages are in `madvise` mode, the large array allocations of NumPy can stall for
seconds each, which makes video preprocessing and mask decoding many times slower. The scripts of this repository set
`NUMPY_MADVISE_HUGEPAGE=0` to avoid it; when you call the Python API from your own program, set that variable in the
environment before NumPy is imported. It does not change any result.

## Command line

```bash
# an image, with a rendered figure and a JSON file
vlm-grounding predict --model concor2 --image examples/bear.jpg \
    --text "a brown bear in lush green grass" --output_dir outputs/

# a video
vlm-grounding predict --model concor2 --video examples/handstand.mp4 --output_dir outputs/ \
    --text "A man tries to handstand on a rock. But he flips forward and he struggles to climb up to the rock and then walks to the right."

# many pairs: a JSON list of {"image" or "video": path, "text": str}
vlm-grounding predict --model concor1 --input_json examples/examples.json --output_dir outputs/

# a local checkpoint and other thresholds
vlm-grounding predict --model concor2 --checkpoint outputs/concor2_0.8b/step40000 \
    --attn_implementation flash_attention_2 --score_threshold 0.1 --image examples/bear.jpg --text "..."
```

| Flag | Default | |
|---|---|---|
| `--model` | inferred from `--config` | `concor1` or `concor2`. Supply the model or a recipe. |
| `--config` | selected model’s recipe | A full prediction YAML from [the checkpoint table](../configs/README.md) |
| `--checkpoint` | the released model of the family | Hub id or local folder |
| `--device` | cuda if available | |
| `--attn_implementation` | `sdpa` | `flash_attention_2` needs `flash-attn`; `sdpa` needs nothing |
| `--output_dir` | - | writes `NNN_<name>.png` per input and `correspondences.json` |
| `--save_html` | off | also writes the grounded text as an HTML fragment |
| `--source_fps` | - | frame rate of a folder of frames given as `--video` |
| `--score_threshold`, `--mask_threshold`, ... | the checkpoint's | see above |

`correspondences.json` carries the spans, phrases, scores, action segments and each mask's area fraction; the mask pixels
are in the figure.

## Rendering

```python
from concor.visualization import render_correspondences, render_video_correspondences, render_text_html

render_correspondences(image, text, result["objects"])                               # image + grounded text + legend
render_video_correspondences(frames, text, result["objects"], result["actions"])     # frames + text + action timeline
render_text_html(text, result["objects"] + result["actions"])                        # an HTML fragment
```

## Demo

```bash
pip install -e ".[demo]"
python demo/app.py --checkpoint UWGZQ/ConCor-2-0.8B
```
