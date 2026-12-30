# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Data pipeline of ConCor.

datasets          annotation tables and samples (`vlm_grounding.data.concor.datasets`)
preprocessing     sample -> example (`image_preprocessor`, `video_preprocessor`)
training stream   deterministic stream over a mixture of datasets (`mixture`, `stream`, `packing`)
collation         examples -> padded batch or packed row (`collator`, `packing`)
assembly          loaders and model inputs of a run (`pipeline`)
"""
