# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training and evaluation loops.

settings            the YAML files of `configs/` as typed settings
trainer             `Trainer`: the training loop
evaluation          `Evaluation`: the benchmarks of an evaluation file
optim               optimizer and learning-rate schedule
checkpoint          checkpoint folders: saving, resuming, initializing from another model
embedding_freeze    training only the bridge-token rows of the embedding table
distributed         rank layout and collectives of multi-GPU runs
"""
