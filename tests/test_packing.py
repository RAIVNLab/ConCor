"""Sequence packing: rows respect both budgets, lose no example, and resume exactly."""

import numpy as np

from vlm_grounding.data.concor.packing import PackerState, SequencePacker, group_samples_for_heads


def make_example(rng: np.random.RandomState) -> dict:
    num_visual = int(rng.randint(50, 600))
    num_tokens = num_visual + int(rng.randint(30, 120))
    mask = np.zeros(num_tokens, dtype=bool)
    mask[:num_visual] = True
    return {"input_ids": np.zeros(num_tokens, dtype=np.int64), "visual_token_mask": mask}


def pack(examples, packer, first_id=0):
    rows = []
    for offset, example in enumerate(examples):
        row = packer.add(first_id + offset, example)
        if row is not None:
            rows.append(row)
    return rows


def test_rows_respect_the_budgets():
    rng = np.random.RandomState(0)
    examples = [make_example(rng) for _ in range(400)]
    rows = pack(examples, SequencePacker(max_tokens=2048, max_visual_tokens=1536, buffer_size=16))
    assert rows
    for row in rows:
        assert sum(len(example["input_ids"]) for _, example in row) <= 2048
        assert sum(int(example["visual_token_mask"].sum()) for _, example in row) <= 1536
    packed_ids = [example_id for row in rows for example_id, _ in row]
    assert len(packed_ids) == len(set(packed_ids))  # every example is packed at most once


def test_resume_continues_the_same_rows():
    rng = np.random.RandomState(1)
    examples = [make_example(rng) for _ in range(300)]
    reference = SequencePacker(max_tokens=2048, buffer_size=16)
    rows, states = [], []
    for example_id, example in enumerate(examples):
        row = reference.add(example_id, example)
        if row is not None:
            rows.append([item_id for item_id, _ in row])
            states.append(reference.state().to_dict())

    resume_after = len(rows) // 2
    state = PackerState.from_dict(states[resume_after])
    resumed = SequencePacker(max_tokens=2048, buffer_size=16)
    resumed.restore(state)
    resumed_rows = []
    for example_id, example in enumerate(examples):
        if example_id <= state.last_example_id and example_id not in state.buffered_ids:
            continue  # left the packer before the interruption
        row = resumed.add(example_id, example)
        if row is not None:
            resumed_rows.append([item_id for item_id, _ in row])
    assert resumed_rows == rows[resume_after + 1 :]


def test_head_groups_cover_every_sample_once():
    groups = group_samples_for_heads([980, 256, 4096, 300, 1024, 8000])
    assert sorted(index for group in groups for index in group) == list(range(6))
    for group in groups:
        sizes = [[980, 256, 4096, 300, 1024, 8000][index] for index in group]
        assert max(sizes) <= 2.0 * min(sizes)
