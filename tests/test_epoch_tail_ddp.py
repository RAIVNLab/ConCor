"""Eight-rank uneven accumulation must equal the original logical objective."""
import copy
import json
import math
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from vlm_grounding.models.gam.multigpu_common import wait_for_last_microbatch


class Objective(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 1, dtype=torch.float64)
        self.unused = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))

    def forward(self, x, y, denominator, scale):
        return (self.layer(x).flatten() - y).square().sum() / denominator * scale


def worker(rank, rendezvous, result, packed_groups):
    from vlm_grounding.engine.trainer import Step, StepEnd, Trainer, TrainingTask
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://' + rendezvous,
                            rank=rank, world_size=8, timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(41)
        model = Objective()
        reference = copy.deepcopy(model)
        ddp = DDP(model, find_unused_parameters=True, broadcast_buffers=False)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        ref_opt = torch.optim.AdamW(reference.parameters(), lr=.001)
        cases = []

        def run_case(total, packed):
            x = torch.arange(total * 3, dtype=torch.float64).reshape(total, 3) / 100
            y = torch.sin(x.sum(1))
            groups = math.ceil(total / 16)
            start = (rank // 2) * 16
            end = min(total, start + 16)
            parent_n = max(0, end - start)
            if parent_n:
                split = math.ceil(parent_n / 2)
                a = start + (rank % 2) * split
                b = min(end, a + split)
                ids = list(range(a, b))
            else:
                ids = []
            real_n = len(ids)
            ids = ids or [0]
            # Replay the actual GAM/ConCor partition, computed in the parent so
            # the eight CPU workers do not each import the full vision stack.
            rows = packed_groups[len(ids)] if packed else [[i] for i in range(len(ids))]
            opt.zero_grad(set_to_none=True)
            ref_opt.zero_grad(set_to_none=True)
            ready_at = released_at = None
            def forward(j):
                nonlocal ready_at, released_at
                row = rows[j]
                indices = [ids[i] for i in row]
                last = j == len(rows) - 1
                if total < 64 and last:
                    ready_at = time.monotonic()
                    wait_for_last_microbatch(dist.group.WORLD, 'cpu', 60)
                    released_at = time.monotonic()
                return ddp(x[indices], y[indices], max(parent_n, 1), 8 / groups if real_n else 0.)

            def after_backward(j):
                if rank == 0:
                    time.sleep(.005)
            gradients = []

            def capture():
                gradients.extend(None if p.grad is None else p.grad.detach().clone() for p in model.parameters())

            task = TrainingTask("gam", model, opt, ddp, float("inf"), 0, 1,
                                lambda step: Step(len(rows), forward, lambda result: StepEnd(),
                                                  after_backward=after_backward, before_step=capture))
            Trainer(task=task).train()
            ref_loss = sum(reference(x[a:a+16], y[a:a+16], min(16, total-a),
                                     1 / groups) for a in range(0, total, 16))
            ref_loss.backward()
            for actual, expected in zip(gradients, reference.parameters(), strict=True):
                if expected.grad is None:
                    assert actual is None
                else:
                    torch.testing.assert_close(actual, expected.grad, rtol=1e-12, atol=1e-12)
            ref_opt.step()
            for actual, expected in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            events = [None] * 8
            dist.all_gather_object(events, (ready_at, released_at, real_n))
            assert sum(event[2] for event in events) == total
            if total < 64:
                assert min(e[1] for e in events) >= max(e[0] for e in events)
            cases.append(total)

        for packed in (False, True):
            for total in (23, 64, 1):
                run_case(total, packed)
        if rank == 0:
            Path(result).write_text(json.dumps({'status': 'PASSED', 'world_size': 8,
                'samples_per_update': cases, 'gradients_and_adamw_match_serial_reference': True,
                'last_microbatch_waits_for_all_ranks': True}) + '\n')
    finally:
        dist.destroy_process_group()


def test_uneven_tail_and_following_update(tmp_path):
    from vlm_grounding.models.gam.vtg.sequence_packing import plan_rows
    costs = [100, 60, 85, 125, 31, 78, 100, 65]
    packed_groups = {n: plan_rows(costs[:n], 185, 8) for n in range(1, 9)}
    assert len(packed_groups[8]) < 8
    assert [i for group in packed_groups[8] for i in group] != list(range(8))
    result = tmp_path / 'result.json'
    mp.spawn(worker, args=(str(tmp_path / 'rendezvous'), str(result), packed_groups), nprocs=8, join=True)
    assert json.loads(result.read_text())['status'] == 'PASSED'
