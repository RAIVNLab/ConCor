"""Learning-rate schedule."""

from vlm_grounding.models.shared.concor.optim import cosine_with_warmup


def test_schedule_endpoints():
    peak, steps, warmup, final_ratio = 4e-4, 1000, 200, 0.05
    assert cosine_with_warmup(peak, 0, steps, warmup, final_ratio) == 0.0
    assert cosine_with_warmup(peak, 100, steps, warmup, final_ratio) == peak / 2
    assert cosine_with_warmup(peak, warmup, steps, warmup, final_ratio) == peak
    assert abs(cosine_with_warmup(peak, steps, steps, warmup, final_ratio) - peak * final_ratio) < 1e-12
    values = [cosine_with_warmup(peak, step, steps, warmup, final_ratio) for step in range(warmup, steps + 1)]
    assert all(a >= b for a, b in zip(values, values[1:]))
