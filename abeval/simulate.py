"""Synthetic eval-set simulator. Prompts have latent difficulty, so two variants'
outcomes on the same prompt are correlated (this is what makes paired tests stronger)."""
from __future__ import annotations
import numpy as np


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def paired_outcomes(rng, n, base=0.70, lift=0.0, difficulty_sd=1.5):
    """Return (a, b) boolean arrays: correctness of variant A and B on the same n prompts.
    Population accuracy of A is `base`; B is `lift` higher (both solved numerically, because
    averaging a sigmoid over varying difficulty does not equal the sigmoid of the average)."""
    c_a, c_b = _intercepts(base, lift, difficulty_sd)
    d = rng.normal(0, difficulty_sd, size=n)
    return rng.random(n) < _sigmoid(c_a + d), rng.random(n) < _sigmoid(c_b + d)


_cache: dict = {}


def _solve(target, sd):
    z = np.random.default_rng(123).normal(0, sd, 200_000)
    lo, hi = -8.0, 8.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(mid + z).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _intercepts(base, lift, sd):
    key = (round(base, 4), round(lift, 4), round(sd, 3))
    if key not in _cache:
        _cache[key] = (_solve(base, sd), _solve(base + lift, sd))
    return _cache[key]


def noisy_judge(rng, truth, error):
    """LLM-as-a-judge that flips the true label with probability `error`."""
    flip = rng.random(len(truth)) < error
    return np.where(flip, ~truth, truth)
