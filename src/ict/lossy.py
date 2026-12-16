"""Simple scalar quantisation routines for lossy source coding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ScalarQuantizer:
    centroids: tuple[float, ...]
    boundaries: tuple[float, ...]
    distortion: float

    def encode(self, samples: Sequence[float]) -> list[int]:
        indices: list[int] = []
        for value in samples:
            lo, hi = 0, len(self.boundaries)
            while lo < hi:
                mid = (lo + hi) // 2
                if value < self.boundaries[mid]:
                    hi = mid
                else:
                    lo = mid + 1
            indices.append(lo)
        return indices

    def decode(self, indices: Sequence[int]) -> list[float]:
        if any(index < 0 or index >= len(self.centroids) for index in indices):
            raise ValueError("quantizer index out of range")
        return [self.centroids[index] for index in indices]


def lloyd_max(
    samples: Sequence[float],
    levels: int,
    max_iterations: int = 500,
    tolerance: float = 1e-10,
) -> ScalarQuantizer:
    """Design a one-dimensional squared-error quantizer using Lloyd-Max.

    The empirical sample distribution is used. Initial centroids are chosen
    from equally spaced quantiles of the sorted samples.
    """
    data = [float(x) for x in samples]
    if not data or levels < 1 or any(not (x == x) for x in data):
        raise ValueError("samples must be non-empty and levels must be positive")
    ordered = sorted(data)
    centroids = [ordered[min(len(ordered) - 1, int((i + 0.5) * len(ordered) / levels))]
                 for i in range(levels)]
    centroids = sorted(centroids)

    for _ in range(max_iterations):
        boundaries = [(centroids[i] + centroids[i + 1]) / 2 for i in range(levels - 1)]
        groups: list[list[float]] = [[] for _ in range(levels)]
        for value in data:
            index = 0
            while index < len(boundaries) and value >= boundaries[index]:
                index += 1
            groups[index].append(value)
        updated = [
            sum(group) / len(group) if group else centroids[i]
            for i, group in enumerate(groups)
        ]
        updated.sort()
        difference = max(abs(a - b) for a, b in zip(centroids, updated))
        centroids = updated
        if difference < tolerance:
            break

    boundaries = tuple((centroids[i] + centroids[i + 1]) / 2 for i in range(levels - 1))
    quantizer = ScalarQuantizer(tuple(centroids), boundaries, 0.0)
    indices = quantizer.encode(data)
    reconstruction = quantizer.decode(indices)
    distortion = sum((x - y) ** 2 for x, y in zip(data, reconstruction)) / len(data)
    return ScalarQuantizer(tuple(centroids), boundaries, distortion)


def rate_distortion_blahut_arimoto(
    source_probabilities: Sequence[float],
    distortion: Sequence[Sequence[float]],
    target_distortion: float,
    base: float = 2.0,
    tolerance: float = 1e-9,
    max_iterations: int = 20_000,
) -> tuple[float, list[list[float]], float]:
    """Numerically compute a finite-alphabet rate-distortion point.

    Returns ``(rate, P(y|x), achieved_distortion)`` using the
    Blahut–Arimoto iteration and a bisection search over its Lagrange
    multiplier. ``distortion[x][y]`` is the cost of reproducing source symbol
    x by reproduction symbol y.
    """
    import math

    p = [float(value) for value in source_probabilities]
    if not p or any(value < 0 for value in p) or sum(p) <= 0:
        raise ValueError("source probabilities must be non-negative with positive sum")
    total = sum(p)
    p = [value / total for value in p]
    d = [[float(value) for value in row] for row in distortion]
    if len(d) != len(p) or not d or not d[0] or any(len(row) != len(d[0]) for row in d):
        raise ValueError("distortion matrix must have one row per source symbol")
    if any(value < 0 or not math.isfinite(value) for row in d for value in row):
        raise ValueError("distortions must be finite and non-negative")
    if base <= 1:
        raise ValueError("information logarithm base must exceed one")

    n_reproduction = len(d[0])
    zero_rate_distortion = min(
        sum(p[x] * d[x][y] for x in range(len(p)))
        for y in range(n_reproduction)
    )
    minimum_distortion = sum(p[x] * min(d[x]) for x in range(len(p)))
    if target_distortion < minimum_distortion - tolerance:
        raise ValueError("target distortion is below the minimum achievable distortion")
    if target_distortion >= zero_rate_distortion - tolerance:
        best_y = min(
            range(n_reproduction),
            key=lambda y: sum(p[x] * d[x][y] for x in range(len(p))),
        )
        conditional = [[0.0] * n_reproduction for _ in p]
        for row in conditional:
            row[best_y] = 1.0
        return 0.0, conditional, zero_rate_distortion

    def at_multiplier(beta: float) -> tuple[float, float, list[list[float]]]:
        q_y = [1.0 / n_reproduction] * n_reproduction
        conditional = [[1.0 / n_reproduction] * n_reproduction for _ in p]
        for _ in range(max_iterations):
            for x in range(len(p)):
                minimum = min(d[x])
                weights = [q_y[y] * math.exp(-beta * (d[x][y] - minimum))
                           for y in range(n_reproduction)]
                normalizer = sum(weights)
                if normalizer == 0:
                    raise ArithmeticError("rate-distortion iteration underflowed")
                conditional[x] = [weight / normalizer for weight in weights]
            updated = [
                sum(p[x] * conditional[x][y] for x in range(len(p)))
                for y in range(n_reproduction)
            ]
            if max(abs(a - b) for a, b in zip(updated, q_y)) < tolerance * 0.1:
                q_y = updated
                break
            q_y = updated
        achieved = sum(
            p[x] * conditional[x][y] * d[x][y]
            for x in range(len(p)) for y in range(n_reproduction)
        )
        rate = 0.0
        for x in range(len(p)):
            for y in range(n_reproduction):
                value = conditional[x][y]
                if value > 0 and q_y[y] > 0:
                    rate += p[x] * value * math.log(value / q_y[y], base)
        return rate, achieved, conditional

    low, high = 0.0, 1.0
    rate_high, distortion_high, channel_high = at_multiplier(high)
    while distortion_high > target_distortion and high < 1e8:
        high *= 2.0
        rate_high, distortion_high, channel_high = at_multiplier(high)
    if distortion_high > target_distortion:
        raise RuntimeError("failed to bracket the target distortion")

    best = (rate_high, distortion_high, channel_high)
    for _ in range(80):
        middle = (low + high) / 2
        candidate = at_multiplier(middle)
        if candidate[1] > target_distortion:
            low = middle
        else:
            high = middle
            best = candidate
        if abs(candidate[1] - target_distortion) < tolerance:
            best = candidate
            break
    return best[0], best[2], best[1]
