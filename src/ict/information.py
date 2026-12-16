"""Numerical routines for finite-alphabet information theory."""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def _normalise(values: Sequence[float]) -> list[float]:
    if not values:
        raise ValueError("probability vector must not be empty")
    if any(p < 0 for p in values):
        raise ValueError("probabilities must be non-negative")
    total = float(sum(values))
    if total <= 0:
        raise ValueError("probabilities must have positive sum")
    return [float(p) / total for p in values]


def entropy(probabilities: Sequence[float], base: float = 2.0) -> float:
    """Shannon entropy of a finite distribution, in the requested logarithm base."""
    if base <= 1:
        raise ValueError("information logarithm base must exceed one")
    p = _normalise(probabilities)
    return -sum(x * math.log(x, base) for x in p if x > 0)


def joint_entropy(joint: Sequence[Sequence[float]], base: float = 2.0) -> float:
    """Joint entropy of a rectangular joint-probability table."""
    if not joint or not joint[0] or any(len(row) != len(joint[0]) for row in joint):
        raise ValueError("joint distribution must be a non-empty rectangular table")
    return entropy([x for row in joint for x in row], base=base)


def conditional_entropy_y_given_x(
    joint: Sequence[Sequence[float]], base: float = 2.0
) -> float:
    """Compute H(Y|X) from joint probabilities joint[x][y]."""
    if not joint or not joint[0] or any(len(row) != len(joint[0]) for row in joint):
        raise ValueError("joint distribution must be a non-empty rectangular table")
    total = sum(sum(row) for row in joint)
    if total <= 0 or any(x < 0 for row in joint for x in row):
        raise ValueError("invalid joint distribution")
    result = 0.0
    for row in joint:
        px = sum(row) / total
        if px > 0:
            result += px * entropy([x / sum(row) for x in row], base=base)
    return result


def mutual_information(joint: Sequence[Sequence[float]], base: float = 2.0) -> float:
    """Compute I(X;Y) = H(Y) - H(Y|X)."""
    if not joint or not joint[0] or any(len(row) != len(joint[0]) for row in joint):
        raise ValueError("joint distribution must be a non-empty rectangular table")
    total = sum(sum(row) for row in joint)
    if total <= 0 or any(x < 0 for row in joint for x in row):
        raise ValueError("invalid joint distribution")
    py = [sum(row[j] for row in joint) / total for j in range(len(joint[0]))]
    return entropy(py, base=base) - conditional_entropy_y_given_x(joint, base=base)


def blahut_arimoto(
    channel: Sequence[Sequence[float]],
    base: float = 2.0,
    tolerance: float = 1e-12,
    max_iterations: int = 100_000,
) -> tuple[float, list[float], int]:
    """Capacity of a finite discrete memoryless channel.

    ``channel[x][y]`` is P(Y=y|X=x). Returns (capacity, input_distribution,
    iterations). This is a numerical optimisation routine, not a proof of a
    channel-capacity theorem.
    """
    if not channel or not channel[0] or any(len(row) != len(channel[0]) for row in channel):
        raise ValueError("channel matrix must be non-empty and rectangular")
    rows = [_normalise(row) for row in channel]
    m, n = len(rows), len(rows[0])
    p = [1.0 / m] * m
    log_base = math.log(base)
    for iteration in range(1, max_iterations + 1):
        py = [sum(p[x] * rows[x][y] for x in range(m)) for y in range(n)]
        q = []
        for x in range(m):
            divergence = 0.0
            for y, pxy in enumerate(rows[x]):
                if pxy > 0 and py[y] > 0:
                    divergence += pxy * math.log(pxy / py[y]) / log_base
            q.append(2.0 ** (divergence * math.log(base, 2)))
        z = sum(q)
        new_p = [v / z for v in q]
        if max(abs(a - b) for a, b in zip(new_p, p)) < tolerance:
            p = new_p
            break
        p = new_p
    else:
        iteration = max_iterations
    py = [sum(p[x] * rows[x][y] for x in range(m)) for y in range(n)]
    joint = [[p[x] * rows[x][y] for y in range(n)] for x in range(m)]
    capacity = mutual_information(joint, base=base)
    return capacity, p, iteration
