"""Shared oracles and device topologies for the arvak-lite test suite.

Testing doctrine: compiled Qiskit circuits are checked against Qiskit's simulators.
Unitary circuits are compared as matrices up to global phase; measured
circuits are compared as exact outcome distributions (deferred measurement on
a statevector) or with a shot-noise tolerance when sampling.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

# Exact-gate oracles. Arvak >= 3.0 resynthesises identity products exactly
# (2.x left H·H -> ry(4.2e-8)), so only float round-off remains; errors from
# real bugs are O(0.1).
ATOL = 1e-8
LEVELS = [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------

def equal_up_to_global_phase(a: np.ndarray, b: np.ndarray, atol: float = ATOL) -> bool:
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)
    if a.shape != b.shape:
        return False
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    if abs(b[idx]) < atol:
        return bool(np.allclose(a, b, atol=atol))
    phase = a[idx] / b[idx]
    if not math.isclose(abs(phase), 1.0, abs_tol=1e-5):
        return False
    return bool(np.allclose(a, phase * b, atol=atol))


def assert_distributions_close(got: dict, want: dict, atol: float) -> None:
    for key in set(got) | set(want):
        assert got.get(key, 0.0) == pytest.approx(want.get(key, 0.0), abs=atol), (key, got, want)


def normalize_counts(counts: dict) -> dict:
    total = sum(counts.values())
    return {k.replace(" ", ""): v / total for k, v in counts.items()}


# ---------------------------------------------------------------------------
# Device topologies (undirected edge lists)
# ---------------------------------------------------------------------------

def linear(n: int) -> list[list[int]]:
    return [[i, i + 1] for i in range(n - 1)]


def grid(rows: int, cols: int) -> list[list[int]]:
    edges = []
    for r in range(rows):
        for c in range(cols):
            q = r * cols + c
            if c + 1 < cols:
                edges.append([q, q + 1])
            if r + 1 < rows:
                edges.append([q, q + cols])
    return edges


def garnet_like() -> list[list[int]]:
    """IQM Garnet topology: 20 qubits, square lattice rotated by 45 degrees."""
    return [
        [0, 1], [0, 3], [1, 4], [2, 3], [2, 7], [3, 4], [3, 8], [4, 5], [4, 9],
        [5, 6], [5, 10], [6, 11], [7, 8], [7, 12], [8, 9], [8, 13], [9, 10],
        [9, 14], [10, 11], [10, 15], [11, 16], [12, 13], [13, 14], [13, 17],
        [14, 15], [14, 18], [15, 16], [15, 19], [17, 18], [18, 19],
    ]


def heavy_hex_27() -> list[list[int]]:
    """IBM Falcon r5.11 heavy-hex topology (27 qubits)."""
    return [
        [0, 1], [1, 2], [1, 4], [2, 3], [3, 5], [4, 7], [5, 8], [6, 7], [7, 10],
        [8, 9], [8, 11], [10, 12], [11, 14], [12, 13], [12, 15], [13, 14],
        [14, 16], [15, 18], [16, 19], [17, 18], [18, 21], [19, 20], [19, 22],
        [21, 23], [22, 25], [23, 24], [24, 25], [25, 26],
    ]


TOPOLOGIES = {
    "linear5": linear(5),
    "grid2x3": grid(2, 3),
    "garnet20": garnet_like(),
    "heavyhex27": heavy_hex_27(),
}


def on_edges(pairs, edges) -> bool:
    undirected = {tuple(sorted(e)) for e in edges}
    return all(tuple(sorted(p)) in undirected for p in pairs)


def angles(rng: random.Random, k: int) -> list[float]:
    return [rng.uniform(-math.pi, math.pi) for _ in range(k)]
