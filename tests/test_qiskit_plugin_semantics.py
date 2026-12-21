"""Semantic correctness of the Qiskit plugin stages on a coupling map.

Gate counts are not enough: a routing stage that moves qubits without
reporting it through ``final_layout`` still produces a valid-looking circuit,
but every EstimatorV2 user (``observable.apply_layout(isa.layout)``) gets
silently wrong expectation values. These tests compare against the ideal
statevector exactly — no shot noise.

The coupling map is a 3 x 4 square lattice: a small model of IBM Nighthawk's
degree-4 connectivity that is still exactly simulable.
"""

from __future__ import annotations

import random

import pytest

qiskit = pytest.importorskip("qiskit")

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from qiskit.transpiler import CouplingMap
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

BASIS = ["cz", "rz", "sx", "x", "rzz", "rx", "measure"]
N_LOGICAL = 5
OBSERVABLE = SparsePauliOp.from_list([("ZIIIZ", 1.0), ("IXZII", 0.7), ("IIIYZ", 0.4)])
STAGES = ["routing", "optimization", "init", "all"]
LAYOUTS = [None, "dense", "trivial"]  # None = Qiskit default (SabreLayout)
# Arvak's QASM3 emitter currently prints angles with 6 decimals, so every
# Qiskit <-> Arvak round trip rounds each angle by up to 5e-7. Layout/routing
# bugs show up as errors of order 0.1-1, far above this tolerance.
TOL = 1e-4


def _grid(rows: int, cols: int) -> CouplingMap:
    edges = []
    for r in range(rows):
        for c in range(cols):
            q = r * cols + c
            if c + 1 < cols:
                edges += [[q, q + 1], [q + 1, q]]
            if r + 1 < rows:
                edges += [[q, q + cols], [q + cols, q]]
    return CouplingMap(edges)


COUPLING = _grid(3, 4)


def _random_circuit(seed: int, measure: bool) -> QuantumCircuit:
    rng = random.Random(seed)
    qc = QuantumCircuit(N_LOGICAL, N_LOGICAL if measure else 0)
    for q in range(N_LOGICAL):
        qc.ry(rng.uniform(0.2, 2.9), q)
    for _ in range(10):
        a, b = rng.sample(range(N_LOGICAL), 2)
        qc.cx(a, b)
        qc.ry(rng.uniform(0.2, 2.9), b)
    if measure:
        qc.measure(range(N_LOGICAL), range(N_LOGICAL))
    return qc


def _transpile(
    qc: QuantumCircuit, stage: str, layout: str | None, level: int
) -> QuantumCircuit:
    kwargs = {}
    if stage == "all":
        kwargs = {"init_method": "arvak", "routing_method": "arvak", "optimization_method": "arvak"}
    else:
        kwargs = {f"{stage}_method": "arvak"}
    if layout is not None:
        kwargs["layout_method"] = layout
    pm = generate_preset_pass_manager(
        optimization_level=level,
        coupling_map=COUPLING,
        basis_gates=BASIS,
        seed_transpiler=3,
        **kwargs,
    )
    return pm.run(qc)


def _assert_on_coupling_map(out: QuantumCircuit) -> None:
    for inst in out.data:
        if inst.operation.num_qubits == 2:
            a, b = (out.find_bit(q).index for q in inst.qubits)
            assert COUPLING.graph.has_edge(a, b) or COUPLING.graph.has_edge(b, a), (
                f"{inst.operation.name} on non-adjacent qubits ({a}, {b})"
            )


def _measured_distribution(qc: QuantumCircuit) -> dict[str, float]:
    """Exact distribution of the classical register.

    Uses deferred measurement: every ``measure q -> c`` becomes ``cx q, anc_c``
    and the ancillas are read out at the end. This stays exact even when a
    router places SWAPs after a measurement (legal, but not "final").
    """
    n_q, n_c = qc.num_qubits, qc.num_clbits
    deferred = QuantumCircuit(n_q + n_c)
    for inst in qc.data:
        qargs = [qc.find_bit(q).index for q in inst.qubits]
        if inst.operation.name == "measure":
            deferred.cx(qargs[0], n_q + qc.find_bit(inst.clbits[0]).index)
        elif inst.operation.name == "barrier":
            continue
        else:
            deferred.append(inst.operation, qargs)
    probs = Statevector(deferred).probabilities_dict(qargs=list(range(n_q, n_q + n_c)))
    return {k: v for k, v in probs.items() if v > TOL}


@pytest.mark.parametrize("layout", LAYOUTS, ids=lambda x: f"layout={x}")
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("level", [1, 3], ids=lambda x: f"O{x}")
@pytest.mark.parametrize("seed", range(3))
def test_estimator_expectation_values_preserved(stage, layout, seed, level):
    qc = _random_circuit(seed, measure=False)
    ideal = Statevector(qc).expectation_value(OBSERVABLE).real

    out = _transpile(qc, stage, layout, level)

    _assert_on_coupling_map(out)
    isa_observable = OBSERVABLE.apply_layout(out.layout)
    value = Statevector(out).expectation_value(isa_observable).real
    assert value == pytest.approx(ideal, abs=TOL)


@pytest.mark.parametrize("layout", LAYOUTS, ids=lambda x: f"layout={x}")
@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("level", [1, 3], ids=lambda x: f"O{x}")
@pytest.mark.parametrize("seed", range(3))
def test_sampler_distribution_preserved(stage, layout, seed, level):
    qc = _random_circuit(seed, measure=True)
    ideal = _measured_distribution(qc)

    out = _transpile(qc, stage, layout, level)

    _assert_on_coupling_map(out)
    got = _measured_distribution(out)
    for key in set(got) | set(ideal):
        assert got.get(key, 0.0) == pytest.approx(ideal.get(key, 0.0), abs=TOL), key
