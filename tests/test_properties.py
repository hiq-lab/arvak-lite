"""Property-based tests (hypothesis, derandomized so CI runs are reproducible).

Property 1: for any circuit and optimization level, ``transpile`` returns an
equivalent circuit (same unitary up to global phase).
Property 2: for any measured circuit and device, the compiled circuit gives
the same exact outcome distribution and only uses coupling-map edges.
Property 3: framework -> arvak -> framework round trips at level 0 are exact
for every framework that is installed.
"""

from __future__ import annotations

import math

import pytest

hypothesis = pytest.importorskip("hypothesis")
pytest.importorskip("qiskit")

from conftest import (
    ATOL,
    TOPOLOGIES,
    assert_distributions_close,
    equal_up_to_global_phase,
    on_edges,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from test_transpile_qiskit import _deferred_distribution

from arvak_lite import transpile

SETTINGS = settings(max_examples=60, deadline=None, derandomize=True,
                    suppress_health_check=[HealthCheck.too_slow])

ONE = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg"]
ONE_P = ["rx", "ry", "rz", "p"]
TWO = ["cx", "cy", "cz", "ch", "swap", "iswap", "ecr", "dcx"]
TWO_P = ["crx", "cry", "crz", "cp", "rxx", "ryy", "rzz", "rzx"]
THREE = ["ccx", "cswap"]

angle = st.floats(min_value=-2 * math.pi, max_value=2 * math.pi, allow_nan=False)


@st.composite
def circuits(draw, max_qubits: int = 4, max_ops: int = 20, measure: bool = False):
    n = draw(st.integers(min_value=1, max_value=max_qubits))
    qc = QuantumCircuit(n, n if measure else 0)
    for _ in range(draw(st.integers(min_value=0, max_value=max_ops))):
        arity = draw(st.sampled_from([1, 1, 2, 2, 3] if n >= 3 else [1, 2] if n == 2 else [1]))
        qubits = draw(st.permutations(range(n)))[:arity]
        if arity == 1:
            if draw(st.booleans()):
                getattr(qc, draw(st.sampled_from(ONE)))(*qubits)
            else:
                getattr(qc, draw(st.sampled_from(ONE_P)))(draw(angle), *qubits)
        elif arity == 2:
            if draw(st.booleans()):
                getattr(qc, draw(st.sampled_from(TWO)))(*qubits)
            else:
                getattr(qc, draw(st.sampled_from(TWO_P)))(draw(angle), *qubits)
        else:
            getattr(qc, draw(st.sampled_from(THREE)))(*qubits)
        if draw(st.integers(0, 9)) == 0:
            qc.barrier()
    if measure:
        targets = draw(st.permutations(range(n)))
        for q, c in zip(range(n), targets):
            qc.measure(q, c)
    return qc


@SETTINGS
@given(qc=circuits(), level=st.integers(0, 3))
def test_equivalence_property(qc, level):
    out = transpile(qc, optimization_level=level)
    assert equal_up_to_global_phase(Operator(out).data, Operator(qc).data)


@SETTINGS
@given(qc=circuits(measure=True), level=st.integers(0, 3),
       topology=st.sampled_from(sorted(TOPOLOGIES)),
       basis=st.sampled_from([None, ["cz", "rz", "sx", "x"], ["prx", "cz"], ["cx", "rz", "sx", "x"]]))
def test_device_property(qc, level, topology, basis):
    edges = TOPOLOGIES[topology]
    out = transpile(qc, coupling_map=edges, basis_gates=basis, optimization_level=level)
    pairs = [[out.find_bit(q).index for q in inst.qubits] for inst in out.data
             if inst.operation.num_qubits == 2 and inst.operation.name != "barrier"]
    assert on_edges(pairs, edges)
    assert_distributions_close(_deferred_distribution(out), _deferred_distribution(qc), ATOL)


@SETTINGS
@given(qc=circuits(max_qubits=3, max_ops=12))
def test_cross_framework_round_trip_property(qc):
    """Random circuits reach Cirq through Qiskit's QASM 2 exporter and come back equal."""
    pytest.importorskip("cirq")
    from cirq.contrib.qasm_import import circuit_from_qasm
    from qiskit import qasm2
    from qiskit import transpile as qiskit_transpile
    from qiskit.transpiler.passes import RemoveBarriers

    # Cirq's QASM importer knows neither barriers nor most qelib1 extras.
    flat = RemoveBarriers()(qiskit_transpile(qc, basis_gates=["u", "cx"], optimization_level=0))
    circuit = circuit_from_qasm(qasm2.dumps(flat))
    out = transpile(circuit, optimization_level=0)
    order = sorted(circuit.all_qubits())
    assert equal_up_to_global_phase(out.unitary(qubit_order=order),
                                    circuit.unitary(qubit_order=order))
