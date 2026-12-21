"""arvak_lite.transpile on Cirq circuits, checked with Cirq's own simulator."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

cirq = pytest.importorskip("cirq")
pytest.importorskip("ply")  # cirq's QASM import dependency

from conftest import LEVELS, TOPOLOGIES, equal_up_to_global_phase, on_edges

from arvak_lite import transpile

Q = cirq.LineQubit.range(4)


def _theta(seed: int) -> float:
    return random.Random(seed).uniform(-math.pi, math.pi)


GATES = {
    "H": lambda: [cirq.H(Q[0])],
    "X": lambda: [cirq.X(Q[1])],
    "Y": lambda: [cirq.Y(Q[0])],
    "Z": lambda: [cirq.Z(Q[0])],
    "S": lambda: [cirq.S(Q[0])],
    "Sdg": lambda: [cirq.S(Q[0]) ** -1],
    "T": lambda: [cirq.T(Q[0])],
    "Tdg": lambda: [cirq.T(Q[0]) ** -1],
    "rx": lambda: [cirq.rx(_theta(1))(Q[0])],
    "ry": lambda: [cirq.ry(_theta(2))(Q[0])],
    "rz": lambda: [cirq.rz(_theta(3))(Q[0])],
    "XPow": lambda: [cirq.X(Q[0]) ** 0.37],
    "YPow": lambda: [cirq.Y(Q[0]) ** 0.21],
    "ZPow": lambda: [cirq.Z(Q[0]) ** 0.43],
    "HPow": lambda: [cirq.H(Q[0]) ** 0.5],
    "PhasedX": lambda: [cirq.PhasedXPowGate(phase_exponent=0.3, exponent=0.4)(Q[0])],
    "PhasedXZ": lambda: [cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)(Q[0])],
    "CNOT": lambda: [cirq.CNOT(Q[0], Q[1])],
    "CNOT_rev": lambda: [cirq.CNOT(Q[2], Q[0])],
    "CZ": lambda: [cirq.CZ(Q[0], Q[1])],
    "CZPow": lambda: [cirq.CZ(Q[0], Q[1]) ** 0.3],
    "CXPow": lambda: [cirq.CNOT(Q[0], Q[1]) ** 0.3],
    "SWAP": lambda: [cirq.SWAP(Q[0], Q[2])],
    "ISWAP": lambda: [cirq.ISWAP(Q[0], Q[1])],
    "ISWAPPow": lambda: [cirq.ISWAP(Q[0], Q[1]) ** 0.5],
    "XX": lambda: [cirq.XX(Q[0], Q[1]) ** 0.3],
    "YY": lambda: [cirq.YY(Q[0], Q[1]) ** 0.3],
    "ZZ": lambda: [cirq.ZZ(Q[0], Q[1]) ** 0.3],
    "FSim": lambda: [cirq.FSimGate(0.3, 0.2)(Q[0], Q[1])],
    "CCX": lambda: [cirq.CCX(Q[0], Q[1], Q[2])],
    "CCZ": lambda: [cirq.CCZ(Q[2], Q[0], Q[1])],
    "CSWAP": lambda: [cirq.CSWAP(Q[0], Q[1], Q[2])],
    "MCX3": lambda: [cirq.X(Q[3]).controlled_by(Q[0], Q[1], Q[2])],
    "MCZ_open": lambda: [cirq.Z(Q[3]).controlled_by(Q[0], Q[1], control_values=[0, 1])],
    "Matrix2q": lambda: [cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=3))(Q[1], Q[0])],
    "Matrix1q": lambda: [cirq.MatrixGate(cirq.testing.random_unitary(2, random_state=4))(Q[2])],
    "QFT": lambda: [cirq.qft(*Q[:3])],
}


def _with_context(ops: list) -> cirq.Circuit:
    qubits = sorted({q for op in ops for q in op.qubits})
    rng = random.Random(len(qubits))
    prep = [cirq.ry(rng.uniform(0.2, 3.0))(q) for q in qubits]
    return cirq.Circuit(prep, ops)


def _equiv(out: cirq.Circuit, qc: cirq.Circuit) -> bool:
    order = sorted(qc.all_qubits())
    assert set(out.all_qubits()) <= set(order)
    return equal_up_to_global_phase(out.unitary(qubit_order=order), qc.unitary(qubit_order=order))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", sorted(GATES))
def test_gates(name, level):
    qc = _with_context(GATES[name]())
    out = transpile(qc, optimization_level=level)
    assert isinstance(out, cirq.Circuit)
    assert _equiv(out, qc), name


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("seed", range(10))
def test_random_circuits(seed, level):
    qubits = cirq.LineQubit.range(1 + seed % 4)
    qc = cirq.testing.random_circuit(qubits, n_moments=12, op_density=0.8, random_state=seed)
    out = transpile(qc, optimization_level=level)
    order = sorted(qc.all_qubits())
    assert equal_up_to_global_phase(out.unitary(qubit_order=order), qc.unitary(qubit_order=order))


def test_qubit_identities_are_kept():
    a, b, c = cirq.GridQubit(3, 4), cirq.NamedQubit("anc"), cirq.LineQubit(7)
    qc = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.rz(0.3)(c), cirq.CZ(c, a))
    for level in LEVELS:
        out = transpile(qc, optimization_level=level)
        assert out.all_qubits() <= {a, b, c}
        assert _equiv(out, qc)


def test_measurement_keys_and_bit_order():
    a, b, c = cirq.LineQubit.range(3)
    qc = cirq.Circuit(
        cirq.X(a),
        cirq.X(c),
        cirq.measure(c, a, b, key="res"),
        cirq.measure(b, key="single"),
        cirq.measure(a, key="inv", invert_mask=(True,)),
        cirq.measure(c, key="weird key!"),
        cirq.measure(a, b, c, key="masked", invert_mask=(False, True, True)),
    )
    for level in LEVELS:
        out = transpile(qc, optimization_level=level)
        result = cirq.Simulator(seed=1).run(out, repetitions=5)
        assert result.measurements["res"].tolist() == [[1, 1, 0]] * 5
        assert result.measurements["single"].tolist() == [[0]] * 5
        assert result.measurements["inv"].tolist() == [[0]] * 5
        assert result.measurements["weird key!"].tolist() == [[1]] * 5
        assert result.measurements["masked"].tolist() == [[1, 1, 0]] * 5


def test_mid_circuit_measure_and_reset_distribution():
    a, b = cirq.LineQubit.range(2)
    qc = cirq.Circuit(
        cirq.H(a), cirq.measure(a, key="m0"), cirq.reset(a), cirq.X(a),
        cirq.measure(a, key="m1"), cirq.CNOT(a, b), cirq.H(b), cirq.measure(b, key="m2"),
    )
    for level in LEVELS:
        out = transpile(qc, optimization_level=level)
        res = cirq.Simulator(seed=5).run(out, repetitions=4000)
        assert res.measurements["m1"].min() == 1
        assert 0.45 < res.measurements["m0"].mean() < 0.55
        assert 0.45 < res.measurements["m2"].mean() < 0.55


def _final_probs(circuit: cirq.Circuit, keys: list[str]) -> dict[tuple, float]:
    """Exact joint distribution of terminal measurements via density-matrix simulation."""
    sim = cirq.DensityMatrixSimulator(dtype=np.complex128)
    unmeasured = cirq.Circuit(op for op in circuit.all_operations() if not cirq.is_measurement(op))
    measured = [op for op in circuit.all_operations() if cirq.is_measurement(op)]
    order = sorted(circuit.all_qubits())
    rho = sim.simulate(unmeasured, qubit_order=order).final_density_matrix
    probs = np.real(np.diag(rho))
    targets = [q for key in keys for op in measured if cirq.measurement_key_name(op) == key
               for q in op.qubits]
    out: dict[tuple, float] = {}
    n = len(order)
    for idx, p in enumerate(probs):
        if p < 1e-9:
            continue
        bits = [(idx >> (n - 1 - order.index(q))) & 1 for q in targets]
        out[tuple(bits)] = out.get(tuple(bits), 0.0) + p
    return out


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("basis", [None, ("cz", "rz", "sx", "x"), ("prx", "cz")],
                         ids=lambda b: "+".join(b) if b else "nobasis")
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("topology", sorted(TOPOLOGIES))
def test_coupling_map(topology, level, basis):
    edges = TOPOLOGIES[topology]
    qs = cirq.LineQubit.range(4)
    for seed in range(2):
        body = cirq.testing.random_circuit(qs, n_moments=10, op_density=0.9, random_state=40 + seed,
                                           gate_domain={cirq.CNOT: 2, cirq.H: 1, cirq.T: 1,
                                                        cirq.CZ: 2, cirq.X: 1, cirq.ISWAP: 2})
        qc = body + cirq.Circuit(cirq.measure(*qs, key="m"))
        out = transpile(qc, coupling_map=edges, optimization_level=level,
                        basis_gates=list(basis) if basis else None)
        assert all(isinstance(q, cirq.LineQubit) for q in out.all_qubits())
        pairs = [[q.x for q in op.qubits] for op in out.all_operations() if len(op.qubits) == 2]
        assert on_edges(pairs, edges)
        want = _final_probs(qc, ["m"])
        got = _final_probs(out, ["m"])
        for key in set(want) | set(got):
            assert got.get(key, 0) == pytest.approx(want.get(key, 0), abs=1e-6), (seed, key)


def test_basis_gates_prx_cz():
    qc = _with_context([cirq.CNOT(Q[0], Q[1]), cirq.ISWAP(Q[1], Q[2])])
    out = transpile(qc, basis_gates=["prx", "cz"])
    for op in out.all_operations():
        assert isinstance(op.gate, (cirq.PhasedXPowGate, cirq.CZPowGate)), op
    assert _equiv(out, qc)


def test_parameterized_circuit_rejected():
    import sympy

    qc = cirq.Circuit(cirq.rx(sympy.Symbol("t"))(Q[0]))
    with pytest.raises(ValueError, match="unresolved parameters"):
        transpile(qc)


def test_classically_controlled_rejected():
    # Classically controlled operations pass through since arvak 3.0 (oracle
    # tests: test_transpile_dynamic.py); the forms arvak cannot express are
    # still rejected loudly.
    qc = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], key="m"),
                      cirq.X(Q[1]).with_classical_controls("m"), cirq.measure(Q[1], key="out"))
    out = transpile(qc)
    assert any(isinstance(op, cirq.ClassicallyControlledOperation) for op in out.all_operations())
    assert (cirq.Simulator(seed=1).run(out, repetitions=100).measurements["out"] == 1).all()
    bitmask = cirq.Circuit(cirq.measure(Q[0], Q[1], key="m"),
                           cirq.X(Q[2]).with_classical_controls(
                               cirq.BitMaskKeyCondition("m", bitmask=1)))
    with pytest.raises(ValueError, match="classical condition"):
        transpile(bitmask)


def test_empty_circuit():
    out = transpile(cirq.Circuit())
    assert isinstance(out, cirq.Circuit) and len(out) == 0
