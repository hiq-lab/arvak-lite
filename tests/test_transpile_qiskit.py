"""arvak_lite.transpile on Qiskit circuits, checked against Qiskit's own simulators.

Unitary circuits: ``Operator`` equality up to global phase.
Measured circuits: exact outcome distribution via deferred measurement on a
``Statevector``; mid-circuit measurement/reset via Aer sampling.
"""

from __future__ import annotations

import math
import random

import pytest

pytest.importorskip("qiskit")

from conftest import (
    ATOL,
    LEVELS,
    TOPOLOGIES,
    angles,
    assert_distributions_close,
    equal_up_to_global_phase,
    normalize_counts,
    on_edges,
)
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.library import (
    MCPhaseGate,
    MCXGate,
    UnitaryGate,
    get_standard_gate_name_mapping,
)
from qiskit.quantum_info import Operator, Statevector, random_unitary

from arvak_lite import transpile

STANDARD = get_standard_gate_name_mapping()
GATE_NAMES = sorted(
    name for name, g in STANDARD.items()
    if name not in ("measure", "reset", "delay", "barrier", "global_phase", "store")
    and g.num_qubits > 0
)


def _equiv(a: QuantumCircuit, b: QuantumCircuit) -> bool:
    return equal_up_to_global_phase(Operator(a).data, Operator(b).data)


def _gate_circuit(name: str, seed: int) -> QuantumCircuit:
    rng = random.Random(seed)
    template = STANDARD[name]
    gate = template.base_class(*angles(rng, len(template.params)))
    qc = QuantumCircuit(template.num_qubits)
    qubits = list(range(template.num_qubits))
    rng.shuffle(qubits)
    # embed in a non-trivial context so wrong qubit order shows up
    for q in range(template.num_qubits):
        qc.ry(rng.uniform(0.1, 3.0), q)
    qc.append(gate, qubits)
    return qc


def _random_circuit(seed: int, n: int, depth: int, measure: bool = False) -> QuantumCircuit:
    rng = random.Random(seed)
    one = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg"]
    one_p = ["rx", "ry", "rz", "p"]
    two = ["cx", "cy", "cz", "ch", "swap", "iswap", "ecr", "dcx"]
    two_p = ["crx", "cry", "crz", "cp", "rxx", "ryy", "rzz", "rzx"]
    qc = QuantumCircuit(n, n if measure else 0)
    for _ in range(depth):
        kind = rng.random()
        if kind < 0.3:
            getattr(qc, rng.choice(one))(rng.randrange(n))
        elif kind < 0.55:
            getattr(qc, rng.choice(one_p))(rng.uniform(-math.pi, math.pi), rng.randrange(n))
        elif kind < 0.7:
            qc.u(*angles(rng, 3), rng.randrange(n))
        elif kind < 0.85 and n >= 2:
            a, b = rng.sample(range(n), 2)
            getattr(qc, rng.choice(two))(a, b)
        elif n >= 2:
            a, b = rng.sample(range(n), 2)
            getattr(qc, rng.choice(two_p))(rng.uniform(-math.pi, math.pi), a, b)
        if n >= 3 and rng.random() < 0.08:
            a, b, c = rng.sample(range(n), 3)
            (qc.ccx if rng.random() < 0.5 else qc.cswap)(a, b, c)
    if measure:
        qc.measure(range(n), range(n))
    return qc


def _deferred_distribution(qc: QuantumCircuit) -> dict[str, float]:
    """Exact distribution of all classical bits; idle qubits are dropped first."""
    active = sorted({qc.find_bit(q).index for inst in qc.data for q in inst.qubits
                     if inst.operation.name != "barrier"})
    index = {q: i for i, q in enumerate(active)}
    n_q, n_c = len(active), qc.num_clbits
    deferred = QuantumCircuit(n_q + n_c)
    for inst in qc.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        qargs = [index[qc.find_bit(q).index] for q in inst.qubits]
        if name == "measure":
            deferred.cx(qargs[0], n_q + qc.find_bit(inst.clbits[0]).index)
        else:
            deferred.append(inst.operation, qargs)
    probs = Statevector(deferred).probabilities_dict(qargs=list(range(n_q, n_q + n_c)))
    return {k: v for k, v in probs.items() if v > 1e-9}


# ---------------------------------------------------------------------------
# Every standard gate, every level
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", GATE_NAMES)
def test_every_standard_gate(name, level):
    for seed in range(2):
        qc = _gate_circuit(name, seed)
        out = transpile(qc, optimization_level=level)
        assert isinstance(out, QuantumCircuit)
        assert out.num_qubits == qc.num_qubits
        assert _equiv(out, qc), f"{name} seed={seed} level={level}"


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("controls", [3, 4])
def test_multi_controlled_gates(controls, level):
    rng = random.Random(controls)
    qc = QuantumCircuit(controls + 1)
    for q in range(controls + 1):
        qc.ry(rng.uniform(0.1, 3.0), q)
    qc.append(MCXGate(controls), list(range(controls + 1)))
    qc.append(MCPhaseGate(rng.uniform(-3, 3), controls), list(range(controls + 1)))
    qc.mcrz(rng.uniform(-3, 3), list(range(1, controls + 1)), 0)
    qc.append(MCXGate(controls, ctrl_state=1), list(range(controls + 1)))  # open control
    assert _equiv(transpile(qc, optimization_level=level), qc)


@pytest.mark.parametrize("level", LEVELS)
def test_unitary_and_custom_gates(level):
    inner = QuantumCircuit(2, name="mygate")
    inner.h(0)
    inner.crx(0.7, 0, 1)
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(random_unitary(4, seed=7)), [2, 0])
    qc.append(inner.to_gate(), [1, 2])
    qc.append(inner.to_gate().control(1), [0, 1, 2])
    assert _equiv(transpile(qc, optimization_level=level), qc)


def test_gate_named_like_standard_is_expanded():
    """A user gate that merely shares a standard name must not be read as one."""
    fake = QuantumCircuit(1, name="h")
    fake.x(0)
    qc = QuantumCircuit(1)
    qc.append(fake.to_gate(), [0])
    out = transpile(qc, optimization_level=0)
    assert _equiv(out, qc)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("seed", range(12))
def test_random_circuits(seed, level):
    qc = _random_circuit(seed, n=1 + seed % 5, depth=25)
    assert _equiv(transpile(qc, optimization_level=level), qc), f"seed={seed}"


# ---------------------------------------------------------------------------
# Measurements, registers, bit order
# ---------------------------------------------------------------------------

def test_registers_and_bits_are_kept():
    a, b = QuantumRegister(2, "a"), QuantumRegister(1, "b")
    x, y = ClassicalRegister(1, "x"), ClassicalRegister(2, "y")
    qc = QuantumCircuit(a, b, x, y, name="regs")
    qc.x(a[1])
    qc.measure(a[0], x[0])
    qc.measure(a[1], y[1])
    qc.measure(b[0], y[0])
    for level in LEVELS:
        out = transpile(qc, optimization_level=level)
        assert out.qregs == qc.qregs and out.cregs == qc.cregs
        assert out.qubits == qc.qubits and out.clbits == qc.clbits
        assert _deferred_distribution(out) == pytest.approx(_deferred_distribution(qc))


@pytest.mark.parametrize("level", LEVELS)
def test_permuted_measurement_targets(level):
    qc = QuantumCircuit(4, 4)
    qc.x(0)
    qc.x(3)
    qc.measure(0, 2)
    qc.measure(1, 0)
    qc.measure(2, 3)
    qc.measure(3, 1)
    out = transpile(qc, optimization_level=level)
    assert _deferred_distribution(out) == {"0110": pytest.approx(1.0)}


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("seed", range(6))
def test_measured_distribution(seed, level):
    qc = _random_circuit(100 + seed, n=4, depth=20, measure=True)
    want = _deferred_distribution(qc)
    got = _deferred_distribution(transpile(qc, optimization_level=level))
    assert_distributions_close(got, want, ATOL)


@pytest.mark.parametrize("level", LEVELS)
def test_mid_circuit_measure_and_reset(level):
    aer = pytest.importorskip("qiskit_aer")
    qc = QuantumCircuit(2, 3)
    qc.h(0)
    qc.measure(0, 0)
    qc.reset(0)
    qc.x(0)
    qc.measure(0, 1)
    qc.cx(0, 1)
    qc.h(1)
    qc.measure(1, 2)
    out = transpile(qc, optimization_level=level)
    assert out.count_ops()["measure"] == 3 and out.count_ops()["reset"] == 1
    sim = aer.AerSimulator(seed_simulator=11)
    want = normalize_counts(sim.run(qc, shots=20000).result().get_counts())
    got = normalize_counts(sim.run(out, shots=20000).result().get_counts())
    assert_distributions_close(got, want, 0.03)


@pytest.mark.parametrize("level", LEVELS)
def test_barriers_are_kept(level):
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier([0, 1, 2])
    qc.h(0)
    qc.h(0)
    qc.barrier(3)
    out = transpile(qc, optimization_level=level)
    assert out.count_ops().get("barrier") == 3
    assert _equiv(out, qc)


def test_global_phase_is_kept_without_optimization():
    qc = QuantumCircuit(1, global_phase=0.5)
    qc.x(0)
    out = transpile(qc, optimization_level=0)
    assert Operator(out) == Operator(qc)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("width", [0, 1, 3])
def test_empty_circuits(width):
    qc = QuantumCircuit(width)
    out = transpile(qc)
    assert out.num_qubits == width and len(out.data) == 0


def test_wide_circuit():
    n = 60
    qc = QuantumCircuit(n, n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(range(n), range(n))
    out = transpile(qc)
    assert out.num_qubits == n and out.count_ops()["measure"] == n
    assert out.count_ops()["cx"] == n - 1


def test_unbound_parameters_rejected():
    theta = Parameter("theta")
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    with pytest.raises(ValueError, match="unbound parameters"):
        transpile(qc)
    bound = qc.assign_parameters({theta: 0.3})
    assert _equiv(transpile(bound), bound)


def test_control_flow_rejected():
    # if_else passes through since arvak 3.0 (oracle tests: test_transpile_dynamic.py) ...
    qc = QuantumCircuit(1, 2)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    qc.x(0)
    qc.measure(0, 1)
    out = transpile(qc)
    assert out.count_ops()["if_else"] == 1
    assert _deferred_distribution_without_blocks(out) == {"10": 1.0}
    # ... loops and switch are still rejected loudly.
    loops = []
    for kind in ("while", "for", "switch"):
        loop = QuantumCircuit(1, 1)
        loop.measure(0, 0)
        if kind == "while":
            with loop.while_loop((loop.clbits[0], 1)):
                loop.x(0)
        elif kind == "for":
            with loop.for_loop(range(2)):
                loop.x(0)
        else:
            with loop.switch(loop.clbits[0]) as case, case(1):
                loop.x(0)
        loops.append(loop)
    for loop in loops:
        with pytest.raises(ValueError, match="control flow"):
            transpile(loop)


def _deferred_distribution_without_blocks(qc: QuantumCircuit) -> dict[str, float]:
    """Deterministic program: the measured |0> never enters the block."""
    from qiskit_aer import AerSimulator

    counts = AerSimulator(seed_simulator=1).run(qc, shots=200).result().get_counts()
    return {k: v / 200 for k, v in counts.items()}


def test_delay_in_dt_kept_and_seconds_rejected():
    qc = QuantumCircuit(1)
    qc.delay(100, 0, unit="dt")
    qc.x(0)
    out = transpile(qc, optimization_level=0)
    assert out.count_ops().get("delay") == 1
    qc2 = QuantumCircuit(1)
    qc2.delay(1.0, 0, unit="us")
    with pytest.raises(ValueError, match="dt"):
        transpile(qc2)


# ---------------------------------------------------------------------------
# Targets: basis gates and coupling maps
# ---------------------------------------------------------------------------

BASES = [
    ["cx", "rz", "sx", "x"],
    ["cz", "rz", "sx", "x"],
    ["prx", "cz"],
    ["rx", "ry", "rz", "cz"],
    ["ecr", "rz", "sx", "x"],
]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("basis", BASES, ids=lambda b: "+".join(b))
def test_basis_gates(basis, level):
    qc = _random_circuit(7, n=3, depth=20)
    out = transpile(qc, basis_gates=basis, optimization_level=level)
    allowed = {"r" if g == "prx" else g for g in basis}
    assert set(out.count_ops()) <= allowed, out.count_ops()
    assert _equiv(out, qc)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("topology", sorted(TOPOLOGIES))
def test_coupling_map_measured_distribution(topology, level):
    edges = TOPOLOGIES[topology]
    for seed in range(3):
        qc = _random_circuit(200 + seed, n=5, depth=18, measure=True)
        out = transpile(qc, coupling_map=edges, optimization_level=level)
        device = max(max(e) for e in edges) + 1
        assert out.num_qubits == device
        assert out.clbits == qc.clbits and out.cregs == qc.cregs
        pairs = [[out.find_bit(q).index for q in inst.qubits]
                 for inst in out.data if inst.operation.num_qubits == 2
                 and inst.operation.name != "barrier"]
        assert on_edges(pairs, edges), topology
        assert not any(inst.operation.num_qubits > 2 for inst in out.data
                       if inst.operation.name != "barrier")
        assert_distributions_close(_deferred_distribution(out), _deferred_distribution(qc), ATOL)


@pytest.mark.parametrize("level", LEVELS)
def test_coupling_map_and_basis(level):
    edges = TOPOLOGIES["garnet20"]
    qc = _random_circuit(300, n=5, depth=18, measure=True)
    out = transpile(qc, coupling_map=edges, basis_gates=["prx", "cz"], optimization_level=level)
    assert set(out.count_ops()) <= {"r", "cz", "measure"}
    assert_distributions_close(_deferred_distribution(out), _deferred_distribution(qc), ATOL)


def test_coupling_map_object_forms():
    import arvak
    from qiskit.transpiler import CouplingMap

    qc = _random_circuit(301, n=3, depth=10, measure=True)
    want = _deferred_distribution(qc)
    for cmap in (CouplingMap([[0, 1], [1, 2]]), arvak.CouplingMap.linear(3), [(0, 1), (1, 2)]):
        out = transpile(qc, coupling_map=cmap)
        assert_distributions_close(_deferred_distribution(out), want, ATOL)


@pytest.mark.parametrize("bad", [[[0, -1]], [[0, 1, 2]], [["a", "b"]], []])
def test_invalid_coupling_maps(bad):
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    with pytest.raises(ValueError):
        transpile(qc, coupling_map=bad)


def test_circuit_wider_than_device_rejected():
    qc = QuantumCircuit(5)
    qc.cx(0, 4)
    with pytest.raises(ValueError, match="coupling map only 3"):
        transpile(qc, coupling_map=[[0, 1], [1, 2]])


@pytest.mark.parametrize("level", [-1, 4, 1.0, True, "3"])
def test_invalid_optimization_level(level):
    with pytest.raises(ValueError, match="optimization_level"):
        transpile(QuantumCircuit(1), optimization_level=level)


def test_metrics():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(range(3), range(3))
    out, metrics = transpile(qc, return_metrics=True)
    assert isinstance(out, QuantumCircuit)
    assert metrics["gate_count"] == 3
    assert metrics["two_qubit_gate_count"] == 2
    assert metrics["ops"]["measure"] == 3
    assert metrics["num_qubits"] == 3
    assert metrics["depth"] >= 3
    assert metrics["arvak_version"] not in ("", "unknown")
