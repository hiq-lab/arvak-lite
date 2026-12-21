"""Dynamic circuits (classical if/else feed-forward) through arvak_lite.transpile.

Oracles, per framework its own simulator:

* Qiskit: an exact branch enumerator built on ``qiskit.quantum_info.Statevector``
  (every measurement splits the state, ``if_else`` evaluates its condition per
  branch), cross-checked against Qiskit Aer sampling; deterministic programs
  (teleportation) are asserted shot by shot on Aer.
* Cirq: ``cirq.Simulator`` with fixed seeds (joint distribution of all keys,
  seeded, so the check is reproducible) and exact shot-by-shot assertions for
  deterministic programs.
* PennyLane: ``default.qubit`` with ``mcm_method="tree-traversal"``, which
  returns exact probabilities and expectation values for mid-circuit programs.
"""

from __future__ import annotations

import math
import random
from collections import Counter

import numpy as np
import pytest
from conftest import LEVELS, TOPOLOGIES, on_edges

from arvak_lite import transpile

DEVICES = {"none": None, "linear5": TOPOLOGIES["linear5"], "grid2x3": TOPOLOGIES["grid2x3"]}
BASES = {"none": None, "ibm": ["cx", "rz", "sx", "x"], "iqm": ["cz", "prx"]}


# ===========================================================================
# Qiskit
# ===========================================================================

qiskit = pytest.importorskip("qiskit")
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.classical import expr
from qiskit.quantum_info import Statevector


def _active(qc: QuantumCircuit) -> list[int]:
    found: set[int] = set()

    def visit(circ, qmap):
        for inst in circ.data:
            op = inst.operation
            qs = [qmap[q] for q in inst.qubits]
            if op.name == "if_else":
                for body in op.blocks:
                    if body is not None:
                        visit(body, dict(zip(body.qubits, qs)))
            elif op.name not in ("barrier", "delay"):
                found.update(qs)

    visit(qc, {q: i for i, q in enumerate(qc.qubits)})
    return sorted(found)


def _cond_value(condition, cmap, bits) -> bool:
    if isinstance(condition, tuple):
        target, value = condition
        if isinstance(target, ClassicalRegister):
            reg = sum(bits[cmap[b]] << i for i, b in enumerate(target))
            return reg == int(value)
        return bits[cmap[target]] == int(value)
    return bool(_eval_expr(condition, cmap, bits))


def _eval_expr(node, cmap, bits):
    if isinstance(node, expr.Var):
        v = node.var
        if isinstance(v, ClassicalRegister):
            return sum(bits[cmap[b]] << i for i, b in enumerate(v))
        return bits[cmap[v]]
    if isinstance(node, expr.Value):
        return int(node.value)
    if isinstance(node, expr.Cast):
        return _eval_expr(node.operand, cmap, bits)
    if isinstance(node, expr.Unary) and node.op == expr.Unary.Op.LOGIC_NOT:
        return not _eval_expr(node.operand, cmap, bits)
    if isinstance(node, expr.Binary):
        a, b = _eval_expr(node.left, cmap, bits), _eval_expr(node.right, cmap, bits)
        ops = {expr.Binary.Op.EQUAL: lambda: a == b, expr.Binary.Op.NOT_EQUAL: lambda: a != b,
               expr.Binary.Op.LOGIC_AND: lambda: bool(a) and bool(b),
               expr.Binary.Op.LOGIC_OR: lambda: bool(a) or bool(b)}
        return ops[node.op]()
    raise NotImplementedError(node)


def exact_distribution(qc: QuantumCircuit) -> dict[str, float]:
    """Exact distribution of all classical bits (key: clbit 0 rightmost)."""
    active = _active(qc)
    index = {q: i for i, q in enumerate(active)}
    n = max(len(active), 1)
    branches = [(1.0, Statevector.from_label("0" * n), (0,) * qc.num_clbits)]

    def run(circ, qmap, cmap, branches):
        for inst in circ.data:
            op = inst.operation
            qs = [qmap[q] for q in inst.qubits]
            cs = [cmap[c] for c in inst.clbits]
            if op.name in ("barrier", "delay"):
                continue
            if op.name == "if_else":
                cond_map = dict(cmap)
                new = []
                for br in branches:
                    taken = _cond_value(op.condition, cond_map, br[2])
                    body = op.blocks[0] if taken else (op.blocks[1] if len(op.blocks) > 1 else None)
                    if body is None:
                        new.append(br)
                        continue
                    bq = {b: qs[i] for i, b in enumerate(body.qubits)}
                    bc = {b: cs[i] for i, b in enumerate(body.clbits)}
                    new += run(body, bq, bc, [br])
                branches = new
                continue
            if op.name in ("measure", "reset"):
                q = index[qs[0]]
                new = []
                for p, sv, bits in branches:
                    probs = sv.probabilities([q])
                    for outcome in (0, 1):
                        if probs[outcome] < 1e-14:
                            continue
                        proj = np.zeros((2, 2))
                        proj[outcome, outcome] = 1 / math.sqrt(probs[outcome])
                        nsv = sv.evolve(proj, [q])
                        nbits = bits
                        if op.name == "measure":
                            nbits = tuple(outcome if i == cs[0] else b for i, b in enumerate(bits))
                        elif outcome:
                            nsv = nsv.evolve(np.array([[0, 1], [1, 0]]), [q])
                        new.append((p * probs[outcome], nsv, nbits))
                branches = new
                continue
            branches = [(p, sv.evolve(op, [index[q] for q in qs]), bits) for p, sv, bits in branches]
        return branches

    out: dict[str, float] = {}
    for p, _, bits in run(qc, {q: i for i, q in enumerate(qc.qubits)},
                          {c: i for i, c in enumerate(qc.clbits)}, branches):
        key = "".join(str(b) for b in reversed(bits))
        out[key] = out.get(key, 0.0) + p
    return {k: v for k, v in out.items() if v > 1e-12}


def assert_same_distribution(got, want, atol=1e-9):
    for k in set(got) | set(want):
        assert abs(got.get(k, 0.0) - want.get(k, 0.0)) < atol, (k, got, want)


def _has_if(qc) -> bool:
    return any(inst.operation.name == "if_else" for inst in qc.data)


def _two_qubit_pairs(qc):
    pairs = []

    def visit(circ, qmap):
        for inst in circ.data:
            qs = [qmap[q] for q in inst.qubits]
            if inst.operation.name == "if_else":
                for body in inst.operation.blocks:
                    if body is not None:
                        visit(body, dict(zip(body.qubits, qs)))
            elif len(qs) == 2 and inst.operation.name != "barrier":
                pairs.append(tuple(qs))

    visit(qc, {q: i for i, q in enumerate(qc.qubits)})
    return pairs


def _gate_names(qc):
    names = set()

    def visit(circ):
        for inst in circ.data:
            if inst.operation.name == "if_else":
                for body in inst.operation.blocks:
                    if body is not None:
                        visit(body)
            else:
                names.add(inst.operation.name)

    visit(qc)
    return names


# -- hand-written dynamic circuits ------------------------------------------

def teleport(bit: int) -> QuantumCircuit:
    q, c = QuantumRegister(3, "q"), ClassicalRegister(3, "c")
    qc = QuantumCircuit(q, c)
    if bit:
        qc.x(0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    with qc.if_test((c[1], 1)):
        qc.x(2)
    with qc.if_test((c[0], 1)):
        qc.z(2)
    qc.measure(2, 2)
    return qc


def if_else_branches() -> QuantumCircuit:
    qc = QuantumCircuit(3, 3)
    qc.ry(1.1, 0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.h(1)
        qc.cx(1, 2)
    with else_:
        qc.ry(0.4, 2)
        qc.cz(2, 1)
        qc.rx(0.9, 1)
    qc.measure([1, 2], [1, 2])
    return qc


def register_conditions() -> QuantumCircuit:
    q = QuantumRegister(4, "q")
    a, b = ClassicalRegister(2, "a"), ClassicalRegister(2, "b")
    qc = QuantumCircuit(q, a, b)
    qc.h(0)
    qc.ry(0.7, 1)
    qc.measure(0, a[0])
    qc.measure(1, a[1])
    with qc.if_test((a, 2)):
        qc.x(2)
    with qc.if_test(expr.not_equal(a, 1)):
        qc.ry(0.5, 3)
    with qc.if_test(expr.logic_not(a[0])):
        qc.cx(2, 3)
    with qc.if_test(expr.equal(a[1], False)):
        qc.h(2)
    qc.measure(2, b[0])
    qc.measure(3, b[1])
    return qc


def nested_and_measure_in_body() -> QuantumCircuit:
    qc = QuantumCircuit(3, 4)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(1)
        qc.measure(1, 1)
        with qc.if_test((qc.clbits[1], 1)):
            qc.x(2)
    with qc.if_test((qc.clbits[1], 0)):
        qc.ry(0.3, 2)
    qc.measure(2, 2)
    qc.reset(0)
    qc.measure(0, 3)
    return qc


def non_contiguous_register() -> QuantumCircuit:
    q = QuantumRegister(3, "q")
    c = ClassicalRegister(3, "c")
    qc = QuantumCircuit(q, c)
    qc.h(0)
    qc.h(1)
    qc.measure(0, 0)
    qc.measure(1, 2)
    # c == 0b101: c[0] = 1, c[1] = 0, c[2] = 1
    with qc.if_test((c, 5)):
        qc.x(2)
    qc.measure(2, 1)
    return qc


def active_reset() -> QuantumCircuit:
    qc = QuantumCircuit(2, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
        qc.x(1)
    qc.measure(0, 1)
    qc.measure(1, 2)
    return qc



def register_truthiness() -> QuantumCircuit:
    """``bool(reg)`` (any bit set) and ``!reg`` (all bits clear) conditions.

    Not checked against Aer: qiskit-aer 0.18.4 evaluates both inverted
    (``bool(reg)`` as ``reg == 0``) while it handles ``reg != 0`` correctly;
    see ``test_register_truthiness_matches_comparison_form``.
    """
    from qiskit.circuit.classical import types

    a, o = ClassicalRegister(2, "a"), ClassicalRegister(2, "o")
    qc = QuantumCircuit(QuantumRegister(4, "q"), a, o)
    qc.ry(0.8, 0)
    qc.ry(1.9, 1)
    qc.measure(0, a[0])
    qc.measure(1, a[1])
    with qc.if_test(expr.cast(a, types.Bool())) as else_:
        qc.x(2)
    with else_:
        qc.ry(0.5, 2)
    with qc.if_test(expr.logic_not(a)):
        qc.cx(2, 3)
    qc.measure(2, o[0])
    qc.measure(3, o[1])
    return qc

HAND = {
    "teleport0": lambda: teleport(0),
    "teleport1": lambda: teleport(1),
    "if_else": if_else_branches,
    "registers": register_conditions,
    "nested": nested_and_measure_in_body,
    "non_contiguous": non_contiguous_register,
    "active_reset": active_reset,
    "register_truthiness": register_truthiness,
}


def random_dynamic(seed: int) -> QuantumCircuit:
    rng = random.Random(seed)
    n, m = rng.randint(2, 4), rng.randint(2, 4)
    qc = QuantumCircuit(n, m)
    measured: list[int] = []

    def gates(k):
        for _ in range(k):
            r = rng.random()
            if r < 0.4:
                getattr(qc, rng.choice(["h", "x", "s", "t", "sx", "y"]))(rng.randrange(n))
            elif r < 0.7:
                getattr(qc, rng.choice(["rx", "ry", "rz"]))(rng.uniform(-3, 3), rng.randrange(n))
            elif n >= 2:
                a, b = rng.sample(range(n), 2)
                name = rng.choice(["cx", "cz", "swap", "cry"])
                if name == "cry":
                    qc.cry(rng.uniform(-3, 3), a, b)
                else:
                    getattr(qc, name)(a, b)

    for _ in range(rng.randint(2, 4)):
        gates(rng.randint(1, 4))
        q, c = rng.randrange(n), rng.randrange(m)
        qc.measure(q, c)
        measured.append(c)
        if rng.random() < 0.85:
            c0 = rng.choice(measured)
            kind = rng.random()
            if kind < 0.6 or len(set(measured)) < 2:
                cond = (qc.clbits[c0], rng.randint(0, 1))
            else:
                bits = rng.sample(sorted(set(measured)), 2)
                cond = expr.equal(expr.lift(qc.clbits[bits[0]]), bool(rng.randint(0, 1)))
            with qc.if_test(cond) as else_:
                gates(rng.randint(1, 3))
            if rng.random() < 0.4:
                with else_:
                    gates(rng.randint(1, 2))
    gates(rng.randint(0, 2))
    for q in range(min(n, m)):
        qc.measure(q, q)
    return qc


RANDOM_SEEDS = list(range(40))


@pytest.mark.parametrize("name", sorted(HAND))
def test_qiskit_hand_written_matches_exact_oracle(name):
    qc = HAND[name]()
    want = exact_distribution(qc)
    for level in LEVELS:
        out = transpile(qc, optimization_level=level)
        assert isinstance(out, QuantumCircuit) and _has_if(out), level
        assert out.num_clbits == qc.num_clbits
        assert_same_distribution(exact_distribution(out), want)


@pytest.mark.parametrize("device", ["linear5", "grid2x3"])
@pytest.mark.parametrize("basis", sorted(BASES))
@pytest.mark.parametrize("name", sorted(HAND))
def test_qiskit_hand_written_on_device(name, basis, device):
    qc = HAND[name]()
    want = exact_distribution(qc)
    edges = DEVICES[device]
    for level in (0, 3):
        out = transpile(qc, optimization_level=level, coupling_map=edges, basis_gates=BASES[basis])
        assert _has_if(out)
        assert on_edges(_two_qubit_pairs(out), edges), (name, basis, level)
        if BASES[basis] is not None:
            allowed = set(BASES[basis]) | {"measure", "reset", "barrier", "delay"}
            allowed |= {"r"} if "prx" in BASES[basis] else set()
            assert _gate_names(out) <= allowed, _gate_names(out)
        assert_same_distribution(exact_distribution(out), want)


@pytest.mark.parametrize("seed", RANDOM_SEEDS)
def test_qiskit_random_dynamic(seed):
    qc = random_dynamic(seed)
    want = exact_distribution(qc)
    rng = random.Random(seed)
    level = LEVELS[seed % len(LEVELS)]
    device = ["none", "linear5", "grid2x3"][seed % 3]
    basis = ["none", "ibm", "iqm"][(seed // 3) % 3]
    out = transpile(qc, optimization_level=level, coupling_map=DEVICES[device],
                    basis_gates=BASES[basis])
    assert_same_distribution(exact_distribution(out), want)
    del rng


def test_random_generator_produces_blocks():
    with_blocks = sum(_has_if(random_dynamic(s)) for s in RANDOM_SEEDS)
    assert with_blocks >= 30


@pytest.mark.parametrize("name", ["if_else", "registers", "nested"])
def test_exact_oracle_agrees_with_aer(name):
    """The enumerator itself is checked against Aer sampling (seeded)."""
    aer = pytest.importorskip("qiskit_aer")
    qc = HAND[name]()
    shots = 20_000
    counts = aer.AerSimulator(seed_simulator=3).run(qc, shots=shots).result().get_counts()
    got = {k.replace(" ", ""): v / shots for k, v in counts.items()}
    assert_same_distribution(got, exact_distribution(qc), atol=0.02)
    out = transpile(qc, coupling_map=TOPOLOGIES["linear5"], basis_gates=BASES["ibm"])
    counts = aer.AerSimulator(seed_simulator=4).run(out, shots=shots).result().get_counts()
    got = {k.replace(" ", ""): v / shots for k, v in counts.items()}
    assert_same_distribution(got, exact_distribution(qc), atol=0.02)



def test_register_truthiness_matches_comparison_form():
    """bool(reg) == (reg != 0) and !reg == (reg == 0), checked on Aer.

    Aer evaluates the comparison form correctly, so the transpiled
    truthiness circuit is compared with Aer on the comparison form.
    """
    aer = pytest.importorskip("qiskit_aer")
    from qiskit.circuit.classical import types

    def build(comparison: bool):
        a, o = ClassicalRegister(2, "a"), ClassicalRegister(1, "o")
        qc = QuantumCircuit(QuantumRegister(3, "q"), a, o)
        qc.ry(0.8, 0)
        qc.ry(1.9, 1)
        qc.measure([0, 1], a)
        cond = expr.not_equal(a, 0) if comparison else expr.cast(a, types.Bool())
        with qc.if_test(cond) as else_:
            qc.x(2)
        with else_:
            qc.ry(0.5, 2)
        cond = expr.equal(a, 0) if comparison else expr.logic_not(a)
        with qc.if_test(cond):
            qc.ry(1.1, 2)
        qc.measure(2, o[0])
        return qc

    want = exact_distribution(build(False))
    assert_same_distribution(exact_distribution(build(True)), want)
    shots = 20_000
    counts = aer.AerSimulator(seed_simulator=6).run(build(True), shots=shots).result().get_counts()
    assert_same_distribution({k.replace(" ", ""): v / shots for k, v in counts.items()},
                             want, atol=0.02)
    out = transpile(build(False), coupling_map=TOPOLOGIES["linear5"], basis_gates=BASES["iqm"])
    assert_same_distribution(exact_distribution(out), want)

@pytest.mark.parametrize("bit", [0, 1])
def test_teleportation_is_deterministic_on_aer(bit):
    aer = pytest.importorskip("qiskit_aer")
    qc = teleport(bit)
    out = transpile(qc, coupling_map=TOPOLOGIES["grid2x3"], basis_gates=BASES["iqm"])
    counts = aer.AerSimulator(seed_simulator=5).run(out, shots=2000).result().get_counts()
    assert all(k.replace(" ", "")[0] == str(bit) for k in counts), counts


def test_qiskit_metrics_count_blocks():
    out, metrics = transpile(teleport(1), return_metrics=True)
    assert metrics["ops"]["if_else"] == 2
    assert out.count_ops()["if_else"] == 2


def test_qiskit_unsupported_control_flow_still_rejected():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 1)):
        qc.x(0)
        qc.measure(0, 0)
    with pytest.raises(ValueError, match="control flow"):
        transpile(qc)
    qc = QuantumCircuit(2, 2)
    qc.measure([0, 1], [0, 1])
    with qc.if_test(expr.logic_and(qc.clbits[0], qc.clbits[1])):
        qc.x(0)
    with pytest.raises(ValueError, match="unsupported if_else condition"):
        transpile(qc)
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with qc.for_loop(range(2)):
        qc.x(0)
    with pytest.raises(ValueError, match="control flow"):
        transpile(qc)


def test_qiskit_plugin_rejects_control_flow_loudly():
    from qiskit import transpile as qiskit_transpile
    from qiskit.transpiler import TranspilerError

    qc = teleport(1)
    with pytest.raises(TranspilerError, match="control flow"):
        qiskit_transpile(qc, optimization_method="arvak", optimization_level=1)


# ===========================================================================
# Cirq
# ===========================================================================

cirq = pytest.importorskip("cirq")
sympy = pytest.importorskip("sympy")

CQ = cirq.LineQubit.range(4)


def _cirq_joint(circuit, reps, seed):
    result = cirq.Simulator(seed=seed).run(circuit, repetitions=reps)
    keys = sorted(result.measurements)
    rows = np.concatenate([result.measurements[k] for k in keys], axis=1)
    return keys, Counter(map(tuple, rows))


def _cirq_tvd(a, b, reps):
    return 0.5 * sum(abs(a[k] - b[k]) for k in set(a) | set(b)) / reps


def cirq_teleport(bit):
    q0, q1, q2 = CQ[:3]
    ops = [cirq.X(q0)] if bit else []
    ops += [cirq.H(q1), cirq.CNOT(q1, q2), cirq.CNOT(q0, q1), cirq.H(q0),
            cirq.measure(q0, key="a"), cirq.measure(q1, key="b"),
            cirq.X(q2).with_classical_controls("b"), cirq.Z(q2).with_classical_controls("a"),
            cirq.measure(q2, key="out")]
    return cirq.Circuit(ops)


def cirq_mixed():
    q0, q1, q2, q3 = CQ
    m = sympy.Symbol("r")
    return cirq.Circuit(
        cirq.H(q0), cirq.ry(0.7).on(q1), cirq.H(q3),
        cirq.measure(q0, key="m"),
        cirq.measure(q1, q3, key="r", invert_mask=(False, True)),
        cirq.X(q2).with_classical_controls("m"),
        cirq.ry(0.4).on(q2).with_classical_controls(cirq.SympyCondition(sympy.Eq(m, 2))),
        cirq.H(q2).with_classical_controls(cirq.SympyCondition(sympy.Ne(m, 1))),
        cirq.CZ(q2, q0).with_classical_controls("r", "m"),
        cirq.rx(0.3).on(q2).with_classical_controls(
            cirq.SympyCondition(sympy.Eq(sympy.Symbol("m"), 0))),
        cirq.measure(q2, key="z"), cirq.measure(q0, key="w"),
    )


@pytest.mark.parametrize("bit", [0, 1])
@pytest.mark.parametrize("device", ["none", "linear5"])
def test_cirq_teleportation_deterministic(bit, device):
    circuit = cirq_teleport(bit)
    for level in LEVELS:
        out = transpile(circuit, optimization_level=level, coupling_map=DEVICES[device])
        assert any(isinstance(op, cirq.ClassicallyControlledOperation) for op in out.all_operations())
        res = cirq.Simulator(seed=level).run(out, repetitions=500)
        assert (res.measurements["out"][:, 0] == bit).all()


@pytest.mark.parametrize("device", ["none", "linear5", "grid2x3"])
def test_cirq_mixed_conditions_match_simulator(device):
    circuit = cirq_mixed()
    reps = 20_000
    keys, want = _cirq_joint(circuit, reps, seed=11)
    for level in (0, 3):
        out = transpile(circuit, optimization_level=level, coupling_map=DEVICES[device])
        keys2, got = _cirq_joint(out, reps, seed=12)
        assert keys2 == keys
        assert _cirq_tvd(got, want, reps) < 0.03, (device, level)


def test_cirq_unsupported_conditions_rejected():
    q0, q1 = CQ[:2]
    bitmask = cirq.Circuit(cirq.measure(q0, q1, key="m"),
                           cirq.X(q1).with_classical_controls(
                               cirq.BitMaskKeyCondition("m", bitmask=1)))
    with pytest.raises(ValueError, match="condition"):
        transpile(bitmask)
    expr_ = cirq.Circuit(cirq.measure(q0, key="m"),
                         cirq.X(q1).with_classical_controls(
                             cirq.SympyCondition(sympy.Symbol("m") > 0)))
    with pytest.raises(ValueError, match="sympy condition"):
        transpile(expr_)


# ===========================================================================
# PennyLane
# ===========================================================================

qml = pytest.importorskip("pennylane")


def _pl_compare(qfunc, kwargs_list):
    dev = qml.device("default.qubit")
    original = qml.QNode(qfunc, dev, mcm_method="tree-traversal")
    want = original()
    for kwargs in kwargs_list:
        out = transpile(original, **kwargs)
        got = out()
        for w, g in zip(want, got):
            np.testing.assert_allclose(np.asarray(g), np.asarray(w), atol=1e-9)
        ops = qml.workflow.construct_tape(out)().operations
        assert any(isinstance(op, qml.ops.Conditional) for op in ops)


PL_KWARGS = [
    {"optimization_level": 0}, {"optimization_level": 3},
    {"coupling_map": TOPOLOGIES["linear5"]},
    {"coupling_map": TOPOLOGIES["grid2x3"], "basis_gates": ["cz", "rx", "ry", "rz"]},
]


def test_pennylane_teleportation():
    def f():
        qml.RY(1.234, 0)
        qml.Hadamard(1)
        qml.CNOT([1, 2])
        qml.CNOT([0, 1])
        qml.Hadamard(0)
        a, b = qml.measure(0), qml.measure(1)
        qml.cond(b, qml.PauliX)(2)
        qml.cond(a, qml.PauliZ)(2)
        return qml.probs(wires=[2]), qml.expval(a), qml.expval(qml.PauliZ(2))

    _pl_compare(f, PL_KWARGS)
    # The teleported state equals RY(1.234)|0> exactly: <Z> = cos(1.234).
    dev = qml.device("default.qubit")
    out = transpile(qml.QNode(f, dev, mcm_method="tree-traversal"), coupling_map=TOPOLOGIES["linear5"])
    assert abs(out()[2] - math.cos(1.234)) < 1e-9


def test_pennylane_conditions_and_reset():
    def f():
        qml.Hadamard(0)
        m0 = qml.measure(0)
        qml.RY(0.8, 1)
        m1 = qml.measure(1, reset=True)
        qml.cond(m0 & ~m1, qml.PauliX)(2)
        qml.cond(m0, qml.RX, qml.RY)(0.3, wires=2)
        qml.cond(m0 + 2 * m1 == 2, qml.CRX)(0.7, wires=[2, 1])
        qml.CNOT([2, 0])
        return qml.probs(wires=[0, 1, 2]), qml.expval(m0), qml.probs(op=[m0, m1])

    _pl_compare(f, PL_KWARGS)


@pytest.mark.parametrize("seed", range(15))
def test_pennylane_random_dynamic(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 3)
    plan = []
    for _ in range(rng.randint(2, 3)):
        plan.append(("gates", [(rng.choice(["RX", "RY", "H", "CNOT"]), rng.uniform(-3, 3),
                                rng.sample(range(n), 2)) for _ in range(rng.randint(1, 3))]))
        plan.append(("measure", rng.randrange(n), rng.random() < 0.3))
        plan.append(("cond", rng.randint(0, 3), rng.choice(["RX", "PauliX", "CNOT"]),
                     rng.uniform(-3, 3), rng.sample(range(n), 2)))

    def apply(name, theta, wires):
        if name in ("RX", "RY"):
            getattr(qml, name)(theta, wires=wires[0])
        elif name == "H":
            qml.Hadamard(wires[0])
        elif name == "PauliX":
            qml.PauliX(wires[0])
        else:
            qml.CNOT(wires)

    def f():
        ms = []
        for step in plan:
            if step[0] == "gates":
                for g in step[1]:
                    apply(*g)
            elif step[0] == "measure":
                ms.append(qml.measure(step[1], reset=step[2]))
            else:
                _, kind, name, theta, wires = step
                cond = ms[-1] if kind == 0 or len(ms) < 2 else (
                    ~ms[-1] if kind == 1 else (ms[-1] & ms[-2] if kind == 2 else ms[-1] + ms[-2] == 1))
                qml.cond(cond, lambda n=name, t=theta, w=wires: apply(n, t, w))()
        return qml.probs(wires=list(range(n))), qml.expval(ms[0])

    _pl_compare(f, [PL_KWARGS[seed % len(PL_KWARGS)]])


def test_pennylane_unsupported_rejected():
    def post():
        qml.Hadamard(0)
        m = qml.measure(0, postselect=1)
        qml.cond(m, qml.PauliX)(1)
        return qml.probs(wires=[1])

    with pytest.raises(ValueError, match="postselect"):
        transpile(qml.QNode(post, qml.device("default.qubit")))

    def wide():
        ms = [qml.measure(i) for i in range(5)]
        qml.cond(sum(ms) == 2, qml.PauliX)(5)
        return qml.probs(wires=[5])

    with pytest.raises(ValueError, match="up to 4"):
        transpile(qml.QNode(wide, qml.device("default.qubit")))
