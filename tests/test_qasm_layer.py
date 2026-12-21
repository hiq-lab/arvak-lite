"""The OpenQASM layer between frameworks and Arvak.

- every gate Arvak emits survives emit -> arvak.from_qasm -> arvak.to_qasm -> parse;
- every lowering rule is an exact identity (up to global phase);
- every framework builder maps every Arvak gate to the same matrix as Qiskit;
- QASM 2.0 input translation and measurement sinking behave as documented.
"""

from __future__ import annotations

import math
import random

import arvak
import pytest

from arvak_lite._qasm import (
    ARVAK_GATES,
    ConversionError,
    Op,
    emit_qasm3,
    eval_angle,
    lower,
    parse_arvak_qasm,
    qasm2_to_arvak_qasm3,
    sink_measurements,
)

ARITY = {
    "id": (1, 0), "x": (1, 0), "y": (1, 0), "z": (1, 0), "h": (1, 0), "s": (1, 0),
    "sdg": (1, 0), "t": (1, 0), "tdg": (1, 0), "sx": (1, 0), "sxdg": (1, 0),
    "rx": (1, 1), "ry": (1, 1), "rz": (1, 1), "p": (1, 1), "u3": (1, 3), "prx": (1, 2),
    "cx": (2, 0), "cy": (2, 0), "cz": (2, 0), "ch": (2, 0), "swap": (2, 0),
    "iswap": (2, 0), "ecr": (2, 0), "crx": (2, 1), "cry": (2, 1), "crz": (2, 1),
    "cp": (2, 1), "rxx": (2, 1), "ryy": (2, 1), "rzz": (2, 1), "ccx": (3, 0), "cswap": (3, 0),
}
GATES = sorted(ARITY)


def _op(name: str, seed: int = 0, n: int = 3) -> Op:
    rng = random.Random(hash((name, seed)) & 0xFFFF)
    nq, np_ = ARITY[name]
    qubits = tuple(rng.sample(range(n), nq))
    return Op(name, tuple(rng.uniform(-math.pi, math.pi) for _ in range(np_)), qubits)


def test_gate_table_covers_arvak_parser():
    assert {g for g in ARVAK_GATES if g not in ("U", "r")} == set(ARITY)


# ---------------------------------------------------------------------------
# Angles and parsing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("expr", "value"),
    [("pi", math.pi), ("-pi/2", -math.pi / 2), ("(pi / 8.0)", math.pi / 8),
     ("(-(pi) / 8.0)", -math.pi / 8), ("0.000000042146848510894035", 4.2146848510894035e-08),
     ("2*pi/3", 2 * math.pi / 3), ("1e-3", 1e-3), ("-(0.5)", -0.5), ("π/4", math.pi / 4)],
)
def test_eval_angle(expr, value):
    assert eval_angle(expr) == pytest.approx(value, abs=1e-15)


@pytest.mark.parametrize("expr", ["__import__('os')", "a+1", "sin(1)", "1 if 1 else 2", ""])
def test_eval_angle_rejects_non_constants(expr):
    with pytest.raises(ValueError):
        eval_angle(expr)


@pytest.mark.parametrize("name", GATES)
def test_every_gate_round_trips_through_arvak(name):
    for seed in range(3):
        op = _op(name, seed)
        text = emit_qasm3(3, 0, [op])
        parsed = parse_arvak_qasm(arvak.to_qasm(arvak.from_qasm(text)))
        assert parsed.num_qubits == 3
        if name == "id":  # arvak drops identities on import
            assert parsed.ops == ()
            continue
        assert len(parsed.ops) == 1
        got = parsed.ops[0]
        assert got.name == op.name and got.qubits == op.qubits
        assert got.params == pytest.approx(op.params, abs=1e-12)


def test_directives_round_trip_through_arvak():
    ops = [Op("h", (), (0,)), Op("barrier", (), (0, 1, 2)), Op("measure", (), (2,), (1,)),
           Op("reset", (), (2,)), Op("delay", (100.0,), (1,)), Op("measure", (), (0,), (0,))]
    parsed = parse_arvak_qasm(arvak.to_qasm(arvak.from_qasm(emit_qasm3(3, 2, ops))))
    assert parsed.num_clbits == 2
    assert sorted(parsed.ops, key=repr) == sorted(ops, key=repr)


@pytest.mark.parametrize(
    "text",
    ["OPENQASM 3.0;\nqubit[1] q;\nfoo q[0];\n",
     "OPENQASM 3.0;\nqubit[1] q;\nx r[0];\n",
     "OPENQASM 3.0;\nqubit[1] q;\nif (c == 1) x q[0];\n",
     "OPENQASM 3.0;\nqubit[1] q;\nrx(theta) q[0];\n"],
)
def test_parse_rejects_unknown_statements(text):
    with pytest.raises(ValueError):
        parse_arvak_qasm(text)


# ---------------------------------------------------------------------------
# Lowering identities and framework builders (Qiskit is the reference)
# ---------------------------------------------------------------------------

qiskit = pytest.importorskip("qiskit")
from conftest import equal_up_to_global_phase
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from arvak_lite import _qiskit


def _reference(ops: list[Op], n: int = 3):
    qc = QuantumCircuit(n)
    for op in ops:
        qc.append(_qiskit.operation(op), list(op.qubits))
    return Operator(qc).data


@pytest.mark.parametrize("name", GATES)
def test_lowering_is_exact(name):
    basis = frozenset({"rz", "ry", "rx", "cx", "h", "x", "y", "z", "s", "sdg", "t", "tdg"})
    for seed in range(3):
        op = _op(name, seed)
        lowered = lower([op], basis)
        assert all(o.name in basis for o in lowered)
        assert equal_up_to_global_phase(_reference(lowered), _reference([op])), name


@pytest.mark.parametrize("name", GATES)
def test_cirq_builder_matches_qiskit(name):
    cirq = pytest.importorskip("cirq")
    from arvak_lite._cirq import CirqContext, from_arvak
    from arvak_lite._qasm import ParsedCircuit

    qubits = tuple(cirq.LineQubit.range(3))
    for seed in range(3):
        op = _op(name, seed)
        out = from_arvak(ParsedCircuit(3, 0, (op,)), CirqContext(qubits, ()), on_device=False)
        u = out.unitary(qubit_order=list(reversed(qubits)))
        assert equal_up_to_global_phase(u, _reference([op])), name


@pytest.mark.parametrize("name", GATES)
def test_pennylane_builder_matches_qiskit(name):
    qml = pytest.importorskip("pennylane")
    from arvak_lite._pennylane import _build_ops

    for seed in range(3):
        op = _op(name, seed)
        ops = _build_ops([op], [0, 1, 2])
        u = qml.matrix(qml.tape.QuantumScript(ops, []), wire_order=[2, 1, 0])
        assert equal_up_to_global_phase(u, _reference([op])), name


@pytest.mark.parametrize("name", GATES)
def test_qrisp_builder_matches_qiskit(name):
    pytest.importorskip("qrisp")
    from qrisp import QuantumCircuit as QrispCircuit

    from arvak_lite._qasm import ParsedCircuit
    from arvak_lite._qrisp import from_arvak

    for seed in range(3):
        op = _op(name, seed)
        out = from_arvak(ParsedCircuit(3, 0, (op,)), QrispCircuit(3), on_device=False)
        u = Operator(out.to_qiskit()).data
        assert equal_up_to_global_phase(u, _reference([op])), name


# ---------------------------------------------------------------------------
# QASM 2.0 input
# ---------------------------------------------------------------------------

def test_qasm2_aliases_and_broadcasts():
    text = """OPENQASM 2.0;
include "qelib1.inc";
qreg a[2];
qreg b[1];
creg c[3];
u1(0.3) a[0];
u2(0.1, 0.2) a[1];
u(0.1,0.2,0.3) b[0];
cu1(pi/4) a[0], b[0];
h a;
measure a -> c[0];
measure b[0] -> c[2];
"""
    parsed = parse_arvak_qasm(arvak.to_qasm(arvak.from_qasm(qasm2_to_arvak_qasm3(text))))
    names = [op.name for op in parsed.ops]
    assert names.count("h") == 2 and names.count("measure") == 3
    assert {"p", "u3", "cp"} <= set(names)


def test_qasm2_string_input_to_transpile():
    from arvak_lite import transpile

    text = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nu2(0,pi) q[0];\ncx q[0],q[1];\nmeasure q -> c;\n'
    out = transpile(text)
    assert out.startswith("OPENQASM 3.0;")
    counts = arvak.run_sim(arvak.from_qasm(out), 2000)
    assert set(counts) == {"00", "11"}


def test_qasm2_conditionals_rejected():
    text = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ncreg c[1];\nif(c==1) x q[0];\n'
    with pytest.raises(ConversionError):
        qasm2_to_arvak_qasm3(text)


# ---------------------------------------------------------------------------
# Measurement sinking
# ---------------------------------------------------------------------------

def test_sink_follows_swaps_and_stops_at_gates():
    ops = [
        Op("measure", (), (0,), (0,)),
        Op("swap", (), (0, 1)),
        Op("h", (), (2,)),
        Op("swap", (), (1, 2)),
        Op("measure", (), (0,), (1,)),
        Op("x", (), (0,)),
    ]
    out = sink_measurements(ops)
    assert out == [
        Op("swap", (), (0, 1)),
        Op("h", (), (2,)),
        Op("swap", (), (1, 2)),
        Op("measure", (), (0,), (1,)),
        Op("x", (), (0,)),
        Op("measure", (), (2,), (0,)),
    ]


def test_sink_keeps_order_of_writes_to_one_clbit():
    """Regression: measure q1 -> c0, then q0 -> c0 must leave q0's value in c0."""
    ops = [Op("x", (), (0,)), Op("measure", (), (1,), (0,)), Op("measure", (), (0,), (0,))]
    out = sink_measurements(ops)
    measures = [op for op in out if op.name == "measure"]
    assert [m.qubits for m in measures] == [(1,), (0,)]


def test_sink_stops_at_feed_forward_blocks():
    from arvak_lite._qasm import if_else

    block = if_else((0, 1), [Op("x", (), (2,))])
    ops = [Op("measure", (), (0,), (0,)), Op("swap", (), (0, 1)), block,
           Op("measure", (), (1,), (1,)), Op("swap", (), (1, 2))]
    out = sink_measurements(ops)
    # The first measurement lands before the block that reads it, after the SWAP.
    assert out[:3] == [Op("swap", (), (0, 1)), Op("measure", (), (1,), (0,)), block]
    assert out[3:] == [Op("swap", (), (1, 2)), Op("measure", (), (2,), (1,))]


def test_feed_forward_round_trip_through_arvak():
    from arvak_lite._qasm import if_else

    ops = [
        Op("h", (), (0,)),
        Op("measure", (), (0,), (0,)),
        if_else((0, 1), [Op("x", (), (1,))]),
        if_else((1, 0), [Op("z", (), (1,))], [Op("ry", (0.25,), (2,)), Op("h", (), (2,))]),
        if_else(((0, 1), 2), [Op("cx", (), (2, 0))]),
        if_else(((2, 4), 3), [Op("s", (), (0,))]),
        if_else((3, 0), [if_else((0, 1), [Op("cz", (), (0, 1))])], [Op("x", (), (0,))]),
        Op("measure", (), (2,), (2,)),
    ]
    text = emit_qasm3(3, 5, ops)
    assert "let _cond0 = c[{2, 4}];" in text and "c[0:1] == 2" in text
    parsed = parse_arvak_qasm(arvak.to_qasm(arvak.from_qasm(text)))
    assert list(parsed.ops) == ops
    assert parse_arvak_qasm(text).ops == tuple(ops)


def test_lower_recurses_into_blocks():
    from arvak_lite._qasm import if_else

    out = lower([if_else((0, 1), [Op("swap", (), (0, 1))], [Op("cz", (), (0, 1))])], {"cx", "h"})
    assert [op.name for op in out[0].true_ops] == ["cx", "cx", "cx"]
    assert [op.name for op in out[0].false_ops] == ["h", "cx", "h"]


# ---------------------------------------------------------------------------
# Custom gate definitions (Arvak ignores definition bodies)
# ---------------------------------------------------------------------------

def _qiskit_custom_gate_circuit():
    inner = QuantumCircuit(2, name="entangle")
    inner.h(0)
    inner.cx(0, 1)
    inner.rz(0.3, 1)
    outer = QuantumCircuit(3, name="outer")
    outer.append(inner.to_gate(), [2, 0])
    outer.ry(0.2, 1)
    qc = QuantumCircuit(3)
    qc.append(outer.to_gate(), [0, 1, 2])
    qc.append(inner.to_gate(), [1, 2])
    return qc


def test_qasm3_string_with_custom_gates():
    from qiskit import qasm3

    from arvak_lite import transpile

    qc = _qiskit_custom_gate_circuit()
    out = transpile(qasm3.dumps(qc), optimization_level=0)
    ref = _qiskit.from_arvak(parse_arvak_qasm(arvak.to_qasm(arvak.from_qasm(out))), qc, False)
    assert equal_up_to_global_phase(Operator(ref).data, Operator(qc).data)


def test_qasm2_string_with_parametric_custom_gates():
    from qiskit import qasm2

    from arvak_lite import transpile

    text = """OPENQASM 2.0;
include "qelib1.inc";
gate twist(a, b) x, y { rz(a/2) x; cx x, y; ry(-b) y; cx y, x; }
gate wrap(t) x, y, z { twist(t, 2*t) z, x; h y; }
qreg q[3];
wrap(0.7) q[0], q[1], q[2];
twist(pi/3, 0.1) q[1], q[0];
"""
    out = transpile(text, optimization_level=0)
    ref = _qiskit.from_arvak(parse_arvak_qasm(arvak.to_qasm(arvak.from_qasm(out))),
                             QuantumCircuit(3), False)
    assert equal_up_to_global_phase(Operator(ref).data, Operator(qasm2.loads(text)).data)
