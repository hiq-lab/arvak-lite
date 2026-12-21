"""arvak_lite.transpile on Qrisp circuits and sessions, checked with Qrisp's simulator."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

pytest.importorskip("qrisp")

from conftest import LEVELS, TOPOLOGIES, equal_up_to_global_phase
from qrisp import QuantumCircuit, QuantumFloat, QuantumVariable, cx, h

from arvak_lite import transpile

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _a(rng):
    return rng.uniform(-math.pi, math.pi)


def _builders(rng):
    return {
        "h": lambda qc: qc.h(0), "x": lambda qc: qc.x(1), "y": lambda qc: qc.y(0),
        "z": lambda qc: qc.z(0), "s": lambda qc: qc.s(0), "s_dg": lambda qc: qc.s_dg(0),
        "t": lambda qc: qc.t(0), "t_dg": lambda qc: qc.t_dg(0), "sx": lambda qc: qc.sx(0),
        "sx_dg": lambda qc: qc.sx_dg(0), "rx": lambda qc: qc.rx(_a(rng), 0),
        "ry": lambda qc: qc.ry(_a(rng), 0), "rz": lambda qc: qc.rz(_a(rng), 0),
        "p": lambda qc: qc.p(_a(rng), 2), "u3": lambda qc: qc.u3(_a(rng), _a(rng), _a(rng), 0),
        "r": lambda qc: qc.r(_a(rng), _a(rng), 1),
        "cx": lambda qc: qc.cx(2, 0), "cy": lambda qc: qc.cy(0, 1), "cz": lambda qc: qc.cz(0, 1),
        "cp": lambda qc: qc.cp(_a(rng), 0, 2), "crx": lambda qc: qc.crx(_a(rng), 1, 0),
        "swap": lambda qc: qc.swap(0, 2), "rxx": lambda qc: qc.rxx(_a(rng), 0, 1),
        "ryy": lambda qc: qc.ryy(_a(rng), 1, 2), "rzz": lambda qc: qc.rzz(_a(rng), 0, 2),
        "ccx": lambda qc: qc.ccx(0, 1, 2), "mcx3": lambda qc: qc.mcx([0, 1, 2], 3),
        "mcx_open": lambda qc: qc.mcx([0, 1], 3, ctrl_state="01"),
        "xxyy": lambda qc: qc.xxyy(_a(rng), _a(rng), 0, 1),
        "gphase": lambda qc: qc.gphase(0.3, 1), "id": lambda qc: qc.id(0),
    }


NAMES = sorted(_builders(random.Random(0)))


def _with_context(name: str, seed: int) -> QuantumCircuit:
    rng = random.Random(seed)
    qc = QuantumCircuit(4)
    for q in range(4):
        qc.ry(rng.uniform(0.2, 3.0), q)
    _builders(rng)[name](qc)
    return qc


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", NAMES)
def test_gates(name, level):
    for seed in range(2):
        qc = _with_context(name, seed)
        out = transpile(qc, optimization_level=level)
        assert isinstance(out, QuantumCircuit)
        assert out.qubits == qc.qubits
        assert equal_up_to_global_phase(out.get_unitary(), qc.get_unitary(), atol=1e-5), name


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("seed", range(6))
def test_random_circuits(seed, level):
    rng = random.Random(seed)
    names = [n for n in NAMES if n not in ("mcx3", "mcx_open")]
    qc = QuantumCircuit(4)
    builders = _builders(rng)
    for _ in range(15):
        builders[rng.choice(names)](qc)
    out = transpile(qc, optimization_level=level)
    assert equal_up_to_global_phase(out.get_unitary(), qc.get_unitary(), atol=1e-5)


@pytest.mark.parametrize("level", LEVELS)
def test_measurement_bit_order(level):
    qc = QuantumCircuit(3, 3)
    qc.x(0)
    qc.x(2)
    qc.measure(0, 1)
    qc.measure(1, 2)
    qc.measure(2, 0)
    out = transpile(qc, optimization_level=level)
    assert out.clbits == qc.clbits
    assert out.run(shots=100) == qc.run(shots=100)


def test_quantum_session_arithmetic():
    a = QuantumFloat(3)
    b = QuantumFloat(3)
    a[:] = 3
    b[:] = 2
    c = a + b
    want = c.get_measurement()
    compiled = transpile(c.qs)
    assert isinstance(compiled, QuantumCircuit)
    reference = c.qs.compile()
    assert equal_up_to_global_phase(compiled.get_unitary()[:, 0], reference.get_unitary()[:, 0],
                                    atol=1e-5)
    assert list(want) == [5]


def test_bell_session():
    qv = QuantumVariable(2)
    h(qv[0])
    cx(qv[0], qv[1])
    compiled = transpile(qv.qs)
    state = compiled.statevector_array()
    np.testing.assert_allclose(np.abs(state) ** 2, [0.5, 0, 0, 0.5], atol=1e-6)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("topology", ["linear5", "grid2x3", "garnet20"])
def test_coupling_map_counts(topology, level):
    qc = QuantumCircuit(4, 4)
    qc.x(0)
    qc.cx(0, 3)
    qc.cx(3, 1)
    qc.h(2)
    qc.cz(2, 0)
    qc.h(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.measure(3, 3)
    out = transpile(qc, coupling_map=TOPOLOGIES[topology], optimization_level=level)
    assert len(out.qubits) == max(max(e) for e in TOPOLOGIES[topology]) + 1
    assert out.run(shots=200) == qc.run(shots=200)


def test_unbound_parameters_rejected():
    from sympy import Symbol

    qc = QuantumCircuit(1)
    qc.rx(Symbol("t"), 0)
    with pytest.raises(ValueError, match="unbound parameters"):
        transpile(qc)
