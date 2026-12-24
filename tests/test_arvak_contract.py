"""The arvak API surface arvak-lite depends on, and execution on arvak's simulator.

arvak-lite deliberately uses only arvak's core API:

- ``arvak.Circuit`` (``isinstance``, ``Circuit(name, num_qubits=...)``,
  ``.num_qubits``, ``.num_clbits``, ``.depth()``)
- ``arvak.from_qasm(str)`` / ``arvak.to_qasm(circuit)`` (OpenQASM 3.0)
- ``arvak.compile(circuit, coupling_map=, basis_gates=, optimization_level=)``
- ``arvak.CouplingMap.from_edge_list(n, edges)`` / ``.num_qubits``
- ``arvak.BasisGates(list[str])``
- the installed distribution's version (``importlib.metadata``)

If a major arvak release changes any of these, this file fails first.
"""

from __future__ import annotations

import inspect
import random
from importlib import metadata

import arvak
import pytest

from arvak_lite import transpile
from arvak_lite._qasm import parse_arvak_qasm
from arvak_lite.transpile import arvak_version


def test_core_api_exists():
    for name in ("Circuit", "from_qasm", "to_qasm", "compile", "CouplingMap", "BasisGates"):
        assert hasattr(arvak, name), name
    assert callable(arvak.CouplingMap.from_edge_list)
    params = inspect.signature(arvak.compile).parameters
    assert {"coupling_map", "basis_gates", "optimization_level"} <= set(params)


def test_version_is_discoverable():
    assert arvak_version() == metadata.version("arvak")


def test_circuit_constructor_and_accessors():
    c = arvak.Circuit("t", num_qubits=3)
    c.h(0).cx(0, 1)
    assert c.num_qubits == 3 and c.num_clbits == 0 and c.depth() == 2


def test_compile_without_coupling_map_keeps_width_and_bits():
    text = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[4] q;\nbit[3] c;\n'
        "h q[0];\ncx q[0], q[3];\nc[2] = measure q[3];\nc[0] = measure q[0];\n"
    )
    for level in range(4):
        out = parse_arvak_qasm(arvak.to_qasm(arvak.compile(arvak.from_qasm(text),
                                                           optimization_level=level)))
        assert out.num_qubits == 4 and out.num_clbits == 3
        measures = sorted((op.clbits[0], op.qubits[0]) for op in out.ops if op.name == "measure")
        assert measures == [(0, 0), (2, 3)]


def test_coupling_map_from_edge_list():
    cmap = arvak.CouplingMap.from_edge_list(4, [(0, 1), (1, 2), (2, 3)])
    assert cmap.num_qubits == 4


def test_parse_errors_are_runtime_errors():
    with pytest.raises(RuntimeError):
        arvak.from_qasm("definitely not qasm")


def test_compile_errors_are_runtime_errors():
    c = arvak.from_qasm('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\ncx q[0], q[2];\n')
    with pytest.raises(RuntimeError):
        arvak.compile(c, coupling_map=arvak.CouplingMap.from_edge_list(3, [(0, 1)]))


# ---------------------------------------------------------------------------
# Inputs that never leave arvak: arvak.Circuit and OpenQASM strings
# ---------------------------------------------------------------------------

def test_arvak_circuit_in_arvak_circuit_out():
    c = arvak.Circuit("bell", num_qubits=2)
    c.h(0).cx(0, 1)
    for level in range(4):
        out = transpile(c, optimization_level=level)
        assert isinstance(out, arvak.Circuit)


def test_qasm_in_qasm_out():
    out = transpile('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n')
    assert isinstance(out, str) and out.startswith("OPENQASM 3.0;")


def _tv_distance(a: dict, b: dict) -> float:
    ta, tb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / ta - b.get(k, 0) / tb) for k in set(a) | set(b))


def _random_qasm(seed: int, n: int) -> str:
    rng = random.Random(seed)
    lines = ['OPENQASM 3.0;', 'include "stdgates.inc";', f"qubit[{n}] q;", f"bit[{n}] c;"]
    for _ in range(20):
        a, b = rng.sample(range(n), 2)
        gate = rng.choice(["h", "x", "t", "sx", "rz", "ry", "cx", "cz", "swap", "crz"])
        if gate in ("rz", "ry"):
            lines.append(f"{gate}({rng.uniform(-3, 3)}) q[{a}];")
        elif gate == "crz":
            lines.append(f"crz({rng.uniform(-3, 3)}) q[{a}], q[{b}];")
        elif gate in ("cx", "cz", "swap"):
            lines.append(f"{gate} q[{a}], q[{b}];")
        else:
            lines.append(f"{gate} q[{a}];")
    lines += [f"c[{i}] = measure q[{i}];" for i in range(n)]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("level", range(4))
@pytest.mark.parametrize("seed", range(3))
def test_execution_on_arvak_sim_matches_aer(seed, level):
    """Backend execution: compile for a device, run on arvak's simulator,
    compare with Qiskit Aer on the uncompiled circuit."""
    aer = pytest.importorskip("qiskit_aer")
    from qiskit import qasm3

    text = _random_qasm(seed, 4)
    out = transpile(text, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]],
                    basis_gates=["cz", "rz", "sx", "x"], optimization_level=level)
    got = arvak.run_sim(arvak.from_qasm(out), 20000)
    want = aer.AerSimulator(seed_simulator=seed).run(qasm3.loads(text), shots=20000).result().get_counts()
    assert _tv_distance(got, want) < 0.03
