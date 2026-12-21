"""Optional integrations: Pulser, qBraid, pyQuil (skipped when not installed)."""

from __future__ import annotations

import arvak
import pytest
from conftest import equal_up_to_global_phase

from arvak_lite import transpile


def _qiskit_bell_plus():
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.4, 2)
    qc.cz(2, 1)
    qc.rzz(0.3, 0, 2)
    return qc


# ---------------------------------------------------------------------------
# Pulser: pulse-level input is not a gate circuit
# ---------------------------------------------------------------------------

def test_pulser_sequence_is_rejected_not_silently_emptied():
    pulser = pytest.importorskip("pulser")
    from pulser.devices import MockDevice

    reg = pulser.Register.square(2, spacing=5, prefix="q")
    seq = pulser.Sequence(reg, MockDevice)
    seq.declare_channel("ryd", "rydberg_global")
    seq.add(pulser.Pulse.ConstantPulse(100, 1.0, 0.0, 0.0), "ryd")
    with pytest.raises(NotImplementedError, match="Pulser"):
        transpile(seq)


# ---------------------------------------------------------------------------
# qBraid: compiled circuits are valid inputs for qBraid's converters
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target", ["cirq", "qasm3", "qasm2", "braket"])
def test_compiled_qiskit_circuit_converts_through_qbraid(target):
    qbraid = pytest.importorskip("qbraid")
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator

    if target == "braket":
        pytest.importorskip("braket")
    qc = _qiskit_bell_plus()
    for basis in (None, ["cz", "rz", "sx", "x"], ["prx", "cz"]):
        compiled = transpile(qc, basis_gates=basis)
        converted = qbraid.transpile(compiled, target)
        back = qbraid.transpile(converted, "qiskit")
        assert equal_up_to_global_phase(Operator(back).data, Operator(qc).data), (target, basis)


def test_qbraid_program_wraps_compiled_qasm():
    qbraid = pytest.importorskip("qbraid")
    out = transpile('OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n',
                    basis_gates=["cz", "rz", "sx", "x"])
    program = qbraid.load_program(out)
    assert program.num_qubits == 2


# ---------------------------------------------------------------------------
# pyQuil: single ``ro`` register, exact gates
# ---------------------------------------------------------------------------

def test_to_pyquil_unitary_and_readout():
    pytest.importorskip("pyquil")
    from pyquil.quilbase import Declare, Measurement
    from pyquil.simulation.tools import program_unitary

    from arvak_lite._pyquil import to_pyquil

    text = (
        'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[3] q;\n'
        "h q[0];\ncx q[0], q[1];\nrz(0.3) q[2];\nry(-1.1) q[1];\nprx(0.7, 0.2) q[2];\n"
        "rzz(0.5) q[0], q[2];\nsdg q[1];\necr q[1], q[2];\nU(0.1, 0.2, 0.3) q[0];\n"
    )
    circuit = arvak.from_qasm(text)
    program = to_pyquil(circuit)
    gates_only = program.copy_everything_except_instructions()
    for inst in program.instructions:
        if not isinstance(inst, (Measurement, Declare)):
            gates_only += inst
    u = program_unitary(gates_only, n_qubits=3)

    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Operator

    from arvak_lite import _qiskit
    from arvak_lite._qasm import parse_arvak_qasm

    parsed = parse_arvak_qasm(arvak.to_qasm(circuit))
    ref = QuantumCircuit(3)
    for op in parsed.ops:
        ref.append(_qiskit.operation(op), list(op.qubits))
    # pyQuil's program_unitary is little-endian like Qiskit
    assert equal_up_to_global_phase(u, Operator(ref).data)

    declares = [i for i in program.instructions if isinstance(i, Declare)]
    assert [(d.name, d.memory_size) for d in declares] == [("ro", 3)]
    assert len([i for i in program.instructions if isinstance(i, Measurement)]) == 3


def test_to_pyquil_keeps_explicit_measurements():
    pytest.importorskip("pyquil")
    from pyquil.quilbase import Measurement

    from arvak_lite._pyquil import to_pyquil

    c = arvak.from_qasm('OPENQASM 3.0;\nqubit[2] q;\nbit[1] c;\nx q[1];\nc[0] = measure q[1];\n')
    program = to_pyquil(c)
    measures = [i for i in program.instructions if isinstance(i, Measurement)]
    assert len(measures) == 1
    assert measures[0].qubit.index == 1 and measures[0].classical_reg.offset == 0
