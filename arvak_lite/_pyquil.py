"""Arvak -> pyQuil, with the single ``ro`` register Rigetti's QVM expects.

qBraid's own ``transpile(circuit, "pyquil")`` declares one register per
classical bit (``m0``, ``m1``, ...), which the QVM rejects.
"""

from __future__ import annotations

from typing import Any

import arvak

from arvak_lite._qasm import ConversionError, lower, parse_arvak_qasm

_SUPPORTED = frozenset({
    "id", "h", "x", "y", "z", "s", "sdg", "t", "tdg", "rx", "ry", "rz", "p",
    "cx", "cz", "swap", "iswap", "cp", "ccx", "cswap",
})


def to_pyquil(compiled: arvak.Circuit) -> Any:
    """Convert an ``arvak.Circuit`` into a ``pyquil.Program``.

    Explicit measurements go to ``ro[clbit]``. A circuit without any
    measurement gets every qubit measured into ``ro[i]``.
    """
    from pyquil import Program
    from pyquil import gates as g

    parsed = parse_arvak_qasm(arvak.to_qasm(compiled))
    plain = {"id": g.I, "h": g.H, "x": g.X, "y": g.Y, "z": g.Z, "s": g.S, "t": g.T,
             "cx": g.CNOT, "cz": g.CZ, "swap": g.SWAP, "iswap": g.ISWAP,
             "ccx": g.CCNOT, "cswap": g.CSWAP}
    param = {"rx": g.RX, "ry": g.RY, "rz": g.RZ, "p": g.PHASE, "cp": g.CPHASE}

    measured = any(op.name == "measure" for op in parsed.ops)
    program = Program()
    ro = program.declare("ro", "BIT", parsed.num_clbits if measured else parsed.num_qubits)
    for op in lower(parsed.ops, _SUPPORTED):
        if op.name in plain:
            program += plain[op.name](*op.qubits)
        elif op.name in param:
            program += param[op.name](*op.params, *op.qubits)
        elif op.name in ("sdg", "tdg"):
            program += (g.S if op.name == "sdg" else g.T)(*op.qubits).dagger()
        elif op.name == "measure":
            program += g.MEASURE(op.qubits[0], ro[op.clbits[0]])
        elif op.name == "reset":
            program += g.RESET(op.qubits[0])
        elif op.name in ("barrier", "delay"):
            continue
        else:
            raise ConversionError(f"no pyQuil gate for arvak operation {op.name!r}")
    if not measured:
        for q in range(parsed.num_qubits):
            program += g.MEASURE(q, ro[q])
    return program
