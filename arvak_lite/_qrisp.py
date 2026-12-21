"""Qrisp <-> Arvak conversion.

Into Arvak: a ``QuantumSession`` is compiled to a ``QuantumCircuit`` first;
composite gates (``mcx``, ``QFT``, ``xx_plus_yy``, ...) are expanded by Qrisp's
own ``transpile()``; the OpenQASM 2.0 export is translated for Arvak. Qrisp
declares one register per qubit/clbit in circuit order, so indices are kept.

Out of Arvak: operations are replayed onto an empty copy of the circuit
(same qubit and clbit objects), or onto fresh qubits on a device.
"""

from __future__ import annotations

from typing import Any

import arvak

from arvak_lite._qasm import (
    ConversionError,
    Op,
    ParsedCircuit,
    lower,
    qasm2_to_arvak_qasm3,
)


def _circuit_of(obj: Any) -> Any:
    from qrisp import QuantumSession

    if isinstance(obj, QuantumSession):
        return obj.compile()
    return obj


def to_arvak(obj: Any) -> tuple[arvak.Circuit, Any]:
    circuit = _circuit_of(obj)
    if getattr(circuit, "abstract_params", None):
        raise ConversionError(
            "circuit has unbound parameters; bind them with "
            "circuit.bind_parameters({...}) before compiling"
        )
    expanded = circuit.transpile()
    qasm2 = expanded.qasm()
    return arvak.from_qasm(qasm2_to_arvak_qasm3(qasm2)), circuit


def _apply(qc: Any, op: Op, q: list[Any], c: list[Any]) -> None:
    n, p = op.name, op.params
    one = {"id": qc.id, "x": qc.x, "y": qc.y, "z": qc.z, "h": qc.h, "s": qc.s,
           "sdg": qc.s_dg, "t": qc.t, "tdg": qc.t_dg, "sx": qc.sx, "sxdg": qc.sx_dg,
           "reset": qc.reset}
    one_param = {"rx": qc.rx, "ry": qc.ry, "rz": qc.rz, "p": qc.p}
    two = {"cx": qc.cx, "cy": qc.cy, "cz": qc.cz, "swap": qc.swap}
    two_param = {"cp": qc.cp, "crx": qc.crx, "rxx": qc.rxx, "ryy": qc.ryy, "rzz": qc.rzz}
    if n in one:
        one[n](q[0])
    elif n in one_param:
        one_param[n](p[0], q[0])
    elif n in two:
        two[n](q[0], q[1])
    elif n in two_param:
        two_param[n](p[0], q[0], q[1])
    elif n == "u3":
        qc.u3(p[0], p[1], p[2], q[0])
    elif n == "prx":
        qc.r(p[0], p[1], q[0])
    elif n == "ccx":
        qc.ccx(q[0], q[1], q[2])
    elif n == "measure":
        qc.measure(q[0], c[0])
    elif n == "barrier":
        qc.barrier(q)
    elif n == "delay":
        return
    else:
        raise ConversionError(f"no Qrisp gate for arvak operation {n!r}")


_SUPPORTED = frozenset({
    "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg", "reset",
    "rx", "ry", "rz", "p", "cx", "cy", "cz", "swap", "cp", "crx", "rxx", "ryy",
    "rzz", "u3", "prx", "ccx",
})


def from_arvak(parsed: ParsedCircuit, original: Any, on_device: bool) -> Any:
    from qrisp import QuantumCircuit

    if on_device:
        out = QuantumCircuit(parsed.num_qubits, len(original.clbits))
    else:
        if parsed.num_qubits > len(original.qubits):
            raise ConversionError("arvak returned more qubits than the circuit has")
        out = original.clearcopy()
    if parsed.num_clbits > len(out.clbits):
        raise ConversionError("arvak returned more classical bits than the circuit has")
    qubits, clbits = out.qubits, out.clbits
    for op in lower(parsed.ops, _SUPPORTED):
        _apply(out, op, [qubits[i] for i in op.qubits], [clbits[i] for i in op.clbits])
    return out
