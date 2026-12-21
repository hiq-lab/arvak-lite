"""Qiskit <-> Arvak conversion, index-preserving.

Into Arvak, a circuit is flattened into one ``q`` and one ``c`` register in
Qiskit bit order, so index ``i`` on the Arvak side is ``circuit.qubits[i]`` /
``circuit.clbits[i]``. Gates Arvak does not parse (``u1``, ``cu3``, ``rzx``,
``mcx``, ``unitary``, custom gates, ...) are expanded through their Qiskit
definitions first, so every circuit Qiskit can describe reaches Arvak with the
same semantics.

Out of Arvak, operations are rebuilt with Qiskit's standard gate classes on
the caller's own bits and registers.
"""

from __future__ import annotations

from typing import Any

import arvak
from qiskit import QuantumCircuit, QuantumRegister, qasm3
from qiskit.circuit import Barrier, Delay, Measure, Reset
from qiskit.circuit import library as lib
from qiskit.circuit.library import get_standard_gate_name_mapping

from arvak_lite._qasm import ConversionError, Op, ParsedCircuit

# Qiskit operation names that Arvak parses with identical semantics.
_NATIVE = frozenset({
    "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg",
    "rx", "ry", "rz", "p", "u", "u3", "r",
    "cx", "cy", "cz", "ch", "swap", "iswap", "ecr",
    "crx", "cry", "crz", "cp", "rxx", "ryy", "rzz", "ccx", "cswap",
})
_CONTROL_FLOW = frozenset({"if_else", "while_loop", "for_loop", "switch_case", "box"})
_MAX_DEPTH = 32
_STANDARD = get_standard_gate_name_mapping()


def _is_native(op: Any) -> bool:
    if op.name not in _NATIVE:
        return False
    # A user gate that merely shares a standard name must be expanded.
    standard = _STANDARD.get(op.name)
    return standard is not None and getattr(op, "base_class", type(op)) is standard.base_class


def _append_flat(flat: QuantumCircuit, op: Any, qargs: list[int], cargs: list[int], depth: int) -> None:
    name = op.name
    if name in _CONTROL_FLOW:
        raise ConversionError(f"arvak does not support control flow ({name})")
    if getattr(op, "condition", None) is not None:
        raise ConversionError("arvak does not support classically conditioned gates")
    if name in ("measure", "reset", "barrier"):
        flat.append(op, qargs, cargs)
        return
    if name == "delay":
        if op.unit != "dt":
            raise ConversionError(
                f"arvak only supports delays in 'dt', got {op.duration}{op.unit}"
            )
        flat.append(op, qargs, cargs)
        return
    if name == "global_phase" or op.num_qubits == 0:
        return
    if _is_native(op):
        flat.append(op, qargs, cargs)
        return
    definition = getattr(op, "definition", None)
    if definition is None or depth >= _MAX_DEPTH:
        raise ConversionError(f"arvak cannot represent gate {name!r} (no definition)")
    for inst in definition.data:
        _append_flat(
            flat,
            inst.operation,
            [qargs[definition.find_bit(q).index] for q in inst.qubits],
            [cargs[definition.find_bit(c).index] for c in inst.clbits],
            depth + 1,
        )


def flatten(circuit: QuantumCircuit) -> QuantumCircuit:
    """Index-preserving copy using only operations Arvak parses."""
    if circuit.parameters:
        names = ", ".join(sorted(p.name for p in circuit.parameters))
        raise ConversionError(
            f"circuit has unbound parameters ({names}); bind them with "
            "circuit.assign_parameters(...) before compiling"
        )
    flat = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
    for inst in circuit.data:
        _append_flat(
            flat,
            inst.operation,
            [circuit.find_bit(q).index for q in inst.qubits],
            [circuit.find_bit(c).index for c in inst.clbits],
            0,
        )
    return flat


def to_arvak(circuit: QuantumCircuit) -> arvak.Circuit:
    flat = flatten(circuit)
    return arvak.from_qasm(qasm3.dumps(flat))


# ---------------------------------------------------------------------------
# Out of Arvak
# ---------------------------------------------------------------------------

_GATES: dict[str, Any] = {
    "id": lib.IGate, "x": lib.XGate, "y": lib.YGate, "z": lib.ZGate, "h": lib.HGate,
    "s": lib.SGate, "sdg": lib.SdgGate, "t": lib.TGate, "tdg": lib.TdgGate,
    "sx": lib.SXGate, "sxdg": lib.SXdgGate,
    "rx": lib.RXGate, "ry": lib.RYGate, "rz": lib.RZGate, "p": lib.PhaseGate,
    "u3": lib.UGate, "prx": lib.RGate,
    "cx": lib.CXGate, "cy": lib.CYGate, "cz": lib.CZGate, "ch": lib.CHGate,
    "swap": lib.SwapGate, "iswap": lib.iSwapGate, "ecr": lib.ECRGate,
    "crx": lib.CRXGate, "cry": lib.CRYGate, "crz": lib.CRZGate, "cp": lib.CPhaseGate,
    "rxx": lib.RXXGate, "ryy": lib.RYYGate, "rzz": lib.RZZGate,
    "ccx": lib.CCXGate, "cswap": lib.CSwapGate,
}


def operation(op: Op) -> Any:
    """Qiskit operation for an Arvak :class:`Op`."""
    if op.name == "measure":
        return Measure()
    if op.name == "reset":
        return Reset()
    if op.name == "barrier":
        return Barrier(len(op.qubits))
    if op.name == "delay":
        return Delay(int(op.params[0]), "dt")
    gate = _GATES.get(op.name)
    if gate is None:
        raise ConversionError(f"no Qiskit gate for arvak operation {op.name!r}")
    return gate(*op.params)


def from_arvak(parsed: ParsedCircuit, original: QuantumCircuit, on_device: bool) -> QuantumCircuit:
    """Rebuild a Qiskit circuit on the caller's bits.

    Without a device, the original registers are kept. On a device (a
    coupling map was given), qubits are the physical qubits ``q[0..N)`` and
    the classical bits/registers are the original ones.
    """
    if parsed.num_clbits > original.num_clbits:
        raise ConversionError("arvak returned more classical bits than the circuit has")
    if on_device:
        out = QuantumCircuit(
            QuantumRegister(parsed.num_qubits, "q"),
            name=original.name,
            global_phase=original.global_phase,
            metadata=dict(original.metadata or {}),
        )
        out.add_bits(original.clbits)
        for creg in original.cregs:
            out.add_register(creg)
    else:
        if parsed.num_qubits > original.num_qubits:
            raise ConversionError("arvak returned more qubits than the circuit has")
        out = original.copy_empty_like()
    qubits, clbits = out.qubits, out.clbits
    for op in parsed.ops:
        out.append(
            operation(op),
            [qubits[q] for q in op.qubits],
            [clbits[c] for c in op.clbits],
            copy=False,
        )
    return out
