"""PennyLane <-> Arvak conversion.

Only the gate part of a tape goes through Arvak. The tape's measurement
processes (``expval``, ``probs``, ``sample``, ``counts``, ...) and shots are
reattached unchanged to the compiled operations, so a compiled tape/QNode
returns what the original returned.

Into Arvak every wire is measured into its own classical bit (``c[i]`` for
``tape.wires[i]``). On a device (coupling map given) those measurements show
where each logical wire ended up after layout and routing; the reattached
measurement processes are moved onto those physical wires.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import arvak
import pennylane as qml

from arvak_lite._qasm import (
    ConversionError,
    Op,
    ParsedCircuit,
    lower,
    qasm2_to_arvak_qasm3,
)


@dataclass(frozen=True)
class PennyLaneContext:
    tape: Any
    qnode: Any | None


def _tape_of(obj: Any) -> tuple[Any, Any | None]:
    if isinstance(obj, qml.QNode):
        try:
            from pennylane.workflow import construct_tape
        except ImportError:  # PennyLane < 0.40
            obj.construct((), {})
            return obj.tape, obj
        return construct_tape(obj)(), obj
    if isinstance(obj, qml.tape.QuantumScript):
        return obj, None
    raise ConversionError(f"unsupported PennyLane object: {type(obj).__name__}")


def to_arvak(obj: Any) -> tuple[arvak.Circuit, PennyLaneContext]:
    tape, qnode = _tape_of(obj)
    from pennylane.measurements import MidMeasureMP

    for op in tape.operations:
        if isinstance(op, MidMeasureMP) or op.name.startswith("Conditional"):
            raise ConversionError("arvak does not support mid-circuit measurements or conditionals")
    gate_tape = qml.tape.QuantumScript(tape.operations, [], shots=tape.shots)
    qasm2 = qml.to_openqasm(gate_tape, wires=tape.wires, rotations=False, measure_all=True)
    return arvak.from_qasm(qasm2_to_arvak_qasm3(qasm2)), PennyLaneContext(tape, qnode)


# ---------------------------------------------------------------------------
# Out of Arvak
# ---------------------------------------------------------------------------

def _adjoint(cls: Any) -> Any:
    return lambda p, w: qml.adjoint(cls(wires=w))


_TABLE: dict[str, Any] = {
    "id": lambda p, w: qml.Identity(wires=w),
    "x": lambda p, w: qml.PauliX(wires=w),
    "y": lambda p, w: qml.PauliY(wires=w),
    "z": lambda p, w: qml.PauliZ(wires=w),
    "h": lambda p, w: qml.Hadamard(wires=w),
    "s": lambda p, w: qml.S(wires=w),
    "sdg": _adjoint(qml.S),
    "t": lambda p, w: qml.T(wires=w),
    "tdg": _adjoint(qml.T),
    "sx": lambda p, w: qml.SX(wires=w),
    "sxdg": _adjoint(qml.SX),
    "rx": lambda p, w: qml.RX(p[0], wires=w),
    "ry": lambda p, w: qml.RY(p[0], wires=w),
    "rz": lambda p, w: qml.RZ(p[0], wires=w),
    "p": lambda p, w: qml.PhaseShift(p[0], wires=w),
    "u3": lambda p, w: qml.U3(p[0], p[1], p[2], wires=w),
    "cx": lambda p, w: qml.CNOT(wires=w),
    "cy": lambda p, w: qml.CY(wires=w),
    "cz": lambda p, w: qml.CZ(wires=w),
    "ch": lambda p, w: qml.CH(wires=w),
    "swap": lambda p, w: qml.SWAP(wires=w),
    "iswap": lambda p, w: qml.ISWAP(wires=w),
    "crx": lambda p, w: qml.CRX(p[0], wires=w),
    "cry": lambda p, w: qml.CRY(p[0], wires=w),
    "crz": lambda p, w: qml.CRZ(p[0], wires=w),
    "cp": lambda p, w: qml.ControlledPhaseShift(p[0], wires=w),
    "rxx": lambda p, w: qml.IsingXX(p[0], wires=w),
    "ryy": lambda p, w: qml.IsingYY(p[0], wires=w),
    "rzz": lambda p, w: qml.IsingZZ(p[0], wires=w),
    "ccx": lambda p, w: qml.Toffoli(wires=w),
    "cswap": lambda p, w: qml.CSWAP(wires=w),
    "barrier": lambda p, w: qml.Barrier(wires=w),
}
_SUPPORTED = frozenset(_TABLE)


def _final_positions(parsed: ParsedCircuit, num_wires: int) -> tuple[dict[int, int], list[Op]]:
    """Strip the synthetic measurements; return logical wire -> final physical qubit."""
    held: dict[int, int] = {}  # physical qubit -> logical wire (measured)
    gates: list[Op] = []
    for op in parsed.ops:
        if op.name == "measure":
            (q,), (c,) = op.qubits, op.clbits
            if c >= num_wires or q in held:
                raise ConversionError("unexpected measurement layout in arvak output")
            held[q] = c
            continue
        if op.name == "swap":
            a, b = op.qubits
            la, lb = held.pop(a, None), held.pop(b, None)
            if la is not None:
                held[b] = la
            if lb is not None:
                held[a] = lb
        elif op.name not in ("barrier", "delay") and any(q in held for q in op.qubits):
            raise ConversionError(
                "arvak placed a gate after the final measurement of a wire; "
                "cannot recover the wire layout"
            )
        gates.append(op)
    if len(held) != num_wires:
        raise ConversionError("arvak output lost a wire's final measurement")
    return {logical: physical for physical, logical in held.items()}, gates


def _build_ops(gates: list[Op], labels: list[Any]) -> list[Any]:
    ops = []
    for op in lower(gates, _SUPPORTED):
        if op.name == "delay":
            continue
        if op.name == "reset":
            raise ConversionError("PennyLane tapes cannot express a reset")
        if op.name == "measure":
            raise ConversionError("unexpected measurement in arvak output")
        ops.append(_TABLE[op.name](op.params, [labels[q] for q in op.qubits]))
    return ops


def from_arvak(parsed: ParsedCircuit, context: PennyLaneContext, on_device: bool) -> Any:
    tape = context.tape
    wires = list(tape.wires)
    final, gates = _final_positions(parsed, len(wires))
    if on_device:
        labels: list[Any] = list(range(parsed.num_qubits))
        wire_map = {wires[i]: final[i] for i in range(len(wires))}
        measurements = [qml.map_wires(m, wire_map) for m in tape.measurements]
    else:
        if any(final[i] != i for i in range(len(wires))):
            raise ConversionError("arvak moved wires although no coupling map was given")
        labels = wires
        measurements = list(tape.measurements)
    ops = _build_ops(gates, labels)

    if context.qnode is None:
        return qml.tape.QuantumScript(ops, measurements, shots=tape.shots)
    return _qnode(context.qnode, ops, measurements, parsed.num_qubits if on_device else None)


def _qnode(original: Any, ops: list[Any], measurements: list[Any], device_wires: int | None) -> Any:
    device = original.device
    if device_wires is not None:
        device = qml.device(device.name, wires=device_wires)

    def compiled():
        for op in ops:
            qml.apply(op)
        if len(measurements) == 1:
            return qml.apply(measurements[0])
        return tuple(qml.apply(m) for m in measurements)

    return qml.QNode(compiled, device, interface=original.interface, diff_method=original.diff_method)
