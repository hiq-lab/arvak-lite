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

import warnings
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
    wires: tuple[Any, ...]
    """Logical wires in Arvak qubit order (qubit ``i`` is ``wires[i]``)."""
    all_wires: tuple[Any, ...]
    """What a measurement without wires (``qml.probs()``) ranges over, in
    PennyLane's order for the original device."""


def _wireless(m: Any) -> bool:
    return len(m.wires) == 0 and getattr(m, "obs", None) is None and getattr(m, "mv", None) is None


def _all_wires(tape: Any, qnode: Any | None) -> tuple[Any, ...]:
    """The wires a wire-less measurement covers when the original runs.

    A device with fixed wires measures all of its wires in its own order.
    Otherwise PennyLane maps the tape to standard wires
    (``QuantumScript.map_to_standard_wires``): consecutive integer labels
    ``0..n-1`` keep their numeric order, anything else is numbered by first
    appearance in the operations.
    """
    device_wires = getattr(getattr(qnode, "device", None), "wires", None)
    if device_wires is not None:
        return tuple(device_wires)
    wires = list(tape.wires)
    if set(wires) == set(range(len(wires))):
        return tuple(range(len(wires)))
    op_wires = list(qml.wires.Wires.all_wires([op.wires for op in tape.operations]))
    return tuple(op_wires + [w for w in wires if w not in op_wires])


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
    all_wires = _all_wires(tape, qnode)
    wires = list(tape.wires)
    if any(_wireless(m) for m in tape.measurements):
        # Idle device wires are measured by ``qml.probs()`` & co.; carry them.
        wires += [w for w in all_wires if w not in wires]
    gate_tape = qml.tape.QuantumScript(tape.operations, [], shots=tape.shots)
    qasm2 = qml.to_openqasm(gate_tape, wires=wires, rotations=False, measure_all=True)
    context = PennyLaneContext(tape, qnode, tuple(wires), all_wires)
    return arvak.from_qasm(qasm2_to_arvak_qasm3(qasm2)), context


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
    wires = list(context.wires)
    final, gates = _final_positions(parsed, len(wires))
    if on_device:
        labels: list[Any] = list(range(parsed.num_qubits))
        wire_map = {wires[i]: final[i] for i in range(len(wires))}
        physical = [wire_map[w] for w in context.all_wires if w in wire_map]
        measurements = [_on_device_measurement(m, wire_map, physical) for m in tape.measurements]
    else:
        if any(final[i] != i for i in range(len(wires))):
            raise ConversionError("arvak moved wires although no coupling map was given")
        labels = wires
        measurements = list(tape.measurements)
    ops = _build_ops(gates, labels)

    if context.qnode is None:
        return qml.tape.QuantumScript(ops, measurements, shots=tape.shots)
    return _qnode(context.qnode, ops, measurements, parsed.num_qubits if on_device else None)


def _on_device_measurement(m: Any, wire_map: dict[Any, int], physical: list[int]) -> Any:
    """Move a measurement process onto the physical wires.

    A measurement without explicit wires (``qml.probs()``, ``qml.counts()``,
    ``qml.sample()``) means "all wires of the original tape". On the wider
    device it would silently cover every device wire, so it is pinned to the
    physical wires of the original logical wires, in logical order.
    """
    from pennylane.measurements import CountsMP, ProbabilityMP, SampleMP

    if not _wireless(m):
        return qml.map_wires(m, wire_map)
    if isinstance(m, CountsMP):
        return qml.counts(wires=physical, all_outcomes=m.all_outcomes)
    if isinstance(m, ProbabilityMP):
        return qml.probs(wires=physical)
    if isinstance(m, SampleMP):
        return qml.sample(wires=physical)
    raise ConversionError(
        f"{type(m).__name__} without wires cannot be kept when compiling onto a "
        "device: the device has more wires than the tape. Measure explicit wires "
        "(e.g. qml.probs(wires=...) or qml.density_matrix(wires=...)) instead."
    )


def _qnode(original: Any, ops: list[Any], measurements: list[Any], device_wires: int | None) -> Any:
    """A QNode that runs ``ops`` + ``measurements`` with the original's settings.

    The QNode is derived with ``QNode.update`` so its shots, interface,
    differentiation method, execution and gradient options are kept. On a
    device (``device_wires`` given) the original device is reused when it
    already has wires ``0..device_wires-1``; otherwise a device of the same
    name with that many wires is created, and device-level shots move to the
    QNode. Other device options (seed, noise, ...) cannot be carried over
    generically; create the original device with the full device width to
    keep them.
    """
    device = original.device
    updates: dict[str, Any] = {}
    if device_wires is not None and not _covers(device, device_wires):
        if _finite(getattr(device, "shots", None)) and not _finite(getattr(original, "shots", None)):
            updates["shots"] = device.shots
        device = qml.device(device.name, wires=device_wires)

    def compiled():
        for op in ops:
            qml.apply(op)
        if len(measurements) == 1:
            return qml.apply(measurements[0])
        return tuple(qml.apply(m) for m in measurements)

    if hasattr(original, "update"):
        with warnings.catch_warnings():
            # Device-level shots moved to the QNode on purpose (see above).
            warnings.filterwarnings("ignore", message="The device's shots value does not match")
            return original.update(func=compiled, device=device, **updates)
    return qml.QNode(  # PennyLane < 0.39
        compiled, device, interface=original.interface, diff_method=original.diff_method
    )


def _covers(device: Any, n: int) -> bool:
    """True if ``device`` can run circuits on wires ``0..n-1`` as it is."""
    wires = getattr(device, "wires", None)
    if wires is None:  # a device without fixed wires takes any wire labels
        return True
    return all(i in wires for i in range(n))


def _finite(shots: Any) -> bool:
    return shots is not None and getattr(shots, "total_shots", None) is not None
