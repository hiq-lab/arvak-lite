"""Cirq <-> Arvak conversion.

Into Arvak via Cirq's own OpenQASM 2.0 export (Cirq decomposes its gates
itself). The qubit order and the measurement-key -> classical-bit layout of
that export are recorded so the result can be rebuilt on the caller's qubit
objects with the caller's measurement keys.

Arvak measures bit by bit; a Cirq measurement of several qubits under one key
is reassembled into a single ``cirq.measure`` once all its bits are measured.
Routing SWAPs between those bit measurements are followed (measuring before a
SWAP equals measuring the swapped-to qubit after it); any other gate on an
already measured qubit before the key is complete cannot be expressed in Cirq
and raises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import arvak
import cirq

from arvak_lite._qasm import (
    ConversionError,
    Op,
    ParsedCircuit,
    lower,
    qasm2_to_arvak_qasm3,
)

_CREG = re.compile(r"^\s*creg\s+(\w+)\s*\[(\d+)\];[ \t]*(?://\s*Measurement:\s*(.*))?$", re.MULTILINE)


@dataclass(frozen=True)
class CirqContext:
    qubits: tuple[Any, ...]
    clbit_keys: tuple[tuple[str, int, int], ...]  # per clbit: (key, position, key size)
    invert_masks: tuple[tuple[str, tuple[bool, ...]], ...] = ()


def _strip_invert_masks(circuit: cirq.Circuit) -> tuple[cirq.Circuit, dict[str, tuple[bool, ...]]]:
    """Cirq exports an inverted measurement as ``x; measure; x``. Keep the mask
    out of the circuit (and re-apply it on the way back) so the bit-wise
    measurements of one key are not separated by gates."""
    masks: dict[str, tuple[bool, ...]] = {}

    def strip(op: cirq.Operation) -> cirq.Operation:
        gate = op.gate if isinstance(op, cirq.GateOperation) else None
        if not isinstance(gate, cirq.MeasurementGate):
            return op
        if gate.confusion_map:
            raise ConversionError("measurement confusion maps are not supported by arvak")
        mask = gate.full_invert_mask()
        if any(mask):
            masks[str(gate.key)] = tuple(mask)
            return cirq.measure(*op.qubits, key=gate.mkey)
        return op

    return circuit.map_operations(strip), masks


def to_arvak(circuit: cirq.Circuit) -> tuple[arvak.Circuit, CirqContext]:
    if cirq.is_parameterized(circuit):
        raise ConversionError(
            "circuit has unresolved parameters; resolve them with "
            "cirq.resolve_parameters(circuit, resolver) before compiling"
        )
    keys = [str(k) for op in circuit.all_operations() for k in cirq.measurement_key_objs(op)]
    if len(keys) != len(set(keys)):
        raise ConversionError("repeated measurement keys are not supported by arvak")
    if any(isinstance(op, cirq.ClassicallyControlledOperation) for op in circuit.all_operations()):
        raise ConversionError("arvak does not support classically controlled operations")

    qubits = tuple(sorted(circuit.all_qubits()))
    circuit, masks = _strip_invert_masks(circuit)
    qasm2 = circuit.to_qasm(qubit_order=qubits)
    key_set = set(keys)
    clbit_keys: list[tuple[str, int, int]] = []
    for name, size, comment in _CREG.findall(qasm2):
        key = comment.strip() if comment else (name.removeprefix("m_"))
        if key not in key_set:
            raise ConversionError(f"cannot map Cirq register {name!r} to a measurement key")
        clbit_keys += [(key, i, int(size)) for i in range(int(size))]
    compiled = arvak.from_qasm(qasm2_to_arvak_qasm3(qasm2))
    return compiled, CirqContext(qubits, tuple(clbit_keys), tuple(masks.items()))


# ---------------------------------------------------------------------------
# Out of Arvak
# ---------------------------------------------------------------------------

_PI = 3.141592653589793


def _gate(op: Op) -> Any:
    n, p = op.name, op.params
    table = {
        "id": lambda: cirq.I, "x": lambda: cirq.X, "y": lambda: cirq.Y, "z": lambda: cirq.Z,
        "h": lambda: cirq.H, "s": lambda: cirq.S, "sdg": lambda: cirq.S**-1,
        "t": lambda: cirq.T, "tdg": lambda: cirq.T**-1,
        "sx": lambda: cirq.XPowGate(exponent=0.5), "sxdg": lambda: cirq.XPowGate(exponent=-0.5),
        "rx": lambda: cirq.rx(p[0]), "ry": lambda: cirq.ry(p[0]), "rz": lambda: cirq.rz(p[0]),
        "p": lambda: cirq.ZPowGate(exponent=p[0] / _PI),
        "prx": lambda: cirq.PhasedXPowGate(phase_exponent=p[1] / _PI, exponent=p[0] / _PI),
        "cx": lambda: cirq.CNOT, "cy": lambda: cirq.Y.controlled(), "cz": lambda: cirq.CZ,
        "ch": lambda: cirq.H.controlled(), "swap": lambda: cirq.SWAP, "iswap": lambda: cirq.ISWAP,
        "crx": lambda: cirq.rx(p[0]).controlled(), "cry": lambda: cirq.ry(p[0]).controlled(),
        "crz": lambda: cirq.rz(p[0]).controlled(),
        "cp": lambda: cirq.CZPowGate(exponent=p[0] / _PI),
        "rxx": lambda: cirq.XXPowGate(exponent=p[0] / _PI, global_shift=-0.5),
        "ryy": lambda: cirq.YYPowGate(exponent=p[0] / _PI, global_shift=-0.5),
        "rzz": lambda: cirq.ZZPowGate(exponent=p[0] / _PI, global_shift=-0.5),
        "ccx": lambda: cirq.CCX, "cswap": lambda: cirq.CSWAP,
    }
    factory = table.get(n)
    return factory() if factory else None


class _Builder:
    def __init__(self, qubits: list[Any], context: CirqContext):
        self.qubits = qubits
        self.context = context
        self.ops: list[Any] = []
        self.pending: dict[str, dict[int, int]] = {}  # key -> position -> qubit index
        # qubit index -> measured bits waiting for their key to complete. Two
        # measurements of a qubit with nothing in between read the same value,
        # so a qubit may hold bits of several keys.
        self.held: dict[int, list[tuple[str, int]]] = {}

    def measure(self, op: Op) -> None:
        (q,), (c,) = op.qubits, op.clbits
        if c >= len(self.context.clbit_keys):
            raise ConversionError("arvak measured into a classical bit Cirq did not declare")
        key, pos, size = self.context.clbit_keys[c]
        bits = self.pending.setdefault(key, {})
        if pos in bits:
            raise ConversionError(f"arvak measured bit {pos} of key {key!r} twice")
        bits[pos] = q
        self.held.setdefault(q, []).append((key, pos))
        if len(bits) == size:
            for position, qubit in bits.items():
                self.held[qubit].remove((key, position))
                if not self.held[qubit]:
                    del self.held[qubit]
            del self.pending[key]
            targets = [self.qubits[bits[i]] for i in range(size)]
            mask = dict(self.context.invert_masks).get(key)
            self.ops.append(cirq.measure(*targets, key=key, invert_mask=mask or ()))

    def swap(self, a: int, b: int) -> None:
        ha, hb = self.held.pop(a, []), self.held.pop(b, [])
        for holders, new in ((ha, b), (hb, a)):
            if holders:
                self.held[new] = holders
                for key, pos in holders:
                    self.pending[key][pos] = new
        self.ops.append(cirq.SWAP(self.qubits[a], self.qubits[b]))

    def gate(self, op: Op) -> None:
        for q in op.qubits:
            if q in self.held:
                raise ConversionError(
                    f"cannot keep measurement key {self.held[q][0][0]!r} together: arvak "
                    "placed a gate on a measured qubit before the key was complete"
                )
        if op.name == "reset":
            self.ops.append(cirq.ResetChannel().on(self.qubits[op.qubits[0]]))
            return
        gate = _gate(op)
        if gate is None:
            for sub in lower([op], _LOWER_TO):
                self.gate(sub)
            return
        self.ops.append(gate.on(*(self.qubits[q] for q in op.qubits)))


_LOWER_TO = frozenset({"rz", "ry", "rx", "cx", "h", "x", "s", "sdg", "t", "tdg"})


def from_arvak(parsed: ParsedCircuit, context: CirqContext, on_device: bool) -> cirq.Circuit:
    """Rebuild on the caller's qubits (or ``cirq.LineQubit(i)`` on a device)."""
    if on_device:
        qubits = list(cirq.LineQubit.range(parsed.num_qubits))
    else:
        if parsed.num_qubits > len(context.qubits):
            raise ConversionError("arvak returned more qubits than the circuit has")
        qubits = list(context.qubits)
    builder = _Builder(qubits, context)
    for op in parsed.ops:
        if op.name == "measure":
            builder.measure(op)
        elif op.name == "swap":
            builder.swap(*op.qubits)
        elif op.name in ("barrier", "delay"):
            continue  # scheduling hints only; Cirq has no equivalent
        else:
            builder.gate(op)
    if builder.pending:
        raise ConversionError(f"incomplete measurement keys: {sorted(builder.pending)}")
    return cirq.Circuit(builder.ops)
