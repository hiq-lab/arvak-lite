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

Classically controlled operations (``op.with_classical_controls(...)``) become
Arvak ``if`` blocks: a ``KeyCondition`` reads "the key's value is not 0", a
``SympyCondition`` may compare one key with an integer (``Eq``/``Ne``), and
several conditions on one operation are nested blocks (a conjunction). Out of
Arvak, a block becomes classically controlled operations again (a
``SympyCondition`` over the keys' bits; the else branch gets the negation).
Measurements inside a controlled operation, ``BitMaskKeyCondition`` and other
sympy expressions raise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import arvak
import cirq
import sympy

from arvak_lite._qasm import (
    ConversionError,
    Op,
    ParsedCircuit,
    lower,
    qasm2_to_arvak_qasm3,
)

_MARKER = "arvaklite_cond_"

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

    qubits = tuple(sorted(circuit.all_qubits()))
    circuit, masks = _strip_invert_masks(circuit)
    circuit, controlled = _mark_controlled(circuit)
    qasm2 = circuit.to_qasm(qubit_order=qubits)
    key_set = set(keys)
    clbit_keys: list[tuple[str, int, int]] = []
    cregs: dict[str, tuple[str, int]] = {}
    for name, size, comment in _CREG.findall(qasm2):
        key = comment.strip() if comment else (name.removeprefix("m_"))
        if key not in key_set:
            raise ConversionError(f"cannot map Cirq register {name!r} to a measurement key")
        clbit_keys += [(key, i, int(size)) for i in range(int(size))]
        cregs[key] = (name, int(size))
    qasm3 = qasm2_to_arvak_qasm3(qasm2)
    if controlled:
        qasm3 = _insert_blocks(qasm3, controlled, qubits, cregs, masks)
    compiled = arvak.from_qasm(qasm3)
    return compiled, CirqContext(qubits, tuple(clbit_keys), tuple(masks.items()))


class _Marker(cirq.Gate):
    """Stands in for a classically controlled operation in Cirq's QASM export."""

    def __init__(self, index: int, num_qubits: int):
        self.index = index
        self._n = num_qubits

    def _num_qubits_(self) -> int:
        return self._n

    def _qasm_(self, args: Any, qubits: tuple[Any, ...]) -> str:
        operands = ",".join(args.format("{0}", q) for q in qubits)
        return f"{_MARKER}{self.index} {operands};\n"

    def _circuit_diagram_info_(self, args: Any) -> tuple[str, ...]:
        return (f"cond{self.index}",) * self._n


def _mark_controlled(circuit: cirq.Circuit) -> tuple[cirq.Circuit, list[Any]]:
    controlled: list[Any] = []

    def mark(op: cirq.Operation) -> cirq.Operation:
        if not isinstance(op, cirq.ClassicallyControlledOperation):
            return op
        base = op.without_classical_controls()
        if cirq.is_measurement(base):
            raise ConversionError("arvak does not support measurements inside classically "
                                  "controlled operations")
        controlled.append(op)
        return _Marker(len(controlled) - 1, len(op.qubits)).on(*op.qubits)

    return circuit.map_operations(mark), controlled


def _insert_blocks(qasm3: str, controlled: list[Any], qubits: tuple[Any, ...],
                   cregs: dict[str, tuple[str, int]], masks: dict[str, tuple[bool, ...]]) -> str:
    """Replace each marker statement by an ``if`` block around the operation's QASM."""
    out = []
    for line in qasm3.splitlines():
        m = re.match(rf"^{_MARKER}(\d+)\b", line.strip())
        if m is None:
            out.append(line)
            continue
        op = controlled[int(m.group(1))]
        body = _body_qasm3(op.without_classical_controls(), qubits)
        conditions = sorted(op.classical_controls, key=str)
        text = body
        for cond in reversed(conditions):
            text = _wrap(cond, text, cregs, masks)
        out.append(text)
    return "\n".join(out) + "\n"


def _body_qasm3(base: cirq.Operation, qubits: tuple[Any, ...]) -> str:
    text = qasm2_to_arvak_qasm3(cirq.Circuit(base).to_qasm(qubit_order=qubits))
    lines = [ln for ln in text.splitlines()
             if ln and not ln.startswith(("OPENQASM", "include", "qubit[", "bit["))]
    return "\n".join(lines)


def _wrap(cond: Any, body: str, cregs: dict[str, tuple[str, int]],
          masks: dict[str, tuple[bool, ...]]) -> str:
    """``if (...) { body }`` for one Cirq condition on the raw (un-inverted) bits."""
    if isinstance(cond, cirq.KeyCondition):
        key = str(cond.key)
        name, size = _creg(key, cregs)
        mask = _mask_value(masks.get(key), size)
        if size == 1:  # value != 0  <=>  raw bit != mask
            return f"if ({'!' if mask else ''}{name}[0]) {{\n{body}\n}}"
        return f"if ({name} == {mask}) {{\n}} else {{\n{body}\n}}"
    if isinstance(cond, cirq.SympyCondition):
        key, value, equal = _sympy_comparison(cond.expr)
        name, size = _creg(key, cregs)
        if not 0 <= value < (1 << size):
            raise ConversionError(f"condition value {value} does not fit key {key!r}")
        raw = _reverse(value, size) ^ _mask_value(masks.get(key), size)
        if equal:
            return f"if ({name} == {raw}) {{\n{body}\n}}"
        return f"if ({name} == {raw}) {{\n}} else {{\n{body}\n}}"
    raise ConversionError(f"unsupported Cirq classical condition {cond!r}")


def _creg(key: str, cregs: dict[str, tuple[str, int]]) -> tuple[str, int]:
    if key not in cregs:
        raise ConversionError(f"condition reads measurement key {key!r}, which is never measured")
    return cregs[key]


def _reverse(value: int, size: int) -> int:
    """Cirq reads a key big-endian (first qubit = most significant bit); Arvak LSB-first."""
    return sum(((value >> (size - 1 - i)) & 1) << i for i in range(size))


def _mask_value(mask: tuple[bool, ...] | None, size: int) -> int:
    return sum(1 << i for i, bit in enumerate(mask or ()) if bit and i < size)


def _sympy_comparison(expr: Any) -> tuple[str, int, bool]:
    if isinstance(expr, (sympy.Eq, sympy.Ne)):
        lhs, rhs = expr.lhs, expr.rhs
        if isinstance(lhs, sympy.Integer) and isinstance(rhs, sympy.Symbol):
            lhs, rhs = rhs, lhs
        if isinstance(lhs, sympy.Symbol) and isinstance(rhs, sympy.Integer):
            return lhs.name, int(rhs), isinstance(expr, sympy.Eq)
    raise ConversionError(
        f"unsupported Cirq sympy condition {expr}; arvak supports key == int and key != int"
    )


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
        self.done: set[str] = set()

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
            self.done.add(key)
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
        self.ops += self._operations(op)

    def _operations(self, op: Op) -> list[Any]:
        for q in op.qubits:
            if q in self.held:
                raise ConversionError(
                    f"cannot keep measurement key {self.held[q][0][0]!r} together: arvak "
                    "placed a gate on a measured qubit before the key was complete"
                )
        if op.name == "reset":
            return [cirq.ResetChannel().on(self.qubits[op.qubits[0]])]
        gate = _gate(op)
        if gate is None:
            return [x for sub in lower([op], _LOWER_TO) for x in self._operations(sub)]
        return [gate.on(*(self.qubits[q] for q in op.qubits))]

    def block(self, op: Op) -> None:
        cond = self._condition(*op.block_condition)
        self.ops += self._controlled(op.true_ops, cond)
        self.ops += self._controlled(op.false_ops, sympy.Not(cond))

    def _controlled(self, ops: Any, cond: Any) -> list[Any]:
        out = []
        for inner in ops:
            if inner.is_block:
                inner_cond = self._condition(*inner.condition)
                out += self._controlled(inner.true_ops, sympy.And(cond, inner_cond))
                out += self._controlled(inner.false_ops, sympy.And(cond, sympy.Not(inner_cond)))
                continue
            if inner.name == "measure":
                raise ConversionError("Cirq cannot classically control a measurement")
            if inner.name in ("barrier", "delay"):
                continue
            out += [x.with_classical_controls(cirq.SympyCondition(cond))
                    for x in self._operations(inner)]
        return out

    def _condition(self, clbits: tuple[int, ...], value: int) -> Any:
        """Sympy condition over measurement keys for ``clbits == value`` (raw bits)."""
        masks = dict(self.context.invert_masks)
        terms = []
        for i, c in enumerate(clbits):
            if c >= len(self.context.clbit_keys):
                raise ConversionError("a condition reads a classical bit Cirq did not declare")
            key, pos, size = self.context.clbit_keys[c]
            if key in self.pending or key not in self.done:
                raise ConversionError(
                    f"a condition reads measurement key {key!r} before it is complete")
            want = ((value >> i) & 1) ^ int(bool((masks.get(key) or ())[pos:pos + 1] == (True,)))
            sym = sympy.Symbol(key)
            bit = sym if size == 1 else sympy.Mod(sympy.floor(sym / 2 ** (size - 1 - pos)), 2)
            terms.append(sympy.Eq(bit, want))
        return sympy.And(*terms)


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
        elif op.is_block:
            builder.block(op)
        else:
            builder.gate(op)
    if builder.pending:
        raise ConversionError(f"incomplete measurement keys: {sorted(builder.pending)}")
    return cirq.Circuit(builder.ops)
