"""Qiskit <-> Arvak conversion, index-preserving.

Into Arvak, a circuit is flattened into one ``q`` and one ``c`` register in
Qiskit bit order, so index ``i`` on the Arvak side is ``circuit.qubits[i]`` /
``circuit.clbits[i]``. Gates Arvak does not parse (``u1``, ``cu3``, ``rzx``,
``mcx``, ``unitary``, custom gates, ...) are expanded through their Qiskit
definitions first, so every circuit Qiskit can describe reaches Arvak with the
same semantics.

Out of Arvak, operations are rebuilt with Qiskit's standard gate classes on
the caller's own bits and registers.

Dynamic circuits: ``if_else`` blocks (``if_test`` / ``IfElseOp``) with a
condition on one clbit, on a register, or an ``expr`` of the form ``b``,
``!b``, ``b == v``, ``b != v``, ``reg == v``, ``reg != v`` pass through
Arvak (which compiles feed-forward since 3.0). ``while_loop``, ``for_loop``,
``switch_case``, ``box`` and other ``expr`` conditions (``&&``, ``<``, ...)
raise :class:`ConversionError`.
"""

from __future__ import annotations

from typing import Any

import arvak
from qiskit import QuantumCircuit, QuantumRegister, qasm3
from qiskit.circuit import Barrier, ClassicalRegister, Clbit, Delay, Measure, Reset
from qiskit.circuit import library as lib
from qiskit.circuit.classical import expr, types
from qiskit.circuit.library import get_standard_gate_name_mapping

from arvak_lite._qasm import ConversionError, Op, ParsedCircuit, emit_qasm3, if_else

# Qiskit operation names that Arvak parses with identical semantics.
_NATIVE = frozenset({
    "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg",
    "rx", "ry", "rz", "p", "u", "u3", "r",
    "cx", "cy", "cz", "ch", "swap", "iswap", "ecr",
    "crx", "cry", "crz", "cp", "rxx", "ryy", "rzz", "ccx", "cswap",
})
_CONTROL_FLOW = frozenset({"while_loop", "for_loop", "switch_case", "box"})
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
    if name == "if_else":
        raise ConversionError("arvak cannot flatten control flow here (if_else); use arvak_lite.transpile")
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


def _has_if_else(circuit: QuantumCircuit) -> bool:
    return any(inst.operation.name == "if_else" for inst in circuit.data)


def to_arvak(circuit: QuantumCircuit) -> arvak.Circuit:
    if _has_if_else(circuit):
        _check_parameters(circuit)
        ops = _ops_of(circuit, {b: i for i, b in enumerate(circuit.qubits)},
                      {b: i for i, b in enumerate(circuit.clbits)})
        return arvak.from_qasm(emit_qasm3(circuit.num_qubits, circuit.num_clbits, ops))
    flat = flatten(circuit)
    return arvak.from_qasm(qasm3.dumps(flat))


# ---------------------------------------------------------------------------
# Dynamic circuits (if_else) into Arvak
# ---------------------------------------------------------------------------

_ARVAK_NAME = {"u": "u3", "r": "prx"}


def _check_parameters(circuit: QuantumCircuit) -> None:
    if circuit.parameters:
        names = ", ".join(sorted(p.name for p in circuit.parameters))
        raise ConversionError(
            f"circuit has unbound parameters ({names}); bind them with "
            "circuit.assign_parameters(...) before compiling"
        )


def _ops_of(circuit: QuantumCircuit, qmap: dict[Any, int], cmap: dict[Any, int]) -> list[Op]:
    """Flat :class:`Op` list (with blocks) for ``circuit`` whose bits map via qmap/cmap."""
    out: list[Op] = []
    for inst in circuit.data:
        op = inst.operation
        qargs = [qmap[q] for q in inst.qubits]
        cargs = [cmap[c] for c in inst.clbits]
        if op.name == "if_else":
            true_body, false_body = op.blocks[0], op.blocks[1] if len(op.blocks) > 1 else None
            bits, value, swap = _condition(op.condition, cmap)
            t_ops = _body_ops(true_body, qargs, cargs)
            f_ops = _body_ops(false_body, qargs, cargs)
            if swap:
                t_ops, f_ops = f_ops, t_ops
            out.append(if_else((bits, value), t_ops, f_ops))
            continue
        nq, nc = (max(qargs, default=-1) + 1), (max(cargs, default=-1) + 1)
        scratch = QuantumCircuit(max(nq, 1), nc)
        _append_flat(scratch, op, qargs, cargs, 0)
        out += [_op_of(scratch, i) for i in scratch.data]
    return out


def _body_ops(body: QuantumCircuit | None, qargs: list[int], cargs: list[int]) -> list[Op]:
    if body is None:
        return []
    bq = {b: qargs[i] for i, b in enumerate(body.qubits)}
    bc = {b: cargs[i] for i, b in enumerate(body.clbits)}
    return _ops_of(body, bq, bc)


def _op_of(circuit: QuantumCircuit, inst: Any) -> Op:
    op = inst.operation
    qs = tuple(circuit.find_bit(q).index for q in inst.qubits)
    cs = tuple(circuit.find_bit(c).index for c in inst.clbits)
    if op.name == "delay":
        return Op("delay", (float(op.duration),), qs)
    if op.name in ("measure", "reset", "barrier"):
        return Op(op.name, (), qs, cs)
    try:
        params = tuple(float(p) for p in op.params)
    except TypeError as exc:
        raise ConversionError(f"gate {op.name!r} has non-numeric parameters") from exc
    return Op(_ARVAK_NAME.get(op.name, op.name), params, qs)


def _bits_of(target: Any, cmap: dict[Any, int]) -> tuple[int, ...]:
    try:
        if isinstance(target, Clbit):
            return (cmap[target],)
        if isinstance(target, ClassicalRegister):
            return tuple(cmap[b] for b in target)
    except KeyError as exc:
        raise ConversionError("condition reads a classical bit outside the circuit") from exc
    raise ConversionError(f"unsupported condition target {target!r}")


def _condition(condition: Any, cmap: dict[Any, int]) -> tuple[tuple[int, ...], int, bool]:
    """``(clbits, value, swap_branches)`` for a Qiskit if_else condition."""
    if isinstance(condition, tuple):
        target, value = condition
        bits = _bits_of(target, cmap)
        return bits, int(value), False
    node = condition
    if isinstance(node, expr.Var):
        bits = _bits_of(node.var, cmap)
        if len(bits) != 1:
            raise ConversionError("a register condition needs an explicit comparison")
        return bits, 1, False
    if isinstance(node, expr.Cast) and node.type.kind is types.Bool:
        # bool(reg) is "any bit set": reg != 0, i.e. reg == 0 with swapped branches.
        inner = _uncast(node.operand)
        if isinstance(inner, expr.Var):
            bits = _bits_of(inner.var, cmap)
            if len(bits) == 1:
                return bits, 1, False
            return bits, 0, True
    if isinstance(node, expr.Unary) and node.op == expr.Unary.Op.LOGIC_NOT:
        bits, value, swap = _condition(node.operand, cmap)
        if len(bits) == 1:
            return bits, 1 - value, swap
        return bits, value, not swap
    if isinstance(node, expr.Binary) and node.op in (expr.Binary.Op.EQUAL, expr.Binary.Op.NOT_EQUAL):
        left, right = _uncast(node.left), _uncast(node.right)
        if isinstance(left, expr.Value):
            left, right = right, left
        if isinstance(left, expr.Var) and isinstance(right, expr.Value):
            bits = _bits_of(left.var, cmap)
            value = int(right.value)
            if not 0 <= value < (1 << len(bits)):
                raise ConversionError(f"condition value {value} does not fit {len(bits)} bit(s)")
            if node.op == expr.Binary.Op.NOT_EQUAL:
                if len(bits) == 1:
                    return bits, 1 - value, False
                return bits, value, True
            return bits, value, False
    raise ConversionError(
        f"unsupported if_else condition {condition!r}; arvak supports b, !b, b == v, "
        "b != v, reg == v, reg != v, bool(reg) and !reg"
    )


def _uncast(node: Any) -> Any:
    while isinstance(node, expr.Cast):
        node = node.operand
    return node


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
    _append_ops(out, parsed.ops, original)
    return out


def _append_ops(out: QuantumCircuit, ops: Any, original: QuantumCircuit) -> None:
    qubits, clbits = out.qubits, out.clbits
    for op in ops:
        if op.is_block:
            with out.if_test(_qiskit_condition(op.condition, out, original)) as else_:
                _append_ops(out, op.true_ops, original)
            if op.false_ops:
                with else_:
                    _append_ops(out, op.false_ops, original)
            continue
        out.append(
            operation(op),
            [qubits[q] for q in op.qubits],
            [clbits[c] for c in op.clbits],
            copy=False,
        )


def _qiskit_condition(condition: Any, out: QuantumCircuit, original: QuantumCircuit) -> Any:
    """Qiskit condition for ``(clbits, value)``: a bit, a matching register, or a conjunction."""
    bits, value = condition
    clbits = out.clbits
    if len(bits) == 1:
        return (clbits[bits[0]], bool(value))
    wanted = [clbits[b] for b in bits]
    for creg in out.cregs:
        if list(creg) == wanted:
            return (creg, value)
    terms = [expr.lift(clbits[b]) if (value >> i) & 1 else expr.logic_not(clbits[b])
             for i, b in enumerate(bits)]
    cond = terms[0]
    for term in terms[1:]:
        cond = expr.logic_and(cond, term)
    return cond
