"""OpenQASM plumbing between frameworks and Arvak.

arvak-lite talks to Arvak only through its stable core API
(``from_qasm`` / ``to_qasm`` / ``compile``). This module owns the two text
boundaries:

- **into Arvak**: :func:`qasm2_to_arvak_qasm3` turns the OpenQASM 2.0 that
  Cirq, PennyLane and Qrisp export into the OpenQASM 3.0 subset Arvak parses
  (register syntax, measurement syntax, ``qelib1.inc`` gate aliases);
- **out of Arvak**: :func:`parse_arvak_qasm` reads Arvak's emitter output into
  a flat list of :class:`Op` (index-addressed, angles as floats), which the
  framework builders turn into native objects. Unknown statements raise
  instead of being dropped silently.

:func:`lower` rewrites gates a target framework does not have into gates it
does, using exact identities (equal up to global phase at most).
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

# Gates Arvak's QASM 3 parser understands (name as written in QASM).
ARVAK_GATES = frozenset({
    "id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg",
    "rx", "ry", "rz", "p", "U", "u3", "prx", "r",
    "cx", "cy", "cz", "ch", "swap", "iswap", "ecr",
    "crx", "cry", "crz", "cp", "rxx", "ryy", "rzz", "ccx", "cswap",
})

# Non-gate operations carried through unchanged.
DIRECTIVES = frozenset({"measure", "reset", "barrier", "delay"})


class ConversionError(ValueError):
    """A circuit cannot be represented across the Arvak boundary."""


@dataclass(frozen=True)
class Op:
    """One operation of a flat, index-addressed circuit."""

    name: str
    params: tuple[float, ...]
    qubits: tuple[int, ...]
    clbits: tuple[int, ...] = ()


@dataclass(frozen=True)
class ParsedCircuit:
    num_qubits: int
    num_clbits: int
    ops: tuple[Op, ...]


# ---------------------------------------------------------------------------
# Angle expressions
# ---------------------------------------------------------------------------

_BINOPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_CONSTANTS = {"pi": math.pi, "π": math.pi, "tau": math.tau, "euler": math.e}


def eval_angle(expr: str) -> float:
    """Evaluate a constant QASM angle expression (numbers, pi, + - * / **)."""

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = ev(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError(f"unsupported angle expression: {expr!r}")

    try:
        return ev(ast.parse(expr.strip().replace("π", "pi"), mode="eval"))
    except SyntaxError as exc:
        raise ValueError(f"unsupported angle expression: {expr!r}") from exc


def _split_params(text: str) -> list[str]:
    """Split ``a, (b, c), d`` on top-level commas."""
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    for ch in text:
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        depth += ch == "("
        depth -= ch == ")"
        current.append(ch)
    if "".join(current).strip():
        parts.append("".join(current))
    return [p.strip() for p in parts]


# ---------------------------------------------------------------------------
# Out of Arvak: parse emitter output
# ---------------------------------------------------------------------------

_BIT = re.compile(r"^(\w+)\[(\d+)\]$")
_DECL = re.compile(r"^(qubit|bit)\[(\d+)\]\s+(\w+)$")
_GATE_CALL = re.compile(r"^([A-Za-z_]\w*)\s*(?:\((.*)\))?\s+(.+)$")
_DELAY = re.compile(r"^delay\[(\d+)dt\]\s+(.+)$")


def _statements(text: str) -> Iterable[str]:
    """Yield ``;``-terminated statements, skipping comments and gate bodies."""
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    # Gate definitions are documentation for other consumers; Arvak's gate
    # names are interpreted by name below.
    text = re.sub(r"\bgate\b[^{;]*\{[^}]*\}", "", text)
    for stmt in text.split(";"):
        stmt = " ".join(stmt.split())
        if stmt:
            yield stmt


def parse_arvak_qasm(text: str) -> ParsedCircuit:
    """Parse ``arvak.to_qasm`` output into index-addressed operations."""
    qregs: dict[str, int] = {}
    cregs: dict[str, int] = {}
    num_qubits = num_clbits = 0
    ops: list[Op] = []

    def qubit(tok: str) -> int:
        m = _BIT.match(tok.strip())
        if not m or m.group(1) not in qregs:
            raise ValueError(f"unexpected qubit operand in arvak output: {tok!r}")
        return qregs[m.group(1)] + int(m.group(2))

    def clbit(tok: str) -> int:
        m = _BIT.match(tok.strip())
        if not m or m.group(1) not in cregs:
            raise ValueError(f"unexpected clbit operand in arvak output: {tok!r}")
        return cregs[m.group(1)] + int(m.group(2))

    for stmt in _statements(text):
        if stmt.startswith(("OPENQASM", "include")):
            continue
        if m := _DECL.match(stmt):
            kind, size, name = m.group(1), int(m.group(2)), m.group(3)
            if kind == "qubit":
                qregs[name] = num_qubits
                num_qubits += size
            else:
                cregs[name] = num_clbits
                num_clbits += size
            continue
        if "= measure" in stmt:
            target, _, source = stmt.partition("=")
            ops.append(Op("measure", (), (qubit(source.replace("measure", "", 1)),),
                          (clbit(target),)))
            continue
        if stmt == "barrier":
            ops.append(Op("barrier", (), tuple(range(num_qubits))))
            continue
        if m := _DELAY.match(stmt):
            qs = tuple(qubit(t) for t in m.group(2).split(","))
            ops.append(Op("delay", (float(m.group(1)),), qs))
            continue
        if stmt.startswith("gphase"):
            # Global phase is unobservable; Arvak does not emit it today.
            continue
        if m := _GATE_CALL.match(stmt):
            name, params_text, args = m.group(1), m.group(2), m.group(3)
            if name not in ARVAK_GATES and name not in ("reset", "barrier"):
                raise ValueError(f"unsupported operation in arvak output: {stmt!r}")
            params = tuple(eval_angle(p) for p in _split_params(params_text or ""))
            qs = tuple(qubit(t) for t in args.split(","))
            ops.append(Op(_CANONICAL.get(name, name), params, qs))
            continue
        raise ValueError(f"unsupported statement in arvak output: {stmt!r}")

    return ParsedCircuit(num_qubits, num_clbits, tuple(ops))


_CANONICAL = {"U": "u3", "r": "prx"}


# ---------------------------------------------------------------------------
# Into Arvak: OpenQASM 2.0 (qelib1.inc) -> Arvak's OpenQASM 3.0 subset
# ---------------------------------------------------------------------------

_QREG = re.compile(r"^qreg\s+(\w+)\s*\[\s*(\d+)\s*\]$")
_CREG = re.compile(r"^creg\s+(\w+)\s*\[\s*(\d+)\s*\]$")
_MEASURE2 = re.compile(r"^measure\s+(.+?)\s*->\s*(.+)$")
_CALL = re.compile(r"^([A-Za-z_]\w*)\s*(?:\((.*)\))?\s+(.+)$")
_GPHASE = re.compile(r"^gphase(_\w+)?\b")


def _rewrite_alias(name: str, params: list[str]) -> tuple[str, list[str]]:
    """Map ``qelib1.inc`` gates Arvak lacks onto exact equivalents."""
    if name == "u1":
        return "p", params
    if name == "cu1":
        return "cp", params
    if name == "u2":
        return "U", ["pi/2", *params]
    if name == "u":
        return "U", params
    if name == "u0":
        return "id", []
    return name, params


_GATE_DEF = re.compile(r"\bgate\s+(\w+)\s*(?:\(([^)]*)\))?\s*([^{]*)\{([^}]*)\}")
_MAX_INLINE_DEPTH = 16


@dataclass(frozen=True)
class _GateDef:
    params: tuple[str, ...]
    qargs: tuple[str, ...]
    body: tuple[str, ...]


def _gate_defs(text: str) -> tuple[str, dict[str, _GateDef]]:
    """Strip ``gate`` definitions from ``text``; return them by name."""
    defs: dict[str, _GateDef] = {}
    for m in _GATE_DEF.finditer(text):
        params = tuple(p.strip() for p in (m.group(2) or "").split(",") if p.strip())
        qargs = tuple(q.strip() for q in m.group(3).split(",") if q.strip())
        body = tuple(" ".join(st.split()) for st in m.group(4).split(";") if st.strip())
        defs[m.group(1)] = _GateDef(params, qargs, body)
    return _GATE_DEF.sub("", text), defs


def _substitute(stmt: str, gate: _GateDef, params: list[str], operands: list[str]) -> str:
    if len(params) != len(gate.params) or len(operands) != len(gate.qargs):
        raise ConversionError(f"wrong number of arguments in call: {stmt!r}")
    mapping = {**{p: f"({v})" for p, v in zip(gate.params, params)},
               **dict(zip(gate.qargs, operands))}
    if not mapping:
        return stmt
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in mapping) + r")\b")
    return pattern.sub(lambda m: mapping[m.group(1)], stmt)


def qasm2_to_arvak_qasm3(qasm2: str) -> str:
    """Translate OpenQASM 2.0 into the OpenQASM 3.0 Arvak parses.

    Register declarations and measurement syntax are rewritten, register-wide
    gate/measure broadcasts are expanded, qelib1.inc aliases (``u1``, ``u2``,
    ``cu1``, ``u``) are mapped onto gates Arvak knows, and calls to custom
    ``gate`` definitions are inlined (Arvak ignores definition bodies).
    """
    sizes: dict[str, int] = {}
    out = ["OPENQASM 3.0;", 'include "stdgates.inc";']
    text, defs = _gate_defs(re.sub(r"//[^\n]*", "", qasm2))

    def expand(args: str) -> list[list[str]]:
        operands = [a.strip() for a in args.split(",")]
        width = max((sizes[a] for a in operands if a in sizes), default=None)
        if width is None:
            return [operands]
        return [[f"{a}[{i}]" if a in sizes else a for a in operands] for i in range(width)]

    def call(stmt: str, depth: int) -> None:
        m = _CALL.match(stmt)
        if m is None:
            raise ConversionError(f"unsupported OpenQASM 2.0 statement: {stmt!r}")
        if _GPHASE.match(m.group(1)):
            return  # global phase (Qrisp emits gphase_<id> variants): unobservable
        name, params = m.group(1), _split_params(m.group(2) or "")
        gate = defs.get(name)
        if gate is not None and name not in ARVAK_GATES and name not in _ALIASES:
            if depth >= _MAX_INLINE_DEPTH:
                raise ConversionError(f"gate definitions nest too deeply at {name!r}")
            for operands in expand(m.group(3)):
                for inner in gate.body:
                    if inner.startswith("barrier"):
                        continue
                    call(_substitute(inner, gate, params, operands), depth + 1)
            return
        name, params = _rewrite_alias(name, params)
        ptext = f"({', '.join(params)})" if params else ""
        for operands in expand(m.group(3)):
            out.append(f"{name}{ptext} {', '.join(operands)};")

    for stmt in (" ".join(s.split()) for s in text.split(";")):
        if not stmt or stmt.startswith(("OPENQASM", "include", "opaque")):
            continue
        if re.match(r"^if\s*\(", stmt):
            raise ConversionError("classically controlled operations are not supported by arvak")
        if m := _QREG.match(stmt):
            sizes[m.group(1)] = int(m.group(2))
            out.append(f"qubit[{m.group(2)}] {m.group(1)};")
            continue
        if m := _CREG.match(stmt):
            sizes[m.group(1)] = int(m.group(2))
            out.append(f"bit[{m.group(2)}] {m.group(1)};")
            continue
        if m := _MEASURE2.match(stmt):
            for src, dst in expand(f"{m.group(1)}, {m.group(2)}"):
                out.append(f"{dst} = measure {src};")
            continue
        if stmt.startswith("barrier"):
            out.append(stmt + ";")
            continue
        if _GPHASE.match(stmt):
            continue
        call(stmt, 0)
    return "\n".join(out) + "\n"


_ALIASES = frozenset({"u1", "u2", "u", "cu1", "u0"})


def inline_custom_gates(qasm3: str) -> str:
    """Inline calls to custom ``gate`` definitions in OpenQASM 3.0 text.

    Arvak's parser skips definition bodies and resolves calls by name, so a
    custom gate would otherwise fail to parse. Definitions of gates Arvak
    knows are left alone. Text without custom gates is returned unchanged.
    """
    stripped, defs = _gate_defs(qasm3)
    custom = {name: d for name, d in defs.items() if name not in ARVAK_GATES}
    if not custom:
        return qasm3
    body = re.sub(r"//[^\n]*", "", stripped)
    if "{" in body:
        raise ConversionError("custom gates combined with block statements are not supported")
    out: list[str] = []

    def emit(stmt: str, depth: int) -> None:
        m = _CALL.match(stmt)
        gate = custom.get(m.group(1)) if m else None
        if m is None or gate is None:
            out.append(stmt + ";")
            return
        if depth >= _MAX_INLINE_DEPTH:
            raise ConversionError(f"gate definitions nest too deeply at {m.group(1)!r}")
        operands = [o.strip() for o in m.group(3).split(",")]
        if any("[" not in o for o in operands):
            raise ConversionError(f"register-wide call to custom gate not supported: {stmt!r}")
        params = _split_params(m.group(2) or "")
        for inner in gate.body:
            emit(_substitute(inner, gate, params, operands), depth + 1)

    for stmt in (" ".join(st.split()) for st in body.split(";")):
        if stmt:
            emit(stmt, 0)
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Lowering: express a gate through simpler gates
# ---------------------------------------------------------------------------

_PI = math.pi


def _lowering(op: Op) -> list[Op] | None:
    n, p, q = op.name, op.params, op.qubits

    def g(name: str, qubits: tuple[int, ...], *params: float) -> Op:
        return Op(name, tuple(params), qubits)

    if n == "prx":
        theta, phi = p
        return [g("rz", q, -phi), g("rx", q, theta), g("rz", q, phi)]
    if n == "u3":
        theta, phi, lam = p
        return [g("rz", q, lam), g("ry", q, theta), g("rz", q, phi)]
    if n == "p":
        return [g("rz", q, p[0])]
    if n == "sxdg":
        return [g("rx", q, -_PI / 2)]
    if n == "sx":
        return [g("rx", q, _PI / 2)]
    if n == "id":
        return []
    if n == "iswap":
        a, b = q
        return [g("s", (a,)), g("s", (b,)), g("h", (a,)), g("cx", (a, b)),
                g("cx", (b, a)), g("h", (b,))]
    if n == "ecr":
        a, b = q
        # ECR = (I ⊗ ... ) exact up to global phase: rzx(pi/4) x rzx(-pi/4)
        return [*_rzx(a, b, _PI / 4), g("x", (a,)), *_rzx(a, b, -_PI / 4)]
    if n == "ch":
        c, t = q
        return [g("s", (t,)), g("h", (t,)), g("t", (t,)), g("cx", (c, t)),
                g("tdg", (t,)), g("h", (t,)), g("sdg", (t,))]
    if n == "cy":
        c, t = q
        return [g("sdg", (t,)), g("cx", (c, t)), g("s", (t,))]
    if n == "crx":
        c, t = q
        return [g("h", (t,)), *_crz(c, t, p[0]), g("h", (t,))]
    if n == "cry":
        c, t = q
        return [g("ry", (t,), p[0] / 2), g("cx", (c, t)), g("ry", (t,), -p[0] / 2),
                g("cx", (c, t))]
    if n == "crz":
        return _crz(q[0], q[1], p[0])
    if n == "cp":
        c, t = q
        return [g("rz", (c,), p[0] / 2), *_crz(c, t, p[0])]
    if n == "rxx":
        a, b = q
        return [g("h", (a,)), g("h", (b,)), *_rzz(a, b, p[0]), g("h", (a,)), g("h", (b,))]
    if n == "ryy":
        a, b = q
        return [g("rx", (a,), _PI / 2), g("rx", (b,), _PI / 2), *_rzz(a, b, p[0]),
                g("rx", (a,), -_PI / 2), g("rx", (b,), -_PI / 2)]
    if n == "rzz":
        return _rzz(q[0], q[1], p[0])
    if n == "cz":
        a, b = q
        return [g("h", (b,)), g("cx", (a, b)), g("h", (b,))]
    if n == "swap":
        a, b = q
        return [g("cx", (a, b)), g("cx", (b, a)), g("cx", (a, b))]
    if n == "cswap":
        c, a, b = q
        return [g("cx", (b, a)), g("ccx", (c, a, b)), g("cx", (b, a))]
    if n == "ccx":
        a, b, c = q
        return [g("h", (c,)), g("cx", (b, c)), g("tdg", (c,)), g("cx", (a, c)),
                g("t", (c,)), g("cx", (b, c)), g("tdg", (c,)), g("cx", (a, c)),
                g("t", (b,)), g("t", (c,)), g("h", (c,)), g("cx", (a, b)),
                g("t", (a,)), g("tdg", (b,)), g("cx", (a, b))]
    return None


def _crz(c: int, t: int, theta: float) -> list[Op]:
    return [Op("rz", (theta / 2,), (t,)), Op("cx", (), (c, t)),
            Op("rz", (-theta / 2,), (t,)), Op("cx", (), (c, t))]


def _rzz(a: int, b: int, theta: float) -> list[Op]:
    return [Op("cx", (), (a, b)), Op("rz", (theta,), (b,)), Op("cx", (), (a, b))]


def _rzx(a: int, b: int, theta: float) -> list[Op]:
    return [Op("h", (), (b,)), *_rzz(a, b, theta), Op("h", (), (b,))]


def lower(ops: Iterable[Op], supported: frozenset[str] | set[str]) -> list[Op]:
    """Rewrite every op whose name is not in ``supported`` (recursively)."""
    result: list[Op] = []
    stack = list(reversed(list(ops)))
    while stack:
        op = stack.pop()
        if op.name in supported or op.name in DIRECTIVES:
            result.append(op)
            continue
        replacement = _lowering(op)
        if replacement is None:
            raise ValueError(f"no lowering for gate {op.name!r}")
        stack.extend(reversed(replacement))
    return result


def count_ops(ops: Iterable[Op]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for op in ops:
        counts[op.name] = counts.get(op.name, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Measurement sinking and re-emission
# ---------------------------------------------------------------------------

def sink_measurements(ops: Iterable[Op]) -> list[Op]:
    """Move measurements forward through routing SWAPs.

    Measuring qubit ``a`` and then swapping ``a`` and ``b`` is the same as
    swapping first and measuring ``b``. Each measurement floats along its
    qubit through SWAPs (and barriers/delays) and lands right before the next
    operation that really uses that qubit, or at the end of the circuit.
    Afterwards no SWAP follows a measurement of the state it moves, so later
    basis translation cannot bury measurements under gates.
    """
    out: list[Op] = []
    floating: dict[int, list[Op]] = {}

    def flush(q: int) -> None:
        for m in floating.pop(q, []):
            out.append(Op("measure", (), (q,), m.clbits))

    for op in ops:
        if op.name == "measure":
            floating.setdefault(op.qubits[0], []).append(op)
        elif op.name == "swap":
            a, b = op.qubits
            fa, fb = floating.pop(a, None), floating.pop(b, None)
            if fa:
                floating[b] = fa
            if fb:
                floating[a] = fb
            out.append(op)
        elif op.name in ("barrier", "delay"):
            out.append(op)
        else:
            for q in op.qubits:
                flush(q)
            out.append(op)
    for q in sorted(floating):
        flush(q)
    return out


_EMIT_NAME = {"u3": "U"}


def _fmt(value: float) -> str:
    return repr(float(value))


def emit_qasm3(num_qubits: int, num_clbits: int, ops: Iterable[Op]) -> str:
    """OpenQASM 3.0 for index-addressed ops, in the subset Arvak parses."""
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{num_qubits}] q;"]
    if num_clbits:
        lines.append(f"bit[{num_clbits}] c;")
    for op in ops:
        qs = ", ".join(f"q[{q}]" for q in op.qubits)
        if op.name == "measure":
            lines.append(f"c[{op.clbits[0]}] = measure {qs};")
        elif op.name == "delay":
            lines.append(f"delay[{int(op.params[0])}dt] {qs};")
        else:
            name = _EMIT_NAME.get(op.name, op.name)
            params = f"({', '.join(_fmt(p) for p in op.params)})" if op.params else ""
            lines.append(f"{name}{params} {qs};")
    return "\n".join(lines) + "\n"
