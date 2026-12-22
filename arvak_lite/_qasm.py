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

Classical feed-forward (Arvak >= 3.0 ``if (...) { ... } else { ... }``) is an
:class:`Op` named ``"if_else"`` carrying a condition ``(clbits, value)``
(``clbits`` LSB-first; one clbit with value 0/1 is a bit condition) and the
two branch bodies. Every helper here recurses into the bodies.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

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


IF_ELSE = "if_else"


@dataclass(frozen=True)
class Op:
    """One operation of a flat, index-addressed circuit.

    A feed-forward block has ``name == "if_else"``, ``condition = (clbits,
    value)`` and the bodies ``true_ops`` / ``false_ops``; its ``qubits`` are
    the sorted union of the qubits its bodies use. Build it with
    :func:`if_else`.
    """

    name: str
    params: tuple[float, ...]
    qubits: tuple[int, ...]
    clbits: tuple[int, ...] = ()
    condition: tuple[tuple[int, ...], int] | None = None
    true_ops: tuple[Op, ...] = ()
    false_ops: tuple[Op, ...] = ()

    @property
    def is_block(self) -> bool:
        return self.name == IF_ELSE

    @property
    def block_condition(self) -> tuple[tuple[int, ...], int]:
        """``(clbits, value)`` of a block; raises for any other op."""
        if self.condition is None:
            raise ConversionError(f"{self.name!r} is not an if_else block")
        return self.condition


def if_else(condition: tuple[Any, int], true_ops: Iterable[Op], false_ops: Iterable[Op] = ()) -> Op:
    """A feed-forward block; ``condition`` is ``(clbit or clbits LSB-first, value)``."""
    clbits, value = condition
    if isinstance(clbits, int):
        clbits = (clbits,)
    clbits = tuple(int(c) for c in clbits)
    value = int(value)
    if not clbits or len(set(clbits)) != len(clbits):
        raise ConversionError(f"invalid condition clbits {clbits!r}")
    if not 0 <= value < (1 << len(clbits)):
        raise ConversionError(f"condition value {value} does not fit {len(clbits)} clbit(s)")
    true_ops, false_ops = tuple(true_ops), tuple(false_ops)
    qubits = tuple(sorted({q for op in true_ops + false_ops for q in op.qubits}))
    return Op(IF_ELSE, (), qubits, (), (clbits, value), true_ops, false_ops)


def walk(ops: Iterable[Op]) -> Iterable[Op]:
    """Every op, descending into block bodies (a block before its bodies)."""
    for op in ops:
        yield op
        if op.is_block:
            yield from walk(op.true_ops)
            yield from walk(op.false_ops)


def has_blocks(ops: Iterable[Op]) -> bool:
    return any(op.is_block for op in ops)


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


def _statements(text: str) -> list[str]:
    """Top-level statements, comments and gate bodies removed.

    An ``if (...) { ... }`` block is one statement (its ``else { ... }`` the
    next); braces inside ``[...]`` (``let x = c[{0, 2}];``) do not open blocks.
    """
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    # Gate definitions are documentation for other consumers; Arvak's gate
    # names are interpreted by name below.
    text = re.sub(r"\bgate\b[^{;]*\{[^}]*\}", "", text)
    out: list[str] = []
    buf: list[str] = []
    depth = bracket = 0
    for ch in text:
        if ch == ";" and depth == 0:
            stmt = " ".join("".join(buf).split())
            if stmt:
                out.append(stmt)
            buf = []
            continue
        buf.append(ch)
        if ch == "[":
            bracket += 1
        elif ch == "]":
            bracket -= 1
        elif ch == "{" and bracket == 0:
            depth += 1
        elif ch == "}" and bracket == 0:
            depth -= 1
            if depth == 0:
                out.append(" ".join("".join(buf).split()))
                buf = []
    rest = " ".join("".join(buf).split())
    if rest:
        out.append(rest)
    return out


_LET = re.compile(r"^let\s+(\w+)\s*=\s*(\w+)\[\s*\{([\d\s,]+)\}\s*\]$")
_LET_SLICE = re.compile(r"^let\s+(\w+)\s*=\s*(\w+)\[\s*(\d+)\s*:\s*(\d+)\s*\]$")
_SLICE = re.compile(r"^(\w+)\[(\d+):(\d+)\]$")


def _match_paren(s: str, start: int) -> int:
    depth = 0
    for i in range(start, len(s)):
        depth += s[i] == "("
        depth -= s[i] == ")"
        if depth == 0:
            return i
    raise ValueError(f"unbalanced parentheses in arvak output: {s[:80]!r}")


def _branch(text: str) -> str:
    text = text.strip()
    if text.startswith("{") and text.endswith("}"):
        return text[1:-1]
    return text


def parse_arvak_qasm(text: str) -> ParsedCircuit:
    """Parse ``arvak.to_qasm`` output into index-addressed operations."""
    qregs: dict[str, int] = {}
    cregs: dict[str, tuple[int, int]] = {}
    aliases: dict[str, tuple[int, ...]] = {}
    counts = [0, 0]  # qubits, clbits

    def qubit(tok: str) -> int:
        m = _BIT.match(tok.strip())
        if not m or m.group(1) not in qregs:
            raise ValueError(f"unexpected qubit operand in arvak output: {tok!r}")
        return qregs[m.group(1)] + int(m.group(2))

    def clbit(tok: str) -> int:
        m = _BIT.match(tok.strip())
        if not m or m.group(1) not in cregs:
            raise ValueError(f"unexpected clbit operand in arvak output: {tok!r}")
        return cregs[m.group(1)][0] + int(m.group(2))

    def clbits(tok: str) -> tuple[int, ...]:
        tok = tok.strip()
        if tok in aliases:
            return aliases[tok]
        if tok in cregs:
            off, size = cregs[tok]
            return tuple(range(off, off + size))
        if m := _SLICE.match(tok):
            if m.group(1) not in cregs:
                raise ValueError(f"unexpected clbit operand in arvak output: {tok!r}")
            off = cregs[m.group(1)][0]
            return tuple(range(off + int(m.group(2)), off + int(m.group(3)) + 1))
        return (clbit(tok),)

    def condition(text: str) -> tuple[tuple[int, ...], int]:
        c = text.strip()
        if "==" in c:
            lhs, _, rhs = c.partition("==")
            return clbits(lhs), int(rhs.strip())
        if c.startswith("!"):
            return clbits(c[1:]), 0
        return clbits(c), 1

    def block(stmts: list[str]) -> list[Op]:
        ops: list[Op] = []
        i = 0
        while i < len(stmts):
            stmt = stmts[i]
            i += 1
            if re.match(r"^if\s*\(", stmt):
                start = stmt.index("(")
                end = _match_paren(stmt, start)
                cond = condition(stmt[start + 1:end])
                true_ops = block(_statements(_branch(stmt[end + 1:])))
                false_ops: list[Op] = []
                if i < len(stmts) and re.match(r"^else\b", stmts[i]):
                    false_ops = block(_statements(_branch(stmts[i][4:])))
                    i += 1
                ops.append(if_else(cond, true_ops, false_ops))
                continue
            statement(stmt, ops)
        return ops

    def statement(stmt: str, ops: list[Op]) -> None:
        if stmt.startswith(("OPENQASM", "include")):
            return
        if m := _DECL.match(stmt):
            kind, size, name = m.group(1), int(m.group(2)), m.group(3)
            if kind == "qubit":
                qregs[name] = counts[0]
                counts[0] += size
            else:
                cregs[name] = (counts[1], size)
                counts[1] += size
            return
        if m := _LET.match(stmt):
            off = cregs[m.group(2)][0]
            aliases[m.group(1)] = tuple(off + int(x) for x in m.group(3).split(","))
            return
        if m := _LET_SLICE.match(stmt):
            off = cregs[m.group(2)][0]
            aliases[m.group(1)] = tuple(range(off + int(m.group(3)), off + int(m.group(4)) + 1))
            return
        if "= measure" in stmt:
            target, _, source = stmt.partition("=")
            ops.append(Op("measure", (), (qubit(source.replace("measure", "", 1)),),
                          (clbit(target),)))
            return
        if stmt == "barrier":
            ops.append(Op("barrier", (), tuple(range(counts[0]))))
            return
        if m := _DELAY.match(stmt):
            qs = tuple(qubit(t) for t in m.group(2).split(","))
            ops.append(Op("delay", (float(m.group(1)),), qs))
            return
        if stmt.startswith("gphase"):
            # Global phase is unobservable; Arvak does not emit it today.
            return
        if m := _GATE_CALL.match(stmt):
            name, params_text, args = m.group(1), m.group(2), m.group(3)
            if name not in ARVAK_GATES and name not in ("reset", "barrier"):
                raise ValueError(f"unsupported operation in arvak output: {stmt!r}")
            params = tuple(eval_angle(p) for p in _split_params(params_text or ""))
            qs = tuple(qubit(t) for t in args.split(","))
            ops.append(Op(_CANONICAL.get(name, name), params, qs))
            return
        raise ValueError(f"unsupported statement in arvak output: {stmt!r}")

    ops = block(_statements(text))
    return ParsedCircuit(counts[0], counts[1], tuple(ops))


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
        if op.is_block:
            result.append(if_else(op.block_condition, lower(op.true_ops, supported),
                                  lower(op.false_ops, supported)))
            continue
        if op.name in supported or op.name in DIRECTIVES:
            result.append(op)
            continue
        replacement = _lowering(op)
        if replacement is None:
            raise ValueError(f"no lowering for gate {op.name!r}")
        stack.extend(reversed(replacement))
    return result


def count_ops(ops: Iterable[Op]) -> dict[str, int]:
    """Top-level counts; a feed-forward block counts once as ``if_else``."""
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

    Two measurements into the same classical bit keep their order (the later
    one wins), and no measurement sinks past a feed-forward block, which may
    read it.
    """
    out: list[Op] = []
    floating: dict[int, list[Op]] = {}

    if has_blocks(ops := list(ops)):
        # A block reads clbits: every measurement must land before it. Sinking
        # stops at each block (bodies are kept as they are).
        result: list[Op] = []
        segment: list[Op] = []
        for op in ops:
            if op.is_block:
                result += sink_measurements(segment)
                result.append(op)
                segment = []
            else:
                segment.append(op)
        return result + sink_measurements(segment)

    def flush(q: int) -> None:
        for m in floating.pop(q, []):
            out.append(Op("measure", (), (q,), m.clbits))

    for op in ops:
        if op.name == "measure":
            for q in [q for q, ms in floating.items()
                      if q != op.qubits[0] and any(m.clbits == op.clbits for m in ms)]:
                flush(q)  # an earlier write to the same clbit lands first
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


def _condition_text(clbits: tuple[int, ...], value: int, num_clbits: int,
                    aliases: dict[tuple[int, ...], str]) -> str:
    if len(clbits) == 1:
        return f"c[{clbits[0]}]" if value else f"!c[{clbits[0]}]"
    if clbits == tuple(range(num_clbits)):
        return f"c == {value}"
    if clbits == tuple(range(clbits[0], clbits[0] + len(clbits))):
        return f"c[{clbits[0]}:{clbits[-1]}] == {value}"
    return f"{aliases[clbits]} == {value}"


def emit_qasm3(num_qubits: int, num_clbits: int, ops: Iterable[Op]) -> str:
    """OpenQASM 3.0 for index-addressed ops, in the subset Arvak parses."""
    ops = list(ops)
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{num_qubits}] q;"]
    if num_clbits:
        lines.append(f"bit[{num_clbits}] c;")
    aliases: dict[tuple[int, ...], str] = {}
    for op in walk(ops):
        if op.is_block:
            bits = op.block_condition[0]
            if len(bits) > 1 and bits != tuple(range(bits[0], bits[0] + len(bits))) \
                    and bits not in aliases:
                aliases[bits] = f"_cond{len(aliases)}"
                lines.append(f"let {aliases[bits]} = c[{{{', '.join(map(str, bits))}}}];")
    _emit_ops(ops, lines, num_clbits, aliases, "")
    return "\n".join(lines) + "\n"


def _emit_ops(ops: Iterable[Op], lines: list[str], num_clbits: int,
              aliases: dict[tuple[int, ...], str], indent: str) -> None:
    for op in ops:
        qs = ", ".join(f"q[{q}]" for q in op.qubits)
        if op.is_block:
            cond = _condition_text(*op.block_condition, num_clbits, aliases)
            lines.append(f"{indent}if ({cond}) {{")
            _emit_ops(op.true_ops, lines, num_clbits, aliases, indent + "  ")
            if op.false_ops:
                lines.append(f"{indent}}} else {{")
                _emit_ops(op.false_ops, lines, num_clbits, aliases, indent + "  ")
            lines.append(f"{indent}}}")
        elif op.name == "measure":
            lines.append(f"{indent}c[{op.clbits[0]}] = measure {qs};")
        elif op.name == "delay":
            lines.append(f"{indent}delay[{int(op.params[0])}dt] {qs};")
        else:
            name = _EMIT_NAME.get(op.name, op.name)
            params = f"({', '.join(_fmt(p) for p in op.params)})" if op.params else ""
            lines.append(f"{indent}{name}{params} {qs};")
