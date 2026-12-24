"""Gate-agnostic SABRE routing with Arvak for Qiskit's routing stage.

Routing only needs to know which qubit pairs interact and in which order.
So Arvak receives a *skeleton*: one placeholder ``cz`` per two-qubit
operation, nothing else. Arvak's answer — the order of those interactions plus
the SWAPs it inserted — is replayed onto the original DAG:

- every original operation is emitted on the physical position its wires
  occupy at that moment (SWAPs move wires);
- non-two-qubit operations (1q gates, ``unitary`` blocks on one qubit,
  measurements, barriers, ...) are emitted as soon as their predecessors are
  done;
- each two-qubit operation is emitted exactly where Arvak placed it, after
  checking that its two positions are adjacent on the coupling map.

The induced permutation is reported as ``final_layout`` (Qiskit's routing
contract), which EstimatorV2 users rely on via ``apply_layout``.
"""

from __future__ import annotations

from collections import deque

import arvak
from qiskit.circuit.library import SwapGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.transpiler import CouplingMap, Layout, TranspilerError
from qiskit.transpiler.basepasses import TransformationPass

# TrivialLayout + SABRE; levels >= 2 would re-place qubits with DenseLayout.
_ROUTING_LEVEL = 1


def _skeleton_qasm(pairs: list[tuple[int, int]], num_qubits: int) -> str:
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{num_qubits}] q;"]
    lines += [f"cz q[{a}], q[{b}];" for a, b in pairs]
    return "\n".join(lines) + "\n"


def _parse_skeleton(qasm: str) -> list[tuple[str, int, int]]:
    """Extract ``(name, a, b)`` for the two-qubit ops in Arvak's routed output."""
    ops = []
    for line in qasm.splitlines():
        line = line.strip()
        if not line or line.startswith(("OPENQASM", "include", "qubit", "bit", "gate", "//")):
            continue
        name, _, args = line.partition(" ")
        qubits = [int(tok.split("[")[1].rstrip("];, ")) for tok in args.split(",") if "[" in tok]
        if len(qubits) == 2:
            ops.append((name, qubits[0], qubits[1]))
        elif qubits:
            raise TranspilerError(f"unexpected operation in arvak routing output: {line}")
    return ops


def _route_skeleton(
    pairs: list[tuple[int, int]], num_qubits: int, coupling_map: CouplingMap
) -> list[tuple[str, int, int]]:
    edges = [tuple(e) for e in coupling_map.get_edges()]
    compiled = arvak.compile(
        arvak.from_qasm(_skeleton_qasm(pairs, num_qubits)),
        coupling_map=arvak.CouplingMap.from_edge_list(num_qubits, edges),
        optimization_level=_ROUTING_LEVEL,
    )
    routed = _parse_skeleton(arvak.to_qasm(compiled))
    placeholders = sum(1 for name, _, _ in routed if name == "cz")
    if placeholders != len(pairs):
        raise TranspilerError(
            f"arvak routing changed the interaction count ({len(pairs)} -> {placeholders})"
        )
    return routed


class _Replay:
    """Emit original DAG nodes onto physical positions while following Arvak's order."""

    def __init__(self, dag: DAGCircuit, coupling_map: CouplingMap):
        self.dag = dag
        self.coupling_map = coupling_map
        self.out = dag.copy_empty_like()
        self.index = {q: i for i, q in enumerate(dag.qubits)}
        self.position = list(range(len(dag.qubits)))  # wire index -> physical position
        self.occupant = list(range(len(dag.qubits)))  # physical position -> wire index
        self.pending = {
            node: sum(1 for p in dag.op_predecessors(node)) for node in dag.topological_op_nodes()
        }
        self.ready = deque(n for n, k in self.pending.items() if k == 0 and not _is_2q(n))
        self.ready_2q: set[DAGOpNode] = {n for n, k in self.pending.items() if k == 0 and _is_2q(n)}

    def _emit(self, node: DAGOpNode) -> None:
        qargs = tuple(self.dag.qubits[self.position[self.index[q]]] for q in node.qargs)
        self.out.apply_operation_back(node.op, qargs, node.cargs, check=False)
        del self.pending[node]
        for succ in self.dag.op_successors(node):
            self.pending[succ] -= 1
            if self.pending[succ] == 0:
                (self.ready_2q.add if _is_2q(succ) else self.ready.append)(succ)

    def flush(self) -> None:
        while self.ready:
            self._emit(self.ready.popleft())

    def swap(self, a: int, b: int) -> None:
        self._check_adjacent(a, b, "swap")
        self.out.apply_operation_back(
            SwapGate(), (self.dag.qubits[a], self.dag.qubits[b]), (), check=False
        )
        wa, wb = self.occupant[a], self.occupant[b]
        self.occupant[a], self.occupant[b] = wb, wa
        self.position[wa], self.position[wb] = b, a

    def interact(self, a: int, b: int) -> None:
        self._check_adjacent(a, b, "two-qubit gate")
        wires = {self.occupant[a], self.occupant[b]}
        node = next(
            (n for n in self.ready_2q if {self.index[q] for q in n.qargs} == wires), None
        )
        if node is None:
            raise TranspilerError("arvak routing order conflicts with circuit dependencies")
        self.ready_2q.discard(node)
        self._emit(node)

    def _check_adjacent(self, a: int, b: int, what: str) -> None:
        graph = self.coupling_map.graph
        if not (graph.has_edge(a, b) or graph.has_edge(b, a)):
            raise TranspilerError(f"arvak routing placed a {what} on non-adjacent qubits ({a}, {b})")

    def final_layout(self) -> Layout:
        return Layout({self.dag.qubits[w]: p for w, p in enumerate(self.position)})


def _is_2q(node: DAGOpNode) -> bool:
    return len(node.qargs) == 2 and not getattr(node.op, "_directive", False)


class ArvakRoutingPass(TransformationPass):
    """Route a laid-out (physical) circuit with Arvak's SABRE, keeping Qiskit's layout."""

    def __init__(self, coupling_map: CouplingMap):
        super().__init__()
        self.coupling_map = coupling_map

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        if len(dag.qregs) != 1 or dag.qregs.get("q") is None:
            raise TranspilerError("arvak routing runs on physical circuits only")
        num_qubits = len(dag.qubits)
        if num_qubits < self.coupling_map.size():
            raise TranspilerError("circuit is narrower than the coupling map")
        for node in dag.op_nodes():
            if len(node.qargs) > 2 and not getattr(node.op, "_directive", False):
                raise TranspilerError(f"arvak routing needs <= 2-qubit operations, got {node.op.name}")
            if node.op.name in ("if_else", "while_loop", "for_loop", "switch_case", "box"):
                raise TranspilerError(f"arvak routing does not support control flow ({node.op.name})")

        index = {q: i for i, q in enumerate(dag.qubits)}
        pairs = [
            (index[n.qargs[0]], index[n.qargs[1]]) for n in dag.topological_op_nodes() if _is_2q(n)
        ]
        replay = _Replay(dag, self.coupling_map)
        for name, a, b in _route_skeleton(pairs, num_qubits, self.coupling_map):
            replay.flush()
            if name == "swap":
                replay.swap(a, b)
            else:
                replay.interact(a, b)
        replay.flush()
        if replay.pending:
            raise TranspilerError("arvak routing did not schedule every operation")

        layout = replay.final_layout()
        previous = self.property_set["final_layout"]
        self.property_set["final_layout"] = (
            layout if previous is None else previous.compose(layout, dag.qubits)
        )
        return replay.out


__all__ = ["ArvakRoutingPass"]
