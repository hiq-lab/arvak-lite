"""Qiskit transpiler plugin for Arvak.

Registers Arvak as a drop-in stage plugin for Qiskit's transpile() function.
Once installed, users can invoke Arvak compilation via:

    from qiskit import transpile
    compiled = transpile(circuit, optimization_method="arvak")

Or use Arvak for the full pipeline (init + routing + optimization):

    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    pm = generate_preset_pass_manager(
        optimization_level=3,
        init_method="arvak",
        routing_method="arvak",
        optimization_method="arvak",
    )
    compiled = pm.run(circuit)

Stage contracts (what Qiskit expects from each stage, and what Arvak does):

- **init / optimization**: must not move qubits. Arvak runs without a coupling
  map here — gate optimization and basis translation only, no layout and no
  routing. Re-laying out a circuit at these stages would permute qubits
  without Qiskit knowing, silently corrupting results.
- **routing**: Qiskit has already chosen the layout. Arvak keeps it (trivial
  layout on the physical wires), routes with SABRE, leaves the inserted SWAPs
  as explicit ``swap`` gates for Qiskit's translation stage, and reports the
  resulting permutation as ``final_layout`` — required for EstimatorV2
  (``observable.apply_layout(isa_circuit.layout)``) and for correct counts.

Plugin registration is handled via setuptools entry_points in pyproject.toml.
"""

from __future__ import annotations

from typing import Any

import arvak
from qiskit import QuantumCircuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import PassManager, TranspilerError
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passmanager_config import PassManagerConfig
from qiskit.transpiler.preset_passmanagers.common import (
    generate_translation_passmanager,
    generate_unroll_3q,
)
from qiskit.transpiler.preset_passmanagers.plugin import PassManagerStagePlugin

from arvak_lite import _qiskit
from arvak_lite._qasm import ConversionError, parse_arvak_qasm
from arvak_lite._qiskit_routing import ArvakRoutingPass

# ---------------------------------------------------------------------------
# Index-preserving conversion between Qiskit DAGs and Arvak circuits
# ---------------------------------------------------------------------------

def _dag_to_arvak(dag: DAGCircuit) -> arvak.Circuit:
    """Convert a DAG to Arvak with qubit/clbit *indices* preserved.

    Registers are flattened into one ``q`` and one ``c`` register in DAG bit
    order, so index ``i`` on the Arvak side is ``dag.qubits[i]`` / ``dag.clbits[i]``.
    Gates Arvak does not parse are expanded through their Qiskit definitions.
    """
    flow = sorted({node.op.name for node in dag.control_flow_op_nodes()})
    if flow:
        # The stage plugins rebuild a DAG op by op; blocks are not replayed.
        # arvak_lite.transpile() handles if_else.
        raise TranspilerError(
            f"arvak plugin does not support control flow ({', '.join(flow)}); "
            "use arvak_lite.transpile for dynamic circuits"
        )
    flat = QuantumCircuit(len(dag.qubits), len(dag.clbits))
    qubit_index = {q: i for i, q in enumerate(dag.qubits)}
    clbit_index = {c: i for i, c in enumerate(dag.clbits)}
    for node in dag.topological_op_nodes():
        flat.append(
            node.op,
            [qubit_index[q] for q in node.qargs],
            [clbit_index[c] for c in node.cargs],
            copy=False,
        )
    try:
        return _qiskit.to_arvak(flat)
    except ConversionError as exc:
        raise TranspilerError(f"arvak plugin: {exc}") from exc
    except Exception as exc:  # arvak raises its own error types
        raise TranspilerError(f"arvak could not import circuit: {exc}") from exc


def _arvak_to_ops(compiled: arvak.Circuit) -> list[tuple[Any, list[int], list[int]]]:
    """Return ``(operation, qubit indices, clbit indices)`` in program order."""
    parsed = parse_arvak_qasm(arvak.to_qasm(compiled))
    return [(_qiskit.operation(op), list(op.qubits), list(op.clbits)) for op in parsed.ops]


def _rebuild(dag: DAGCircuit, ops: list[tuple[Any, list[int], list[int]]]) -> DAGCircuit:
    """Apply index-addressed ops onto an empty copy of ``dag`` (same bits/registers)."""
    out = dag.copy_empty_like()
    for op, qargs, cargs in ops:
        if any(q >= len(dag.qubits) for q in qargs) or any(c >= len(dag.clbits) for c in cargs):
            raise TranspilerError(f"arvak returned {op.name} on a bit outside the circuit")
        out.apply_operation_back(
            op,
            tuple(dag.qubits[q] for q in qargs),
            tuple(dag.clbits[c] for c in cargs),
            check=False,
        )
    return out


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------

class ArvakCompilePass(TransformationPass):
    """Optimize (and optionally translate) a circuit with Arvak, in place.

    Never receives a coupling map: it must not move qubits. Used for the init
    and optimization stages.
    """

    def __init__(self, optimization_level: int = 3, basis_gates: list[str] | None = None):
        super().__init__()
        self.optimization_level = optimization_level
        self._basis_gates = basis_gates

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        compile_kwargs: dict[str, Any] = {"optimization_level": self.optimization_level}
        if self._basis_gates is not None:
            compile_kwargs["basis_gates"] = arvak.BasisGates(self._basis_gates)
        compiled = arvak.compile(_dag_to_arvak(dag), **compile_kwargs)
        return _rebuild(dag, _arvak_to_ops(compiled))


# ---------------------------------------------------------------------------
# Stage plugins: registered via entry_points
# ---------------------------------------------------------------------------

def _level(optimization_level: int | None) -> int:
    return optimization_level if optimization_level is not None else 3


class ArvakInitPlugin(PassManagerStagePlugin):
    """Arvak as the init stage — device-independent optimization before layout.

    Qiskit's init contract is a circuit of 1- and 2-qubit operations (layout
    and routing rely on it). Arvak keeps ``ccx``/``cswap`` when it has no
    coupling map, so Qiskit's own 3q+ unrolling runs after it.
    """

    def pass_manager(
        self,
        pass_manager_config: PassManagerConfig,
        optimization_level: int | None = None,
    ) -> PassManager:
        unroll = generate_unroll_3q(
            pass_manager_config.target,
            basis_gates=pass_manager_config.basis_gates,
            approximation_degree=pass_manager_config.approximation_degree,
            unitary_synthesis_method=pass_manager_config.unitary_synthesis_method,
            unitary_synthesis_plugin_config=pass_manager_config.unitary_synthesis_plugin_config,
            hls_config=pass_manager_config.hls_config,
        )
        pm = PassManager([ArvakCompilePass(optimization_level=_level(optimization_level))])
        pm.append(unroll.to_flow_controller())
        return pm


class ArvakRoutingPlugin(PassManagerStagePlugin):
    """Arvak as the routing stage — SABRE routing on Qiskit's layout."""

    def pass_manager(
        self,
        pass_manager_config: PassManagerConfig,
        optimization_level: int | None = None,
    ) -> PassManager:
        coupling_map = pass_manager_config.coupling_map
        if coupling_map is None and pass_manager_config.target is not None:
            coupling_map = pass_manager_config.target.build_coupling_map()
        if coupling_map is None:
            # No coupling map → nothing to route, pass through
            return PassManager()
        return PassManager([ArvakRoutingPass(coupling_map)])


class ArvakOptimizationPlugin(PassManagerStagePlugin):
    """Arvak as the optimization stage — gate reduction on the routed circuit.

    Arvak optimizes without its own basis translation; Qiskit's translator
    then maps the result back onto the target's basis, so the stage output is
    always valid for the device (ISA), whatever basis the target uses.
    """

    def pass_manager(
        self,
        pass_manager_config: PassManagerConfig,
        optimization_level: int | None = None,
    ) -> PassManager:
        translation = generate_translation_passmanager(
            target=pass_manager_config.target,
            basis_gates=pass_manager_config.basis_gates,
            approximation_degree=pass_manager_config.approximation_degree,
            coupling_map=pass_manager_config.coupling_map,
            unitary_synthesis_method=pass_manager_config.unitary_synthesis_method,
            unitary_synthesis_plugin_config=pass_manager_config.unitary_synthesis_plugin_config,
            hls_config=pass_manager_config.hls_config,
        )
        pm = PassManager([ArvakCompilePass(optimization_level=_level(optimization_level))])
        pm.append(translation.to_flow_controller())
        return pm
