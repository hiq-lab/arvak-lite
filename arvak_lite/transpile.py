"""The only function that matters.

    from arvak_lite import transpile
    compiled = transpile(circuit)

Accepts Qiskit, Cirq, PennyLane, Qrisp, raw OpenQASM, or ``arvak.Circuit``.
Returns the same type you gave it — compiled, optimized, ready to run.
"""

from __future__ import annotations

import time
from importlib import metadata
from typing import Any

import arvak

from arvak_lite._qasm import (
    DIRECTIVES,
    ConversionError,
    emit_qasm3,
    parse_arvak_qasm,
    sink_measurements,
)


def transpile(
    circuit: Any,
    *,
    optimization_level: int = 3,
    coupling_map: Any = None,
    basis_gates: Any = None,
    backend: str | None = None,
    return_metrics: bool = False,
) -> Any:
    """Compile a quantum circuit. Any framework in, same framework out.

    Args:
        circuit: A quantum circuit in any supported format:
            - ``qiskit.QuantumCircuit``
            - ``cirq.Circuit``
            - ``pennylane`` ``QuantumScript``/``QuantumTape`` or ``QNode``
            - ``qrisp.QuantumCircuit`` or ``qrisp.QuantumSession``
            - ``arvak.Circuit``
            - ``str`` (OpenQASM 3.0, or OpenQASM 2.0 with ``qelib1.inc``)

        optimization_level: How hard to optimize (0–3). Default 3.

        coupling_map: Device connectivity as an edge list, e.g.
            ``[[0, 1], [1, 2], [2, 3]]`` (also accepts a Qiskit
            ``CouplingMap`` or an ``arvak.CouplingMap``). If None, all-to-all.
            With a coupling map the result lives on the *physical* qubits
            ``0..N-1`` of the device (``cirq.LineQubit(i)``, PennyLane wire
            ``i``, Qiskit ``q[i]``). Measurement results keep their classical
            bits; PennyLane measurement processes are moved to the physical
            wire each logical wire ends on. The initial/final layout is not
            reported for Qiskit outputs — use the Qiskit plugin
            (``routing_method="arvak"``) when you need ``circuit.layout``.

        basis_gates: Target gate set, e.g. ``["cx", "rz", "sx", "x"]``.

        backend: Non-binding backend hint, e.g. ``"ibm_torino"``. Currently
            unused; reserved for target-aware compilation.

        return_metrics: If True, return ``(compiled_circuit, metrics)``.

    Returns:
        Compiled circuit in the **same type** as the input. The output is
        equivalent to the input up to a global phase.

    Raises:
        TypeError: unsupported circuit type.
        ValueError: invalid arguments, or a circuit arvak cannot represent
            (unbound parameters, loops, unsupported condition expressions, ...).
            Classical if/else feed-forward is supported (Qiskit ``if_test``,
            Cirq ``with_classical_controls``, PennyLane ``qml.measure`` +
            ``qml.cond``).
        NotImplementedError: Pulser sequences (pulse-level input).
        RuntimeError: Arvak failed to parse or compile the circuit.
    """
    del backend  # reserved
    if (
        isinstance(optimization_level, bool)
        or not isinstance(optimization_level, int)
        or not 0 <= optimization_level <= 3
    ):
        raise ValueError(f"optimization_level must be 0, 1, 2 or 3, got {optimization_level!r}")

    source_type, arvak_circuit, context = _to_arvak(circuit)

    cmap = None if coupling_map is None else _coupling_map(coupling_map, arvak_circuit.num_qubits)
    basis = None if basis_gates is None else _basis_gates(basis_gates)

    t0 = time.perf_counter()
    compiled = _compile(arvak_circuit, optimization_level, cmap, basis)
    t1 = time.perf_counter()

    result = _from_arvak(compiled, source_type, context, on_device=coupling_map is not None)

    if return_metrics:
        return result, _metrics(compiled, (t1 - t0) * 1000)
    return result


def _compile(circuit: Any, level: int, cmap: Any, basis: Any) -> Any:
    """Run arvak's pipeline.

    With a coupling map, compilation runs in up to two arvak passes:

    1. layout + routing (SWAPs stay explicit SWAP gates);
    2. measurements are moved forward through the routing SWAPs that follow
       them (:func:`sink_measurements`), so terminal measurements stay
       terminal — Cirq keys and PennyLane wires can be reassembled, backends
       that only accept final measurements accept the result, and simulators
       that read measurements from the final state (arvak's ``run_sim``)
       report the right counts;
    3. basis translation without a coupling map, which never moves qubits.
    """
    if cmap is None:
        kwargs = {} if basis is None else {"basis_gates": basis}
        return arvak.compile(circuit, optimization_level=level, **kwargs)
    routed = arvak.compile(circuit, coupling_map=cmap, optimization_level=level)
    parsed = parse_arvak_qasm(arvak.to_qasm(routed))
    routed = arvak.from_qasm(
        emit_qasm3(parsed.num_qubits, parsed.num_clbits, sink_measurements(parsed.ops))
    )
    if basis is None:
        return routed
    return arvak.compile(routed, basis_gates=basis, optimization_level=level)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------

def _coupling_map(coupling_map: Any, circuit_width: int) -> Any:
    if isinstance(coupling_map, arvak.CouplingMap):
        device_width = coupling_map.num_qubits
        cmap = coupling_map
    else:
        raw = coupling_map.get_edges() if hasattr(coupling_map, "get_edges") else coupling_map
        edges: list[tuple[int, int]] = []
        for edge in raw:
            pair = tuple(edge)
            if len(pair) != 2 or not all(
                isinstance(q, int) and not isinstance(q, bool) and q >= 0 for q in pair
            ):
                raise ValueError(
                    f"coupling map edges must be pairs of qubit indices >= 0, got {edge!r}"
                )
            edges.append((int(pair[0]), int(pair[1])))
        if not edges:
            raise ValueError("coupling map has no edges")
        device_width = max(max(a, b) for a, b in edges) + 1
        # Every index is < device_width by construction: an out-of-range edge
        # aborts arvak's native module instead of raising.
        cmap = arvak.CouplingMap.from_edge_list(device_width, edges)
    if circuit_width > device_width:
        raise ValueError(
            f"circuit has {circuit_width} qubits but the coupling map only {device_width}"
        )
    return cmap


def _basis_gates(basis_gates: Any) -> Any:
    if isinstance(basis_gates, arvak.BasisGates):
        return basis_gates
    if isinstance(basis_gates, str) or not all(isinstance(g, str) for g in basis_gates):
        raise ValueError("basis_gates must be a list of gate names")
    return arvak.BasisGates(list(basis_gates))


def _metrics(compiled: Any, time_ms: float) -> dict[str, Any]:
    parsed = parse_arvak_qasm(arvak.to_qasm(compiled))
    gates = [op for op in parsed.ops if op.name not in DIRECTIVES]
    counts: dict[str, int] = {}
    for op in parsed.ops:
        counts[op.name] = counts.get(op.name, 0) + 1
    return {
        "time_ms": time_ms,
        "gate_count": len(gates),
        "two_qubit_gate_count": sum(1 for op in gates if len(op.qubits) == 2),
        "depth": compiled.depth(),
        "num_qubits": parsed.num_qubits,
        "ops": counts,
        "arvak_version": arvak_version(),
    }


def arvak_version() -> str:
    """Installed arvak version (``arvak.__version__`` is not set by arvak 2.x)."""
    version = getattr(arvak, "__version__", None)
    if version:
        return str(version)
    try:
        return metadata.version("arvak")
    except metadata.PackageNotFoundError:
        return "unknown"


# ---------------------------------------------------------------------------
# Framework detection and conversion
# ---------------------------------------------------------------------------

def _to_arvak(circuit: Any) -> tuple[str, Any, Any]:
    """Convert any supported circuit to ``arvak.Circuit``.

    Returns ``(source_type, arvak_circuit, context)``; the context carries
    what the reverse conversion needs (original bits, measurement keys, ...).
    """
    if isinstance(circuit, arvak.Circuit):
        return "arvak", circuit, None

    if isinstance(circuit, str):
        return "qasm", _from_qasm_text(circuit), None

    framework = _framework(circuit)

    if framework == "qiskit":
        from arvak_lite import _qiskit

        return "qiskit", _qiskit.to_arvak(circuit), circuit

    if framework == "cirq":
        from arvak_lite import _cirq

        converted, cirq_context = _cirq.to_arvak(circuit)
        return "cirq", converted, cirq_context

    if framework == "pennylane":
        from arvak_lite import _pennylane

        converted, pl_context = _pennylane.to_arvak(circuit)
        return "pennylane", converted, pl_context

    if framework == "qrisp":
        from arvak_lite import _qrisp

        converted, original = _qrisp.to_arvak(circuit)
        return "qrisp", converted, original

    if framework == "pulser":
        raise NotImplementedError(
            "Pulser sequences are pulse-level programs; arvak-lite compiles gate "
            "circuits. Compile the gate circuit first, then build the Pulser "
            "sequence from it (arvak.get_integration('pulser'))."
        )

    raise TypeError(
        f"Unsupported circuit type: {type(circuit).__name__}. "
        "Supported: qiskit.QuantumCircuit, cirq.Circuit, pennylane QNode/tape, "
        "qrisp.QuantumCircuit/QuantumSession, arvak.Circuit, or QASM string."
    )


def _from_qasm_text(text: str) -> Any:
    from arvak_lite._qasm import inline_custom_gates, qasm2_to_arvak_qasm3

    if text.lstrip().startswith("OPENQASM 2") or "qelib1.inc" in text:
        return arvak.from_qasm(qasm2_to_arvak_qasm3(text))
    return arvak.from_qasm(inline_custom_gates(text))


def _from_arvak(compiled: Any, source_type: str, context: Any, on_device: bool) -> Any:
    """Convert compiled ``arvak.Circuit`` back to the original framework."""
    if source_type == "arvak":
        return compiled
    if source_type == "qasm":
        return arvak.to_qasm(compiled)

    parsed = parse_arvak_qasm(arvak.to_qasm(compiled))
    if source_type == "qiskit":
        from arvak_lite import _qiskit

        return _qiskit.from_arvak(parsed, context, on_device)
    if source_type == "cirq":
        from arvak_lite import _cirq

        return _cirq.from_arvak(parsed, context, on_device)
    if source_type == "pennylane":
        from arvak_lite import _pennylane

        return _pennylane.from_arvak(parsed, context, on_device)
    if source_type == "qrisp":
        from arvak_lite import _qrisp

        return _qrisp.from_arvak(parsed, context, on_device)
    raise ConversionError(f"unknown source type {source_type!r}")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

_FRAMEWORKS = ("qiskit", "cirq", "pennylane", "qrisp", "pulser")


def _framework(obj: Any) -> str | None:
    """Top-level package of ``obj``'s class or of one of its bases."""
    for cls in type(obj).__mro__:
        package = cls.__module__.split(".")[0].lower()
        if package == "cirq_google" or package.startswith("cirq_"):
            package = "cirq"
        if package in _FRAMEWORKS:
            return package
    return None


def _to_pyquil(compiled: Any) -> Any:
    """Kept for callers of arvak-lite 0.1; see :func:`arvak_lite._pyquil.to_pyquil`."""
    from arvak_lite._pyquil import to_pyquil

    return to_pyquil(compiled)
