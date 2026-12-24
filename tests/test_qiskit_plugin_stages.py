"""Qiskit transpiler plugin stages on real device topologies.

``qiskit.transpile(..., routing_method="arvak")`` etc. must give circuits that
(1) only use coupling-map edges and the target basis, and (2) implement the
input once Qiskit's reported layout is taken into account
(``Operator.from_circuit`` applies ``circuit.layout``). Large devices are
checked through exact measured distributions instead of full unitaries.
"""

from __future__ import annotations

import random

import pytest

pytest.importorskip("qiskit")

from conftest import (
    ATOL,
    TOPOLOGIES,
    assert_distributions_close,
    equal_up_to_global_phase,
    on_edges,
)
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import C3SXGate
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import CouplingMap
from test_transpile_qiskit import _deferred_distribution, _random_circuit

BASIS = ["cz", "rz", "sx", "x", "measure", "reset"]
STAGES = {
    "routing": {"routing_method": "arvak"},
    "init": {"init_method": "arvak"},
    "optimization": {"optimization_method": "arvak"},
    "all": {"init_method": "arvak", "routing_method": "arvak", "optimization_method": "arvak"},
}


def _coupling(name: str) -> CouplingMap:
    return CouplingMap([list(e) for e in TOPOLOGIES[name]] + [list(e)[::-1] for e in TOPOLOGIES[name]])


def _layout_equiv(out: QuantumCircuit, qc: QuantumCircuit) -> bool:
    """``out`` implements ``qc`` on its virtual qubits, ancillas starting and ending in |0>."""
    dim = 2**qc.num_qubits
    full = Operator.from_circuit(out).data
    return equal_up_to_global_phase(full[:dim, :dim], Operator(qc).data)


def _check_target(out: QuantumCircuit, topology: str) -> None:
    pairs = [[out.find_bit(q).index for q in inst.qubits]
             for inst in out.data if inst.operation.num_qubits == 2
             and inst.operation.name != "barrier"]
    assert on_edges(pairs, TOPOLOGIES[topology])
    assert set(out.count_ops()) <= set(BASIS) | {"barrier"}, out.count_ops()


@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize("stage", sorted(STAGES))
@pytest.mark.parametrize("topology", ["linear5", "grid2x3"])
def test_unitary_equivalence_with_layout(topology, stage, level):
    for seed in range(3):
        qc = _random_circuit(500 + seed, n=4, depth=20)
        out = transpile(qc, coupling_map=_coupling(topology), basis_gates=BASIS,
                        optimization_level=level, seed_transpiler=seed, **STAGES[stage])
        _check_target(out, topology)
        assert _layout_equiv(out, qc), f"seed={seed}"


@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize("stage", ["routing", "all"])
@pytest.mark.parametrize("topology", ["garnet20", "heavyhex27"])
def test_measured_distribution_on_large_devices(topology, stage, level):
    for seed in range(2):
        qc = _random_circuit(600 + seed, n=5, depth=18, measure=True)
        out = transpile(qc, coupling_map=_coupling(topology), basis_gates=BASIS,
                        optimization_level=level, seed_transpiler=seed, **STAGES[stage])
        _check_target(out, topology)
        assert_distributions_close(_deferred_distribution(out), _deferred_distribution(qc), ATOL)


@pytest.mark.parametrize("level", [1, 3])
def test_estimator_contract_on_heavy_hex(level):
    """EstimatorV2 users rely on observable.apply_layout(isa.layout)."""
    from qiskit.quantum_info import SparsePauliOp

    qc = _random_circuit(700, n=4, depth=16)
    obs = SparsePauliOp.from_list([("ZIIZ", 1.0), ("IXYI", 0.5), ("ZZZZ", 0.25)])
    ideal = Statevector(qc).expectation_value(obs).real
    out = transpile(qc, coupling_map=_coupling("linear5"), basis_gates=BASIS,
                    optimization_level=level, routing_method="arvak", seed_transpiler=1)
    value = Statevector(out).expectation_value(obs.apply_layout(out.layout)).real
    assert value == pytest.approx(ideal, abs=ATOL)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_routing_keeps_wide_barriers_and_ops_behind_them(level):
    """Regression for issue #59: wide barriers and 1q ops behind them survive routing."""
    qc = QuantumCircuit(4, 4)
    qc.h(0)
    qc.cx(0, 3)
    qc.barrier([0, 1, 2, 3])
    qc.x(1)
    qc.h(2)
    qc.barrier([1, 2, 3])
    qc.cx(3, 1)
    qc.s(0)
    qc.measure(range(4), range(4))
    out = transpile(qc, coupling_map=_coupling("linear5"), basis_gates=BASIS,
                    optimization_level=level, routing_method="arvak", seed_transpiler=3)
    _check_target(out, "linear5")
    assert out.count_ops().get("barrier", 0) >= 2
    assert out.count_ops()["measure"] == 4
    assert_distributions_close(_deferred_distribution(out), _deferred_distribution(qc), ATOL)


@pytest.mark.parametrize("stage", ["init", "all"])
def test_init_stage_handles_gates_arvak_does_not_parse(stage):
    rng = random.Random(4)
    qc = QuantumCircuit(4)
    for q in range(4):
        qc.ry(rng.uniform(0.2, 3), q)
    qc.rzx(0.4, 0, 1)
    qc.dcx(1, 2)
    qc.cs(2, 3)
    qc.append(C3SXGate(), [0, 1, 2, 3])
    qc.cu(0.1, 0.2, 0.3, 0.4, 3, 0)
    out = transpile(qc, coupling_map=_coupling("grid2x3"), basis_gates=BASIS,
                    optimization_level=2, seed_transpiler=0, **STAGES[stage])
    _check_target(out, "grid2x3")
    assert _layout_equiv(out, qc)


def test_no_coupling_map_all_stages():
    qc = _random_circuit(800, n=3, depth=20)
    out = transpile(qc, basis_gates=BASIS, **STAGES["all"])
    assert set(out.count_ops()) <= set(BASIS)
    assert _layout_equiv(out, qc)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize("stage", sorted(STAGES))
@pytest.mark.parametrize("basis", [["cx", "rz", "sx", "x"], ["ecr", "rz", "sx", "x"]],
                         ids=["cx", "ecr"])
def test_directed_coupling_map_is_respected(basis, stage, level):
    """On a directed device every 2q gate must follow an allowed direction.

    Arvak's router accepts either direction of an edge; Qiskit's preset
    pass manager fixes directions after the plugin stages (GateDirection).
    """
    directed = CouplingMap([list(e) for e in TOPOLOGIES["linear5"]])  # 0->1->2->3->4 only
    allowed = {tuple(e) for e in directed.get_edges()}
    for seed in range(2):
        qc = _random_circuit(800 + seed, n=4, depth=16)
        out = transpile(qc, coupling_map=directed, basis_gates=basis,
                        optimization_level=level, seed_transpiler=seed, **STAGES[stage])
        for inst in out.data:
            if inst.operation.num_qubits == 2 and inst.operation.name != "barrier":
                pair = tuple(out.find_bit(q).index for q in inst.qubits)
                assert pair in allowed, (inst.operation.name, pair)
        assert set(out.count_ops()) <= set(basis) | {"barrier"}, out.count_ops()
        assert _layout_equiv(out, qc), f"seed={seed}"
