"""arvak_lite.transpile on PennyLane tapes and QNodes, checked with default.qubit."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

qml = pytest.importorskip("pennylane")

from conftest import LEVELS, TOPOLOGIES, equal_up_to_global_phase, on_edges

from arvak_lite import transpile


def _ops_catalogue(rng: random.Random):
    a = lambda: rng.uniform(-math.pi, math.pi)
    return {
        "Hadamard": lambda: [qml.Hadamard(0)],
        "PauliX": lambda: [qml.PauliX(1)],
        "PauliY": lambda: [qml.PauliY(0)],
        "PauliZ": lambda: [qml.PauliZ(0)],
        "S": lambda: [qml.S(0)],
        "Sdg": lambda: [qml.adjoint(qml.S(0))],
        "T": lambda: [qml.T(0)],
        "SX": lambda: [qml.SX(0)],
        "RX": lambda: [qml.RX(a(), 0)],
        "RY": lambda: [qml.RY(a(), 0)],
        "RZ": lambda: [qml.RZ(a(), 0)],
        "PhaseShift": lambda: [qml.PhaseShift(a(), 1)],
        "U1": lambda: [qml.U1(a(), 0)],
        "U2": lambda: [qml.U2(a(), a(), 0)],
        "U3": lambda: [qml.U3(a(), a(), a(), 0)],
        "Rot": lambda: [qml.Rot(a(), a(), a(), 0)],
        "CNOT": lambda: [qml.CNOT([0, 1])],
        "CNOT_rev": lambda: [qml.CNOT([2, 0])],
        "CZ": lambda: [qml.CZ([0, 1])],
        "CY": lambda: [qml.CY([1, 0])],
        "CH": lambda: [qml.CH([0, 2])],
        "SWAP": lambda: [qml.SWAP([0, 2])],
        "ISWAP": lambda: [qml.ISWAP([0, 1])],
        "ECR": lambda: [qml.ECR([1, 0])],
        "CRX": lambda: [qml.CRX(a(), [0, 1])],
        "CRY": lambda: [qml.CRY(a(), [1, 0])],
        "CRZ": lambda: [qml.CRZ(a(), [0, 2])],
        "CRot": lambda: [qml.CRot(a(), a(), a(), [0, 1])],
        "ControlledPhaseShift": lambda: [qml.ControlledPhaseShift(a(), [0, 1])],
        "IsingXX": lambda: [qml.IsingXX(a(), [0, 1])],
        "IsingYY": lambda: [qml.IsingYY(a(), [0, 1])],
        "IsingZZ": lambda: [qml.IsingZZ(a(), [0, 1])],
        "IsingXY": lambda: [qml.IsingXY(a(), [0, 1])],
        "Toffoli": lambda: [qml.Toffoli([0, 1, 2])],
        "CSWAP": lambda: [qml.CSWAP([0, 1, 2])],
        "CCZ": lambda: [qml.CCZ([2, 1, 0])],
        "MultiControlledX": lambda: [qml.MultiControlledX(wires=[0, 1, 2, 3])],
        "MultiRZ": lambda: [qml.MultiRZ(a(), [0, 1, 2])],
        "QubitUnitary": lambda: [qml.QubitUnitary(qml.matrix(qml.CRot(0.1, 0.2, 0.3, [0, 1])), [1, 0])],
        "QFT": lambda: [qml.QFT([0, 1, 2])],
    }


NAMES = sorted(_ops_catalogue(random.Random(0)))


def _tape(ops, measurements=None):
    wires = sorted({w for op in ops for w in op.wires})
    rng = random.Random(len(wires))
    prep = [qml.RY(rng.uniform(0.2, 3.0), w) for w in wires]
    return qml.tape.QuantumScript(prep + ops, measurements or [qml.state()])


def _matrix(tape, wires):
    return qml.matrix(qml.tape.QuantumScript(tape.operations, []), wire_order=wires)


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("name", NAMES)
def test_gates(name, level):
    tape = _tape(_ops_catalogue(random.Random(1))[name]())
    out = transpile(tape, optimization_level=level)
    assert isinstance(out, qml.tape.QuantumScript)
    assert list(out.measurements) == list(tape.measurements)
    wires = list(tape.wires)
    assert equal_up_to_global_phase(_matrix(out, wires), _matrix(tape, wires)), name


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("seed", range(8))
def test_random_tapes_all_measurement_types(seed, level):
    rng = random.Random(seed)
    names = rng.sample(NAMES, 6)
    catalogue = _ops_catalogue(rng)
    ops = [op for n in names for op in catalogue[n]()]
    measurements = [qml.probs(wires=[0, 1]), qml.expval(qml.PauliZ(0) @ qml.PauliX(1)),
                    qml.var(qml.PauliY(0))]
    tape = _tape(ops, measurements)
    out = transpile(tape, optimization_level=level)
    dev = qml.device("default.qubit")
    want = qml.execute([tape], dev)[0]
    got = qml.execute([out], dev)[0]
    for w, g in zip(want, got):
        np.testing.assert_allclose(g, w, atol=1e-6)


def test_qnode_keeps_return_values_and_device():
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.RY(0.3, 2)
        qml.CRZ(0.7, [2, 0])
        return qml.probs(wires=[0, 1, 2])

    for level in LEVELS:
        out = transpile(circuit, optimization_level=level)
        assert isinstance(out, qml.QNode)
        assert out.device is dev
        np.testing.assert_allclose(out(), circuit(), atol=1e-6)


def test_qnode_multiple_returns():
    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev)
    def circuit():
        qml.RX(0.4, 0)
        qml.CNOT([0, 1])
        return qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1) @ qml.PauliZ(0))

    out = transpile(circuit)
    for w, g in zip(circuit(), out()):
        assert g == pytest.approx(w, abs=1e-6)


def test_string_wire_labels_are_kept():
    dev = qml.device("default.qubit", wires=["a", "b", "c"])

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard("a")
        qml.CNOT(["a", "c"])
        qml.RY(0.3, "b")
        return qml.probs(wires=["c", "a"])

    out = transpile(circuit)
    np.testing.assert_allclose(out(), circuit(), atol=1e-6)


def test_state_is_equal_up_to_global_phase():
    tape = _tape([qml.Hadamard(0), qml.CNOT([0, 1]), qml.T(1), qml.ISWAP([1, 2])])
    out = transpile(tape)
    dev = qml.device("default.qubit")
    want, got = qml.execute([tape], dev)[0], qml.execute([out], dev)[0]
    assert equal_up_to_global_phase(np.asarray(got), np.asarray(want))


def test_shots_are_kept():
    tape = qml.tape.QuantumScript([qml.PauliX(0), qml.CNOT([0, 1])],
                                  [qml.counts(wires=[0, 1])], shots=50)
    out = transpile(tape)
    assert out.shots == tape.shots
    counts = qml.execute([out], qml.device("default.qubit"))[0]
    assert dict(counts) == {"11": 50}


def _device_probs(tape, n_wires):
    return np.asarray(qml.execute([tape], qml.device("default.qubit"))[0])


@pytest.mark.parametrize("basis", [None, ("cz", "rz", "sx", "x"), ("prx", "cz")],
                         ids=lambda b: "+".join(b) if b else "nobasis")
@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("topology", sorted(TOPOLOGIES))
def test_coupling_map_moves_measurements_with_the_wires(topology, level, basis):
    edges = TOPOLOGIES[topology]
    rng = random.Random(level)
    catalogue = _ops_catalogue(rng)
    ops = [op for n in ("CNOT_rev", "CH", "SWAP", "IsingZZ", "Toffoli", "CRZ") for op in catalogue[n]()]
    ops += [qml.CNOT([3, 0]), qml.RX(0.3, 3), qml.CZ([1, 3])]
    measurements = [qml.probs(wires=[0, 1, 2, 3]), qml.expval(qml.PauliZ(0) @ qml.PauliY(3))]
    tape = _tape(ops, measurements)
    out = transpile(tape, coupling_map=edges, optimization_level=level,
                    basis_gates=list(basis) if basis else None)
    pairs = [list(op.wires) for op in out.operations if len(op.wires) == 2]
    assert on_edges(pairs, edges)
    want = qml.execute([tape], qml.device("default.qubit"))[0]
    got = qml.execute([out], qml.device("default.qubit"))[0]
    for w, g in zip(want, got):
        np.testing.assert_allclose(g, w, atol=1e-6)


def test_qnode_on_device_gets_a_device_wide_qnode():
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(0)
        qml.CNOT([0, 2])
        qml.CNOT([2, 1])
        return qml.probs(wires=[0, 1, 2])

    out = transpile(circuit, coupling_map=TOPOLOGIES["linear5"])
    np.testing.assert_allclose(out(), circuit(), atol=1e-6)


def test_mid_circuit_measurement_rejected():
    # Mid-circuit measurements and qml.cond pass through since arvak 3.0
    # (oracle tests: test_transpile_dynamic.py) ...
    def body():
        qml.Hadamard(0)
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(1)
        return qml.probs(wires=[1])

    dev = qml.device("default.qubit", wires=2)
    original = qml.QNode(body, dev, mcm_method="tree-traversal")
    np.testing.assert_allclose(transpile(original)(), original(), atol=1e-9)

    # ... postselection is still rejected loudly.
    def post():
        qml.Hadamard(0)
        m = qml.measure(0, postselect=1)
        qml.cond(m, qml.PauliX)(1)
        return qml.probs(wires=[1])

    with pytest.raises(ValueError, match="postselect"):
        transpile(qml.QNode(post, dev))


# ---------------------------------------------------------------------------
# On-device compiles: wire-less measurements and QNode settings
# ---------------------------------------------------------------------------

def _bell_like_ops():
    return [qml.Hadamard(0), qml.CNOT([0, 2]), qml.RY(0.7, 1), qml.CNOT([2, 1])]


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("topology", ["linear5", "garnet20"])
def test_wireless_probs_on_device_keep_logical_shape(topology, level):
    tape = qml.tape.QuantumScript(_bell_like_ops(), [qml.probs()])
    out = transpile(tape, coupling_map=TOPOLOGIES[topology], optimization_level=level)
    want = np.asarray(qml.execute([tape], qml.device("default.qubit"))[0])
    got = np.asarray(qml.execute([out], qml.device("default.qubit"))[0])
    assert got.shape == want.shape == (8,)
    np.testing.assert_allclose(got, want, atol=1e-6)


@pytest.mark.parametrize("measure", ["counts", "sample"])
def test_wireless_counts_and_samples_on_device(measure):
    ops = [qml.PauliX(0), qml.CNOT([0, 2]), qml.PauliX(1)]  # deterministic |111>... wire 1 too
    mp = qml.counts() if measure == "counts" else qml.sample()
    tape = qml.tape.QuantumScript(ops, [mp], shots=40)
    out = transpile(tape, coupling_map=TOPOLOGIES["garnet20"], optimization_level=1)
    want = qml.execute([tape], qml.device("default.qubit"))[0]
    got = qml.execute([out], qml.device("default.qubit"))[0]
    if measure == "counts":
        assert dict(got) == dict(want) == {"111": 40}
    else:
        assert np.asarray(got).shape == np.asarray(want).shape == (40, 3)
        np.testing.assert_array_equal(got, want)


def test_wireless_probs_qnode_on_device():
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev)
    def circuit():
        for op in _bell_like_ops():
            qml.apply(op)
        return qml.probs()

    out = transpile(circuit, coupling_map=TOPOLOGIES["linear5"])
    got, want = np.asarray(out()), np.asarray(circuit())
    assert got.shape == want.shape == (8,)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_wireless_state_on_device_is_rejected():
    tape = qml.tape.QuantumScript(_bell_like_ops(), [qml.state()])
    with pytest.raises(ValueError, match="StateMP"):
        transpile(tape, coupling_map=TOPOLOGIES["linear5"])


def test_shot_based_qnode_on_device_keeps_qnode_shots():
    dev = qml.device("default.qubit", wires=3)

    @qml.qnode(dev, shots=30)
    def circuit():
        qml.PauliX(0)
        qml.CNOT([0, 2])
        return qml.counts(wires=[0, 1, 2])

    out = transpile(circuit, coupling_map=TOPOLOGIES["garnet20"])
    assert out.shots == circuit.shots
    assert dict(out()) == dict(circuit()) == {"101": 30}


def test_shot_based_qnode_on_device_keeps_device_shots():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # device-level shots are deprecated in PennyLane
        dev = qml.device("default.qubit", wires=3, shots=25)

    @qml.qnode(dev)
    def circuit():
        qml.PauliX(1)
        return qml.sample(wires=[0, 1, 2])

    out = transpile(circuit, coupling_map=TOPOLOGIES["linear5"])
    got = np.asarray(out())
    assert got.shape == (25, 3)
    np.testing.assert_array_equal(got, np.asarray(circuit()))


def test_qnode_on_device_keeps_diff_method_and_gradient_kwargs():
    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev, diff_method="parameter-shift", gradient_kwargs={"shifts": [(0.3,)]})
    def circuit():
        qml.RX(0.4, 0)
        qml.CNOT([0, 1])
        return qml.expval(qml.PauliZ(1))

    out = transpile(circuit, coupling_map=TOPOLOGIES["linear5"])
    assert out.diff_method == "parameter-shift"
    assert out.gradient_kwargs == circuit.gradient_kwargs
    assert out() == pytest.approx(circuit(), abs=1e-6)


def test_device_without_fixed_wires_is_reused_on_device():
    dev = qml.device("default.qubit", seed=11)

    @qml.qnode(dev, shots=20)
    def circuit():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        return qml.sample(wires=[0, 1])

    out = transpile(circuit, coupling_map=TOPOLOGIES["linear5"])
    assert out.device is dev
    samples = np.asarray(out())
    assert samples.shape == (20, 2)
    assert all(a == b for a, b in samples)


@pytest.mark.parametrize("on_device", [False, True])
def test_wireless_probs_cover_idle_device_wires(on_device):
    dev = qml.device("default.qubit", wires=[2, 0, 1])  # wire 1 stays idle

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(0)
        qml.CRY(0.9, [0, 2])
        return qml.probs()

    kwargs = {"coupling_map": TOPOLOGIES["grid2x3"]} if on_device else {}
    out = transpile(circuit, **kwargs)
    got, want = np.asarray(out()), np.asarray(circuit())
    assert got.shape == want.shape == (8,)
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_wireless_probs_with_string_labels_on_device():
    ops = [qml.Hadamard("b"), qml.CNOT(["b", "a"]), qml.RX(0.4, "c")]
    tape = qml.tape.QuantumScript(ops, [qml.probs()])
    out = transpile(tape, coupling_map=TOPOLOGIES["linear5"], optimization_level=2)
    want = np.asarray(qml.execute([tape], qml.device("default.qubit"))[0])
    got = np.asarray(qml.execute([out], qml.device("default.qubit"))[0])
    np.testing.assert_allclose(got, want, atol=1e-6)
