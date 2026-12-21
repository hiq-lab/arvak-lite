# arvak-lite

[![Qiskit Ecosystem](https://img.shields.io/badge/Qiskit-Ecosystem-blueviolet)](https://qiskit.github.io/ecosystem/)

Lightweight quantum circuit compiler wrapping [Arvak](https://arvak.io).
Takes circuits from any major framework, compiles them, and returns the same type.

```python
from arvak_lite import transpile

compiled = transpile(circuit)
```

Also registers as a [Qiskit transpiler plugin](https://docs.quantum.ibm.com/guides/transpiler-plugins):

```python
from qiskit.compiler import transpile

compiled = transpile(circuit, optimization_method="arvak")
```

## Installation

```bash
pip install arvak-lite
```

With framework extras:

```bash
pip install arvak-lite[qiskit]      # Qiskit + transpiler plugin
pip install arvak-lite[cirq]        # Cirq
pip install arvak-lite[pennylane]   # PennyLane
pip install arvak-lite[qrisp]       # Qrisp
pip install arvak-lite[qbraid]      # qBraid multi-backend
pip install arvak-lite[all]         # Everything
```

## Usage

### Any framework

```python
from arvak_lite import transpile

compiled = transpile(circuit)  # Qiskit in → Qiskit out, Cirq in → Cirq out, etc.
```

### Qiskit transpiler plugin

Once installed, `arvak` is available as a named plugin in Qiskit's `transpile()`:

```python
from qiskit.compiler import transpile

# Use Arvak for optimization
compiled = transpile(circuit, optimization_method="arvak")

# Use Arvak for routing
compiled = transpile(circuit, coupling_map=coupling, routing_method="arvak")

# Or via pass manager
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
pm = generate_preset_pass_manager(optimization_level=3, optimization_method="arvak")
compiled = pm.run(circuit)
```

### With metrics

```python
compiled, metrics = transpile(circuit, return_metrics=True)
print(f"{metrics['time_ms']:.2f}ms, {metrics['gate_count']} gates")
```

## Parameters

```python
transpile(
    circuit,                          # Any supported circuit type
    optimization_level=3,             # 0=parse, 1=basic, 2=standard, 3=aggressive
    coupling_map=[[0,1], [1,2]],      # Device connectivity (None = all-to-all)
    basis_gates=["cx", "rz", "sx"],   # Target gate set
    return_metrics=True,              # Return (circuit, metrics) tuple
)
```

## Supported frameworks

| Framework | Input | Output |
|---|---|---|
| Qiskit | `QuantumCircuit` | `QuantumCircuit` on the same qubits, clbits and registers |
| Cirq | `cirq.Circuit` | `cirq.Circuit` on the same qubit objects and measurement keys |
| PennyLane | `QuantumScript`/tape, QNode | same type; the original measurements (`expval`, `probs`, `sample`, ...) and shots are kept |
| Qrisp | `QuantumCircuit` / `QuantumSession` | `QuantumCircuit` on the same qubits and clbits |
| OpenQASM | `str` (3.0, or 2.0 with `qelib1.inc`; custom `gate` definitions are inlined) | OpenQASM 3.0 `str` |
| Arvak | `arvak.Circuit` | `arvak.Circuit` |
| Pulser | — | raises `NotImplementedError` (pulse-level sequences are not gate circuits) |

Compiled circuits are equivalent to the input up to a global phase. Gates Arvak
does not have natively (`u1`, `cu3`, `rzx`, `mcx`, `unitary`, custom gates, ...)
are expanded through the framework's own definitions first. Unbound
parameters raise `ValueError`.

Dynamic circuits (classical feed-forward, arvak >= 3.0) pass through: Qiskit
`if_test` with a bit, register or simple `expr` condition, Cirq
`with_classical_controls` (`KeyCondition`, or `SympyCondition` comparing one
key with an integer), and PennyLane mid-circuit measurements with `qml.cond`
(up to 4 measurements per condition). Loops, `switch`, other expressions and
`postselect` raise `ValueError`.

### Compiling for a device (`coupling_map`)

With a coupling map the result lives on the device's *physical* qubits
`0..N-1` (`q[i]` in Qiskit, `cirq.LineQubit(i)`, PennyLane wire `i`):

- every two-qubit gate sits on a coupling-map edge;
- measurements keep their classical bits (Qiskit/Qrisp/QASM), Cirq measurement
  keys are kept, and PennyLane measurement processes are moved to the physical
  wire each logical wire ends on;
- terminal measurements stay terminal: they are moved through the routing
  SWAPs that follow them before basis translation, so backends that only allow
  final measurements accept the result.
- PennyLane measurements without wires (`qml.probs()`, `qml.counts()`,
  `qml.sample()`) keep meaning "the original wires": they are pinned to the
  physical wires of the original logical wires, in PennyLane's order for the
  original device. `qml.state()` without wires cannot be kept on a wider
  device and raises `ValueError`;
- a compiled QNode keeps the original's shots, interface, differentiation
  method and execution/gradient options. The original device is reused when it
  already has wires `0..N-1` (or no fixed wires); otherwise a device of the
  same name with `N` wires is created, so other device options (seed, noise)
  are only kept if you create the device with the full device width.

`transpile` does not report the initial/final layout for Qiskit outputs. If you
need `circuit.layout` (EstimatorV2: `observable.apply_layout(isa.layout)`), use
the Qiskit plugin stages (`routing_method="arvak"`), which follow Qiskit's
layout contract.

### Metrics

`return_metrics=True` returns `(circuit, metrics)` with `time_ms`,
`gate_count` (gates, without measure/reset/barrier/delay),
`two_qubit_gate_count`, `depth`, `num_qubits`, `ops` (counts per operation)
and `arvak_version`.

## Compatibility

arvak-lite 0.2 requires **arvak >= 3.0.0, < 4** (it relies on 3.0's parser and
compiler behaviour: `gphase`, exact identity resynthesis, `measure_all`
routing, validated coupling maps). Use arvak-lite 0.1.x with arvak 2.x.
See [CHANGELOG.md](CHANGELOG.md) for the behaviour changes in 0.2.0.

arvak-lite uses only Arvak's core API (`from_qasm`, `to_qasm`, `compile`,
`CouplingMap.from_edge_list`, `BasisGates`); `tests/test_arvak_contract.py`
pins that surface. Tested with Qiskit 2.6, Cirq 1.8, PennyLane 0.45,
Qrisp 0.9.9, qBraid 0.13 and Pulser 1.10.

## How it works

arvak-lite is a thin Python wrapper. The actual compilation happens in
[Arvak](https://github.com/hiq-lab/arvak), a Rust-native compiler exposed via
PyO3. The full compiler fits in a ~600 KB wheel — no LLVM, no JVM, no heavy
runtime. The speed comes from Rust, not from skipping optimization passes.

1. Detect the input framework from the circuit's type
2. Convert to `arvak.Circuit` (index-preserving, via OpenQASM)
3. Compile in Rust (layout, routing, basis translation, optimization)
4. Rebuild the original framework type on the caller's own qubits and bits

## Development

```bash
pip install -e ".[dev,test,qiskit,cirq,pennylane,qrisp]"
pytest tests -n auto
```

Every framework is tested against its own simulator: unitaries are compared up
to global phase, measured circuits by exact outcome distributions.

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE).
