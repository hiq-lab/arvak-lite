# Changelog

All notable changes to arvak-lite are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor
version bump may contain breaking changes.

## [0.2.0] - 2026-12-21

Companion release to arvak 3.0.0. Every framework is now tested against its own
simulator (1,295 new tests); compiled circuits return what the original
returned.

### Breaking

- **Requires arvak >= 3.0.0, < 4** (was `>= 2.1.3, < 4`). Stay on arvak-lite
  0.1.x for arvak 2.x.
- **PennyLane**: a tape in gives a tape out, and a QNode in gives a QNode out,
  with the original measurement processes, shots and wire labels. Before, every
  input came back as a QNode returning `expval(PauliZ)` of all wires.
  Mid-circuit measurements raise `ValueError`.
- **PennyLane on a device**: measurements without wires (`qml.probs()`,
  `qml.counts()`, `qml.sample()`) are pinned to the physical wires of the
  original logical wires, so their shape stays `2**n_logical`.
  `qml.state()` without wires raises `ValueError` when compiling onto a device.
- **Cirq**: output uses the caller's own qubit objects (`GridQubit`,
  `NamedQubit`, `LineQubit`) and measurement keys, including multi-qubit keys
  and invert masks. Before, qubits came back as `q_0, q_1, ...` and keys were
  lost. Classically controlled operations and unresolved sympy parameters raise.
- **Pulser**: a `Sequence` input raises `NotImplementedError`. It used to
  compile to an empty circuit without warning.
- **Metrics**: `gate_count` excludes measure/reset/barrier/delay. New keys:
  `two_qubit_gate_count`, `depth`, `num_qubits`, `ops`.
- **Validation**: `optimization_level` must be 0-3 (arvak clamped silently);
  coupling maps are validated (an out-of-range edge used to abort the Python
  process) and a circuit wider than the device raises `ValueError`.

### Fixed

- PennyLane: a compiled QNode keeps the original's shots (QNode- or
  device-level), interface, differentiation method and execution/gradient
  options; a device without fixed wires, or one that already has the device's
  wires, is reused as is.
- Qiskit input: gates arvak's QASM parser lacks (`u1`, `cu3`, `cs`, `rzx`,
  `mcx`, `unitary`, custom gates, user gates that only share a standard name)
  are expanded through their Qiskit definitions. Registers, bits and global
  phase are kept.
- Qiskit plugin: the init stage unrolls gates on 3+ qubits, so
  `init_method="arvak"` works with any router on `ccx`/`cswap` circuits; all
  stages expand gates arvak cannot parse instead of failing.
- With a coupling map, terminal measurements stay terminal (moved through the
  routing SWAPs before basis translation).
- Qrisp: composite gates and `gphase_<id>` variants parse; output is rebuilt on
  the original qubits and clbits.
- pyQuil export keeps parametric gates and explicit measurements.
- OpenQASM 2/3 string input: custom gate definitions are inlined; qelib1
  aliases and register broadcasts are translated.

### Tests

- Framework-oracle suites for transpile, the Qiskit plugin stages (including
  directed coupling maps) and the arvak API contract; exact-gate oracles now
  use `atol=1e-8`.
- CI installs the qiskit/cirq/pennylane/qrisp extras so the framework suites
  actually run.

## [0.1.3]

- Keep Qiskit's layout contract in the transpiler plugin stages.
