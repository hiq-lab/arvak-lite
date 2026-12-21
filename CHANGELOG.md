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
  Mid-circuit measurements and `qml.cond` pass through (see Added);
  `postselect` raises `ValueError`.
- **PennyLane on a device**: measurements without wires (`qml.probs()`,
  `qml.counts()`, `qml.sample()`) are pinned to the physical wires of the
  original logical wires, so their shape stays `2**n_logical`.
  `qml.state()` without wires raises `ValueError` when compiling onto a device.
- **Cirq**: output uses the caller's own qubit objects (`GridQubit`,
  `NamedQubit`, `LineQubit`) and measurement keys, including multi-qubit keys
  and invert masks. Before, qubits came back as `q_0, q_1, ...` and keys were
  lost. Unresolved sympy parameters raise.
- **Pulser**: a `Sequence` input raises `NotImplementedError`. It used to
  compile to an empty circuit without warning.
- **Metrics**: `gate_count` excludes measure/reset/barrier/delay. New keys:
  `two_qubit_gate_count`, `depth`, `num_qubits`, `ops`.
- **Validation**: `optimization_level` must be 0-3 (arvak clamped silently);
  coupling maps are validated (an out-of-range edge used to abort the Python
  process) and a circuit wider than the device raises `ValueError`.

### Added

- **Dynamic circuits** (classical if/else feed-forward, arvak >= 3.0):
  `transpile` passes Qiskit `if_test`/`IfElseOp` (bit, register and simple
  `expr` conditions: `b`, `!b`, `b == v`, `b != v`, `reg == v`, `reg != v`,
  `bool(reg)` = `reg != 0`, `!reg` = `reg == 0`),
  Cirq `with_classical_controls` (`KeyCondition`, `SympyCondition` of the form
  `key == int` / `key != int`, several conditions as a conjunction) and
  PennyLane mid-circuit measurements (`reset=True` included) with `qml.cond`
  (conditions over up to 4 measurements, else branches) through Arvak and
  back, with and without a coupling map and basis. Loops, `switch`,
  `BitMaskKeyCondition`, other expressions and `postselect` raise
  `ValueError`. The Qiskit stage plugins reject control flow with a
  `TranspilerError` naming `arvak_lite.transpile`.

### Fixed

- With a coupling map, two measurements into the same classical bit could be
  reordered while measurements were moved through routing SWAPs, so the bit
  ended with the wrong value (e.g. `measure q1 -> c0; measure q0 -> c0`).
  Writes to one bit now keep their order.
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
