# Changelog

All notable changes to arvak-lite are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, a minor
version bump may contain breaking changes.

## [0.2.0] - 2026-12-23

Companion release to arvak 3.0.0. arvak-lite now focuses on Qiskit; compiled
circuits are tested against Qiskit's simulators and return what the original
returned.

### Breaking

- **Requires arvak >= 3.0.0, < 4** (was `>= 2.1.3, < 4`). Stay on arvak-lite
  0.1.x for arvak 2.x.
- **Qiskit only**: Cirq, PennyLane, Qrisp, Pulser, pyQuil and qBraid support and
  their extras were removed. Such circuits raise `TypeError`. Use arvak
  directly for other frameworks. OpenQASM strings and `arvak.Circuit` still work.
- **Requires Python >= 3.11** (was `>= 3.10`).
- **Metrics**: `gate_count` excludes measure/reset/barrier/delay. New keys:
  `two_qubit_gate_count`, `depth`, `num_qubits`, `ops`.
- **Validation**: `optimization_level` must be 0-3 (arvak clamped silently);
  coupling maps are validated (an out-of-range edge used to abort the Python
  process) and a circuit wider than the device raises `ValueError`.

### Added

- **Dynamic circuits** (classical if/else feed-forward, arvak >= 3.0):
  `transpile` passes Qiskit `if_test`/`IfElseOp` (bit, register and simple
  `expr` conditions: `b`, `!b`, `b == v`, `b != v`, `reg == v`, `reg != v`,
  `bool(reg)` = `reg != 0`, `!reg` = `reg == 0`) through Arvak and back, with
  and without a coupling map and basis. Loops, `switch` and other expressions
  raise `ValueError`. The Qiskit stage plugins reject control flow with a
  `TranspilerError` naming `arvak_lite.transpile`.

### Fixed

- Qiskit plugin: Arvak no longer re-places qubits without telling Qiskit. With a
  coupling map, 0.1.2 could return wrong EstimatorV2 expectation values and, at
  optimization level 3, wrong sampled distributions.
- With a coupling map, two measurements into the same classical bit could be
  reordered while measurements were moved through routing SWAPs, so the bit
  ended with the wrong value (e.g. `measure q1 -> c0; measure q0 -> c0`).
  Writes to one bit now keep their order.
- Qiskit input: gates arvak's QASM parser lacks (`u1`, `cu3`, `cs`, `rzx`,
  `mcx`, `unitary`, custom gates, user gates that only share a standard name)
  are expanded through their Qiskit definitions. Registers, bits and global
  phase are kept.
- Qiskit plugin: the init stage unrolls gates on 3+ qubits, so
  `init_method="arvak"` works with any router on `ccx`/`cswap` circuits; all
  stages expand gates arvak cannot parse instead of failing.
- With a coupling map, terminal measurements stay terminal (moved through the
  routing SWAPs before basis translation).
- OpenQASM 2/3 string input: custom gate definitions are inlined; qelib1
  aliases and register broadcasts are translated.

## [0.1.3]

- Keep Qiskit's layout contract in the transpiler plugin stages.
