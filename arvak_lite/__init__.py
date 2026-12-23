"""arvak-lite — Lightweight quantum circuit compiler for Qiskit.

One function, plus transpiler plugins for Qiskit. Powered by Arvak.

    from arvak_lite import transpile
    compiled = transpile(circuit)
"""

from __future__ import annotations

from arvak_lite.transpile import transpile

__version__ = "0.2.0"
__all__ = ["transpile"]
