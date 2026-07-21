"""Optional Rust acceleration dispatch for Optuna numerical kernels.

The extension module ``optuna._optuna_rust`` is built with maturin from
``rust/optuna_rust``. If it is not installed, or ``OPTUNA_FORCE_PYTHON=1`` is
set, callers fall back to pure Python implementations.
"""

from __future__ import annotations

import os
from types import ModuleType
from typing import Any


def _force_python() -> bool:
    return os.environ.get("OPTUNA_FORCE_PYTHON", "").strip().lower() in {"1", "true", "yes"}


def _load_rust() -> ModuleType | None:
    if _force_python():
        return None
    try:
        from optuna import _optuna_rust as rust  # type: ignore[attr-defined]

        return rust
    except Exception:
        return None


_RUST = _load_rust()


def is_rust_available() -> bool:
    """Return True if the optional Rust extension is loaded and usable."""

    return _RUST is not None


def rust_module() -> ModuleType | None:
    """Return the loaded ``optuna._optuna_rust`` module, or None."""

    return _RUST


def reload_dispatch() -> bool:
    """Reload capability flags (useful in tests after env changes)."""

    global _RUST
    _RUST = _load_rust()
    return is_rust_available()


def backend_name() -> str:
    return "rust" if is_rust_available() else "python"


# Capability helpers used by individual call sites.
def has_is_pareto_front() -> bool:
    return is_rust_available() and hasattr(_RUST, "is_pareto_front")


def has_calculate_nondomination_rank() -> bool:
    return is_rust_available() and hasattr(_RUST, "calculate_nondomination_rank")


def has_fast_non_domination_rank() -> bool:
    return is_rust_available() and hasattr(_RUST, "fast_non_domination_rank")


def has_compute_hypervolume() -> bool:
    return is_rust_available() and hasattr(_RUST, "compute_hypervolume")


def has_cv_error_std() -> bool:
    return is_rust_available() and hasattr(_RUST, "cv_error_std")


def call_rust(name: str, *args: Any, **kwargs: Any) -> Any:
    if _RUST is None:
        raise RuntimeError("Rust extension is not available")
    return getattr(_RUST, name)(*args, **kwargs)
