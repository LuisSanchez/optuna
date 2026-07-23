from __future__ import annotations

import pytest

from optuna import _rust_dispatch


def test_backend_name_is_python_or_rust() -> None:
    assert _rust_dispatch.backend_name() in ("python", "rust")


def test_force_python_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTUNA_FORCE_PYTHON", "1")
    assert _rust_dispatch.reload_dispatch() is False
    assert _rust_dispatch.backend_name() == "python"
    assert _rust_dispatch.is_rust_available() is False
    assert _rust_dispatch.rust_module() is None
    assert _rust_dispatch.has_is_pareto_front() is False
    assert _rust_dispatch.has_calculate_nondomination_rank() is False
    assert _rust_dispatch.has_fast_non_domination_rank() is False
    assert _rust_dispatch.has_compute_hypervolume() is False
    assert _rust_dispatch.has_cv_error_std() is False

    monkeypatch.delenv("OPTUNA_FORCE_PYTHON", raising=False)
    available = _rust_dispatch.reload_dispatch()
    assert isinstance(available, bool)
    assert _rust_dispatch.backend_name() in ("python", "rust")


def test_call_rust_raises_when_forced_python(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTUNA_FORCE_PYTHON", "1")
    _rust_dispatch.reload_dispatch()
    with pytest.raises(RuntimeError, match="Rust extension is not available"):
        _rust_dispatch.call_rust("is_pareto_front")
    monkeypatch.delenv("OPTUNA_FORCE_PYTHON", raising=False)
    _rust_dispatch.reload_dispatch()


def test_capability_flags_consistent() -> None:
    if _rust_dispatch.is_rust_available():
        assert _rust_dispatch.rust_module() is not None
        # Full extension ships all kernels together.
        assert _rust_dispatch.has_is_pareto_front()
        assert _rust_dispatch.has_calculate_nondomination_rank()
        assert _rust_dispatch.has_fast_non_domination_rank()
        assert _rust_dispatch.has_compute_hypervolume()
        assert _rust_dispatch.has_cv_error_std()
    else:
        assert _rust_dispatch.rust_module() is None


def test_call_rust_success_path() -> None:
    if not _rust_dispatch.is_rust_available():
        pytest.skip("Rust extension not built")
    import numpy as np

    loss = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    out = _rust_dispatch.call_rust("is_pareto_front", loss, False)
    assert len(out) == 2
    assert _rust_dispatch.backend_name() == "rust"
