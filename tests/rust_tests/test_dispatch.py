from __future__ import annotations

from optuna import _rust_dispatch


def test_backend_name_is_python_or_rust() -> None:
    assert _rust_dispatch.backend_name() in {"python", "rust"}


def test_force_python_env(monkeypatch) -> None:
    monkeypatch.setenv("OPTUNA_FORCE_PYTHON", "1")
    assert _rust_dispatch.reload_dispatch() is False
    assert _rust_dispatch.backend_name() == "python"
    monkeypatch.delenv("OPTUNA_FORCE_PYTHON", raising=False)
    _rust_dispatch.reload_dispatch()
