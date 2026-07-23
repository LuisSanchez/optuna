"""Logical equivalence between optional Rust kernels and pure-Python references."""

from __future__ import annotations

import os
from typing import Any
from typing import Callable

import numpy as np
import pytest

from optuna import _rust_dispatch
from optuna.study import _multi_objective as mo


@pytest.fixture
def python_backend(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPTUNA_FORCE_PYTHON", "1")
    _rust_dispatch.reload_dispatch()
    yield
    monkeypatch.delenv("OPTUNA_FORCE_PYTHON", raising=False)
    _rust_dispatch.reload_dispatch()


def _with_python(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    old = os.environ.get("OPTUNA_FORCE_PYTHON")
    os.environ["OPTUNA_FORCE_PYTHON"] = "1"
    _rust_dispatch.reload_dispatch()
    try:
        return fn(*args, **kwargs)
    finally:
        if old is None:
            os.environ.pop("OPTUNA_FORCE_PYTHON", None)
        else:
            os.environ["OPTUNA_FORCE_PYTHON"] = old
        _rust_dispatch.reload_dispatch()


def test_pareto_front_python_path_stable(python_backend: None) -> None:
    rng = np.random.default_rng(0)
    loss = rng.random((40, 3))
    a = mo._is_pareto_front(loss, assume_unique_lexsorted=False)
    b = mo._is_pareto_front(loss, assume_unique_lexsorted=False)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("n_obj", [1, 2, 3, 4])
def test_pareto_front_rust_matches_python(n_obj: int) -> None:
    if not _rust_dispatch.has_is_pareto_front():
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(n_obj + 7)
    loss = rng.random((50, n_obj))
    loss = np.vstack([loss, loss[:5]])
    py = _with_python(mo._is_pareto_front, loss, False)
    rust = mo._is_pareto_front(loss, False)
    np.testing.assert_array_equal(py, rust)

    unique = np.unique(loss, axis=0)
    py_u = _with_python(mo._is_pareto_front, unique, True)
    rust_u = mo._is_pareto_front(unique, True)
    np.testing.assert_array_equal(py_u, rust_u)


@pytest.mark.parametrize("n_obj", [1, 2, 3, 4])
def test_nondomination_rank_rust_matches_python(n_obj: int) -> None:
    if not _rust_dispatch.has_calculate_nondomination_rank():
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(n_obj + 11)
    loss = rng.random((40, n_obj))
    py = _with_python(mo._calculate_nondomination_rank, loss)
    rust = mo._calculate_nondomination_rank(loss)
    np.testing.assert_array_equal(py, rust)

    py_nb = _with_python(mo._calculate_nondomination_rank, loss, n_below=10)
    rust_nb = mo._calculate_nondomination_rank(loss, n_below=10)
    np.testing.assert_array_equal(py_nb, rust_nb)

    if not _rust_dispatch.has_fast_non_domination_rank():
        return
    penalty = rng.normal(size=loss.shape[0])
    penalty[:3] = np.nan
    penalty[3:8] = np.abs(penalty[3:8]) + 0.1
    penalty[8:] = -np.abs(penalty[8:])
    py_p = _with_python(mo._fast_non_domination_rank, loss, penalty=penalty)
    rust_p = mo._fast_non_domination_rank(loss, penalty=penalty)
    np.testing.assert_array_equal(py_p, rust_p)


from optuna._hypervolume import wfg as wfg_mod


@pytest.mark.parametrize("n_obj", [2, 3, 4, 5])
def test_hypervolume_rust_matches_python(n_obj: int) -> None:
    if not _rust_dispatch.has_compute_hypervolume():
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(n_obj + 13)
    loss = rng.random((25, n_obj))
    ref = np.ones(n_obj) * 1.2
    mask = np.all(loss <= ref, axis=1)
    if not np.any(mask):
        loss = np.clip(loss, 0, 1.0)
        ref = np.ones(n_obj) * 1.5
    else:
        loss = loss[mask]
    py = _with_python(wfg_mod.compute_hypervolume, loss, ref, False)
    rust = wfg_mod.compute_hypervolume(loss, ref, False)
    assert np.isclose(py, rust, rtol=1e-9, atol=1e-12)

    front = loss[_with_python(mo._is_pareto_front, loss, False)]
    if front.size:
        py2 = _with_python(wfg_mod.compute_hypervolume, front, ref, True)
        rust2 = wfg_mod.compute_hypervolume(front, ref, True)
        assert np.isclose(py2, rust2, rtol=1e-9, atol=1e-12)


def test_hypervolume_rejects_nondominating_points() -> None:
    if not _rust_dispatch.has_compute_hypervolume():
        pytest.skip("Rust extension not built")
    loss = np.array([[2.0, 2.0]])
    ref = np.array([1.0, 1.0])
    with pytest.raises(ValueError):
        wfg_mod.compute_hypervolume(loss, ref)


from optuna.terminator import erroreval as err_mod


def test_cv_error_std_rust_matches_python() -> None:
    if not _rust_dispatch.has_cv_error_std():
        pytest.skip("Rust extension not built")
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    k = len(scores)
    scale = 1 / k + 1 / (k - 1)
    py = float(np.sqrt(scale * np.var(scores)))
    rust = float(_rust_dispatch.call_rust("cv_error_std", scores))
    assert np.isclose(py, rust)
    assert np.isclose(err_mod._cv_error_std(scores), rust)


def test_existing_public_api_unaffected_by_dispatch(python_backend: None) -> None:
    """Smoke: multi-objective helpers remain callable with Python backend."""
    loss = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 3.0]])
    front = mo._is_pareto_front(loss, assume_unique_lexsorted=False)
    assert front.dtype == bool
    ranks = mo._fast_non_domination_rank(loss)
    assert ranks.shape == (3,)
    hv = wfg_mod.compute_hypervolume(loss[front], np.array([3.0, 3.0]), assume_pareto=True)
    assert hv > 0
    assert err_mod._CROSS_VALIDATION_SCORES_KEY.startswith("terminator")


def test_empty_and_edge_cases() -> None:
    if not _rust_dispatch.has_is_pareto_front():
        pytest.skip("Rust extension not built")
    empty = np.zeros((0, 2))
    py = _with_python(mo._is_pareto_front, empty, False)
    rust = mo._is_pareto_front(empty, False)
    np.testing.assert_array_equal(py, rust)

    py_r = _with_python(mo._calculate_nondomination_rank, empty)
    rust_r = mo._calculate_nondomination_rank(empty)
    np.testing.assert_array_equal(py_r, rust_r)

    py_h = _with_python(wfg_mod.compute_hypervolume, empty, np.array([1.0, 1.0]), False)
    rust_h = wfg_mod.compute_hypervolume(empty, np.array([1.0, 1.0]), False)
    assert py_h == rust_h == 0.0
