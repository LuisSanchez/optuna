from __future__ import annotations

import os
from typing import Callable

import numpy as np
import pytest

from optuna import _rust_dispatch
from optuna.study import _multi_objective as mo


def _with_python(fn: Callable, *args, **kwargs):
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


@pytest.mark.parametrize("n_obj", [1, 2, 3, 4])
def test_pareto_front_rust_matches_python(n_obj: int) -> None:
    if not _rust_dispatch.has_is_pareto_front():
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(n_obj + 7)
    loss = rng.random((50, n_obj))
    loss = np.vstack([loss, loss[:5]])  # duplicates
    py = _with_python(mo._is_pareto_front, loss, False)
    rust = mo._is_pareto_front(loss, False)
    np.testing.assert_array_equal(py, rust)
    unique = np.unique(loss, axis=0)
    py_u = _with_python(mo._is_pareto_front, unique, True)
    rust_u = mo._is_pareto_front(unique, True)
    np.testing.assert_array_equal(py_u, rust_u)


@pytest.mark.parametrize("n_obj", [1, 2, 3, 4])
def test_nondomination_rank_rust_matches_python(n_obj: int) -> None:
    if not _rust_dispatch.has_fast_non_domination_rank():
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(100 + n_obj)
    loss = rng.random((30, n_obj))
    py = _with_python(mo._fast_non_domination_rank, loss, penalty=None, n_below=None)
    rust = mo._fast_non_domination_rank(loss, penalty=None, n_below=None)
    np.testing.assert_array_equal(py, rust)
    penalty = rng.normal(size=30)
    penalty[::5] = np.nan
    py_p = _with_python(mo._fast_non_domination_rank, loss, penalty=penalty, n_below=10)
    rust_p = mo._fast_non_domination_rank(loss, penalty=penalty, n_below=10)
    np.testing.assert_array_equal(py_p, rust_p)


from optuna._hypervolume import wfg as wfg_mod


@pytest.mark.parametrize("n_obj", [2, 3, 4])
def test_hypervolume_rust_matches_python(n_obj: int) -> None:
    if not _rust_dispatch.has_compute_hypervolume():
        pytest.skip("Rust extension not built")
    rng = np.random.default_rng(200 + n_obj)
    loss = rng.random((15, n_obj))
    ref = np.ones(n_obj) * 1.1
    py = _with_python(wfg_mod.compute_hypervolume, loss, ref, False)
    rust = wfg_mod.compute_hypervolume(loss, ref, False)
    assert py == pytest.approx(rust, rel=1e-12, abs=1e-12)


def test_cv_error_std_rust_matches_python() -> None:
    if not _rust_dispatch.has_cv_error_std():
        pytest.skip("Rust extension not built")
    scores = np.array([0.1, 0.2, 0.15, 0.22, 0.18], dtype=float)
    k = len(scores)
    scale = 1 / k + 1 / (k - 1)
    py = float(np.sqrt(scale * np.var(scores)))
    rust = float(_rust_dispatch.call_rust("cv_error_std", scores))
    assert py == pytest.approx(rust, rel=1e-12, abs=1e-12)
