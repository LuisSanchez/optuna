# [OPTUNA] Optional Rust extension bootstrap (PyO3 + dispatch)

**Project:** Optuna  
**Labels:** rust, infrastructure  
**Priority:** High  

## Goal
Add an optional `rust/optuna_rust` PyO3 extension and `optuna._rust_dispatch` so hot-path numerical kernels can use Rust when built, without requiring Rust for a normal `pip install optuna`.

## Scope
- `rust/optuna_rust/` crate (maturin)
- Pure-Rust kernels (not yet wired at call sites in this issue)
- `optuna/_rust_dispatch.py` + `OPTUNA_FORCE_PYTHON=1`
- `tests/rust_tests/test_dispatch.py`

## Acceptance
- Extension builds with `maturin develop --release`
- Without extension, Optuna imports and tests behave as pure Python
- Dispatch reports `python` vs `rust` backend correctly

## Branch / PR
- Branch: `rust/optuna-bootstrap`
