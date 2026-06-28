# Rust Migration Report — Multi-objective & Terminator Kernels

**Date:** 2026-06-28  
**Project:** [Optuna on Linear](https://linear.app/luis-sanchez/project/optuna-c39de7f69da0/issues)  
**Epic:** [LUI-33](https://linear.app/luis-sanchez/issue/LUI-33/epic-migrate-multi-objective-terminator-kernels-to-rust)

## 1. Feasibility assessment

| Subsystem | Location | Migratable? | Rationale |
|-----------|----------|-------------|-----------|
| Pareto front detection | `optuna/study/_multi_objective.py` (`_is_pareto_front*`) | **Yes (high)** | Pure `f64` dominance / lexsort logic; no Trial/Study dependencies in the kernel. |
| Non-domination ranking | `_fast_non_domination_rank`, `_calculate_nondomination_rank` | **Yes (high)** | Iterative Pareto peeling + optional penalty partitioning; maps cleanly to Rust vectors. |
| Hypervolume (WFG / 2D / 3D) | `optuna/_hypervolume/wfg.py` | **Yes (high)** | Hot path in multi-objective samplers; WFG recursion and special cases are numerical only. Box decomposition / HSSP left for later. |
| Error function (terminator CV std) | `optuna/terminator/erroreval.py` (`CrossValidationErrorEvaluator`) | **Yes (medium)** | Kernel is small (scaled population variance + sqrt), but establishes the same optional-extension pattern; Trial I/O stays in Python. |

**Out of scope for this effort:** samplers orchestration, storage, GP, visualizations, HSSP, box decomposition.

**Design choice:** optional PyO3 extension (`optuna._optuna_rust`) with **pure-Python fallback**, so default installs do not require a Rust toolchain. Set `OPTUNA_FORCE_PYTHON=1` to disable Rust at runtime.

## 2. Linear issues (one PR each)

| Issue | Title | Branch |
|-------|-------|--------|
| [LUI-33](https://linear.app/luis-sanchez/issue/LUI-33) | Epic | — |
| [LUI-34](https://linear.app/luis-sanchez/issue/LUI-34) | Bootstrap extension + dispatch | `rust/lui-34-bootstrap` |
| [LUI-36](https://linear.app/luis-sanchez/issue/LUI-36) | Pareto front | `rust/lui-36-pareto` |
| [LUI-37](https://linear.app/luis-sanchez/issue/LUI-37) | Non-domination ranking | `rust/lui-37-nondom` |
| [LUI-38](https://linear.app/luis-sanchez/issue/LUI-38) | Hypervolume | `rust/lui-38-hypervolume` |
| [LUI-39](https://linear.app/luis-sanchez/issue/LUI-39) | Terminator error kernel | `rust/lui-39-error` |
| [LUI-35](https://linear.app/luis-sanchez/issue/LUI-35) | This report | `rust/lui-35-report` |

PRs are stacked on the fork `LuisSanchez/optuna` (not pushed to upstream `optuna/optuna` by default):

| Order | PR | Issue |
|------:|----|-------|
| 1 | https://github.com/LuisSanchez/optuna/pull/4 | LUI-34 bootstrap |
| 2 | https://github.com/LuisSanchez/optuna/pull/2 | LUI-36 Pareto |
| 3 | https://github.com/LuisSanchez/optuna/pull/6 | LUI-37 non-domination ranking |
| 4 | https://github.com/LuisSanchez/optuna/pull/5 | LUI-38 hypervolume |
| 5 | https://github.com/LuisSanchez/optuna/pull/1 | LUI-39 error kernel |
| 6 | https://github.com/LuisSanchez/optuna/pull/3 | LUI-35 report |

## 3. Files changed and why

### Bootstrap (LUI-34)

| File | Reason |
|------|--------|
| `rust/optuna_rust/Cargo.toml` | PyO3/numpy crate definition for the extension. |
| `rust/optuna_rust/pyproject.toml` | Maturin build config; module name `optuna._optuna_rust`. |
| `rust/optuna_rust/src/lib.rs` | Rust implementations of all kernels (exposed as Python functions). |
| `rust/optuna_rust/README.md` | How to build with maturin. |
| `optuna/_rust_dispatch.py` | Load extension if present; capability flags; `OPTUNA_FORCE_PYTHON`. |
| `tests/rust_tests/test_dispatch.py` | Backend smoke tests without requiring Rust build for CI default path. |

### Pareto (LUI-36)

| File | Reason |
|------|--------|
| `optuna/study/_multi_objective.py` | Dispatch in `_is_pareto_front` to Rust when available. |
| `tests/rust_tests/test_equivalence.py` | Assert Rust == Python for 1–4 objectives and duplicates. |

### Non-domination ranking (LUI-37)

| File | Reason |
|------|--------|
| `optuna/study/_multi_objective.py` | Dispatch in `_fast_non_domination_rank` and `_calculate_nondomination_rank`. |
| `tests/rust_tests/test_equivalence.py` | Ranking with/without penalty and `n_below`. |

### Hypervolume (LUI-38)

| File | Reason |
|------|--------|
| `optuna/_hypervolume/wfg.py` | Dispatch in `compute_hypervolume`. |
| `tests/rust_tests/test_equivalence.py` | HV equivalence for 2D/3D/4D. |

### Error function (LUI-39)

| File | Reason |
|------|--------|
| `optuna/terminator/erroreval.py` | Use Rust `cv_error_std` inside `CrossValidationErrorEvaluator.evaluate`. |
| `tests/rust_tests/test_equivalence.py` | CV std kernel match vs NumPy. |

### Report (LUI-35)

| File | Reason |
|------|--------|
| `docs/RUST_MIGRATION_REPORT.md` | This document. |

## 4. How to build

```bash
# Requires Rust (rustup) and maturin
pip install maturin
cd rust/optuna_rust
maturin develop --release
# On Python 3.14+ with older PyO3, you may need:
# PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release
```

Without building Rust, Optuna behaves exactly as before (Python kernels only).

## 5. How to test

### Existing suites (must stay green on Python path)

```bash
export OPTUNA_FORCE_PYTHON=1   # optional explicit force
pytest tests/study_tests/test_multi_objective.py \
       tests/hypervolume_tests/ \
       tests/terminator_tests/test_erroreval.py -q
```

### New logical / equivalence tests

```bash
# Works without Rust (skips Rust comparisons; dispatch tests pass)
pytest tests/rust_tests/ -q

# With Rust extension built — full equivalence
maturin develop --release  # from rust/optuna_rust
unset OPTUNA_FORCE_PYTHON
pytest tests/rust_tests/ tests/study_tests/test_multi_objective.py \
       tests/hypervolume_tests/test_wfg.py tests/terminator_tests/test_erroreval.py -q
```

### Verify backend

```python
from optuna._rust_dispatch import backend_name, is_rust_available
print(backend_name(), is_rust_available())
```

## 6. Local branch cleanup

All local branches except `master` were deleted (worktrees pruned) before implementation so work starts from a clean `master`.

## 7. Risks & follow-ups

- **Packaging:** shipping wheels per platform would need CI maturin jobs; currently optional/dev build only.
- **HSSP / box decomposition:** still Python; can reuse Pareto/HV Rust kernels later.
- **Numerical edge cases:** equivalence tests use tight tolerances; inf/nan HV behavior mirrors Python (`inf` on non-finite HV).
- **Upstream contribution:** PRs target personal fork first; upstream Optuna may prefer a different packaging strategy (separate package vs in-tree extension).

## 8. Summary

All four requested subsystems are feasible to migrate. An optional Rust extension was implemented and wired behind a safe Python fallback, with separate Linear issues and stacked PRs per subsystem, plus equivalence tests that do not replace or break existing Optuna tests.
