# Rust Migration Report — Multi-Objective & Terminator Kernels

**Date:** 2026-07-22  
**Epic:** [LUI-48](https://linear.app/luis-sanchez/issue/LUI-48/epic-migrate-multi-objective-terminator-kernels-to-rust-v2)  
**Scope:** hypervolume, Pareto front detection, non-domination ranking, terminator error function

## 1. Feasibility summary

| Subsystem | Location | Feasibility | Rationale |
| --- | --- | --- | --- |
| Pareto front | `optuna/study/_multi_objective.py` | **High** | Pure comparison / cummin loops on dense `f64` matrices; no I/O or Study objects. |
| Non-domination ranking | same | **High** | Iterative Pareto peeling + optional penalty partition; reuses Pareto kernel. |
| Hypervolume (WFG/2D/3D) | `optuna/_hypervolume/wfg.py` | **High** | Dominant numeric cost in multi-objective sampling; algorithm is self-contained. |
| Error function (CV std) | `optuna/terminator/erroreval.py` | **Medium** | Tiny kernel (`scale * var` → std); most of terminator stays Python. |
| Box decomposition / HSSP | `optuna/_hypervolume/box_decomposition.py`, `hssp.py` | **Out of scope** | Higher complexity / lower ROI for this stack. |

**Conclusion:** All four requested subsystems can be migrated to Rust **without changing public Optuna APIs**, behind an **optional** extension so default `pip install optuna` does not require a Rust toolchain.

## 2. Architecture

```
Python public API (unchanged)
        │
        ▼
optuna/_rust_dispatch.py
  • OPTUNA_FORCE_PYTHON=1 → force pure Python
  • Missing extension → pure Python
  • Otherwise → optuna._optuna_rust (PyO3)
        │
        ▼
rust/optuna_rust (maturin)
  pareto.rs | rank.rs | hypervolume.rs | error.rs
```

### Design rules

1. **Python remains the source of truth and fallback.** Existing algorithms stay in-tree.
2. **Optional acceleration only.** Users without the extension see identical behavior.
3. **Logical equivalence tests** compare Rust vs forced-Python on random and edge cases.
4. **Separate Linear issues + Graphite stack PRs** — not a single mega-PR.

## 3. Linear issues

| Issue | Title | Role |
| --- | --- | --- |
| [LUI-48](https://linear.app/luis-sanchez/issue/LUI-48) | Epic | Tracking parent |
| [LUI-49](https://linear.app/luis-sanchez/issue/LUI-49) | Bootstrap PyO3 + dispatch | Foundation PR |
| [LUI-50](https://linear.app/luis-sanchez/issue/LUI-50) | Pareto front → Rust | Subsystem PR |
| [LUI-51](https://linear.app/luis-sanchez/issue/LUI-51) | Non-domination ranking → Rust | Subsystem PR |
| [LUI-52](https://linear.app/luis-sanchez/issue/LUI-52) | Hypervolume (WFG) → Rust | Subsystem PR |
| [LUI-53](https://linear.app/luis-sanchez/issue/LUI-53) | Terminator error kernel → Rust | Subsystem PR |
| [LUI-54](https://linear.app/luis-sanchez/issue/LUI-54) | Migration report | Docs PR |

## 4. Files changed and rationale

### New files

| File | Reason |
| --- | --- |
| `rust/optuna_rust/Cargo.toml` | Rust crate metadata and dependencies (PyO3, numpy, ndarray). |
| `rust/optuna_rust/pyproject.toml` | Maturin build config; module name `optuna._optuna_rust`. |
| `rust/optuna_rust/README.md` | How to build the optional extension. |
| `rust/optuna_rust/src/lib.rs` | PyO3 module exports. |
| `rust/optuna_rust/src/pareto.rs` | Pareto front kernels (1D/2D/ND + unique lexsort). |
| `rust/optuna_rust/src/rank.rs` | `_calculate_nondomination_rank` / `_fast_non_domination_rank`. |
| `rust/optuna_rust/src/hypervolume.rs` | 2D / 3D / WFG `compute_hypervolume`. |
| `rust/optuna_rust/src/error.rs` | `cv_error_std` scaled population std. |
| `optuna/_rust_dispatch.py` | Capability flags, env force-Python, safe fallbacks. |
| `tests/rust_tests/__init__.py` | Test package. |
| `tests/rust_tests/test_dispatch.py` | Backend selection / force-Python / call_rust errors. |
| `tests/rust_tests/test_equivalence.py` | Logical parity Rust ↔ Python without relying on flaky timings. |
| `docs/RUST_MIGRATION_REPORT.md` | This report. |

### Modified files

| File | Reason |
| --- | --- |
| `optuna/study/_multi_objective.py` | Dispatch Pareto + ranking to Rust when available; cast inputs to `float64`. |
| `optuna/_hypervolume/wfg.py` | Dispatch `compute_hypervolume`; ravel reference point for 1-D PyO3 arrays. |
| `optuna/terminator/erroreval.py` | Extract `_cv_error_std` and dispatch; keep evaluator API unchanged. |

## 5. Graphite / stacked PRs

| PR | Issue | URL |
| --- | --- | --- |
| #13 | LUI-49 Bootstrap | https://github.com/LuisSanchez/optuna/pull/13 |
| #14 | LUI-50 Pareto | https://github.com/LuisSanchez/optuna/pull/14 |
| #15 | LUI-51 Ranking | https://github.com/LuisSanchez/optuna/pull/15 |
| #16 | LUI-52 Hypervolume | https://github.com/LuisSanchez/optuna/pull/16 |
| #17 | LUI-53 Error function | https://github.com/LuisSanchez/optuna/pull/17 |
| #18 | LUI-54 Report | https://github.com/LuisSanchez/optuna/pull/18 |

Stack base: `master` → #13 → #14 → #15 → #16 → #17 → #18

## 5b. Graphite PR stack (intended)

```
master
  └─ LUI-49 bootstrap (crate + dispatch + dispatch tests)
       └─ LUI-50 Pareto wiring + equivalence
            └─ LUI-51 Ranking wiring + equivalence
                 └─ LUI-52 Hypervolume wiring + equivalence
                      └─ LUI-53 Error-function wiring + equivalence
                           └─ LUI-54 Report
```

Each PR is independently reviewable and keeps green tests with pure-Python fallback.

## 6. How to build

```bash
# Optional: build the acceleration extension
cd rust/optuna_rust
maturin develop --release

# Verify backend
python -c "from optuna import _rust_dispatch as d; print(d.backend_name())"
# → rust
```

Force pure Python at any time:

```bash
export OPTUNA_FORCE_PYTHON=1
```

## 7. How to test

### Logical equivalence + dispatch (new)

```bash
pytest tests/rust_tests/ -v
```

### Existing subsystems (must stay green)

```bash
pytest tests/study_tests/test_multi_objective.py \
       tests/hypervolume_tests/ \
       tests/terminator_tests/test_erroreval.py -v

# And with pure Python only:
OPTUNA_FORCE_PYTHON=1 pytest tests/study_tests/test_multi_objective.py \
       tests/hypervolume_tests/ \
       tests/terminator_tests/test_erroreval.py \
       tests/rust_tests/ -v
```

### Coverage (>75% gate on migrated surfaces)

```bash
pytest tests/rust_tests/ \
       tests/study_tests/test_multi_objective.py \
       tests/hypervolume_tests/test_wfg.py \
       tests/terminator_tests/test_erroreval.py \
  --cov=optuna._rust_dispatch \
  --cov=optuna.study._multi_objective \
  --cov=optuna._hypervolume.wfg \
  --cov=optuna.terminator.erroreval \
  --cov-report=term-missing \
  --cov-fail-under=75
```

Measured at implementation time: **≈75.5%** on the listed modules.

## 8. Behavioral guarantees

- Public Optuna APIs are unchanged.
- Without the extension, code paths are the historical pure-Python algorithms.
- With the extension, numeric results match pure Python (boolean masks equal; ranks equal; hypervolume/cv std allclose).
- Integer or non-contiguous inputs are cast to contiguous `float64` before crossing the FFI boundary.
- Reference points shaped `(1, n)` (used by some existing tests) are raveled to 1-D for Rust.

## 9. Non-goals / follow-ups

- Box decomposition and HSSP not migrated.
- No change to packaging of the main `optuna` wheel to *require* Rust; shipping prebuilt wheels of `optuna-rust` is a future packaging task.
- Further speedups (parallel WFG, SIMD) can build on this crate without touching Python APIs again.
