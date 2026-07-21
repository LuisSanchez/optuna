# Optuna Rust Migration Report

**Date:** 2026-07-21  
**Upstream base:** `optuna/optuna` `master` @ `4267ccb77`  
**Fork:** https://github.com/LuisSanchez/optuna  
**Scope:** hypervolume, Pareto front detection, non-domination ranking, terminator error function

---

## 1. Feasibility assessment

| Subsystem | Primary location | Migrate to Rust? | Rationale |
|-----------|------------------|------------------|-----------|
| Pareto front detection | `optuna/study/_multi_objective.py` (`_is_pareto_front*`) | **Yes (high)** | Pure `f64` dominance / lexsort logic; no Trial/Study dependencies in the kernel. |
| Non-domination ranking | `_fast_non_domination_rank`, `_calculate_nondomination_rank` | **Yes (high)** | Iterative Pareto peeling + optional penalty partitioning; maps cleanly to Rust vectors. |
| Hypervolume (WFG / 2D / 3D) | `optuna/_hypervolume/wfg.py` | **Yes (high)** | Hot path in multi-objective samplers; WFG recursion and special cases are numerical only. Box decomposition / HSSP left for later. |
| Error function (CV std) | `optuna/terminator/erroreval.py` (`CrossValidationErrorEvaluator`) | **Yes (medium)** | Tiny kernel (`var` + scale + `sqrt`); still useful as a binding/dispatch template for terminator paths. Static error evaluator is trivial and stays Python. |

### Design principles

1. **Optional acceleration** — default `pip install optuna` stays pure Python (no Rust toolchain required).
2. **Python remains authoritative** — Rust must match Python results; `OPTUNA_FORCE_PYTHON=1` forces the NumPy path.
3. **Thin dispatch** — call sites check `_rust_dispatch.has_*()` and fall back silently.
4. **Stacked PRs** — one subsystem (or bootstrap/docs) per PR on the fork for review/testing before any upstream contribution.

---

## 2. Linear issues (import drafts)

Linear MCP authentication was unavailable (token 401). Issue bodies ready for import live at:

- `docs/linear-issues/01-bootstrap.md`
- `docs/linear-issues/02-pareto.md`
- `docs/linear-issues/03-nondom.md`
- `docs/linear-issues/04-hypervolume.md`
- `docs/linear-issues/05-error.md`
- `docs/linear-issues/06-report.md`

Project URL: https://linear.app/luis-sanchez/project/optuna-c39de7f69da0/issues

Re-auth Linear MCP in Grok settings, then create one issue per file under that project.

---

## 3. PR stack (fork only — not upstream)

| Order | PR | Branch | Focus |
|------:|---:|--------|--------|
| 1 | [#9](https://github.com/LuisSanchez/optuna/pull/9) | `rust/optuna-bootstrap` | Crate + dispatch + dispatch tests |
| 2 | [#12](https://github.com/LuisSanchez/optuna/pull/12) | `rust/optuna-pareto` | Pareto front wire + equivalence |
| 3 | [#8](https://github.com/LuisSanchez/optuna/pull/8) | `rust/optuna-nondom` | Non-domination ranking wire + equivalence |
| 4 | [#7](https://github.com/LuisSanchez/optuna/pull/7) | `rust/optuna-hypervolume` | Hypervolume wire + equivalence |
| 5 | [#10](https://github.com/LuisSanchez/optuna/pull/10) | `rust/optuna-error` | CV error std wire + equivalence |
| 6 | [#11](https://github.com/LuisSanchez/optuna/pull/11) | `rust/optuna-report` | This report + Linear issue drafts |

PRs target **LuisSanchez/optuna** `master` (synced from upstream). No PRs opened against `optuna/optuna`.

---

## 4. Files changed and why

### PR1 — bootstrap

| File | Reason |
|------|--------|
| `rust/optuna_rust/src/lib.rs` | Pure-Rust implementations + PyO3 exports (`is_pareto_front`, `calculate_nondomination_rank`, `fast_non_domination_rank`, `compute_hypervolume`, `cv_error_std`). |
| `rust/optuna_rust/Cargo.toml` / `Cargo.lock` | Crate metadata; `pyo3` + `numpy` deps. |
| `rust/optuna_rust/pyproject.toml` | Maturin config; module name `optuna._optuna_rust`. |
| `rust/optuna_rust/README.md` | Build / force-Python docs. |
| `optuna/_rust_dispatch.py` | Optional loader, capability helpers, `OPTUNA_FORCE_PYTHON`. |
| `tests/rust_tests/test_dispatch.py` | Backend name + force-python behavior. |
| `tests/rust_tests/__init__.py` | Package marker. |

### PR2 — Pareto

| File | Reason |
|------|--------|
| `optuna/study/_multi_objective.py` | Early dispatch in `_is_pareto_front`. |
| `tests/rust_tests/test_equivalence.py` | Rust vs Python for 1–4 objectives. |

### PR3 — non-domination

| File | Reason |
|------|--------|
| `optuna/study/_multi_objective.py` | Dispatch in `_fast_non_domination_rank` and `_calculate_nondomination_rank`. |
| `tests/rust_tests/test_equivalence.py` | Penalty / `n_below` cases. |

### PR4 — hypervolume

| File | Reason |
|------|--------|
| `optuna/_hypervolume/wfg.py` | Dispatch in `compute_hypervolume`. |
| `tests/rust_tests/test_equivalence.py` | 2D/3D/4D HV match within 1e-12. |

### PR5 — error function

| File | Reason |
|------|--------|
| `optuna/terminator/erroreval.py` | Dispatch `cv_error_std` inside `CrossValidationErrorEvaluator.evaluate`. |
| `tests/rust_tests/test_equivalence.py` | Std match vs NumPy formula. |

### PR6 — report

| File | Reason |
|------|--------|
| `docs/RUST_MIGRATION_REPORT.md` | This document. |
| `docs/linear-issues/*.md` | Linear import drafts. |

---

## 5. How to test final results

### 5.1 Environment

```bash
git clone https://github.com/LuisSanchez/optuna.git
cd optuna
git checkout rust/optuna-report   # full stack tip
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip maturin numpy pytest
pip install -e .
cd rust/optuna_rust && maturin develop --release && cd ../..
```

### 5.2 With Rust extension

```bash
python -c "from optuna import _rust_dispatch as d; print(d.backend_name(), d.is_rust_available())"
# expect: rust True

pytest tests/rust_tests/ \
       tests/hypervolume_tests/test_wfg.py \
       tests/study_tests/test_multi_objective.py \
       tests/test_multi_objective.py \
       tests/terminator_tests/test_erroreval.py -q
```

### 5.3 Force pure Python (regression: dispatch must not break)

```bash
export OPTUNA_FORCE_PYTHON=1
pytest tests/rust_tests/ tests/hypervolume_tests/test_wfg.py \
       tests/study_tests/test_multi_objective.py \
       tests/terminator_tests/test_erroreval.py -q
# equivalence tests skip (no rust); other tests must still pass
unset OPTUNA_FORCE_PYTHON
```

### 5.4 Without building the extension

```bash
# fresh venv, pip install -e . only (skip maturin)
pytest tests/hypervolume_tests/ tests/study_tests/test_multi_objective.py \
       tests/terminator_tests/ -q
```

### 5.5 Broader multi-objective / NSGA smoke (optional)

```bash
pytest tests/samplers_tests/test_nsgaii.py tests/samplers_tests/test_nsgaiii.py -q
```

### Local verification (2026-07-21)

- `maturin develop --release` succeeded on macOS arm64 / CPython 3.10
- **190 passed** for rust + multi-objective + hypervolume WFG + terminator error tests with Rust enabled

---

## 6. What was intentionally not migrated

- `box_decomposition.py`, `hssp.py` (hypervolume helpers used less on hot sampler paths)
- Full NSGA-II/III selection strategies (only the shared rank/front kernels)
- `StaticErrorEvaluator` (constant return)
- Packaging Rust wheels into official PyPI `optuna` releases (future work)

---

## 7. Risk notes

- Floating-point order of operations in ND hypervolume can drift; equivalence uses tight tolerances and mirrors Python algorithms closely.
- `np.unique` / lexsort stability vs custom Rust unique/sort must preserve inverse mapping for ranks and fronts (covered by duplicate-row tests).
- Extension ABI is tied to the active Python; rebuild after Python upgrades.
