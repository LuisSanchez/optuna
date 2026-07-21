# [OPTUNA] Migrate Pareto front detection to optional Rust

**Project:** Optuna  
**Labels:** rust, multi-objective  
**Depends on:** bootstrap  

## Goal
Dispatch `_is_pareto_front` to Rust when available; keep pure-Python fallback.

## Scope
- Wire `optuna/study/_multi_objective.py::_is_pareto_front`
- Equivalence tests Rust vs Python for 1–4 objectives (+ duplicates)

## Acceptance
- Existing multi-objective tests pass with and without Rust
- Equivalence tests pass when extension is built

## Branch / PR
- Branch: `rust/optuna-pareto`
