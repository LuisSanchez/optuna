# [OPTUNA] Migrate non-domination ranking to optional Rust

**Project:** Optuna  
**Labels:** rust, multi-objective  
**Depends on:** pareto  

## Goal
Dispatch `_fast_non_domination_rank` and `_calculate_nondomination_rank` to Rust.

## Scope
- Penalty partitioning (feasible / infeasible / NaN)
- `n_below` early termination
- Equivalence tests including constrained ranking

## Acceptance
- NSGA-II related tests pass
- Rust ranks match Python bit-for-bit on random instances

## Branch / PR
- Branch: `rust/optuna-nondom`
