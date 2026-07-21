# [OPTUNA] Migrate hypervolume (WFG / 2D / 3D) to optional Rust

**Project:** Optuna  
**Labels:** rust, multi-objective, hypervolume  
**Depends on:** nondom  

## Goal
Dispatch `compute_hypervolume` in `optuna/_hypervolume/wfg.py` to Rust.

## Scope
- 2D, 3D, and ND (WFG-style) paths
- Validation: points must dominate reference; non-finite reference → inf
- Equivalence tests (rel/abs 1e-12)

## Out of scope
- Box decomposition, HSSP

## Branch / PR
- Branch: `rust/optuna-hypervolume`
