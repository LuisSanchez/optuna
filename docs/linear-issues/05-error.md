# [OPTUNA] Migrate terminator CV error std to optional Rust

**Project:** Optuna  
**Labels:** rust, terminator  
**Depends on:** hypervolume (stack order only; logically independent of HV)  

## Goal
Dispatch `CrossValidationErrorEvaluator` variance/std kernel to Rust `cv_error_std`.

## Scope
- `optuna/terminator/erroreval.py`
- Population variance (ddof=0) × scale √ — match NumPy

## Acceptance
- Existing terminator error tests pass
- Equivalence test for cv_error_std

## Branch / PR
- Branch: `rust/optuna-error`
