# optuna_rust

Optional PyO3 extension providing accelerated numerical kernels for Optuna:

- Pareto front detection
- Non-domination ranking
- Hypervolume (WFG / 2D / 3D)
- Cross-validation error standard deviation

## Build

Requires a Rust toolchain and maturin:

```bash
cd rust/optuna_rust
maturin develop --release
```

Optuna falls back to pure Python when this extension is not installed.

Force the Python path at runtime:

```bash
export OPTUNA_FORCE_PYTHON=1
```
