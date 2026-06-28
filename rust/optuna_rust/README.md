# optuna_rust

Optional PyO3 extension providing Rust implementations of Optuna numerical kernels:

- Pareto front detection
- Non-domination ranking
- Hypervolume (WFG / 2D / 3D)
- Cross-validation error standard deviation (terminator)

## Build (development)

From the repository root (requires Rust toolchain + `maturin`):

```bash
pip install maturin
cd rust/optuna_rust
maturin develop --release
```

Force pure Python at runtime:

```bash
export OPTUNA_FORCE_PYTHON=1
```

Default `pip install optuna` does **not** require Rust; the extension is optional.
