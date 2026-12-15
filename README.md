# ml-scaler-pipeline

Serializable pure-Python standard, min-max, robust, and log1p feature transformers with a composable pipeline. Built with Python for classical ML, feature engineering, and model evaluation, it is designed to run locally and be exercised entirely offline in tests.

## Problem

Scaling parameters must be fitted on train and reused verbatim at inference. These transformers do exactly that, with JSON-serializable state and exact inverses.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Scale a JSON matrix:

```bash
ml-scaler-pipeline matrix.json --scaler standard --json
```

3. Round-trip check via inverse:

```bash
ml-scaler-pipeline matrix.json --scaler robust --inverse
```

## Architecture

Each scaler stores per-column (center, scale) params; `Log1pScaler` composes log1p→standardize with `expm1` inversion. Constant columns get scale 1. `Pipeline` chains fit/transform/inverse in order/reverse.

## Usage

```python
from ml_scaler_pipeline import StandardScaler

scaler = StandardScaler().fit(rows)
scaled = scaler.transform(rows)
```

CLI flags: positional `matrix` (or `-`), `--scaler {standard,minmax,robust,log1p}`, `--inverse`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
