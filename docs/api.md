# API overview

Install:

```bash
pip install -e ".[dev]"
```

## High-level entry points

| Function | Module | Role |
|----------|--------|------|
| `make_regime(name, n, d, seed)` | `regimes` | Positive-control synthetic data |
| `evaluate_maps_nested(X, y, ...)` | `protocol` | Outer nested CV over feature maps |
| `summarize_results(results)` | `protocol` | Mean RMSE by map |
| `select_optimum_k(X, y, ...)` | `optimum_k_selection` | 1-SE largest-$k$ on a training fold |
| `suitability_diagnostic(X, y, ...)` | `diagnostic` | Train-only patterned-map screen |

Default maps in `DEFAULT_MAPS`: Raw, Binary, Soft, Sliding, Pairwise, PLS, SIR.

## Regimes

`make_regime(name, n, d, seed)` draws one of five positive controls. Each regime is built so a particular map family is the natural match; the others are there so a fixed small $k$ cannot be mistaken for a better representation.

| Name | What the response depends on | Natural map |
|------|-------------------------------|-------------|
| `blocks` | Multi-scale block averages | Binary / Soft |
| `scattered` | A few distant coordinates | Raw (patterned adjacency should not help) |
| `linear_index` | A nonlinear function of one linear index | PLS / SIR |
| `local_max` | A local moving maximum | Sliding |
| `pairwise` | A product and an absolute difference | Pairwise |

## Manual test procedure

```bash
pytest -q
python examples/quickstart_blocks.py
python examples/suitability_demo.py
python examples/select_k_demo.py
```

Expected: tests pass; Blocks quickstart shows Binary RMSE below Raw on average.
