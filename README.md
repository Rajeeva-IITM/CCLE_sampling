# CCLE Sampling

Flux sampling pipeline for context-specific metabolic models. Uses the OptGP hit-and-run sampler from [COBRApy](https://opencobra.github.io/cobrapy/) with a custom parallelized FVA warmup phase for significantly faster initialization. Works with any set of COBRA-compatible MATLAB models (`.mat`).

## Overview

The pipeline:

1. Loads context-specific MATLAB metabolic models (`.mat` files) built for individual cell lines
2. Constrains the biomass reaction to a minimum fraction (default 90%) of the pre-computed growth rate
3. Samples the feasible flux space using the OptGP sampler to generate thousands of flux distributions per model
4. Saves each model's samples as a `.parquet` file

## Requirements

- [Pixi](https://pixi.sh) for environment management
- A [Gurobi](https://www.gurobi.com/) license (set `GUROBI_LICENSE` to the path of your `gurobi.lic`)

## Setup

```bash
pixi install
```

## Usage

### Sampling models

```bash
pixi run python sample_models.py \
    --model_dir outputs/built_models/spectra_tradeoff/ \
    --output_dir outputs/sampling/spectra_tradeoff/ \
    --growth_path outputs/characterization/spectra_tradeoff/growths.csv \
    --sample_size 5000 \
    --njobs 8
```

**Arguments:**

| Argument | Required | Default | Description |
|---|---|---|---|
| `--model_dir` | Yes | | Directory containing `.mat` model files |
| `--output_dir` | Yes | | Directory to write `.parquet` sample files |
| `--growth_path` | Yes | | Path to `growths.csv` (output of `characterize_contextual_model.m`) |
| `--sample_size` | No | 10000 | Number of flux samples per model |
| `--seed` | No | 42 | Random seed for reproducibility |
| `--thinning` | No | 100 | Thinning factor for the sampling chain |
| `--njobs` | No | 1 | Number of parallel processes for warmup and sampling |
| `--nproj` | No | None | Re-projection frequency |
| `--growth_percent` | No | 0.9 | Minimum growth fraction (biomass lower bound = growth_percent * growth) |
| `--growth_reaction` | No | MAR13082 | Biomass reaction ID in the model |

Already-sampled models (existing `.parquet` in `output_dir`) are automatically skipped, so the pipeline is safe to restart.

### Merging samples

After sampling, combine all per-model parquet files into a single file:

```bash
pixi run python merge_samples.py \
    --input_dir outputs/sampling/spectra_tradeoff/ \
    --output_dir outputs/sampling/ \
    --file_name final_samples.parquet
```

## Project structure

```
.
├── sample_models.py        # Main sampling CLI
├── merge_samples.py        # Merge per-model parquet files into one
├── sampling_ext/
│   ├── __init__.py
│   └── optgp.py            # FastOptGPSampler — OptGPSampler with parallel FVA warmup
├── job.sh                  # Example shell script
├── pixi.toml               # Environment and dependencies
├── pyproject.toml           # Pyright config
└── outputs/                 # Data directory (gitignored)
    ├── built_models/        # Input .mat model files
    ├── characterization/    # Growth rate CSVs
    └── growths.csv
```

## Key dependencies

- **[COBRApy](https://opencobra.github.io/cobrapy/)** — constraint-based metabolic modeling
- **[Gurobi](https://www.gurobi.com/)** — LP solver
- **[Polars](https://pola.rs/)** — dataframe library for reading/writing parquet
- **[Rich](https://rich.readthedocs.io/)** — terminal progress bars and logging
