# Contributing

Thank you for your interest in contributing! This document explains how to set up your development environment, run tests, and submit changes.

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md). To report a security problem, see the [security policy](SECURITY.md) instead of opening an issue.

This repository contains both the research codebase (training/evaluation scripts in `experiments/scripts/`, experiment drivers in `experiments/running_scripts/`) and the installable `msfiddle` package (in `msfiddle/`). The package directory is the single source of truth for the shared core (`msfiddle/model_tcn.py`, `msfiddle/dataset.py`, `msfiddle/utils/`, `msfiddle/config/`) — research scripts import from it.

## Development Setup

**1. Clone the repository**

```bash
git clone https://github.com/JosieHong/FIDDLE.git
cd FIDDLE
```

**2. Create a conda environment**

```bash
conda create -n msfiddle-dev python=3.10
conda activate msfiddle-dev
```

(For the full research environment, use `conda env create -f experiments/environment.yml` instead.)

**3. Install the package in editable mode**

```bash
pip install -e .
pip install pytest black
```

**4. Install PyTorch** (required to run the full pipeline, not needed for utility tests)

Follow the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) for your system, or use `pip install -e ".[inference]"`.

## Running Tests

```bash
pytest tests/ -v
```

The utility and format tests do **not** require PyTorch or downloaded model weights; torch-dependent tests are skipped when torch is unavailable.

## Code Style

This repository uses [Black](https://black.readthedocs.io/) for code formatting. Before submitting a pull request, format with:

```bash
black .
```

To check formatting without making changes:

```bash
black --check .
```

Note: do not run an import sorter (isort etc.) on `experiments/scripts/` — the scripts insert the repo root onto `sys.path` before importing `msfiddle`, and reordering those imports breaks them.

## What to Contribute

Good candidates for contributions:

- **Bug fixes** in utility functions (`msfiddle/utils/`)
- **New precursor type support** in `msfiddle/utils/msms_utils.py`
- **Test coverage** for currently untested edge cases
- **Documentation** improvements

Please open an issue before starting work on larger changes.

## Submitting a Pull Request

1. Fork the repository and create a branch from `dev`
2. Make your changes and add tests if applicable
3. Format your code: `black .`
4. Ensure all tests pass: `pytest tests/ -v`
5. Open a pull request against `dev` and fill in the template. `main` only receives release merges from `dev`

## Reporting Issues

Please use [GitHub Issues](https://github.com/JosieHong/FIDDLE/issues) to report bugs. Include:

- Your OS and Python version
- The full error traceback
- A minimal reproducible example if possible
