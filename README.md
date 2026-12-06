<p align="center">
  <a href="https://github.com/JosieHong/FIDDLE">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/JosieHong/FIDDLE/main/img/fiddle-logo-dark@2x.png">
      <img src="https://raw.githubusercontent.com/JosieHong/FIDDLE/main/img/fiddle-logo-light@2x.png" alt="FIDDLE" width="480">
    </picture>
  </a>
</p>

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19181279-blue)](https://doi.org/10.5281/zenodo.19181279)
[![Release](https://img.shields.io/github/v/release/JosieHong/FIDDLE?label=Release)](https://github.com/JosieHong/FIDDLE/releases)

FIDDLE predicts molecular formulas from MS/MS spectra with deep learning.

**[Paper](https://www.nature.com/articles/s41467-025-66060-9)** · **[Documentation](https://msfiddle.readthedocs.io)** · **[Try the demo on Hugging Face](https://huggingface.co/spaces/J0siee/FIDDLE)**

## Quick start

Install [`msfiddle`](https://pypi.org/project/msfiddle/), download the models once, then predict:

```bash
pip install "msfiddle[inference]"
msfiddle download
msfiddle predict --demo --result_path demo.csv   # 21 example spectra

# your own spectra; --instrument_type is qtof, orbitrap or timstof
msfiddle predict --test_data spectra.mgf --instrument_type orbitrap --result_path results.csv
```

Each spectrum needs `TITLE`, `PRECURSOR_MZ`, `PRECURSOR_TYPE` and `COLLISION_ENERGY`. The results rank candidates per spectrum in `Refined Formula (0)`, `Refined Formula (1)`, …, with scores in `Rescore (k)`.

- `msfiddle validate --test_data spectra.mgf` checks a file without the models and says why a spectrum would be skipped.
- `--eval` reports top-k accuracy, saved as `results_eval.csv`, when each spectrum has a `SMILES` or `FORMULA` field. If accuracy is lower than expected, see [troubleshooting](https://msfiddle.readthedocs.io/en/latest/troubleshooting.html).
- The `inference` extra installs PyTorch. For another build (a different CUDA version, CPU only), install PyTorch [from pytorch.org](https://pytorch.org/get-started/locally/) first, then `pip install msfiddle`.

The [documentation](https://msfiddle.readthedocs.io) covers the Python API, BUDDY and SIRIUS integration, custom checkpoints, all output columns and [benchmark results](https://msfiddle.readthedocs.io/en/latest/benchmarks.html).

## Reproduce the paper

The training and evaluation code for the paper is in [`experiments/`](https://github.com/JosieHong/FIDDLE/tree/main/experiments). It is not part of the `msfiddle` package.

## Citation

If you use FIDDLE, please cite:

```
@article{hong2025fiddle,
  title={FIDDLE: a deep learning method for chemical formulas prediction from tandem mass spectra},
  author={Hong, Yuhui and Li, Sujun and Ye, Yuzhen and Tang, Haixu},
  journal={Nature Communications},
  volume={16},
  number={1},
  pages={11102},
  year={2025},
  publisher={Nature Publishing Group UK London}
}
```
