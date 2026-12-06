# Reproduce the paper

Training and evaluation code for the paper. It is not part of the `msfiddle` package on PyPI. Run everything from the repository root (`FIDDLE/`), not from this folder.

- `scripts/`: Python scripts for data preparation, training, evaluation and plotting
- `running_scripts/`: shell drivers that run the experiments end to end
- `environment.yml`, `environment_mac.yml`: the research environment (the second for Apple Silicon)

1. Create the environment with [Anaconda](https://docs.anaconda.com/anaconda/install/) (use `experiments/environment_mac.yml` on Apple Silicon):

```bash
conda env create -f experiments/environment.yml
```

2. (optional) Install [BUDDY](https://github.com/Philipbear/msbuddy) and [SIRIUS](https://v6.docs.sirius-ms.io/) for the comparison experiments. SIRIUS needs a free account; log in once as `install_sirius.sh` prints at the end.

```bash
bash experiments/running_scripts/install_buddy.sh
bash experiments/running_scripts/install_sirius.sh
```

3. Download the models into `./check_point/`, where the scripts expect them:

```bash
msfiddle download -d ./check_point
```

| Script | Description |
|---|---|
| `experiments/running_scripts/train_release_v2.5.sh` | Build the data, train the release models (TCN and rescore) for Q-TOF, Orbitrap and timsTOF and evaluate them; `INSTRUMENTS=timstof` runs one of them. As in the paper, the precursor m/z of NIST20 and NIST23, computed from the structure, is replaced by the theoretical m/z plus a seeded Gaussian error. timsTOF trains on the Enveda CASMI 2026 library at `data/origin/casmi2026/train.parquet` |
| `experiments/running_scripts/experiments_test_benchmark.sh` | Evaluate on external benchmarks (CASMI 2016, CASMI 2017, EMBL-MCF 2.0) |
| `experiments/running_scripts/experiments_test_nist23.sh` | Train and evaluate with compounds new in NIST23 held out |
| `experiments/running_scripts/experiments_test_chimeric.sh` | Evaluate on chimeric spectra |
| `experiments/running_scripts/experiments_test_noised.sh` | Evaluate on spectra with added noise peaks |

The benchmark, chimeric and noise experiments use the released models; the chimeric and noise ones also need the data those models were trained on.

To train from scratch, see `experiments/scripts/train_tcn_gpus_cl.py` and `experiments/scripts/train_rescore.py` with the configs in [`msfiddle/config/`](https://github.com/JosieHong/FIDDLE/tree/main/msfiddle/config).
