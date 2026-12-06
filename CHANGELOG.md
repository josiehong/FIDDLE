# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The paper's training and evaluation code is now in `experiments/`: `scripts/` is `experiments/scripts/`, `running_scripts/` is `experiments/running_scripts/`, and the conda environment files are in `experiments/`. Run the scripts from the repository root, as before. The `msfiddle` package is unchanged.

### Security

- Model checkpoints are loaded with `torch.load(weights_only=True)`, so a tampered `.pt` file can no longer run code when loaded. The released checkpoints load unchanged. A checkpoint that holds more than state dicts and plain values is refused with a `ValueError` naming the file. The `inference` extra now needs `torch>=1.13`.

## [2.5.1] - 2026-12-05

Easier use from other tools, such as agent skills that pass SIRIUS candidates to FIDDLE. The models are the v2.5.0 ones (`msfiddle-download-models` installs them into `~/.msfiddle/check_point/v2.5.0`, as before), and predictions are unchanged.

### Added

- `predict_batch`, `predict_spectrum` and `predict_from_spectrum` take another tool's candidate formulas per spectrum (`extra_formulas`, any list-like; missing values are skipped), which seed refinement next to FIDDLE's prediction as `predict_mgf --sirius_path` does, without writing an MGF and a SIRIUS table. In `predict_batch`, each record's metadata reports what became of each formula in `external_formulas`: `returned` with its rank, `outside_mass_window`, `not_returned`, `unmodeled_elements` or `invalid_formula`. `outside_mass_window` is judged from the refinement window, not reported by refinement itself ([#18](https://github.com/JosieHong/FIDDLE/issues/18)).
- Each candidate of `predict_batch` lists its `sources` in its metadata: `tcn_prediction`, `external` or `refinement`.
- A collision energy of `Unknown`, which FIDDLE replaces by 40 eV, is now reported: `predict_batch` sets `collision_energy_imputed` in each record's metadata, `predict` and `predict_batch` warn with the number of such spectra, and `validate` marks them with the warning `collision_energy_imputed`.
- `SpectrumRejected` and `REJECTION_REASONS` are exported from `msfiddle`, so callers can catch a rejected spectrum and read its `reason`.
- `msfiddle --version`.

### Fixed

- Reading an MGF file left it open, which raised `ResourceWarning`s in callers.
- msfiddle's warnings (stepped collision energies, unmatched BUDDY or SIRIUS results, a rescore model from another TCN) pointed at a line inside msfiddle when called through `predict_from_mgf` or the other module-level functions; they now point at the caller's line.

## [2.5.0] - 2026-11-25

New Q-TOF, Orbitrap and timsTOF models, trained on the measured precursor m/z (simulated for NIST20 and NIST23, as in the paper) and on MaxMin splits for all three instruments (`running_scripts/train_release_v2.5.sh`). `msfiddle-download-models` installs them from the v2.5.0 release into `~/.msfiddle/check_point/v2.5.0`. On the public benchmarks, FIDDLE's top-1 is 91.2% on CASMI 2016 (92.4% with the v2.4.0 models), 95.0% on CASMI 2017 (87.5%) and 89.0% on EMBL-MCF 2.0 (89.6%); with BUDDY and SIRIUS, 94.0%, 92.5% and 93.0%. On unseen compounds FIDDLE alone gives 77.1%, 94.4% and 80.3%. The documentation's benchmark page has the full figure.

### Added

- `scripts/export_split_manifest.py` writes the timsTOF compound split of a data build (split, InChIKey, spectrum count, source libraries; no spectra), to share on request. The TCN and the rescorer share one split, so the list covers both stages, and test rows from `enveda-np-examples` are the natural-product holdout. The Q-TOF and Orbitrap splits include NIST data and are not exported.

### Changed

- `experiments_test_benchmark.sh` no longer draws `result/benchmarks_all.{csv,png}`; it writes each method's `result/<method>_<benchmark>_eval.csv`, and `experiments_test_benchmark_unseen.sh` draws the one figure, all compounds and unseen ones.
- timsTOF trains on the MaxMin split like Q-TOF and Orbitrap, instead of the scaffold split, so all three test sets are drawn the same way. MaxMin picking makes its data step slower: about 25 minutes for the 181k CASMI 2026 compounds on one fast core, growing with the square of the count. `SPLIT=scaffold` still selects the scaffold split.
- `running_scripts/train_release_v2.4.sh` is now `train_release_v2.5.sh`, the release recipe, with `DATA_TAG=v2.5` by default (data in `data/cl_pkl_v2.5/`, checkpoints `check_point/fiddle_{tcn,rescore}_<instrument>_v2.5_muon.pt`). The v2.4 data (`112026`) encode the theoretical precursor m/z (see Fixed) and must not be reused. The noise, chimeric and unseen-compound scripts default to the v2.5 data and the v2.5.0 manifest (`data/benchmark/unseen_v2.5.0.csv`, written by `experiments_test_benchmark_unseen.sh --rebuild_manifest`). The v2.4.0 manifest is removed; the `v2.4.0` tag keeps it (`git show v2.4.0:data/benchmark/unseen_v2.4.0.csv`).
- The precursor m/z simulation for NIST20 and NIST23 is set in the configs (`simulate_precursor_ppm` in their sections: 10 ppm for Q-TOF, 5 for Orbitrap), so every data build simulates them: `prepare_msms.py` without flags, `train_release_v2.5.sh`, and the NIST23 hold-out (`prepare_msms_nist23.py`), which did not simulate before. `prepare_msms.py --simulate_ppm` overrides the tolerance (0 keeps the library values); `--simulate_datasets` and the release script's `SIMULATE_PPM_*` and `SIMULATE_DATASETS` are gone.

### Removed

- `train_tcn_gpus_cl.py --amp` (fp16 mixed precision): on an H100 it was 6x slower than the fp32 training with TF32 matrix multiplies that the v2.4.0 models used, and every config fits in memory without it. `experiments_test_nist23.sh` now trains its Orbitrap model in fp32 too.
- `running_scripts/train_release_v2.3.sh`, which could no longer reproduce the v2.3.0 models since the precursor m/z fixes.

### Fixed

- Training encoded every spectrum with its theoretical precursor m/z, whatever `use_simulated_precursor_mz` said, while prediction reads `PRECURSOR_MZ`. The TCN's mass input, the precursor-peak removal and the eV-to-NCE conversion therefore saw the exact mass in training and a measured one at test time, and the rescorer learned from candidate lists centred on the exact mass. Training now reads the same field as prediction: `PRECURSOR_MZ`, which is measured, or simulated for NIST20 and NIST23; or `SIMULATED_PRECURSOR_MZ` with `use_simulated_precursor_mz: True`. The v2.4.0 models were trained before this fix, so the simulation of 2.4.0 reached only the test sets; the `.pkl` files need rebuilding and the models retraining.
- `train_release_v2.5.sh` stamped a TCN run that had no split record with the current split and reused it; it now stops instead. The TCN's data workers are forked only on Linux, since forking is unsafe on macOS.
- A repeated `TITLE` whose last spectrum is unusable was not predicted at all, while `validate` said its last spectrum would be. The last usable spectrum of a `TITLE` is now predicted. An empty `TITLE` is rejected as `missing_metadata`, as evaluation already skipped it.
- The simulated NIST precursor error was seeded by title alone, so spectra sharing a title drew the same error; the seed now includes each spectrum's position in the library.
- `--eval` read a repeated `TITLE`'s truth from its last spectrum, even when prediction used an earlier copy because the last was unusable; it now reads the copy prediction kept. `export_split_manifest.py` stops if a split file is missing instead of writing a manifest without it.
- `msfiddle validate` blamed the MGF file for a bad `--config_path`; it now names the config. `predict --eval` exits with a one-line error, not a traceback, when the MGF's truth values cannot be read. `experiments_test_benchmark.sh` rejects unknown arguments, so a typo such as `--fiddle-only` no longer runs BUDDY and SIRIUS.

## [2.4.0] - 2026-11-21

New Q-TOF, Orbitrap and timsTOF models, retrained as the paper describes: the theoretical precursor m/z of NIST20 and NIST23 is replaced by a simulated measured one, with the electron mass fixed (see Fixed), on a fresh data build (`running_scripts/train_release_v2.4.sh`). `msfiddle-download-models` installs them from the v2.4.0 release into `~/.msfiddle/check_point/v2.4.0`. On the public benchmarks, with the same input for both, FIDDLE's top-1 is 92.4% on CASMI 2016 (91.4% with the v2.3.0 models), 87.5% on CASMI 2017 (90.0%, one spectrum of 40) and 89.6% on EMBL-MCF 2.0 (89.0%); the documentation's benchmark page gives the results with BUDDY and SIRIUS and on unseen compounds.

This release includes the changes prepared for 2.3.1, which was not released.

### Added

- `remove_training_compounds.py --manifest_out` saves which benchmark spectra have compounds absent from the training data, and `--manifest` splits by that file instead of the training data. `experiments_test_benchmark_unseen.sh` splits by the release's manifest (`data/benchmark/unseen_v2.4.0.csv`), so the unseen-compound benchmark runs without the training data; where the training data are (`DATA_TAG`, default now `112026`), it splits by them and rewrites the manifest. It draws its figure to `result/benchmarks.png` instead of `docs/_static/benchmarks.png`, so running it no longer changes the documentation.
- `msfiddle validate --test_data <mgf> --instrument_type <type>` checks every spectrum against the model's encoding without loading or downloading checkpoints, prints the counts by rejection reason, and with `--report_path` saves each spectrum's status, reason and message as CSV ([#12](https://github.com/JosieHong/FIDDLE/issues/12)). `predict` runs the same checks and skips exactly the rejected spectra; in verbose mode it prints the counts by reason. `msfiddle.validate_mgf` returns the report as a DataFrame.
- `predict --eval_details` saves one row per spectrum (true formula, top-1 prediction, rank of the true formula, top-k correctness, precursor m/z, adduct, collision energy, peak count) to `<result>_eval_details.csv` and accuracy by precursor m/z, adduct, peak count and NCE to `<result>_eval_groups.csv`, and prints the evaluation coverage ([#13](https://github.com/JosieHong/FIDDLE/issues/13)). `--eval` output is unchanged.
- A troubleshooting page for low accuracy in the documentation, which rules out the installation by reproducing FIDDLE's benchmark results, and a GitHub issue form for low-accuracy reports ([#14](https://github.com/JosieHong/FIDDLE/issues/14)).
- `scripts/download_benchmarks.py` downloads the benchmark data from their original hosts: CASMI 2016 and EMBL-MCF 2.0 from MoNA, looking up the current export in its catalog, and CASMI 2017 from casmi-contest.org. It records the URL, size and SHA-256 of each file in `data/benchmark/manifest.json`, since MoNA re-exports its libraries, and warns when a file differs from the one the documented results were computed from.
- `scripts/check_precursor_origin.py` checks whether a training library's precursor m/z is measured or computed from the structure, by how many spectra sit within rounding of the theoretical m/z. It reads the raw libraries from `--raw_dir` as `prepare_msms.py` does, or from their zip archives, and flags libraries that look computed. Most spectra of NIST20, Agilent, MoNA, GNPS's MassBank export and several CASMI 2026 sources (`pluskal_ms2`, `msdial`, `drug_plus`, `massbank`, `mona`, `spectraverse`) carry computed values, as the paper states for NIST; Waters, most of GNPS and the largest CASMI 2026 source, `enveda-180`, are measured. CASMI 2016 and EMBL-MCF 2.0, from MoNA, have computed precursor m/z as well; CASMI 2017's, taken from its MS1 spectra, is measured.
- `prepare_msms.py --simulate_ppm <ppm>` replaces the precursor m/z of every spectrum of `--simulate_datasets` (default `nist20 nist23`, the training libraries the paper says have theoretical precursor m/z) by the theoretical m/z plus a Gaussian error with a standard deviation of a third of the tolerance, as in the paper. The draws are seeded per spectrum (`--simulation_seed`), so a data build is the same in every run and with any number of workers. `running_scripts/train_release_v2.4.sh` trains the v2.4 models this way (10 ppm for Q-TOF, 5 ppm for Orbitrap; the timsTOF data has no NIST) on a fresh data build (`DATA_TAG=112026`) filtered with the corrected precursor m/z. It trains one instrument after another on two GPUs (`DEVICE_*`, default `0 1`, sized for two 11 GB cards; `PARALLEL=1` runs them at once), and the timsTOF TCN takes steps of 256 with two accumulated, the same effective batch of 512 as before. The TCNs train in fp32 with TF32 matrix multiplies, without `--amp`: on an H100, a training step took 0.36 s with TF32 and 2.3 s with fp16 AMP. `TCN_BATCH_SIZE` and `TCN_GRAD_ACCUM` (`train_tcn_gpus_cl.py --batch_size` and `--grad_accum_steps`) override the config's batch, e.g. 512 x 1 on one large GPU. It appends to each instrument's log, so a resumed run keeps the earlier output.

### Changed

- msfiddle works with NumPy 2, so it installs on Python 3.13 and later; it required NumPy 1.x, which has no releases for those versions. With NumPy 2.5 on Python 3.13, the v2.4.0 models return the same candidates on all three benchmarks as with NumPy 1.26 (rescore scores within 2e-6). CI tests Python 3.10 and 3.13, and NumPy 1.x on one job.
- The installation instructions lead with `pip install "msfiddle[inference]"`, which installs PyTorch, and describe installing a particular PyTorch build first as the alternative.
- The benchmarks are split in two. `experiments_test_benchmark.sh` downloads the data and reports all compounds; it reads no training data, so anyone can run it, and `--fiddle_only` runs FIDDLE alone, without BUDDY and SIRIUS. `experiments_test_benchmark_unseen.sh` reports the compounds absent from the training and validation data (by the release's manifest; see Added) and draws the documentation's figure, all compounds above unseen ones. The figure names the methods as the paper does (FIDDLE w. BUDDY, FIDDLE w. BUDDY & SIRIUS) and labels each bar with its value.
- As in the paper, `casmi2mgf.py` gives CASMI 2016 and CASMI 2017 spectra the theoretical m/z plus a Gaussian error with a standard deviation of a third of `--simulate_ppm` (5, the paper's Orbitrap setting) and `--simulate_ppm_casmi2017` (10, its Q-TOF setting), drawn with a fixed `--seed`, and keeps the library value as `LIBRARY_PRECURSOR_MZ` (`msfiddle.utils.msms_utils.simulate_precursor_mz`). Every method gets the simulated value, and each conversion gives the same file. EMBL-MCF 2.0 keeps its library value, which is computed too (`embl2mgf.py --simulate_ppm` simulates it).
- EMBL-MCF 2.0 is predicted with the Orbitrap release config instead of `fiddle_tcn_embl.yml`'s 50 ppm window. Its larger precursor mass errors, the reason for that window, came from the electron mass error: EMBL's compounds are smaller, and the error was 549 ppm divided by the m/z.
- `filter_spec` draws the `simulated_precursor_mz` it writes with a generator seeded per spectrum instead of numpy's global state, so preprocessing gives the same file every time.

### Fixed

- RDKit 2026.9.2 fails in `MurckoDecompose` ("bad any cast"), which the timsTOF scaffold split uses; `setup.py` excludes that version.
- `experiments_test_benchmark_unseen.sh` takes `--fiddle_only`; after a FIDDLE-only run it failed reading the BUDDY and SIRIUS results. It now splits by the release's manifest even where the training data are; `--rebuild_manifest` splits by the training data and rewrites the manifest.
- `remove_training_compounds.py` marked manifest rows unseen by title, so a training compound sharing a title with an unseen one was marked unseen too. The v2.4.0 manifest has no shared titles and is unchanged.
- The simulated precursor m/z of the EMBL and CASMI conversions left `ppm` and `PEPMASS` at the library values.
- Reading SIRIUS results from XLSX without `openpyxl` installed now says what to install.
- `train_release_v2.4.sh` reused checkpoints trained on another `SPLIT` with the same `DATA_TAG`; it now stops.
- `train_tcn_gpus_cl.py --batch_size` below 4 gave a validation batch of 0.
- `check_precursor_origin.py` crashed on a zip without the requested file and on a library with no valid mass comparison.
- `precursor_mz_calculator` and `mass_calculator` left out the electron mass: an `[M+H]+` ion was given a hydrogen atom (1.007825 Da) instead of a proton (1.007276 Da), so every theoretical precursor m/z, and the neutral mass refinement searches around, was 0.55 mDa off (about 1.8 ppm at m/z 300; beyond the 5 ppm Orbitrap window below about m/z 110). This affected the refinement window, the ppm filters of preprocessing, the simulated precursor m/z and `check_precursor_error.py`, and benchmark and preprocessing results change with the fix. Data preprocessed before it carries the shifted `ppm` and `simulated_precursor_mz` values. With realistic precursor mass error, the offset pushed the true formula out of the Orbitrap window often: with the same models and input, the fix raises FIDDLE's top-1 from 83.7% to 91.4% on CASMI 2016, from 68.3% to 82.5% on its unseen compounds, and from 73.4% to 88.3% on EMBL-MCF 2.0.
- `predict` and `--eval` read MGF files with pyteomics' indexed reader, which drops spectra without a `TITLE` and all but the last of a repeated `TITLE` without saying so. They now read every spectrum, and `validate` reports those as `missing_metadata` and `duplicate_id`; the spectra predicted and evaluated are the same as before.
- A non-numeric `PRECURSOR_MZ` stopped `predict` with an error, as did a zero one; such spectra, and negative ones, are now skipped as `invalid_precursor_mz`. A peak with a negative m/z was binned among the highest m/z; such spectra are skipped as `invalid_peaks`.
- `scripts/run_buddy_sirius.py` read the MGF file with the same indexed reader.
- `scripts/train_tcn_gpus_cl.py` on Python 3.14, which starts DataLoader workers with forkserver on Linux: the whole training set was pickled to every worker at every epoch, which was slow and held a copy per worker (the Orbitrap training ran out of memory). The workers are now forked once per run. The per-step error lists were rebuilt at every step, which took time quadratic in the epoch length; they are now extended.
- `fiddle_tcn_casmi.yml` set `use_simulated_precursor_mz: True`, so CASMI 2017 was predicted from a precursor m/z drawn at random around the true molecule's m/z instead of the measured one: it gave FIDDLE information from the answer that BUDDY and SIRIUS did not get, and changed with every conversion of the data. It now reads `PRECURSOR_MZ`, like the other benchmarks, which every method is given (for CASMI 2017, a seeded simulated value; see Changed).

- The demo spectra (`msfiddle/demo/input_msms.mgf`, from EMBL-MCF 2.0) give their collision energy as NCE (`50 nce`). They had a bare `50.0`, which is read as eV and turned into an NCE several times too high.

## [2.3.0] - 2026-10-24

### Added

- timsTOF as a third instrument type, with released checkpoints (`--instrument_type timstof`, `MsFiddlePredictor(instrument_type="timstof")`, `msfiddle/config/fiddle_tcn_timstof.yml`). `prepare_msms.py --dataset casmi2026 --instrument_type timstof` reads the Enveda CASMI 2026 `train.parquet` (or the Enveda-180 deposit) through `msfiddle.utils.casmi2026`, keeping the timsTOF libraries, and `train_release_v2.3.sh` trains the timsTOF models as a third parallel job (`INSTRUMENTS` selects the jobs), holding out the `enveda-np-examples` library as the test set. The timsTOF model settings equal the Q-TOF ones, so `TIMSTOF_TRANSFER_FROM` can fine-tune from a Q-TOF checkpoint instead.
- `prepare_msms.py --split {random,maxmin,scaffold}` (`--maxmin_pick` still means `maxmin`): a Bemis-Murcko scaffold split for libraries too large for MaxMin picking; `--holdout_lib` sends every compound of a source library to the test set; `--max_spectra_per_compound` thins a library.
- `encoding.stepped_collision_energy` (`drop`, the default, or `mean`): with `mean`, spectra merged over several collision energies (`20,40,60`) are encoded at the mean energy instead of being skipped, in preprocessing, the MGF dataset and the prediction API.
- The formate adduct `[M+CH2O2-H]-` (also spelled `[M+FA-H]-`, `[M+HCOO]-`), folded into `[M-H]-` like the other neutral adducts.
- `running_scripts/train_release_v2.3.sh`: builds the data with validation sets, trains both TCNs and rescorers (several seeds, keeping the best by validation top-1) and evaluates on the test sets.
- `prepare_msms.py --report_only` loads and filters the raw libraries and reports what each dataset keeps and drops, including isotope-peak precursors and stepped collision energies, without the split, encoding or output files.
- Isotope-error search ([#8](https://github.com/JosieHong/FIDDLE/issues/8)): `post_processing.isotope_errors` (default `[0]`) lists 13C isotope offsets k to refine at, for precursors read from the M+k isotope peak, and `isotope_penalty` (default 0.5) is subtracted from the rescore per unit of k. Results gain `Isotope Shift (k)` columns when enabled. `prepare_augment_rescore.py` adds the candidates found at those offsets as decoys, so the rescorer is trained on them.
- `msfiddle.settings.load_config`: every config is read through it. It fills defaults, rejects invalid post-processing settings, and warns when a dataset's `ppm_tolerance` is wider than `mass_tolerance`.
- `scripts/run_buddy_sirius.py` runs msbuddy and SIRIUS on an MGF file. It writes their input with `PEPMASS`, `CHARGE` and `ION` from `PRECURSOR_MZ` and `PRECURSOR_TYPE`, the fields both tools read the precursor from, without the true structure and formula, which SIRIUS would take as the answer, and with `ION` as the only field starting with `ION`, since SIRIUS reads `IONMODE=P` as the adduct `[M+P]+`. It stops when SIRIUS writes no results. `running_scripts/install_buddy.sh` and `install_sirius.sh` install the tools, and `running_scripts/compare.sh` runs FIDDLE alone, with BUDDY, and with BUDDY and SIRIUS for each experiment. The experiment scripts run BUDDY and SIRIUS through it again.
- `scripts/check_precursor_error.py` classifies each spectrum's precursor mass error as within tolerance, a 13C isotope peak, or other, and flags spectra within tolerance on the m/z but not on the neutral mass. Preprocessing reports isotope-peak precursors as `isotope_error` instead of `ppm_tolerance`; they are still dropped.
- The experiment scripts take `MODEL_TAG` to evaluate locally trained checkpoints (`check_point/fiddle_{tcn,rescore}_<instrument>_<MODEL_TAG>.pt`) instead of the released ones, and the noised and chimeric scripts take `DATA_TAG` for the matching test sets.
- Rescore checkpoints record a hash of the weights of the TCN they were trained with, and prediction warns when it is given a different TCN, whose embeddings the rescore model cannot read.
- A step-by-step guide in the documentation to running BUDDY and SIRIUS on your own data and comparing FIDDLE alone, with BUDDY, and with both.
- A benchmarks page in the documentation, and `scripts/remove_training_compounds.py`, which removes the compounds of a model's training data from benchmark MGF files. `experiments_test_benchmark.sh` reports each benchmark on all compounds and on the unseen ones, and runs each with the models of its instrument: the Orbitrap models for CASMI 2016 and EMBL-MCF 2.0, which were measured on Orbitraps, and the Q-TOF models for CASMI 2017. `fiddle_tcn_embl.yml` follows the Orbitrap model settings with a wider refinement window.

### Changed

- Training uses a validation set, so the test set is used only for the final evaluation. `prepare_msms.py` (and `prepare_msms_nist23.py`) hold out a share of the training compounds (`--val_ratio`, default 0.1) as `*_val.pkl`/`.mgf`; the test set is the same as without it. `train_tcn_gpus_cl.py` early-stops and picks its checkpoint on `--val_data` (it was `--test_data`, which made the test set choose the model). `prepare_augment_rescore.py` builds validation pairs from the validation set (`--val_data`) and no longer builds test pairs, and `train_rescore.py` picks checkpoints by top-1 on them (`--val_data`) instead of pair AUC on test pairs; pair-level AUC barely changes between retrains whose top-1 differs by several points. The rescore learning rate halves after `train_rescore.patience` (3) stalled epochs.
- The refinement window `mass_tolerance` is in ppm of the precursor m/z, the unit of the data filters' `ppm_tolerance`, and is converted to each adduct's neutral mass ([#9](https://github.com/JosieHong/FIDDLE/issues/9)). It used to be ppm of the neutral mass, so for adducts lighter than their ion, such as small `[M+Na]+`, spectra the filter admitted could fall outside the window. The CASMI and EMBL configs' windows are raised to their filters' tolerances (10 and 50 ppm), which changes those benchmark results. Rescore training pairs use the same window.
- With the default `encoding.stepped_collision_energy: drop`, spectra with a stepped or ranged collision energy (`HCD (NCE 20-30-40%)`, `30-50 eV`) are skipped with one warning that gives the count, where `predict` used to drop them without saying why; `predict_from_spectrum` raises a clear error. Preprocessing reports how many it drops. The Q-TOF and Orbitrap models were trained on single-energy spectra, so their configs keep `drop`; the timsTOF config sets `mean`, which encodes such spectra at their mean energy. ([#7](https://github.com/JosieHong/FIDDLE/issues/7))
- BUDDY and SIRIUS results are looked up by spectrum ID through an index, not by scanning the whole table for every spectrum. Results are unchanged.
- Each instrument's TCN and rescore model are released in one zip, `fiddle_<instrument>.zip`, so the pair that belongs together is always downloaded together. `msfiddle download` and `msfiddle-download-models` take `--instruments` instead of `--models`, and `download_models(instruments=...)` instead of `models=`; the checkpoint files on disk keep their names. `package_release_checkpoints.py` packages per instrument and adds the TCN hash to older rescore checkpoints.

### Fixed

- Preprocessing dropped every spectrum of a library passed in as a one-pass MGF reader: `filter_spec` read its input twice, and the second pass was empty. One Q-TOF training library was affected; data built since the August 2026 preprocessing speed-up, including the 2.2 release data, lacks its spectra.
- Resuming TCN training reset the learning rate to its initial value, discarding the halvings restored with the optimizer state.
- fp32 TCN training skips a step with NaN or infinite gradients, as AMP training already did, and stops with a message when the validation error turns NaN.
- SIRIUS 6 results were not matched to their spectra unless the MGF had a `FEATURE_ID`: the summaries identify spectra by a mapping ID that adds an internal ID and the source to the title, so SIRIUS added no candidates. msfiddle now recovers the title from it, and `predict` warns when no BUDDY or SIRIUS result matches a spectrum. `run_buddy_sirius.py` and the docs set `FEATURE_ID` to the title.
- A BUDDY or SIRIUS candidate with an element FIDDLE does not model, such as Si, stopped prediction with a `KeyError`; such candidates are now skipped.
- `embl2mgf.py` writes EMBL-MCF 2.0 collision energies as NCE (`50 nce`). They are normalized energies, but the bare number it wrote was read as eV and turned into an NCE several times too high.
- `run_buddy_sirius.py` clears its earlier outputs first: SIRIUS adds to an existing project, so results from an earlier MGF were pooled in.

### Removed

- `running_scripts/train_release_v2.2.sh`, replaced by `train_release_v2.3.sh`.
- `scripts/train_tcn_gpus.py`; `scripts/train_tcn_gpus_cl.py` trains the TCN.
- `--test_title_list` in `prepare_msms.py` and `prepare_msms_nist23.py`, which nothing used.
- Unused imports and a duplicate collision-energy pattern in the package, and the manual test scripts at the end of the `msfiddle/utils` modules.

## [2.2.1] - 2026-10-19

### Added

- `msfiddle` subcommands: `predict`, `download` and `paths`. Arguments without a subcommand still go to `predict`, `python -m msfiddle` works without installing, and `msfiddle-download-models` / `msfiddle-checkpoint-paths` remain as aliases.
- `msfiddle predict --eval`: after predicting, report top-k accuracy per spectrum and per compound against the input MGF's SMILES or FORMULA fields, and save it as `<result>_eval.csv`.
- `--num_workers` for `msfiddle predict` and `num_workers` for `predict_mgf` / `predict_from_mgf`: formula refinement in parallel processes, with identical results.

### Changed

- Research evaluation uses the package CLI (`python -m msfiddle predict --eval`), so reported accuracy comes from the same code users run. `scripts/run_fiddle.py` and `scripts/eval_topk.py` are removed. The package computes the neutral mass from the full-precision precursor m/z, which can swap a decoy candidate at the edge of the mass window; top-k accuracy is unchanged on a 300-spectrum check.
- New FIDDLE logo, with a dark-mode variant, in the README and docs. The README opens with a quick start.
- Faster rescoring: the rescorer's spectrum embedding is computed in the batched model pass, not once more per spectrum. `predict` shows a "Rescore" progress bar. `scripts/train_rescore.py` also embeds each spectrum once, not once per candidate pair.
- The experiment scripts in `running_scripts/` run again: they called scripts and flags that no longer existed. The benchmark, chimeric and noise experiments use the released models, and the NIST23 experiment trains on its own split. The BUDDY and SIRIUS runner steps are removed; FIDDLE + BUDDY runs read existing BUDDY output.

### Fixed

- Evaluation scored spectra with neutral-loss adducts (`[M+H-H2O]+`, `[M-H-H2O]-`, `[M+NH4]+`, `[M+H-NH3]+`, `[M-H-CO2]-`, ...) against the test .pkl target, which is the formula without the neutral loss, while predictions are the intact molecule. Every such spectrum counted as wrong, which affects Orbitrap more than Q-TOF. Evaluation now uses the MGF's SMILES or FORMULA. Accuracies reported for 2.2.0 and earlier are therefore too low; comparisons between models evaluated the same way are unaffected.
- `prepare_augment_rescore.py` built rescore training pairs from the .pkl target, which folds neutral losses into the formula (candidates around M - H2O, positives M - H2O for `[M+H-H2O]+`), while inference rescores candidates around the intact molecule. Pairs are now built for the intact molecule, using each compound's SMILES. Spectra without neutral losses keep the same positives. Rescore models retrained on the corrected pairs performed on par with the 2.2.0 ones, so 2.2.1 keeps the 2.2.0 checkpoints.

### Removed

- `msfiddle.test_step` and `msfiddle.rescore_candidates`, unused leftovers of the pre-API CLI.
- `scripts/analyze_count_ambiguity.py`.
- `running_scripts/experiments_demo.sh` and `experiments_ablation_study.sh`, which depended on removed scripts and configs, with `scripts/prepare_msms_ablation.py` and `prepare_msms_ablation_ins.py`.
- `running_scripts/train_released_models.sh`, `train_release_v2.1.sh` and `scripts/balance_ce_cap.py`; `train_release_v2.2.sh` trains the current models.
- `scripts/plot_training_log.py` and `scripts/test_caffeine.py`.
- Unused `ce2nce` and `exceed_refine_atom_limit` utilities.

### Known issues

- The Orbitrap refinement window is 5 ppm. For small molecules (below about 200 Da), a precursor error under 1 mDa can exceed 5 ppm, and the true formula is then not generated. Widening the window to 20 ppm lowered held-out accuracy, so it stays at 5 ppm until a ppm-plus-absolute tolerance is added.

## [2.2.0] - 2026-10-18

### Added

- `msfiddle/optim.py`: Muon optimizer (momentum + Newton-Schulz orthogonalisation) for the TCN's matrix weights, with AdamW for biases, weight-norm gains and embeddings. CL training now uses it.
- Gradient accumulation for CL training (`grad_accum_steps` in the config), so an effective batch of 512 fits on 11 GB GPUs.
- `scripts/plot_training_log.py`: plots a training log and estimates the remaining time.
- `scripts/analyze_count_ambiguity.py`: error anatomy (exact / H-only / heavy-atom) of a result CSV.

### Changed

- Formula refinement: the best-first search is replaced by a complete bounded enumeration of every formula within the caps, ranked by heavy-atom edit distance from the prediction and then mass error. Faster, and the true formula reaches the candidate set more often.
- Post-processing configs: S/P refinement caps, `top_k` 10 → 20 for both instruments, Orbitrap `mass_tolerance` 20 → 5 ppm to match the data filters.
- Training: fused Siamese forward pass, optional mixed precision (`--amp`), cuDNN autotuning, ReduceLROnPlateau instead of StepLR, and early stopping on validation MAE with a minimum-epoch floor and a rolling last-epoch checkpoint.
- Preprocessing: faster binning, O(n) pair generation, and parallel filtering/encoding.
- Pre-trained checkpoints: from 2.2 on, each minor version downloads from its own release tag (`v2.2.0`), and the local cache is keyed by that tag (`~/.msfiddle/check_point/v2.2.0/`), so upgrading never silently reuses older weights. Run `msfiddle-download-models` after upgrading.
- Released Q-TOF and Orbitrap models retrained from scratch with Muon on rebuilt data, with rescore models retrained on enumeration-generated candidates.
- Merged the [msfiddle](https://pypi.org/project/msfiddle/) PyPI package repository into this repo. The `msfiddle/` package directory is now the single source of truth for the shared core (`model_tcn.py`, `dataset.py`, `utils/`, `config/`, `demo/`); the research scripts import from it and the former top-level copies are removed. Packaging (`setup.py`), docs (readthedocs), package tests, and the PyPI publish workflow now live here. Pre-merge package release history is appended at the bottom of this file.
- The package picks up fixes that had only landed on the research side: `fast_mass` refinement speedup, the `generate_ms` per-bin m/z fix, the Python 3.11 `random.sample` fix, and the halogen-extended refinement configs.
- `msfiddle/utils/refine_utils.py`: refinement search internals optimised (deque frontier with O(1) membership, `f0_list` parsed once per call, hydrogen adjustment without string round-trips) — ~3.4× faster, output verified identical against the previous implementation on 400 randomised cases.
- Research scripts moved from the repo root into `scripts/` (shell drivers stay in `running_scripts/`, with paths updated). Each script bootstraps the repo root onto `sys.path` and the conda environments now install the package in editable mode, so `msfiddle` imports resolve regardless of working directory; scripts should still be run from the repo root so their relative default paths resolve.

### Fixed

- Preprocessing: contrastive augmentation paired the wrong spectra when `noised_times >= 2`; precursor-isotope removal stepped downward and deleted real fragments; the NCE feature mixed fraction and percent scales; `[M+H-2H2O]+` losses were unparsed (formula labels off by 2 H2O); GNPS adduct handling dropped or corrupted some spectra; plus crash guards for missing molecules, SDF properties, unsupported adducts and peaks at exactly `max_mz`.
- `dataset.py`: padding no longer upcasts spectra to float64, halving the training set's memory.
- `prepare_augment_rescore.py`: each split is loaded once instead of twice.

### Removed

- The Poisson count-likelihood formula loss and `--formula_loss`: an ablation on the rebuilt data showed MSE ahead at every k, so MSE is the only loss.

## [2.1.0] - 2026-06-13

### Added

- `eval_topk.py`: top-1..top-K formula accuracy from a `run_fiddle` result CSV and a test set, reported both per spectrum (micro) and per compound (macro, each compound weighted equally — robust to replicate-rich compounds).
- `tests/test_generate_ms.py`: first pytest in the repo; regression tests for the spectral-binning m/z channel.
- `running_scripts/experiments_release_v2.1.sh`: end-to-end maxmin rebuild + evaluation of both release models (Q-TOF + Orbitrap) on the corrected pipeline.
- `logs/experiment_v3.md`: experiment notes for this cycle (training-set composition, precursor-isotope feasibility, halogen reachability/rescoring, efficiency).

### Changed

- `config/fiddle_tcn_qtof.yml`, `config/fiddle_tcn_orbitrap.yml`: refinement search space extended with halogens (`refine_atom_type` now `C/O/N/H + Cl/Br/F/I`) and candidate budget widened (`top_k` 5 → 10), so halogenated formulas are reachable and not crowded out of the returned set. On the Q-TOF release split this raises chlorine top-1 from 3.4% to ~26% while preserving overall accuracy (~70%).
- `utils/refine_utils.py`: monoisotopic mass in the refinement search now uses a memoised `fast_mass` (~19× faster), numerically identical to the previous implementation up to floating-point summation order (far below the ppm acceptance window).
- `utils/pkl_utils.py` (`generate_ms`): the per-bin representative-m/z channel now records the m/z of the most intense peak in each bin (previously a dead branch left it identically zero). Not consumed by the current model.
- Released Q-TOF and Orbitrap models retrained on the corrected pipeline.

### Fixed

- `prepare_msms.py`: replaced the O(n²) train/test partition (linear membership tests) with set lookups; made the train/test split reproducible by sorting the deduplicated compound list (hash-randomised set iteration previously made splits differ run-to-run even with a fixed seed).
- `utils/msms_utils.py`: the `[M-H2O-H]-` adduct is now handled (treated as equivalent to `[M-H-H2O]-`); it was accepted by the data filter but unrecognised by the m/z calculator, which crashed preprocessing.
- `train_tcn_gpus.py`, `train_tcn_gpus_cl.py`: early-stop best-metric initialisation changed from `0` to `-1` (`best_formula_acc`, `best_formula_wo_acc`), so a first epoch with 0 accuracy counts as an improvement instead of spuriously incrementing the early-stop counter at epoch 1.

## [2.0.0] - 2026-03-23

### Added

- `test_caffeine.py`: inference scripts for caffeine (C8H10N4O2) GNPS spectra.
- `running_scripts/retrain_031826.sh`: end-to-end retraining script for both Orbitrap and Q-TOF (031826 data).
- `train_rescore.py`: Siamese rescore trainer. Freezes the TCN spectrum encoder; trains `FormulaEncoder` + `RescoreHead` with BCE loss. Checkpoint stores `formula_encoder_state_dict` and `rescore_head_state_dict`.
- `prepare_augment_rescore.py`: unified rescore data preparation script. Takes the TCN train and test sets directly, runs inference on both, and augments the train split — capping positives per formula (`--pos_cap`), generating cross-spectrum negatives within a precursor m/z window (`--tolerance` ppm), and downsampling to 1:1 positive:negative ratio. Formula refinement is parallelised via `multiprocessing.Pool` (`--num_workers`). The test split is saved without augmentation.
- `model_tcn.py`: added `FormulaEncoder` (atom-count vector → 512-dim L2-normalised embedding) and `RescoreHead` (element-wise product `z_spec ⊙ z_form` → scalar logit).
- `environment_mac.yml` for macOS ARM64 (Apple Silicon) setup.
- Docstrings added across `model_tcn.py`, `dataset.py`, `utils/mol_utils.py`, `utils/msms_utils.py`, `utils/pkl_utils.py`, and `utils/refine_utils.py`.

### Changed

- `train_rescore.py`, `run_fiddle.py`: replaced `FDRNet`-based reranking with the Siamese rescore architecture. Output CSV columns renamed from `FDR (k)` to `Rescore (k)`.
- Rescore pipeline (`train_rescore.py`, `run_fiddle.py`, `test_caffeine.py`): `env[:, 0]` (precursor m/z) is zeroed before the spectrum encoder to prevent the model from learning a mass-based frequency prior.

### Removed

- `model_tcn.py`: removed `FDRNet` class.

### Fixed

- `config/fiddle_tcn_orbitrap.yml`: added `'ftms'` to the `gnps_orbitrap` instrument allowlist. Orbitrap dataset expanded to 28,751 training / 3,195 test compounds.
- `prepare_augment_rescore.py`, `run_fiddle.py`: `refine_atom_type` is now extended with atoms present in the predicted formula before calling `formula_refinement`, ensuring the refinement search space at training time matches inference.
- `train_tcn_gpus_cl.py`: fixed result export loading from `resume_path` instead of `checkpoint_path`.
- `train_tcn_gpus_cl.py`: embeddings are L2-normalized before contrastive loss; gradient clipping added (`max_norm=1.0`); division by zero in H/C ratio target fixed (`y[:, 0].clamp(min=1)`); checkpoint saved only when `formula_acc` (with H) improves.
- `model_tcn.py`: multi-scale feature collection now uses `isinstance(layer, TemporalBlock)` instead of `i % 2 == 0`.

## [1.1.0] - 2025-08-20

### Added

- Ablation study scripts (`prepare_msms_ablation.py`, `prepare_msms_ablation_ins.py`) and corresponding running scripts for systematic evaluation of model components.
- Chimeric spectra experiment (`prepare_msms_chimeric.py`, `running_scripts/experiments_test_chimeric.sh`) to evaluate robustness to co-eluting compounds.
- Noised spectra experiment (`prepare_msms_noised.py`, `running_scripts/experiments_test_noised.sh`) to evaluate robustness to spectral noise.
- Demo training and evaluation script (`running_scripts/experiments_demo.sh`).

## [1.0.0] - 2024-11-26

### Added

- Initial FIDDLE version.

---

# msfiddle package (pre-merge history)

Releases of the `msfiddle` PyPI package while it lived in its own repository (`josiehong/msfiddle`, now merged here).

## [2.1.0] - 2026-06-05

### Added
- Accept native/original BUDDY/msbuddy output for `--buddy_path` (and the Python API): an `msbuddy_result_summary.tsv` file, or the full output directory. When the directory contains per-query `formula_results.tsv` files (msbuddy `-d`), their per-candidate FDR scores are used for ranks 2–5.
- Accept native/original SIRIUS formula summaries for `--sirius_path` (and the Python API): a `formula_identifications` file (TSV/CSV/XLSX) or a SIRIUS summary output directory.

### Deprecated
- The msfiddle-normalized BUDDY and SIRIUS CSV formats are deprecated and will be removed in 3.0.0. Pass native/original msbuddy or SIRIUS output instead. Loading a normalized CSV now emits a `DeprecationWarning`.

## [2.0.1] - 2026-05-02

### Added
- Added `MsFiddlePredictor` for reusable Python inference with single-spectrum, batch, and MGF prediction methods.
- Added `predict_from_spectrum`, `predict_batch_from_spectra`, and `predict_from_mgf` convenience APIs.
- Added the optional `inference` extra for installing PyTorch with `pip install "msfiddle[inference]"`.

### Changed
- Refactored the CLI to use the shared predictor internals while preserving the existing command-line interface and CSV output shape.
- Deferred checkpoint warnings/errors until prediction instead of warning during import.
- Set package metadata to require Python 3.8+, matching the existing pandas 2 dependency.
- Derived checkpoint downloads from the package major version, so all `2.*.*` releases use the FIDDLE `v2.0.0` checkpoint assets.

## [2.0.0] - 2026-03-23

### Changed
- Replaced `FDRNet` with a Siamese-style rescoring architecture: new `FormulaEncoder` (MLP → L2-normalised embedding) and `RescoreHead` (element-wise product → scalar logit) classes in `model_tcn.py`
- Renamed `FDRDataset` → `RescoreDataset` in `dataset.py` and updated references from `prepare_fdr.py` to `prepare_rescore.py`
- Renamed `train_fdr` config section to `train_rescore` across all four config YAMLs
- Reduced `early_stop_step` from 10 to 5 in Orbitrap and Q-TOF training configs

### Added
- `formula_dim: 64` parameter added to Orbitrap and Q-TOF model configs

## [0.1.0] - 2025-03-20

### Added
- Initial release
- Chemical formula prediction from tandem mass spectra (MS/MS) using pre-trained TCN models
- Support for Orbitrap and Q-TOF instrument types
- Formula refinement with confidence scoring (FDR)
- Integration with BUDDY and SIRIUS results
- `msfiddle` CLI for running predictions
- `msfiddle-download-models` CLI for downloading pre-trained model weights
- `msfiddle-checkpoint-paths` CLI for inspecting model locations
- Demo data for quick testing (`--demo` flag)
