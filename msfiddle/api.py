"""Public prediction API for msfiddle."""

from __future__ import annotations

import math
import os
import pickle
import re
import sys
import time
import warnings
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pyteomics import mgf

from .settings import load_config
from .download import download_models as download_pretrained_models
from .download import get_checkpoint_dir
from .external_results import load_buddy_results, load_sirius_results
from .utils.mol_utils import (
    ATOMS_INDEX,
    formula_to_dict,
    formula_to_vector,
    vector_to_formula,
)
from .utils.msms_utils import (
    isotope_mass_shift,
    mass_calculator,
    precursor_window_da,
)
from .utils.pkl_utils import (
    UNKNOWN_COLLISION_ENERGY,
    UNKNOWN_COLLISION_ENERGY_EV,
    generate_ms,
    is_stepped_collision_energy,
    parse_collision_energy,
    precursor_mz_key,
    resolve_collision_energy,
    unify_precursor_type,
)
from .utils.refine_utils import (
    ISOTOPE_MASS,
    fast_mass,
    format_formula,
    formula_refinement,
    parse_formula,
)

_INSTRUMENT_TYPES = {"orbitrap", "qtof", "timstof"}
_NEUTRAL_FORMULAS = ("CH4O2", "CH2O2", "H2O", "NH3", "CO2")


UNKNOWN_COLLISION_ENERGY_WARNING = (
    f"collision energy is {UNKNOWN_COLLISION_ENERGY!r}, so FIDDLE assumes "
    f"{UNKNOWN_COLLISION_ENERGY_EV} eV; give the measured energy where it is known"
)

# Why a spectrum is left out of prediction. predict and validate share them.
REJECTION_REASONS = (
    "missing_metadata",
    "duplicate_id",
    "invalid_precursor_mz",
    "unsupported_adduct",
    "insufficient_peaks",
    "invalid_peaks",
    "peak_mz_out_of_range",
    "stepped_collision_energy",
    "invalid_collision_energy",
    "encoding_failure",
)


class SpectrumRejected(ValueError):
    """A spectrum the model cannot take; ``reason`` is one of REJECTION_REASONS."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass
class _EncodedSpectrum:
    id: str
    precursor_type: str
    precursor_mz: float
    collision_energy: str
    spec: np.ndarray
    env: np.ndarray
    neutral_add: np.ndarray
    # True when COLLISION_ENERGY was 'Unknown' and the parser assumed 40 eV
    collision_energy_imputed: bool = False


@dataclass
class _SpectrumCheck:
    index: int
    id: str
    status: str  # ok, warning or rejected
    reason: str
    message: str
    value: str = ""  # the offending metadata value, for summaries

    @classmethod
    def rejected(cls, index, id, reason, message, value=""):
        return cls(index, id, "rejected", reason, message, value)


def _resolve_duplicate_titles(results, titles):
    """Keep the last valid spectrum of each repeated TITLE, as predicted, and
    reject its other valid copies as duplicate_id. Copies rejected for another
    reason keep that reason."""
    counts: dict[str, int] = {}
    last_valid: dict[str, int] = {}
    for idx, title in enumerate(titles):
        counts[title] = counts.get(title, 0) + 1
    for encoded, check in results:
        if encoded is not None:
            last_valid[check.id] = check.index
    resolved = []
    for encoded, check in results:
        n = counts[check.id]
        if encoded is None or n == 1:
            resolved.append((encoded, check))
        elif last_valid[check.id] != check.index:
            resolved.append(
                (
                    None,
                    _SpectrumCheck.rejected(
                        check.index,
                        check.id,
                        "duplicate_id",
                        f"TITLE {check.id!r} is repeated; a later spectrum "
                        "with it is predicted",
                    ),
                )
            )
        else:
            message = (
                f"TITLE {check.id!r} is shared by {n} spectra; only this one "
                "is predicted"
            )
            resolved.append(
                (
                    encoded,
                    _SpectrumCheck(
                        check.index,
                        check.id,
                        "warning",
                        ";".join(filter(None, [check.reason, "duplicate_id"])),
                        "; ".join(filter(None, [check.message, message])),
                    ),
                )
            )
    return resolved


@dataclass
class _ModelPrediction:
    spectrum: _EncodedSpectrum
    vector_string: str
    pred_formula: str
    pred_mass: float
    pred_atom_count: float
    pred_hc_count: float
    prediction_time: float
    # L2-normalised embedding with precursor m/z zeroed, as the rescorer sees it
    rescore_embedding: np.ndarray | None = None


class MsFiddlePredictor:
    """Reusable predictor for msfiddle formula inference.

    Instantiate this class once in long-running Python applications to avoid
    loading model checkpoints for each spectrum.
    """

    def __init__(
        self,
        *,
        instrument_type: str = "orbitrap",
        device: str | int | Sequence[int] | None = "cpu",
        no_cuda: bool = False,
        config_path: str | os.PathLike[str] | None = None,
        resume_path: str | os.PathLike[str] | None = None,
        rescore_resume_path: str | os.PathLike[str] | None = None,
        download_models: bool = False,
        batch_size: int = 32,
        verbose: bool = False,
    ) -> None:
        self.instrument_type = _normalize_instrument_type(instrument_type)
        self.requested_device = device
        self.no_cuda = no_cuda
        self.download_models = download_models
        self.batch_size = _validate_batch_size(batch_size)
        self.verbose = verbose

        package_dir = Path(__file__).resolve().parent
        self.config_path = (
            Path(config_path)
            if config_path
            else (package_dir / "config" / f"fiddle_tcn_{self.instrument_type}.yml")
        )
        self.config = _load_config(self.config_path)

        checkpoint_dir = Path(get_checkpoint_dir())
        self.resume_path = (
            Path(resume_path)
            if resume_path
            else (checkpoint_dir / f"fiddle_tcn_{self.instrument_type}.pt")
        )
        self.rescore_resume_path = (
            Path(rescore_resume_path)
            if rescore_resume_path
            else checkpoint_dir / f"fiddle_rescore_{self.instrument_type}.pt"
        )

        self._torch = None
        self._nn = None
        self._F = None
        self.device = None
        self.device_ids: list[int] = []
        self.model = None
        self.formula_encoder = None
        self.rescore_head = None
        self._models_loaded = False

    def predict_spectrum(
        self,
        mz_array: Sequence[float],
        intensity_array: Sequence[float],
        precursor_mz: float,
        adduct: str,
        *,
        top_k: int = 5,
        collision_energy: str | float = "Unknown",
        extra_formulas: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Predict formula candidates for one native MS/MS spectrum.

        ``extra_formulas`` seeds refinement with another tool's candidates;
        ``predict_batch`` also reports what became of each of them."""

        result = self.predict_batch(
            [
                {
                    "id": "spectrum_0",
                    "mz_array": mz_array,
                    "intensity_array": intensity_array,
                    "precursor_mz": precursor_mz,
                    "adduct": adduct,
                    "collision_energy": collision_energy,
                    "extra_formulas": extra_formulas,
                }
            ],
            top_k=top_k,
        )
        return result[0]["candidates"]

    def predict_batch(
        self,
        spectra: Sequence[Mapping[str, Any]],
        *,
        top_k: int = 5,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Predict formula candidates for multiple native MS/MS spectra.

        Each spectrum mapping must contain ``mz_array``, ``intensity_array``,
        ``precursor_mz``, and ``adduct``. Optional keys are ``collision_energy``,
        ``id`` and ``extra_formulas``: candidate formulas from another tool
        (SIRIUS, BUDDY, ...) that seed refinement next to FIDDLE's own
        prediction, as ``predict_mgf`` does with ``sirius_path``.

        Each record's metadata reports ``collision_energy_imputed`` (an
        'Unknown' energy, which FIDDLE replaces by 40 eV) and, with
        ``extra_formulas``, what became of each formula in
        ``external_formulas``. Each candidate's metadata lists its
        ``sources``: ``tcn_prediction``, ``external`` or ``refinement``.
        """

        top_k = _validate_top_k(top_k)
        batch_size = (
            self.batch_size if batch_size is None else _validate_batch_size(batch_size)
        )
        encoded, extras = [], []
        for idx, spectrum in enumerate(_validate_spectra_collection(spectra)):
            encoded.append(self._encode_spectrum_record(spectrum, idx))
            extras.append(_classify_extra_formulas(spectrum.get("extra_formulas"), idx))
        _warn_if_collision_energy_imputed(encoded)
        predictions = self._predict_encoded(encoded, batch_size=batch_size)

        records = []
        for prediction, external in zip(predictions, extras):
            # Canonical forms: element symbols with nonzero counts only
            usable = [key for _, status, key in external if status == "usable"]
            start_time = time.time()
            refined_results, neutral_mass = self._refine_and_rescore(
                prediction, top_k, extra_formulas=usable
            )
            refinement_time = time.time() - start_time
            metadata = self._metadata_for_prediction(
                prediction,
                neutral_mass,
                running_time=prediction.prediction_time + refinement_time,
            )
            candidates = self._format_candidates(
                refined_results, prediction, neutral_mass
            )
            # Formulas are compared by canonical form, each parsed once
            keys = [_canonical_formula(c["formula"]) for c in candidates]
            tcn_key = _canonical_formula(prediction.pred_formula)
            external_keys = {key for _, status, key in external if status == "usable"}
            for candidate, key in zip(candidates, keys):
                sources = []
                if key == tcn_key:
                    sources.append("tcn_prediction")
                if key in external_keys:
                    sources.append("external")
                candidate["metadata"]["sources"] = sources or ["refinement"]
            rank_of = {key: rank for rank, key in enumerate(keys, 1)}
            if external:
                metadata["external_formulas"] = self._external_formula_report(
                    prediction, external, rank_of
                )
            records.append(
                {
                    "id": prediction.spectrum.id,
                    "candidates": candidates,
                    "metadata": metadata,
                }
            )
        return records

    def _external_formula_report(
        self,
        prediction: _ModelPrediction,
        external: Sequence[tuple[str, str, str | None]],
        rank_of: Mapping[str, int],
    ) -> list[dict[str, Any]]:
        """The status of each external formula (statuses in docs/usage.rst)."""
        windows = None
        report = []
        for formula, status, key in external:
            entry: dict[str, Any] = {"formula": formula, "rank": None}
            if status == "usable":
                entry["mass"] = mass = fast_mass(key)
                if key in rank_of:
                    status, entry["rank"] = "returned", rank_of[key]
                else:
                    windows = windows or [
                        self._neutral_mass_and_window(prediction, k)
                        for k in self.config["post_processing"]["isotope_errors"]
                    ]
                    inside = any(abs(mass - m) <= w for m, w in windows)
                    status = "not_returned" if inside else "outside_mass_window"
            entry["status"] = status
            report.append(entry)
        return report

    def predict_mgf(
        self,
        test_data_path: str | os.PathLike[str],
        *,
        buddy_path: str | os.PathLike[str] | None = "",
        sirius_path: str | os.PathLike[str] | None = "",
        top_k: int | None = None,
        batch_size: int | None = None,
        num_workers: int = 1,
    ) -> pd.DataFrame:
        """Predict formulas for spectra in an MGF file.

        ``buddy_path`` and ``sirius_path`` may point to either native/original
        BUDDY/msbuddy and SIRIUS formula-identification outputs or legacy
        msfiddle-normalized CSV files.

        ``num_workers`` > 1 runs formula refinement (CPU-bound, per spectrum)
        in that many processes; results are identical to a single process.

        The returned DataFrame uses the same result columns as the CLI CSV.
        """

        top_k = (
            _validate_top_k(top_k)
            if top_k is not None
            else int(self.config["post_processing"]["top_k"])
        )
        batch_size = (
            self.batch_size if batch_size is None else _validate_batch_size(batch_size)
        )
        encoded = self._load_mgf_spectra(test_data_path)
        predictions = self._predict_encoded(encoded, batch_size=batch_size)

        # Indexed by ID: looked up once per spectrum
        buddy_df = _index_by_id(load_buddy_results(buddy_path)) if buddy_path else None
        sirius_df = (
            _index_by_id(load_sirius_results(sirius_path)) if sirius_path else None
        )
        ids = {prediction.spectrum.id for prediction in predictions}
        _warn_if_unmatched("BUDDY", buddy_df, ids)
        _warn_if_unmatched("SIRIUS", sirius_df, ids)

        refined_formula = {f"Refined Formula ({k})": [] for k in range(top_k)}
        refined_mass = {f"Refined Mass ({k})": [] for k in range(top_k)}
        refined_rescore = {f"Rescore ({k})": [] for k in range(top_k)}
        isotope_shift = {f"Isotope Shift ({k})": [] for k in range(top_k)}
        offsets = self.config["post_processing"]["isotope_errors"]
        running_time: list[float] = []

        # One refinement per spectrum and isotope offset
        jobs = []  # (spectrum index, offset, refine args, neutral mass)
        for i, prediction in enumerate(predictions):
            extra_formulas = self._external_formula_candidates(
                prediction.spectrum.id, buddy_df=buddy_df, sirius_df=sirius_df
            )
            for k in offsets:
                refine_args, mass = self._refinement_args(
                    prediction, top_k, extra_formulas=extra_formulas, isotope_shift=k
                )
                jobs.append((i, k, refine_args, mass))
        refined = _run_refinement(
            [refine_args for _, _, refine_args, _ in jobs], num_workers, self.verbose
        )
        parts: list[list] = [[] for _ in predictions]
        refine_times = [0.0] * len(predictions)
        neutral_masses: list[float] = [0.0] * len(predictions)
        for (i, k, _, mass), (refined_results, refine_time) in zip(jobs, refined):
            parts[i].append((k, refined_results))
            refine_times[i] += refine_time
            if k == 0:
                neutral_masses[i] = mass

        rescore_jobs = zip(predictions, parts, refine_times)
        if self.verbose:
            from tqdm import tqdm

            rescore_jobs = tqdm(rescore_jobs, total=len(parts), desc="Rescore")
        for prediction, spectrum_parts, refine_time in rescore_jobs:
            start_time = time.time()
            results = self._rank_candidates(prediction, spectrum_parts, top_k)
            running_time.append(
                prediction.prediction_time + refine_time + time.time() - start_time
            )

            for idx, (formula, mass, score) in enumerate(
                zip(results["formula"], results["mass"], results["rescore"])
            ):
                refined_formula[f"Refined Formula ({idx})"].append(formula)
                refined_mass[f"Refined Mass ({idx})"].append(mass)
                refined_rescore[f"Rescore ({idx})"].append(score)
                if offsets != [0]:
                    isotope_shift[f"Isotope Shift ({idx})"].append(
                        results["isotope_shift"][idx]
                    )

        base_columns = {
            "ID": [prediction.spectrum.id for prediction in predictions],
            "Y Pred": [prediction.vector_string for prediction in predictions],
            "Mass": neutral_masses,
            "Pred Formula": [prediction.pred_formula for prediction in predictions],
            "Pred Mass": [prediction.pred_mass for prediction in predictions],
            "Pred Atom Num": [prediction.pred_atom_count for prediction in predictions],
            "Pred H/C Num": [prediction.pred_hc_count for prediction in predictions],
            "Running Time": running_time,
        }
        columns = {**base_columns, **refined_formula, **refined_mass, **refined_rescore}
        if offsets != [0]:
            columns.update(isotope_shift)
        return pd.DataFrame(columns)

    def _encode_spectrum_record(
        self,
        spectrum: Mapping[str, Any],
        idx: int,
    ) -> _EncodedSpectrum:
        for key in ("mz_array", "intensity_array", "precursor_mz", "adduct"):
            if key not in spectrum:
                raise ValueError(f"Malformed spectrum at index {idx}: missing '{key}'")
        return self._encode_spectrum(
            mz_array=spectrum["mz_array"],
            intensity_array=spectrum["intensity_array"],
            precursor_mz=spectrum["precursor_mz"],
            adduct=spectrum["adduct"],
            collision_energy=spectrum.get("collision_energy", "Unknown"),
            spec_id=str(spectrum.get("id", f"spectrum_{idx}")),
        )

    def _encode_spectrum(
        self,
        *,
        mz_array: Sequence[float],
        intensity_array: Sequence[float],
        precursor_mz: float,
        adduct: str,
        collision_energy: str | float,
        spec_id: str,
    ) -> _EncodedSpectrum:
        encoder = self.config["encoding"]
        mz_values, intensity_values = _validate_arrays(
            mz_array,
            intensity_array,
            min_peak_num=5,
            max_mz=float(encoder["max_mz"]),
            min_mz=50.0,
        )
        precursor_mz = _validate_float("precursor_mz", precursor_mz)
        precursor_type = _validate_adduct(adduct, encoder)
        charge = int(encoder["type2charge"][unify_precursor_type(precursor_type)])

        good_spec, _, _, spec_arr = generate_ms(
            x=mz_values,
            y=intensity_values,
            precursor_mz=precursor_mz,
            resolution=encoder["resolution"],
            max_mz=encoder["max_mz"],
            charge=charge,
        )
        if not good_spec:
            raise SpectrumRejected(
                "encoding_failure",
                "Invalid spectrum: no peaks left to encode after removing the "
                "precursor isotope peaks, or all intensities are equal",
            )

        neutral_add, adjusted_precursor_type = _melt_neutral_precursor(precursor_type)
        if adjusted_precursor_type not in encoder["precursor_type"]:
            raise SpectrumRejected(
                "unsupported_adduct",
                "Unsupported adduct after neutral-loss normalization: "
                f"{adjusted_precursor_type}",
            )

        ce_str = resolve_collision_energy(
            _collision_energy_to_string(collision_energy),
            encoder.get("stepped_collision_energy", "drop"),
        )
        if ce_str is None:
            raise SpectrumRejected(
                "stepped_collision_energy",
                f"Stepped collision energy {collision_energy!r} is not supported: "
                "this model was trained on single-energy spectra (the timsTOF "
                "config sets encoding.stepped_collision_energy to 'mean')",
            )
        ce, nce = parse_collision_energy(
            ce_str=ce_str,
            precursor_mz=precursor_mz,
            charge=abs(charge),
        )
        if ce is None and nce is None:
            raise SpectrumRejected(
                "invalid_collision_energy",
                f"Could not parse collision energy: {collision_energy!r}",
            )

        env_arr = np.array(
            [
                precursor_mz,
                nce,
                encoder["precursor_type"][adjusted_precursor_type],
            ],
            dtype=np.float32,
        )
        return _EncodedSpectrum(
            id=spec_id,
            precursor_type=precursor_type,
            precursor_mz=precursor_mz,
            collision_energy=ce_str,
            spec=spec_arr[:, 0].astype(np.float32),
            env=env_arr,
            neutral_add=np.array(neutral_add, dtype=np.float32),
            collision_energy_imputed=ce_str == UNKNOWN_COLLISION_ENERGY,
        )

    def validate_mgf(self, test_data_path: str | os.PathLike[str]) -> pd.DataFrame:
        """Check every spectrum of an MGF file without loading the models.

        Returns one row per spectrum in file order: ``index``, ``id``,
        ``status`` (``ok``, ``warning`` or ``rejected``), ``reason`` (one of
        ``REJECTION_REASONS`` for a rejected spectrum, else the warning codes
        joined by ``;``) and ``message``. ``predict_mgf`` keeps exactly the
        spectra whose status is not ``rejected``.
        """
        rows = [
            {
                "index": check.index,
                "id": check.id,
                "status": check.status,
                "reason": check.reason,
                "message": check.message,
            }
            for _, check in self._check_mgf_spectra(test_data_path)
        ]
        return pd.DataFrame(
            rows, columns=["index", "id", "status", "reason", "message"]
        )

    def _check_mgf_spectra(
        self, test_data_path: str | os.PathLike[str]
    ) -> list[tuple[_EncodedSpectrum | None, _SpectrumCheck]]:
        path = Path(test_data_path)
        if not path.exists():
            raise FileNotFoundError(f"MGF file not found: {path}")

        # Read sequentially: the indexed reader that mgf.read returns by default
        # silently drops untitled spectra and all but the last of a repeated
        # TITLE. Those are now rejected with a reason, keeping the same spectra.
        with mgf.read(str(path), use_index=False) as reader:
            spectra = list(reader)
        if self.verbose:
            print(len(spectra), "spectra loaded from", str(path))

        encoder = self.config["encoding"]
        mz_key = precursor_mz_key(encoder)
        required = ("title", mz_key, "precursor_type", "collision_energy")
        stepped_mode = encoder.get("stepped_collision_energy", "drop")
        titles = [str(s.get("params", {}).get("title", "")) for s in spectra]

        # Check every spectrum on its own first; a repeated TITLE is resolved
        # below, from the copies that pass
        results = []
        for idx, spectrum in enumerate(spectra):
            params = spectrum.get("params", {})
            spec_id = titles[idx]
            # An empty TITLE counts as missing: results are keyed by it
            missing = [
                key
                for key in required
                if key not in params or (key == "title" and not spec_id.strip())
            ]
            if missing:
                results.append(
                    (
                        None,
                        _SpectrumCheck.rejected(
                            idx,
                            spec_id,
                            "missing_metadata",
                            "Missing MGF field(s): "
                            + ", ".join(key.upper() for key in missing),
                        ),
                    )
                )
                continue
            ce = params["collision_energy"]
            if stepped_mode == "drop" and is_stepped_collision_energy(ce):
                results.append(
                    (
                        None,
                        _SpectrumCheck.rejected(
                            idx,
                            spec_id,
                            "stepped_collision_energy",
                            f"Stepped collision energy {str(ce)!r}: this model "
                            "was trained on single-energy spectra",
                            str(ce),
                        ),
                    )
                )
                continue
            try:
                encoded = self._encode_spectrum(
                    mz_array=spectrum.get("m/z array", []),
                    intensity_array=spectrum.get("intensity array", []),
                    precursor_mz=params[mz_key],
                    adduct=params["precursor_type"],
                    collision_energy=ce,
                    spec_id=spec_id,
                )
            except SpectrumRejected as exc:
                results.append(
                    (None, _SpectrumCheck.rejected(idx, spec_id, exc.reason, str(exc)))
                )
                continue
            except ValueError as exc:
                results.append(
                    (
                        None,
                        _SpectrumCheck.rejected(
                            idx, spec_id, "encoding_failure", str(exc)
                        ),
                    )
                )
                continue

            warning_codes, warning_messages = [], []
            if is_stepped_collision_energy(ce):
                warning_codes.append("stepped_collision_energy_averaged")
                warning_messages.append(
                    f"Stepped collision energy {str(ce)!r} encoded at its mean "
                    f"({encoded.collision_energy})"
                )
            if encoded.collision_energy_imputed:
                warning_codes.append("collision_energy_imputed")
                warning_messages.append(UNKNOWN_COLLISION_ENERGY_WARNING)
            check = _SpectrumCheck(
                idx,
                spec_id,
                "warning" if warning_codes else "ok",
                ";".join(warning_codes),
                "; ".join(warning_messages),
            )
            results.append((encoded, check))
        return _resolve_duplicate_titles(results, titles)

    def _load_mgf_spectra(
        self, test_data_path: str | os.PathLike[str]
    ) -> list[_EncodedSpectrum]:
        results = self._check_mgf_spectra(test_data_path)
        # A repeated TITLE keeps its last spectrum at its first position, as
        # the indexed reader did, so prediction output is unchanged.
        first_index: dict[str, int] = {}
        for _, check in results:
            first_index.setdefault(check.id, check.index)
        encoded = sorted(
            (spectrum for spectrum, _ in results if spectrum is not None),
            key=lambda spectrum: first_index[spectrum.id],
        )
        rejected = [check for _, check in results if check.status == "rejected"]
        # The file index of the spectrum predicted for each TITLE, so that
        # evaluation reads the truth of the same copy (load_eval_inputs)
        self._kept_index = {
            check.id: check.index for spectrum, check in results if spectrum is not None
        }

        _warn_if_collision_energy_imputed(encoded)
        stepped = [c for c in rejected if c.reason == "stepped_collision_energy"]
        if stepped:
            warnings.warn(
                f"Skipped {len(stepped)} spectra with a stepped collision energy "
                f"(e.g. {stepped[0].value!r}): FIDDLE was trained on "
                "single-energy spectra. Set COLLISION_ENERGY to a single energy "
                "to predict them.",
                stacklevel=_caller_stacklevel(),
            )
        if self.verbose:
            counts: dict[str, int] = {}
            for check in rejected:
                counts[check.reason] = counts.get(check.reason, 0) + 1
            for reason, count in sorted(counts.items()):
                print(f"Skipped {count} spectra: {reason}")
            if counts:
                print("Run 'msfiddle validate' for the reason for each spectrum")
            print(len(encoded), "spectra left after filtering")
        return encoded

    def _predict_encoded(
        self,
        encoded: Sequence[_EncodedSpectrum],
        *,
        batch_size: int,
    ) -> list[_ModelPrediction]:
        if not encoded:
            return []
        self._ensure_models_loaded()
        torch = self._torch
        assert torch is not None

        start_time = time.time()
        formula_vectors: list[np.ndarray] = []
        mass_predictions: list[np.ndarray] = []
        atom_predictions: list[np.ndarray] = []
        hc_predictions: list[np.ndarray] = []
        rescore_embeddings: list[np.ndarray] = []

        batch_starts: Sequence[int] = range(0, len(encoded), batch_size)
        if self.verbose:
            from tqdm import tqdm

            batch_starts = tqdm(
                batch_starts, total=math.ceil(len(encoded) / batch_size), desc="Eval"
            )

        assert self.model is not None
        self.model.eval()
        for start in batch_starts:
            batch = encoded[start : start + batch_size]
            spec_t = torch.from_numpy(np.stack([item.spec for item in batch])).to(
                self.device,
                dtype=torch.float32,
            )
            env_t = torch.from_numpy(np.stack([item.env for item in batch])).to(
                self.device,
                dtype=torch.float32,
            )
            neutral_t = torch.from_numpy(
                np.stack([item.neutral_add for item in batch])
            ).to(
                self.device,
                dtype=torch.float32,
            )
            with torch.no_grad():
                _, pred_f, pred_mass, pred_atomnum, pred_hcnum = self.model(
                    spec_t, env_t
                )
                env_t[:, 0] = 0.0  # the rescorer never sees the precursor m/z
                z_spec, _, _, _, _ = self.model(spec_t, env_t)
                rescore_embeddings.append(
                    self._F.normalize(z_spec, dim=1).cpu().numpy()
                )
            pred_f = pred_f - neutral_t
            formula_vectors.append(pred_f.detach().cpu().numpy())
            mass_predictions.append(pred_mass.detach().cpu().numpy())
            atom_predictions.append(pred_atomnum.detach().cpu().numpy())
            hc_predictions.append(pred_hcnum.detach().cpu().numpy())

        prediction_time = (time.time() - start_time) / len(encoded)
        formula_arr = np.concatenate(formula_vectors, axis=0)
        mass_arr = np.concatenate(mass_predictions, axis=0)
        atom_arr = np.concatenate(atom_predictions, axis=0)
        hc_arr = np.concatenate(hc_predictions, axis=0)
        z_arr = np.concatenate(rescore_embeddings, axis=0)

        predictions = []
        for idx, item in enumerate(encoded):
            vector = formula_arr[idx]
            predictions.append(
                _ModelPrediction(
                    spectrum=item,
                    vector_string=";".join(vector.astype("str")),
                    pred_formula=vector_to_formula(vector),
                    pred_mass=float(mass_arr[idx]),
                    pred_atom_count=float(atom_arr[idx]),
                    pred_hc_count=float(hc_arr[idx]),
                    prediction_time=prediction_time,
                    rescore_embedding=z_arr[idx],
                )
            )
        return predictions

    def _ensure_models_loaded(self) -> None:
        if self._models_loaded:
            return
        self._ensure_model_files()
        self._load_torch_dependencies()
        self._load_models()
        self._models_loaded = True

    def _ensure_model_files(self) -> None:
        missing_paths = [
            path
            for path in (self.resume_path, self.rescore_resume_path)
            if not path.exists()
        ]
        if missing_paths and self.download_models:
            download_pretrained_models(instruments=[self.instrument_type])
            missing_paths = [
                path
                for path in (self.resume_path, self.rescore_resume_path)
                if not path.exists()
            ]
        if missing_paths:
            missing = ", ".join(str(path) for path in missing_paths)
            raise FileNotFoundError(
                "Missing msfiddle checkpoint file(s): "
                f"{missing}. Run 'msfiddle-download-models' or pass "
                "download_models=True."
            )

    def _load_torch_dependencies(self) -> None:
        if self._torch is not None:
            return
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except ImportError as exc:
            raise ImportError(
                "msfiddle inference requires PyTorch. Install it with "
                "'pip install \"msfiddle[inference]\"' or follow the PyTorch "
                "installation guide for your platform."
            ) from exc
        self._torch = torch
        self._nn = nn
        self._F = F

    def _load_models(self) -> None:
        torch = self._torch
        nn = self._nn
        assert torch is not None
        assert nn is not None

        from .model_tcn import FormulaEncoder, MS2FNet_tcn, RescoreHead, tcn_hash

        self.device, self.device_ids = _resolve_torch_device(
            torch,
            self.requested_device,
            self.no_cuda,
        )

        if self.verbose:
            print(f"Loaded model & training configuration from {self.config_path}")
            print(f"Device(s): {self.requested_device}")

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"`torch\.nn\.utils\.weight_norm` is deprecated",
                category=FutureWarning,
            )
            model = MS2FNet_tcn(self.config["model"]).to(self.device)
        if self.verbose:
            num_params = sum(p.numel() for p in model.parameters())
            print(f"# MS2FNet_tcn Params: {num_params}")
            print("Loading the formula prediction model...")
        state_dict = _load_checkpoint(torch, self.resume_path, self.device)[
            "model_state_dict"
        ]
        model.load_state_dict(_strip_module_prefix(state_dict))
        model.eval()
        if len(self.device_ids) > 1:
            model = nn.DataParallel(model, device_ids=self.device_ids)

        formula_encoder = FormulaEncoder(self.config["model"]).to(self.device)
        rescore_head = RescoreHead(self.config["model"]).to(self.device)
        if self.verbose:
            n_params = sum(p.numel() for p in formula_encoder.parameters()) + sum(
                p.numel() for p in rescore_head.parameters()
            )
            print(f"# Rescore Params: {n_params}")
            print("Loading the rescore model...")
        ckpt = _load_checkpoint(torch, self.rescore_resume_path, self.device)
        formula_encoder.load_state_dict(ckpt["formula_encoder_state_dict"])
        rescore_head.load_state_dict(ckpt["rescore_head_state_dict"])
        expected = ckpt.get("tcn_hash")  # absent in older checkpoints
        if expected and expected != tcn_hash(state_dict):
            warnings.warn(
                f"The rescore model {self.rescore_resume_path} was trained with a "
                f"different TCN than {self.resume_path}; its scores are not "
                "meaningful with this TCN. Use the two checkpoints of one release "
                "or training run.",
                stacklevel=_caller_stacklevel(),
            )
        formula_encoder.eval()
        rescore_head.eval()

        self.model = model
        self.formula_encoder = formula_encoder
        self.rescore_head = rescore_head

    def _refine_and_rescore(
        self,
        prediction: _ModelPrediction,
        top_k: int,
        *,
        extra_formulas: Sequence[str] | None = None,
    ) -> tuple[dict[str, list[Any]], float]:
        parts = []
        for k in self.config["post_processing"]["isotope_errors"]:
            refine_args, mass = self._refinement_args(
                prediction, top_k, extra_formulas=extra_formulas, isotope_shift=k
            )
            parts.append((k, formula_refinement(*refine_args)))
            if k == 0:
                neutral_mass = mass
        return self._rank_candidates(prediction, parts, top_k), neutral_mass

    def _rank_candidates(
        self,
        prediction: _ModelPrediction,
        parts: Sequence[tuple[int, dict[str, list[Any]]]],
        top_k: int,
    ) -> dict[str, list[Any]]:
        """Rescore the candidates refined at each isotope offset k and rank them.

        With the single offset 0 this is plain rescoring. Otherwise the
        candidates are pooled (a formula found at several offsets keeps the
        smallest k) and ranked by rescore - isotope_penalty * k.
        """
        if len(parts) == 1:
            return self._rescore_candidates(
                prediction.rescore_embedding, parts[0][1], top_k
            )
        merged, shift_of = _merge_isotope_refinements(parts)
        results = self._rescore_candidates(prediction.rescore_embedding, merged, top_k)
        return _apply_isotope_penalty(
            results,
            shift_of,
            self.config["post_processing"]["isotope_penalty"],
            top_k,
        )

    def _neutral_mass_and_window(
        self, prediction: _ModelPrediction, isotope_shift: int
    ) -> tuple[float, float]:
        """The neutral mass refinement searches around, and its window in Da.
        ``isotope_shift`` = k assumes the precursor m/z was read from the k-th
        13C isotope peak."""
        spectrum = prediction.spectrum
        # Aliases such as [M+FA-H]- are encoded under their canonical name
        adduct = unify_precursor_type(spectrum.precursor_type)
        neutral_mass = float(
            mass_calculator(adduct, spectrum.precursor_mz)
        ) - isotope_mass_shift(adduct, isotope_shift)
        pp = self.config["post_processing"]
        # A ppm tolerance applies to the precursor m/z, like the data filters
        window = (
            precursor_window_da(adduct, spectrum.precursor_mz, pp["mass_tolerance"])
            if pp["ppm_mode"]
            else pp["mass_tolerance"]
        )
        return neutral_mass, window

    def _refinement_args(
        self,
        prediction: _ModelPrediction,
        top_k: int,
        *,
        extra_formulas: Sequence[str] | None = None,
        isotope_shift: int = 0,
    ) -> tuple[tuple, float]:
        """Positional arguments of formula_refinement for one prediction, and
        the neutral mass it refines around (see _neutral_mass_and_window)."""
        neutral_mass, window = self._neutral_mass_and_window(prediction, isotope_shift)
        f0_list = [prediction.pred_formula]
        if extra_formulas:
            f0_list.extend(extra_formulas)
        f0_list = _dedupe_nonempty(f0_list)

        refine_atom_type = list(self.config["post_processing"]["refine_atom_type"])
        refine_atom_num = list(self.config["post_processing"]["refine_atom_num"])
        for formula in f0_list:
            for atom, count in formula_to_dict(formula).items():
                if atom == "H" or atom in refine_atom_type:
                    continue
                refine_atom_type.append(atom)
                refine_atom_num.append(max(1, int(count)))

        refine_args = (
            f0_list,
            neutral_mass,
            window,
            False,  # window is in Da
            top_k,
            self.config["post_processing"]["maxium_miss_atom_num"],
            self.config["post_processing"]["time_out"],
            refine_atom_type,
            refine_atom_num,
        )
        return refine_args, neutral_mass

    def _rescore_candidates(
        self,
        z_spec: np.ndarray,
        refined_results: dict[str, list[Any]],
        top_k: int,
    ) -> dict[str, list[Any]]:
        torch = self._torch
        assert torch is not None
        assert self.formula_encoder is not None
        assert self.rescore_head is not None

        refine_f = [
            formula for formula in refined_results["formula"] if formula is not None
        ]
        refine_m = [
            mass
            for formula, mass in zip(
                refined_results["formula"], refined_results["mass"]
            )
            if formula is not None
        ]
        if not refine_f:
            refined_results["rescore"] = [0.0] * top_k
            return refined_results

        f_vecs = torch.from_numpy(
            np.array([formula_to_vector(formula) for formula in refine_f])
        )
        self.formula_encoder.eval()
        self.rescore_head.eval()
        with torch.no_grad():
            z_spec_rep = (
                torch.from_numpy(z_spec[None, :])
                .to(self.device)
                .expand(len(refine_f), -1)
            )
            f_t = f_vecs.to(self.device, dtype=torch.float32)
            z_form = self.formula_encoder(f_t)
            logits = self.rescore_head(z_spec_rep * z_form)
            scores = torch.sigmoid(logits).detach().cpu().numpy()

        ranked = sorted(
            zip(scores, refine_f, refine_m), key=lambda item: item[0], reverse=True
        )
        sorted_rescore, sorted_f, sorted_m = map(list, zip(*ranked))
        while len(sorted_f) < top_k:
            sorted_f.append(None)
            sorted_m.append(None)
            sorted_rescore.append(0.0)
        return {"formula": sorted_f, "mass": sorted_m, "rescore": sorted_rescore}

    def _format_candidates(
        self,
        refined_results: dict[str, list[Any]],
        prediction: _ModelPrediction,
        neutral_mass: float,
    ) -> list[dict[str, Any]]:
        candidates = []
        base_metadata = self._metadata_for_prediction(prediction, neutral_mass)
        shifts = refined_results.get("isotope_shift", [])
        for idx, (formula, mass, raw_score) in enumerate(
            zip(
                refined_results["formula"],
                refined_results["mass"],
                refined_results["rescore"],
            )
        ):
            if formula is None:
                continue
            metadata = dict(base_metadata)
            metadata["raw_rescore"] = float(raw_score)
            if shifts:
                metadata["isotope_shift"] = shifts[idx]
            candidates.append(
                {
                    "formula": formula,
                    "score": _normalize_score(raw_score),
                    "mass": None if mass is None else float(mass),
                    "metadata": metadata,
                }
            )
        return candidates

    def _metadata_for_prediction(
        self,
        prediction: _ModelPrediction,
        neutral_mass: float,
        *,
        running_time: float | None = None,
    ) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "pred_formula": prediction.pred_formula,
            "pred_mass": prediction.pred_mass,
            "pred_atom_count": prediction.pred_atom_count,
            "pred_hc_count": prediction.pred_hc_count,
            "neutral_mass": neutral_mass,
            "instrument_type": self.instrument_type,
            "collision_energy": prediction.spectrum.collision_energy,
            "adduct": prediction.spectrum.precursor_type,
            "collision_energy_imputed": prediction.spectrum.collision_energy_imputed,
        }
        if running_time is not None:
            metadata["running_time"] = running_time
        return metadata

    def _external_formula_candidates(
        self,
        spec_id: str,
        *,
        buddy_df: pd.DataFrame | None,
        sirius_df: pd.DataFrame | None,
    ) -> list[str]:
        candidates: list[str] = []
        if buddy_df is not None:
            if spec_id in buddy_df.index:
                row = buddy_df.loc[spec_id]
                formulas = row[
                    [
                        "Pred Formula (1)",
                        "Pred Formula (2)",
                        "Pred Formula (3)",
                        "Pred Formula (4)",
                        "Pred Formula (5)",
                    ]
                ].tolist()
                scores = row[
                    [
                        "BUDDY Score (1)",
                        "BUDDY Score (2)",
                        "BUDDY Score (3)",
                        "BUDDY Score (4)",
                        "BUDDY Score (5)",
                    ]
                ].tolist()
                candidates.extend(
                    formula
                    for formula, score in zip(formulas, scores)
                    if _is_external_formula(formula)
                    and pd.notna(score)
                    and score < self.config["post_processing"]["buddy_fdr_thr"]
                )
        if sirius_df is not None:
            if spec_id in sirius_df.index:
                row = sirius_df.loc[spec_id]
                formulas = row[
                    [
                        "Pred Formula (1)",
                        "Pred Formula (2)",
                        "Pred Formula (3)",
                        "Pred Formula (4)",
                        "Pred Formula (5)",
                    ]
                ].tolist()
                scores = row[
                    [
                        "SIRIUS Score (1)",
                        "SIRIUS Score (2)",
                        "SIRIUS Score (3)",
                        "SIRIUS Score (4)",
                        "SIRIUS Score (5)",
                    ]
                ].tolist()
                candidates.extend(
                    formula
                    for formula, score in zip(formulas, scores)
                    if _is_external_formula(formula)
                    and pd.notna(score)
                    and score > self.config["post_processing"]["sirius_score_thr"]
                )
        return candidates


def _index_by_id(df: pd.DataFrame) -> pd.DataFrame:
    """One row per spectrum ID (the first, as before), indexed by ID."""
    return df.drop_duplicates("ID").set_index("ID")


def _warn_if_unmatched(tool: str, df: pd.DataFrame | None, ids: set[str]) -> None:
    """Warn when none of a tool's results belongs to a spectrum being predicted."""
    if df is not None and len(df) and ids.isdisjoint(df.index):
        warnings.warn(
            f"No {tool} result matches a spectrum title, so {tool} adds no "
            f"candidates. Its IDs look like {df.index[0]!r}.",
            stacklevel=_caller_stacklevel(),
        )


def _merge_isotope_refinements(
    parts: Sequence[tuple[int, dict[str, list[Any]]]],
) -> tuple[dict[str, list[Any]], dict[str, int]]:
    """Pool the candidates refined at each isotope offset. A formula found at
    several offsets keeps the smallest one."""
    formulas, masses, shift_of = [], [], {}
    for k, refined in sorted(parts, key=lambda part: part[0]):
        for formula, mass in zip(refined["formula"], refined["mass"]):
            if formula is not None and formula not in shift_of:
                shift_of[formula] = k
                formulas.append(formula)
                masses.append(mass)
    return {"formula": formulas, "mass": masses}, shift_of


def _apply_isotope_penalty(
    results: dict[str, list[Any]],
    shift_of: Mapping[str, int],
    penalty: float,
    top_k: int,
) -> dict[str, list[Any]]:
    """Rank rescored candidates by rescore - penalty * isotope shift, keep top_k."""
    ranked = sorted(
        (
            (rescore - penalty * shift_of[formula], formula, mass, rescore)
            for formula, mass, rescore in zip(
                results["formula"], results["mass"], results["rescore"]
            )
            if formula is not None
        ),
        key=lambda item: item[0],
        reverse=True,
    )[:top_k]
    pad = [None] * (top_k - len(ranked))
    return {
        "formula": [r[1] for r in ranked] + pad,
        "mass": [r[2] for r in ranked] + pad,
        "rescore": [r[3] for r in ranked] + [0.0] * len(pad),
        "isotope_shift": [shift_of[r[1]] for r in ranked] + pad,
    }


def _timed_refinement(refine_args: tuple) -> tuple[dict[str, list[Any]], float]:
    start_time = time.time()
    return formula_refinement(*refine_args), time.time() - start_time


def _run_refinement(
    jobs: Sequence[tuple], num_workers: int, verbose: bool
) -> list[tuple[dict[str, list[Any]], float]]:
    """Refine every job, in num_workers processes when > 1, preserving order."""
    if verbose and jobs:
        from tqdm import tqdm

        def progress(it):
            return tqdm(it, total=len(jobs), desc="Refine")

    else:

        def progress(it):
            return it

    if num_workers > 1 and len(jobs) > 1:
        from multiprocessing import Pool

        with Pool(num_workers) as pool:
            return list(progress(pool.imap(_timed_refinement, jobs, chunksize=16)))
    return [_timed_refinement(job) for job in progress(jobs)]


def predict_from_spectrum(
    mz_array: Sequence[float],
    intensity_array: Sequence[float],
    precursor_mz: float,
    adduct: str,
    *,
    top_k: int = 5,
    instrument_type: str = "orbitrap",
    collision_energy: str | float = "Unknown",
    extra_formulas: Sequence[str] | None = None,
    device: str | int | Sequence[int] | None = "cpu",
    no_cuda: bool = False,
    config_path: str | os.PathLike[str] | None = None,
    resume_path: str | os.PathLike[str] | None = None,
    rescore_resume_path: str | os.PathLike[str] | None = None,
    download_models: bool = False,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Predict formula candidates for one native MS/MS spectrum."""

    predictor = MsFiddlePredictor(
        instrument_type=instrument_type,
        device=device,
        no_cuda=no_cuda,
        config_path=config_path,
        resume_path=resume_path,
        rescore_resume_path=rescore_resume_path,
        download_models=download_models,
        batch_size=batch_size,
    )
    return predictor.predict_spectrum(
        mz_array,
        intensity_array,
        precursor_mz,
        adduct,
        top_k=top_k,
        collision_energy=collision_energy,
        extra_formulas=extra_formulas,
    )


def predict_batch_from_spectra(
    spectra: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 5,
    instrument_type: str = "orbitrap",
    device: str | int | Sequence[int] | None = "cpu",
    no_cuda: bool = False,
    config_path: str | os.PathLike[str] | None = None,
    resume_path: str | os.PathLike[str] | None = None,
    rescore_resume_path: str | os.PathLike[str] | None = None,
    download_models: bool = False,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Predict formula candidates for multiple native MS/MS spectra."""

    predictor = MsFiddlePredictor(
        instrument_type=instrument_type,
        device=device,
        no_cuda=no_cuda,
        config_path=config_path,
        resume_path=resume_path,
        rescore_resume_path=rescore_resume_path,
        download_models=download_models,
        batch_size=batch_size,
    )
    return predictor.predict_batch(spectra, top_k=top_k, batch_size=batch_size)


def predict_from_mgf(
    test_data_path: str | os.PathLike[str],
    *,
    instrument_type: str = "orbitrap",
    buddy_path: str | os.PathLike[str] | None = "",
    sirius_path: str | os.PathLike[str] | None = "",
    device: str | int | Sequence[int] | None = "cpu",
    no_cuda: bool = False,
    config_path: str | os.PathLike[str] | None = None,
    resume_path: str | os.PathLike[str] | None = None,
    rescore_resume_path: str | os.PathLike[str] | None = None,
    download_models: bool = False,
    top_k: int | None = None,
    batch_size: int = 32,
    num_workers: int = 1,
) -> pd.DataFrame:
    """Predict formulas for spectra in an MGF file."""

    predictor = MsFiddlePredictor(
        instrument_type=instrument_type,
        device=device,
        no_cuda=no_cuda,
        config_path=config_path,
        resume_path=resume_path,
        rescore_resume_path=rescore_resume_path,
        download_models=download_models,
        batch_size=batch_size,
    )
    return predictor.predict_mgf(
        test_data_path,
        buddy_path=buddy_path,
        sirius_path=sirius_path,
        top_k=top_k,
        batch_size=batch_size,
        num_workers=num_workers,
    )


def validate_mgf(
    test_data_path: str | os.PathLike[str],
    *,
    instrument_type: str = "orbitrap",
    config_path: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Check each spectrum of an MGF file against an instrument's encoding,
    without loading or downloading checkpoints. See
    ``MsFiddlePredictor.validate_mgf`` for the returned columns."""
    predictor = MsFiddlePredictor(
        instrument_type=instrument_type, config_path=config_path
    )
    return predictor.validate_mgf(test_data_path)


def summarize_validation(report: pd.DataFrame) -> str:
    """A short text summary of a ``validate_mgf`` report."""
    n = len(report)
    rejected = report[report["status"] == "rejected"]
    warned = report[report["status"] == "warning"]
    lines = [
        f"{n} spectra: {n - len(rejected)} usable "
        f"({len(warned)} with warnings), {len(rejected)} rejected"
    ]
    if len(rejected):
        lines.append("Rejected (prediction skips these):")
        for reason, count in rejected["reason"].value_counts().items():
            lines.append(f"  {reason:<28s}{count}")
    if len(warned):
        codes = warned["reason"].str.split(";").explode().value_counts()
        lines.append("Warnings (predicted, but may be less reliable):")
        for code, count in codes.items():
            lines.append(f"  {code:<28s}{count}")
    return "\n".join(lines)


def _normalize_instrument_type(instrument_type: str) -> str:
    normalized = str(instrument_type).lower()
    if normalized not in _INSTRUMENT_TYPES:
        raise ValueError(
            "instrument_type must be one of "
            f"{sorted(_INSTRUMENT_TYPES)}, got {instrument_type!r}"
        )
    return normalized


def _warn_if_collision_energy_imputed(encoded: Sequence[_EncodedSpectrum]) -> None:
    imputed = [item.id for item in encoded if item.collision_energy_imputed]
    if imputed:
        warnings.warn(
            f"{len(imputed)} spectra (e.g. {imputed[0]!r}): "
            + UNKNOWN_COLLISION_ENERGY_WARNING,
            stacklevel=_caller_stacklevel(),
        )


def _caller_stacklevel() -> int:
    """The ``stacklevel`` that points a warning at the first caller outside
    msfiddle, however many msfiddle functions lie in between."""
    package_dir = os.path.dirname(os.path.abspath(__file__))
    frame, level = sys._getframe(1), 1
    while frame is not None and frame.f_code.co_filename.startswith(package_dir):
        frame, level = frame.f_back, level + 1
    return level


def _classify_extra_formulas(value: Any, idx: int) -> list[tuple[str, str, str | None]]:
    """(formula, status, canonical form) for each of a spectrum's
    ``extra_formulas``; status is usable, invalid_formula or
    unmodeled_elements. Any list-like is accepted; missing values are skipped."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        raise ValueError(
            f"Malformed spectrum at index {idx}: 'extra_formulas' must be a "
            "list of formula strings"
        )
    classified = []
    for item in value:
        if pd.isna(item):
            continue
        formula = str(item)
        key = _canonical_formula(formula)
        if key is None:
            status = "invalid_formula"
        elif parse_formula(key).keys() <= ISOTOPE_MASS.keys():
            status = "usable"
        else:
            status = "unmodeled_elements"
        classified.append((formula, status, key))
    return classified


def _canonical_formula(formula: str) -> str | None:
    """The formula with its elements in a fixed order, or None if it is not a
    neutral formula, so that C7H6N2 and H6C7N2 compare equal."""
    text = formula.strip()
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", text):
        return None
    counts = {el: n for el, n in parse_formula(text).items() if n}
    return format_formula(counts) if counts else None


def _is_external_formula(value: object) -> bool:
    """A BUDDY or SIRIUS formula that refinement can use: present, and made only
    of elements FIDDLE models (SIRIUS may propose Si or Se, for example)."""
    if pd.isna(value):
        return False
    text = str(value).strip()
    if text.lower() in {"", "na", "nan", "none", "null", "<na>"}:
        return False
    return parse_formula(text).keys() <= ISOTOPE_MASS.keys()


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return load_config(config_path)


def _validate_top_k(top_k: int) -> int:
    if not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
    return top_k


def _validate_batch_size(batch_size: int) -> int:
    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    return batch_size


def _validate_spectra_collection(
    spectra: Sequence[Mapping[str, Any]],
) -> Sequence[Mapping[str, Any]]:
    if isinstance(spectra, (str, bytes)) or not isinstance(spectra, Sequence):
        raise ValueError("spectra must be a sequence of spectrum mappings")
    for idx, spectrum in enumerate(spectra):
        if not isinstance(spectrum, Mapping):
            raise ValueError(f"Malformed spectrum at index {idx}: expected a mapping")
    return spectra


def _validate_arrays(
    mz_array: Sequence[float],
    intensity_array: Sequence[float],
    *,
    min_peak_num: int,
    min_mz: float,
    max_mz: float,
) -> tuple[np.ndarray, np.ndarray]:
    mz_values = np.asarray(mz_array, dtype=float)
    intensity_values = np.asarray(intensity_array, dtype=float)
    if mz_values.ndim != 1 or intensity_values.ndim != 1:
        raise SpectrumRejected(
            "invalid_peaks", "mz_array and intensity_array must be one-dimensional"
        )
    if len(mz_values) != len(intensity_values):
        raise SpectrumRejected(
            "invalid_peaks",
            "mz_array and intensity_array must have the same length: "
            f"{len(mz_values)} != {len(intensity_values)}",
        )
    if len(mz_values) < min_peak_num:
        raise SpectrumRejected(
            "insufficient_peaks",
            f"Spectrum must contain at least {min_peak_num} peaks "
            f"(has {len(mz_values)})",
        )
    if not np.isfinite(mz_values).all() or not np.isfinite(intensity_values).all():
        raise SpectrumRejected(
            "invalid_peaks",
            "mz_array and intensity_array must contain only finite values",
        )
    if not np.isfinite(intensity_values.max() - intensity_values.min()):
        raise SpectrumRejected("invalid_peaks", "Invalid intensity array")
    # A negative m/z would bin at a negative index, i.e. among the highest m/z
    if float(np.min(mz_values)) < 0:
        raise SpectrumRejected("invalid_peaks", "m/z values must not be negative")
    if float(np.max(mz_values)) < min_mz:
        raise SpectrumRejected(
            "peak_mz_out_of_range", f"Spectrum maximum m/z must be at least {min_mz}"
        )
    if float(np.max(mz_values)) > max_mz:
        raise SpectrumRejected(
            "peak_mz_out_of_range",
            f"Spectrum maximum m/z must be no greater than {max_mz}",
        )
    return mz_values, intensity_values


def _validate_float(name: str, value: Any) -> float:
    reason = f"invalid_{name}"
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SpectrumRejected(
            reason, f"{name} must be numeric, got {value!r}"
        ) from exc
    if not math.isfinite(result) or result <= 0:
        raise SpectrumRejected(
            reason, f"{name} must be finite and positive, got {value!r}"
        )
    return result


def _validate_adduct(adduct: Any, encoder: Mapping[str, Any]) -> str:
    precursor_type = str(adduct)
    normalized = unify_precursor_type(precursor_type)
    if normalized not in encoder["type2charge"]:
        raise SpectrumRejected("unsupported_adduct", f"Unsupported adduct: {adduct!r}")
    return precursor_type


def _collision_energy_to_string(collision_energy: str | float) -> str:
    if isinstance(collision_energy, (int, float)):
        return str(float(collision_energy))
    return str(collision_energy)


def _melt_neutral_precursor(precursor_type: str) -> tuple[list[int], str]:
    precursor_type = unify_precursor_type(precursor_type)
    neutral_counts = {}
    for neutral in _NEUTRAL_FORMULAS:
        if neutral in precursor_type:
            pattern = r"([-+]?\d*)" + neutral
            count = re.findall(pattern, precursor_type)
            if count:
                value: str | int = count[0]
                if value == "+":
                    value = 1
                elif value == "-":
                    value = -1
                else:
                    value = int(value)
                neutral_counts[neutral] = value
                break

    pattern = r"([-+]?\d*)(?:" + "|".join(_NEUTRAL_FORMULAS) + ")"
    adjusted_precursor_type = re.sub(pattern, "", precursor_type)

    neutral_add = {}
    for neutral, count in neutral_counts.items():
        for atom, value in formula_to_dict(neutral).items():
            neutral_add[atom] = neutral_add.get(atom, 0) + value * count

    vector = [0] * len(ATOMS_INDEX)
    for atom, count in neutral_add.items():
        index = ATOMS_INDEX.get(atom)
        if index is not None:
            vector[index] = int(count) if count else 1
    return vector, adjusted_precursor_type


def _resolve_torch_device(
    torch: Any,
    device: str | int | Sequence[int] | None,
    no_cuda: bool,
) -> tuple[Any, list[int]]:
    if no_cuda or not torch.cuda.is_available():
        return torch.device("cpu"), []
    if device is None:
        return torch.device("cpu"), []
    if isinstance(device, str):
        if device.lower() == "cpu":
            return torch.device("cpu"), []
        if device.startswith("cuda"):
            if ":" in device:
                idx = int(device.split(":", 1)[1])
            else:
                idx = 0
            return torch.device(f"cuda:{idx}"), [idx]
        idx = int(device)
        return torch.device(f"cuda:{idx}"), [idx]
    if isinstance(device, int):
        return torch.device(f"cuda:{device}"), [device]
    device_ids = [int(item) for item in device]
    if not device_ids:
        return torch.device("cpu"), []
    return torch.device(f"cuda:{device_ids[0]}"), device_ids


def _load_checkpoint(torch: Any, path: Path, device: Any) -> dict[str, Any]:
    """Load only tensors and plain values: other pickled objects can run code."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except pickle.UnpicklingError as exc:
        raise ValueError(
            f"{path} holds more than model weights, and loading it could run code. "
            "msfiddle loads checkpoints that hold only state dicts and plain values."
        ) from exc


def _strip_module_prefix(state_dict: Mapping[str, Any]) -> OrderedDict[str, Any]:
    stripped = OrderedDict()
    for key, value in state_dict.items():
        stripped[key[7:] if key.startswith("module.") else key] = value
    return stripped


def _dedupe_nonempty(values: Sequence[Any]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if not value or str(value) == "nan":
            continue
        value = str(value)
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _normalize_score(score: Any) -> float:
    score = float(score)
    if score < 0.0:
        return 0.0
    if score > 1.0:
        return 1.0
    return score
