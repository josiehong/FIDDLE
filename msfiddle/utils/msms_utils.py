import random
import re
import zlib
import numpy as np
from tqdm import tqdm

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

from .mol_utils import ATOMS_WEIGHT, monoisotopic_mass_calculator

MSLEVEL_MAP = {
    "MS2": 2,
    "MS1": 1,
    "2": 2,
    "1": 1,
}
# this is the superset of spectra keys in our data
mgf_key_order = [
    "title",
    "precursor_type",
    "precursor_mz",
    "molmass",
    "ms_level",
    "ionmode",
    "source_instrument",
    "instrument_type",
    "collision_energy",
    "smiles",
    "inchi_key",
]


C13_SHIFT = 1.0033548  # 13C - 12C, the spacing of isotope peaks


def sdf2mgf(path, prefix):
    """Read an SDF file and convert each record to an MGF-style spectrum dict.

    Args:
        path: Path to the SDF file.
        prefix: String prefix for spectrum titles. Each spectrum is titled
            ``<prefix>_<index>``.

    Returns:
        list[dict]: Each dict has keys ``params`` (metadata), ``m/z array``,
            and ``intensity array``. Records missing required SDF properties
            (MASS SPECTRAL PEAKS, PRECURSOR TYPE, PRECURSOR M/Z, SPECTRUM TYPE,
            COLLISION ENERGY, ION MODE) are skipped.
    """
    supp = Chem.SDMolSupplier(path)
    print("Read {} data from {}".format(len(supp), path))

    spectra = []
    for idx, mol in enumerate(tqdm(supp)):
        if (
            mol == None
            or not mol.HasProp("MASS SPECTRAL PEAKS")
            or not mol.HasProp("PRECURSOR TYPE")
            or not mol.HasProp("PRECURSOR M/Z")
            or not mol.HasProp("SPECTRUM TYPE")
            or not mol.HasProp("COLLISION ENERGY")
            or not mol.HasProp("ION MODE")
        ):
            continue

        mz_array = []
        intensity_array = []
        raw_ms = mol.GetProp("MASS SPECTRAL PEAKS").split("\n")
        for line in raw_ms:
            mz_array.append(float(line.split()[0]))
            intensity_array.append(float(line.split()[1]))
        mz_array = np.array(mz_array)
        intensity_array = np.array(intensity_array)

        inchi_key = (
            "Unknown" if not mol.HasProp("INCHIKEY") else mol.GetProp("INCHIKEY")
        )
        instrument = (
            "Unknown" if not mol.HasProp("INSTRUMENT") else mol.GetProp("INSTRUMENT")
        )
        # These two are also optional in real MoNA exports — default like the
        # fields above instead of letting GetProp raise KeyError mid-run.
        molmass = (
            "Unknown" if not mol.HasProp("EXACT MASS") else mol.GetProp("EXACT MASS")
        )
        instrument_type = (
            "Unknown"
            if not mol.HasProp("INSTRUMENT TYPE")
            else mol.GetProp("INSTRUMENT TYPE")
        )
        spectrum = {
            "params": {
                "title": prefix + "_" + str(idx),
                "precursor_type": mol.GetProp("PRECURSOR TYPE"),
                "precursor_mz": mol.GetProp("PRECURSOR M/Z"),
                "molmass": molmass,
                "ms_level": mol.GetProp("SPECTRUM TYPE"),
                "ionmode": mol.GetProp("ION MODE"),
                "source_instrument": instrument,
                "instrument_type": instrument_type,
                "collision_energy": mol.GetProp("COLLISION ENERGY"),
                "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "inchi_key": inchi_key,
            },
            "m/z array": mz_array,
            "intensity array": intensity_array,
        }
        spectra.append(spectrum)
    return spectra


def _filter_spec_indexed(item, config, type2charge):
    """_filter_spec_single on an (index, spectrum) pair, for Pool.imap."""
    index, spectrum = item
    return _filter_spec_single(spectrum, config, type2charge, index)


def _filter_spec_single(spectrum, config, type2charge, index=0):
    """Filter/clean one spectrum. Returns (kept_spectrum_or_None, reject_key).

    reject_key is the records category the rejection counts under, or None for
    rejections the original code did not record (bad SMILES, atom count).
    """
    smiles = spectrum["params"]["smiles"]
    # Guard before AddHs: AddHs(None) raises instead of returning None,
    # so one malformed SMILES would abort the whole run.
    mol = Chem.MolFromSmiles(smiles)
    if mol == None:
        return None, None
    mol = Chem.AddHs(mol)

    # Unify the smiles format
    smiles = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    spectrum["params"]["smiles"] = smiles

    # Filter by instrument type
    if "instrument_type" in config.keys():
        instrument_type = spectrum["params"]["instrument_type"]
        if instrument_type not in config["instrument_type"]:
            return None, "instrument_type"

    # Filter by instrument (MoNA contains too many intrument names to filter out)
    if "instrument" in config.keys():
        instrument = spectrum["params"]["source_instrument"]
        if instrument not in config["instrument"]:
            return None, "instrument"

    # Filter by mslevel
    if "ms_level" in config.keys():
        mslevel = spectrum["params"]["ms_level"]
        if mslevel != config["ms_level"]:
            return None, "ms_level"

    # Filter by atom number and atom type
    if (
        len(mol.GetAtoms()) > config["max_atom_num"]
        or len(mol.GetAtoms()) < config["min_atom_num"]
    ):
        return None, None
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in config["atom_type"]:
            return None, "atom_type"

    # Filter by precursor type
    precursor_type = spectrum["params"]["precursor_type"]
    if precursor_type not in config["precursor_type"]:
        return None, "precursor_type"

    # Filt by peak number
    if len(spectrum["m/z array"]) < config["min_peak_num"]:
        return None, "peak_num"

    # Filter by max m/z
    if (
        np.max(spectrum["m/z array"]) < config["min_mz"]
        or np.max(spectrum["m/z array"]) > config["max_mz"]
    ):
        return None, "max_mz"

    # Theoretical precursor m/z and mass error are always computed (they
    # are stamped on every surviving spectrum for downstream encoders);
    # the ppm cut itself only applies when the config sets a tolerance.
    f = CalcMolFormula(mol)
    molmass = monoisotopic_mass_calculator(f, "f")
    theo_mz = precursor_mz_calculator(precursor_type, molmass)
    ppm = abs(theo_mz - float(spectrum["params"]["precursor_mz"])) / theo_mz * 10**6

    # Filter by ppm (mass error); a precursor picked at a 13C isotope peak is
    # dropped too, but counted separately
    if "ppm_tolerance" in config.keys() and ppm > config["ppm_tolerance"]:
        charge = abs(int(type2charge[precursor_type]))
        error = float(spectrum["params"]["precursor_mz"]) - theo_mz
        for k in (1, 2):
            shifted = abs(error - k * C13_SHIFT / charge) / theo_mz * 10**6
            if shifted <= config["ppm_tolerance"]:
                return None, "isotope_error"
        return None, "ppm_tolerance"

    # Remove the invalid spectra
    if spectrum["intensity array"].max() == spectrum["intensity array"].min():
        return None, "invalid_intensity_array"

    # Seeded per spectrum, so serial and pooled runs draw the same values; the
    # position in the input keeps spectra with one title (or none) independent
    title = str(spectrum["params"].get("title", smiles))
    rng = np.random.default_rng(
        [int(config.get("simulation_seed", 0)), zlib.crc32(title.encode()), index]
    )
    spectrum["params"]["theoretical_precursor_mz"] = theo_mz
    spectrum["params"]["ppm"] = ppm
    spectrum["params"]["simulated_precursor_mz"] = (
        simulate_experimental_mz(theo_mz, config["ppm_tolerance"], rng)
        if "ppm_tolerance" in config.keys()
        else theo_mz
    )
    # With simulate_precursor_ppm set (by prepare_msms.py for the libraries
    # whose precursor m/z the paper treats as theoretical), the library value
    # is replaced by the theoretical m/z plus a Gaussian error within that
    # tolerance, as in the paper.
    simulate_ppm = config.get("simulate_precursor_ppm", 0)
    if simulate_ppm:
        spectrum["params"]["library_precursor_mz"] = spectrum["params"]["precursor_mz"]
        simulated = simulate_experimental_mz(theo_mz, simulate_ppm, rng)
        _replace_precursor_mz(spectrum["params"], round(simulated, 6), theo_mz)
    spectrum["params"]["charge"] = type2charge[precursor_type]  # add charge
    return spectrum, None


def filter_spec(spectra, config, type2charge, num_workers=0):
    """Filter and clean a list of spectra according to a configuration dict.

    Applies sequential filters: instrument type/name, MS level, atom count/type,
    precursor type, peak count, m/z range, and ppm mass error. Each spectrum is
    independent, so with num_workers > 1 the work runs in a process pool
    (order-preserving, output identical to serial).

    Args:
            spectra: List of spectra dicts in MGF format.
            config: Dict of filter thresholds (keys: 'instrument_type', 'ms_level',
                    'atom_type', 'precursor_type', 'min_peak_num', 'min_mz', 'max_mz',
                    'ppm_tolerance', etc.).
            type2charge: Dict mapping precursor type string to charge int.
            num_workers: Process count for parallel filtering (0/1 = serial).

    Returns:
            tuple: (clean_spectra, smiles_list) — filtered spectra and their SMILES.
    """
    # The input is read twice below (filtering, then pairing with results), so
    # a one-pass reader such as pyteomics' IndexedMGF must be materialized.
    spectra = list(spectra)
    if num_workers and num_workers > 1:
        from functools import partial
        from multiprocessing import Pool

        with Pool(num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap(
                        partial(
                            _filter_spec_indexed,
                            config=config,
                            type2charge=type2charge,
                        ),
                        enumerate(spectra),
                        chunksize=256,
                    ),
                    total=len(spectra),
                )
            )
    else:
        results = [
            _filter_spec_single(s, config, type2charge, i)
            for i, s in enumerate(tqdm(spectra))
        ]

    clean_spectra = []
    smiles_list = []
    records = {
        "instrument_type": [],
        "instrument": [],
        "ms_level": [],
        "atom_type": [],
        "precursor_type": [],
        "peak_num": [],
        "max_mz": [],
        "invalud_formula": [],
        "ppm_tolerance": [],
        "isotope_error": [],
        "invalid_intensity_array": [],
    }
    for spectrum, (kept, reject_key) in zip(spectra, results):
        if kept is not None:
            clean_spectra.append(kept)
            smiles_list.append(kept["params"]["smiles"])
        elif reject_key is not None:
            records[reject_key].append(spectrum["params"]["title"])

    print("Filtering records: ")
    for k, v in records.items():
        print("\t{}: {}".format(k, len(v)))

    return clean_spectra, smiles_list


def split_by_scaffold(smiles_list, train_ratio, val_ratio, seed=42):
    """Split compounds into (train, validation, test) SMILES sets, keeping every
    Bemis-Murcko scaffold in one split. The test set is the 1 - train_ratio
    share of the compounds and the validation set the val_ratio share, like
    the random and MaxMin splits in experiments/scripts/prepare_msms.py; unlike MaxMin it
    is fast enough for 100k+ compounds."""
    from rdkit.Chem.Scaffolds import MurckoScaffold

    groups = {}
    for smiles in sorted(set(smiles_list)):
        mol = Chem.MolFromSmiles(smiles)
        key = (
            MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if mol is not None
            else ""
        )
        groups.setdefault(key or smiles, []).append(smiles)  # acyclic: own group
    buckets = list(groups.values())
    random.Random(seed).shuffle(buckets)

    n = sum(len(b) for b in buckets)
    sizes = [int(round(n * (1.0 - train_ratio))), int(round(n * val_ratio))]
    test, val, train = set(), set(), set()
    for bucket in buckets:
        if len(test) < sizes[0]:
            test.update(bucket)
        elif len(val) < sizes[1]:
            val.update(bucket)
        else:
            train.update(bucket)
    return train, val, test


def simulate_experimental_mz(theoretical_mz, relative_mass_tolerance_ppm, rng=None):
    """Simulate experimental precursor m/z by shifting the theoretical value
    within a Gaussian distribution of mass deviations.

    Args:
        theoretical_mz: Theoretical precursor m/z value.
        relative_mass_tolerance_ppm: Relative mass tolerance in ppm.
        rng: numpy Generator to draw from; the global numpy state if None.

    Returns:
        float: Simulated experimental precursor m/z value.
    """

    # Calculate the standard deviation of the Gaussian distribution as 1/3 of the relative mass tolerance
    std_dev = (relative_mass_tolerance_ppm / 1e6 * theoretical_mz) / 3

    # Randomly sample a mass deviation from the Gaussian distribution
    mass_deviation = (rng or np.random).normal(0, std_dev)

    # Shift the theoretical m/z value by the sampled mass deviation to simulate the experimental value
    experimental_mz = theoretical_mz + mass_deviation

    return experimental_mz


def _replace_precursor_mz(params, mz, theo_mz):
    """Set a spectrum's precursor m/z, keeping the fields derived from it in
    step: ppm (the error against the theoretical m/z) and PEPMASS, whose
    intensity, if any, is kept."""
    params["precursor_mz"] = mz
    params["ppm"] = abs(mz - theo_mz) / theo_mz * 10**6
    pepmass = params.get("pepmass")
    if isinstance(pepmass, (tuple, list)):
        params["pepmass"] = (mz, *pepmass[1:])
    elif pepmass is not None:
        params["pepmass"] = mz


def simulate_precursor_mz(spectra, ppm, seed=0):
    """Give spectra whose library precursor m/z is computed from the structure
    a realistic one: the theoretical m/z shifted by a Gaussian error with a
    standard deviation of ppm / 3, as in the FIDDLE paper. The draws are
    seeded, so a file is converted the same way every time. The library value
    is kept as library_precursor_mz.

    Args:
        spectra: Spectra (pyteomics dicts) with precursor_mz, precursor_type
            and a SMILES or molmass to compute the theoretical m/z from.
        ppm: Mass tolerance the error is drawn within (5 for Orbitrap, 10 for
            Q-TOF in the paper).
        seed: Seed of the random generator.

    Returns:
        list: The spectra, with precursor_mz replaced (and ppm and pepmass
        updated to match) and the library value in library_precursor_mz.
    """
    rng = np.random.default_rng(seed)
    out = []
    for spectrum in spectra:
        params = spectrum["params"]
        if params.get("molmass") not in (None, "", "Unknown"):
            mass = float(params["molmass"])
        else:
            mol = Chem.MolFromSmiles(params["smiles"])
            mass = monoisotopic_mass_calculator(mol, mode="mol")
        theo = precursor_mz_calculator(params["precursor_type"], mass)
        params["library_precursor_mz"] = params["precursor_mz"]
        _replace_precursor_mz(
            params, round(simulate_experimental_mz(theo, ppm, rng), 6), theo
        )
        # filter_spec's unseeded draw would be a second, conflicting value
        params.pop("simulated_precursor_mz", None)
        out.append(spectrum)
    return out


def _atom_precursor_mz(precursor_type, mass):
    """Precursor m/z from the atom masses alone, without the electron mass;
    precursor_mz_calculator adds that. Raises ValueError for an unsupported
    precursor type."""
    if precursor_type == "[M+H]+":
        return mass + ATOMS_WEIGHT["H"]
    elif precursor_type == "[M+2H]2+":
        return (mass + 2 * ATOMS_WEIGHT["H"]) / 2
    elif precursor_type == "[M+Na]+":
        return mass + ATOMS_WEIGHT["Na"]
    elif precursor_type == "[M-H]-":
        return mass - ATOMS_WEIGHT["H"]
    elif precursor_type == "[M+H-H2O]+" or precursor_type == "[M-H2O+H]+":
        return mass + ATOMS_WEIGHT["H"] - (ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"])
    elif precursor_type == "[2M+H]+":
        return 2 * mass + ATOMS_WEIGHT["H"]
    elif precursor_type == "[2M-H]-":
        return 2 * mass - ATOMS_WEIGHT["H"]
    elif precursor_type == "[M+H-2H2O]+":
        return (
            mass + ATOMS_WEIGHT["H"] - 2 * (ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"])
        )
    elif precursor_type == "[M+H-NH3]+":
        return mass + ATOMS_WEIGHT["H"] - (ATOMS_WEIGHT["N"] + ATOMS_WEIGHT["H"] * 3)
    elif precursor_type == "[M+H+NH3]+" or precursor_type == "[M+NH4]+":
        return mass + ATOMS_WEIGHT["H"] + (ATOMS_WEIGHT["N"] + ATOMS_WEIGHT["H"] * 3)
    elif precursor_type == "[M+H-CH2O2]+":
        return (
            mass
            + ATOMS_WEIGHT["H"]
            - (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"] * 2)
        )
    elif precursor_type == "[M+H-CH4O2]+":
        return (
            mass
            + ATOMS_WEIGHT["H"]
            - (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["H"] * 4 + ATOMS_WEIGHT["O"] * 2)
        )
    elif precursor_type == "[M-H-CO2]-" or precursor_type == "[M-CHO2]-":
        return mass - ATOMS_WEIGHT["H"] - (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["O"] * 2)
    elif precursor_type == "[M-H-H2O]-" or precursor_type == "[M-H2O-H]-":
        return mass - ATOMS_WEIGHT["H"] - (ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"])
    elif precursor_type == "[M+CH2O2-H]-":  # formate adduct, [M+FA-H]-
        return (
            mass
            - ATOMS_WEIGHT["H"]
            + (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"] * 2)
        )
    else:
        raise ValueError("Unsupported precursor type: {}".format(precursor_type))


def _atom_neutral_mass(precursor_type, precursor_mz):
    """The inverse of _atom_precursor_mz, without the electron mass;
    mass_calculator applies that. Raises ValueError for an unsupported
    precursor type."""
    if precursor_type == "[M+H]+":
        return precursor_mz - ATOMS_WEIGHT["H"]
    elif precursor_type == "[M+2H]2+":
        return precursor_mz * 2 - 2 * ATOMS_WEIGHT["H"]
    elif precursor_type == "[M+Na]+":
        return precursor_mz - ATOMS_WEIGHT["Na"]
    elif precursor_type == "[M-H]-":
        return precursor_mz + ATOMS_WEIGHT["H"]
    elif precursor_type == "[M+H-H2O]+" or precursor_type == "[M-H2O+H]+":
        return (
            precursor_mz
            - ATOMS_WEIGHT["H"]
            + (ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"])
        )
    elif precursor_type == "[2M+H]+":
        return (precursor_mz - ATOMS_WEIGHT["H"]) / 2
    elif precursor_type == "[2M-H]-":
        return (precursor_mz + ATOMS_WEIGHT["H"]) / 2
    elif precursor_type == "[M+H-2H2O]+":
        return (
            precursor_mz
            - ATOMS_WEIGHT["H"]
            + 2 * (ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"])
        )
    elif precursor_type == "[M+H-NH3]+":
        return (
            precursor_mz
            - ATOMS_WEIGHT["H"]
            + (ATOMS_WEIGHT["N"] + ATOMS_WEIGHT["H"] * 3)
        )
    elif precursor_type == "[M+H+NH3]+" or precursor_type == "[M+NH4]+":
        return (
            precursor_mz
            - ATOMS_WEIGHT["H"]
            - (ATOMS_WEIGHT["N"] + ATOMS_WEIGHT["H"] * 3)
        )
    elif precursor_type == "[M+H-CH2O2]+":
        return (
            precursor_mz
            - ATOMS_WEIGHT["H"]
            + (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"] * 2)
        )
    elif precursor_type == "[M+H-CH4O2]+":
        return (
            precursor_mz
            - ATOMS_WEIGHT["H"]
            + (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["H"] * 4 + ATOMS_WEIGHT["O"] * 2)
        )
    elif precursor_type == "[M-H-CO2]-" or precursor_type == "[M-CHO2]-":
        return (
            precursor_mz
            + ATOMS_WEIGHT["H"]
            + (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["O"] * 2)
        )
    elif precursor_type == "[M-H-H2O]-" or precursor_type == "[M-H2O-H]-":
        return (
            precursor_mz
            + ATOMS_WEIGHT["H"]
            + (ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"])
        )
    elif precursor_type == "[M+CH2O2-H]-":  # formate adduct, [M+FA-H]-
        return (
            precursor_mz
            + ATOMS_WEIGHT["H"]
            - (ATOMS_WEIGHT["C"] + ATOMS_WEIGHT["H"] * 2 + ATOMS_WEIGHT["O"] * 2)
        )
    else:
        raise ValueError("Unsupported precursor type: {}".format(precursor_type))


# Mass of an electron (Da). An ion's m/z is the mass of its atoms minus that of
# the electrons it lost (or plus those it gained), per charge: [M+H]+ adds a
# proton (1.007276 Da), not a hydrogen atom (1.007825 Da).
ELECTRON_MASS = 0.000548579909


def _charge_sign(precursor_type):
    text = str(precursor_type).strip()
    if text.endswith("+"):
        return 1
    if text.endswith("-"):
        return -1
    raise ValueError("Unsupported precursor type: {}".format(precursor_type))


def precursor_mz_calculator(precursor_type, mass):
    """Compute the theoretical precursor m/z from a neutral monoisotopic mass.

    Args:
            precursor_type: Adduct string, e.g. '[M+H]+'.
            mass: Neutral monoisotopic mass in Da.

    Returns:
            float: Theoretical precursor m/z, with the electron mass accounted
            for (an [M+H]+ ion is M plus a proton).

    Raises:
            ValueError: If precursor_type is not supported.
    """
    atoms = _atom_precursor_mz(precursor_type, mass)
    return atoms - _charge_sign(precursor_type) * ELECTRON_MASS


def mass_calculator(precursor_type, precursor_mz):
    """Back-calculate the neutral monoisotopic mass from a precursor m/z.

    The inverse of precursor_mz_calculator.

    Args:
            precursor_type: Adduct string, e.g. '[M+H]+'.
            precursor_mz: Observed precursor m/z.

    Returns:
            float: Neutral monoisotopic mass in Da.

    Raises:
            ValueError: If precursor_type is not supported.
    """
    sign = _charge_sign(precursor_type)
    return _atom_neutral_mass(precursor_type, precursor_mz + sign * ELECTRON_MASS)


def precursor_charge(precursor_type):
    """Absolute charge of an adduct, e.g. 2 for '[M+2H]2+'."""
    match = re.search(r"\](\d*)[+-]$", precursor_type)
    if match is None:
        raise ValueError("Unsupported precursor type: {}".format(precursor_type))
    return int(match.group(1) or 1)


def neutral_mass_per_mz(precursor_type):
    """d(neutral mass)/d(m/z) for an adduct: charge / (number of M), e.g. 1 for
    '[M+H]+', 2 for '[M+2H]2+' and 0.5 for '[2M+H]+'."""
    return mass_calculator(precursor_type, 1001.0) - mass_calculator(
        precursor_type, 1000.0
    )


def precursor_window_da(precursor_type, precursor_mz, ppm):
    """Neutral-mass window (Da) for a precursor m/z error of `ppm`.

    Instrument error is relative to the measured m/z, so a ppm tolerance is
    applied there and carried to the neutral mass of the adduct.
    """
    return ppm * precursor_mz / 1e6 * neutral_mass_per_mz(precursor_type)


def isotope_mass_shift(precursor_type, k):
    """How much heavier the neutral mass looks when the precursor m/z was read
    from the k-th 13C isotope peak instead of the monoisotopic one."""
    return (
        k
        * C13_SHIFT
        / precursor_charge(precursor_type)
        * neutral_mass_per_mz(precursor_type)
    )
