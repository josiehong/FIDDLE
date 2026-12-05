import numpy as np
import re
from decimal import Decimal
from tqdm import tqdm
import pandas as pd
import random

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

from .mol_utils import (
    monoisotopic_mass_calculator,
    formula_to_dict,
    formula_to_vector,
    dict_to_formula,
)

# ------------------------ Main Functions ------------------------


# Several energies in one spectrum ("HCD (NCE 20-30-40%)", "30-50 eV",
# "stepped 20,40,60"). The model was trained on single-energy spectra, so these
# are dropped rather than encoded as, say, the mean energy.
_STEPPED_CE = re.compile(r"\d\s*%?\s*[-,/]\s*\d|\bstep", re.IGNORECASE)


def is_stepped_collision_energy(ce_str):
    """True for a stepped or ranged collision energy string."""
    return bool(_STEPPED_CE.search(str(ce_str)))


_CE_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def precursor_mz_key(encoder):
    """The spectrum field the model reads its precursor m/z from, in training
    and in prediction alike: PRECURSOR_MZ, or SIMULATED_PRECURSOR_MZ with the
    encoding's use_simulated_precursor_mz set. PRECURSOR_MZ is the measured
    value; the data filter replaces it for the libraries whose value is
    computed from the structure (simulate_precursor_ppm in their config
    section: NIST20 and NIST23)."""
    if encoder.get("use_simulated_precursor_mz", False):
        return "simulated_precursor_mz"
    return "precursor_mz"


def mean_collision_energy(ce_str):
    """The mean of the energies in a stepped collision energy string, as a
    single-energy string parse_collision_energy reads ('20,40,60' -> '40.0',
    'HCD (NCE 20-30-40%)' -> '30.0 nce'). None when no number is found."""
    numbers = [float(n) for n in _CE_NUMBER.findall(str(ce_str))]
    if not numbers:
        return None
    mean = sum(numbers) / len(numbers)
    text = str(ce_str).lower()
    return f"{mean} nce" if "%" in text or "nce" in text else str(mean)


def resolve_collision_energy(ce_str, mode="drop"):
    """Apply an encoder's ``stepped_collision_energy`` policy to a collision
    energy string: 'drop' returns None for a stepped energy, 'mean' replaces it
    with its mean energy (timsTOF libraries merge 20/40/60 eV spectra). Single
    energies pass through unchanged."""
    ce_str = str(ce_str)
    if not is_stepped_collision_energy(ce_str):
        return ce_str
    if mode == "mean":
        return mean_collision_energy(ce_str)
    if mode == "drop":
        return None
    raise ValueError(f"Unknown stepped_collision_energy mode {mode!r}")


def spec2arr(spectra, encoder, num_workers=0):
    """data format
    [
        {'title': <str>, 'formula': <numpy array>, 'env': <numpy array>, 'spec': <numpy array>},
        {'title': <str>, 'formula': <numpy array>, 'env': <numpy array>, 'spec': <numpy array>},
        ....
    ]

    Encoding is independent per spectrum, so with num_workers > 1 the work is
    farmed to a process pool (order-preserving, output identical to serial).
    """
    if num_workers and num_workers > 1:
        from functools import partial
        from multiprocessing import Pool

        with Pool(num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap(
                        partial(spec2arr_single, encoder=encoder),
                        spectra,
                        chunksize=64,
                    ),
                    total=len(spectra),
                )
            )
    else:
        results = [spec2arr_single(s, encoder) for s in tqdm(spectra)]

    data = []
    bad_data = []
    for spectrum, data_item in zip(spectra, results):
        if data_item != None:
            data.append(data_item)
        else:
            bad_data.append(spectrum["params"]["title"])

    if encoder.get("stepped_collision_energy", "drop") == "drop":
        n_stepped = sum(
            is_stepped_collision_energy(s["params"].get("collision_energy", ""))
            for s in spectra
        )
        if n_stepped:
            print(f"Dropped {n_stepped} spectra with a stepped collision energy")
    return data, bad_data


def spec2pair(data, bad_title, encoder):
    # Extract df of spectra index and smiles
    df = {"index": [], "smiles": []}

    for idx, data_item in enumerate(tqdm(data)):
        if data_item["title"] in bad_title:
            continue

        df["index"].append(idx)
        df["smiles"].append(data_item["smiles"])
    df = pd.DataFrame(df)

    # Extract positive pairs
    print("Extracting positive and negative pairs...")
    positive_pairs, negative_pairs = generate_pairs(df)

    # Ensure balanced samples
    num_samples = min(len(positive_pairs), len(negative_pairs))
    # sort the sets to a sequence first: random.sample rejects sets (Python >=3.11)
    # and a deterministic population order makes the seeded sample reproducible.
    sampled_positive_pairs = random.sample(sorted(positive_pairs), num_samples)
    sampled_negative_pairs = random.sample(sorted(negative_pairs), num_samples)

    # Convert pairs to dataframe
    data_pairs = {"idx1": [], "idx2": [], "label": []}
    for idx1, idx2 in sampled_positive_pairs:
        data_pairs["idx1"].append(idx1)
        data_pairs["idx2"].append(idx2)
        data_pairs["label"].append(1)
    for idx1, idx2 in sampled_negative_pairs:
        data_pairs["idx1"].append(idx1)
        data_pairs["idx2"].append(idx2)
        data_pairs["label"].append(0)

    return data_pairs


# ------------------------ Helper Functions ------------------------


def generate_pairs(df):
    """Sample one positive (same compound) and one negative (different
    compound) partner per spectrum.

    Same sampling distribution as the original implementation — uniform over
    the row's group minus itself for positives; uniform over the other groups,
    then uniform over that group's members, for negatives — but O(n) instead
    of rescanning every group per row (each row belongs to exactly one smiles
    group, so "groups not containing this row" is just "every other group").
    """
    group_members = {s: list(idx) for s, idx in df.groupby("smiles").groups.items()}
    group_keys = list(group_members.keys())
    n_groups = len(group_keys)

    positive_pairs = set()
    negative_pairs = set()

    for row_name, smiles in tqdm(zip(df.index, df["smiles"]), total=len(df)):
        # Positive pair (from the same group)
        members = group_members[smiles]
        if len(members) > 1:
            positive_pair = row_name
            while positive_pair == row_name:
                positive_pair = random.choice(members)
            positive_pairs.add(tuple(sorted((row_name, positive_pair))))

        # Negative pair (from a different group)
        if n_groups > 1:
            other = smiles
            while other == smiles:
                other = group_keys[random.randrange(n_groups)]
            negative_pair = random.choice(group_members[other])
            negative_pairs.add(tuple(sorted((row_name, negative_pair))))

    return positive_pairs, negative_pairs


def spec2arr_single(spectrum, encoder):
    # convert molecular object to formula string
    mol = Chem.MolFromSmiles(spectrum["params"]["smiles"])
    if mol is None:
        # AddHs(None) raises instead of returning None — skip the record
        print("Failed to parse smiles: {}".format(spectrum["params"]["smiles"]))
        return None
    mol = Chem.AddHs(mol)
    try:
        formula = CalcMolFormula(mol)  # formula string
    except:
        print(
            "Failed to convert smiles to formula: {}".format(
                spectrum["params"]["smiles"]
            )
        )
        return None

    charge = int(encoder["type2charge"][spectrum["params"]["precursor_type"]])
    precursor_mz = float(spectrum["params"][precursor_mz_key(encoder)])

    # spec array
    good_spec, mz_array, int_array, spec_arr = generate_ms(
        x=spectrum["m/z array"],
        y=spectrum["intensity array"],
        precursor_mz=precursor_mz,
        resolution=encoder["resolution"],
        max_mz=encoder["max_mz"],
        charge=charge,
    )
    if not good_spec:
        print("Failed to generate mass spectra: {}".format(spectrum["params"]["title"]))
        return None  # invalid spectra

    ce_str = resolve_collision_energy(
        spectrum["params"]["collision_energy"],
        encoder.get("stepped_collision_energy", "drop"),
    )
    if ce_str is None:
        return None  # stepped collision energy, counted in spec2arr

    # env array
    adjust_formula, adjust_precursor_type = melt_neutral_precursor(
        formula, spectrum["params"]["precursor_type"]
    )
    ce, nce = parse_collision_energy(
        ce_str=ce_str,
        precursor_mz=precursor_mz,
        charge=abs(charge),
    )
    if ce == None and nce == None:
        print(
            'Failed to parse collision energy: "{}"'.format(
                spectrum["params"]["collision_energy"]
            )
        )
        return None
    env_arr = np.array(
        [
            precursor_mz,
            nce,
            encoder["precursor_type"][adjust_precursor_type],
        ]
    )

    # mass
    # iso_mass = monoisotopic_mass_calculator(mol, mode='mol')
    iso_mass = monoisotopic_mass_calculator(adjust_formula, mode="f")

    # formula array
    formula_vec = formula_to_vector(adjust_formula)
    f_arr = np.array(formula_vec)

    return {
        "title": spectrum["params"]["title"],
        "smiles": spectrum["params"]["smiles"],
        "formula": f_arr.astype(np.float32),
        "mass": iso_mass,
        "charge": charge,
        "spec": spec_arr.astype(np.float32),
        "env": env_arr.astype(np.float32),
        "mz": mz_array,
        "intensity": int_array,
    }


def generate_ms(x, y, precursor_mz, resolution=1, max_mz=1500, charge=1):
    """
    Input:  x   [float list denotes the x-coordinate of peaks]
            y   [float list denotes the y-coordinate of peaks]
            precursor_mz    [float denotes the parent ion]
            resolution      [float denotes the resolution of spectra]
            max_mz          [integer denotes the maximum m/z value of spectra]
            charge          [float denotes the charge of spectra]
    Return: ms  [numpy array denotes the mass spectra]
    """
    assert len(x) == len(y), "The length of x and y should be the same."

    x, y = remove_precursor_isotopic_peaks(
        x, y, precursor_mz, charge, tolerance=resolution / 10
    )
    x = np.array(x)
    y = np.array(y)
    if len(x) == 0 or y.max() - y.min() == 0:
        return False, None, None, None

    # (1) Smooth the MS/MS (no benefit)
    # y = np.sqrt(y)
    # (2) Sharpen the MS/MS
    # y = y ** 2

    # Prepare parameters using Decimal for precision
    resolution = Decimal(str(resolution))
    max_mz = Decimal(str(max_mz))

    # Initialize mass spectra vector with zeros
    intensity_val = np.zeros(int(max_mz // resolution))
    mz_val = np.zeros(
        int(max_mz // resolution)
    )  # Save the m/z of the strongest peak falling in this bin
    bin_max_intensity = np.zeros(
        int(max_mz // resolution)
    )  # Track the per-bin max single-peak intensity

    # Convert x, y to indices and accumulate in the mass spectra vector.
    # Bin index = floor(mz / resolution), computed in float with a small
    # epsilon instead of per-peak Decimal parsing (~100x cheaper in the
    # hottest loop of preprocessing). The epsilon absorbs float representation
    # error on exact bin boundaries (100.2 * 5 = 500.99999... must bin to
    # 501): peak m/z values carry <= 5 decimals, so true off-boundary products
    # sit >= 5e-4 from an integer while float error is < 1e-8 — 1e-6 separates
    # the two cleanly. Parity with the old Decimal formula is pinned by tests.
    inv_res = float(1 / resolution)
    n_bins = len(intensity_val)
    for mz, intensity in zip(x, y):
        idx = int(mz * inv_res + 1e-6)
        if idx >= n_bins:
            # A peak at exactly max_mz bins one past the end (filters admit
            # m/z == max_mz); drop it rather than crash mid-run.
            continue

        intensity_val[idx] += intensity  # Accumulate the intensity in the bin
        if (
            intensity > bin_max_intensity[idx]
        ):  # Record m/z of the strongest peak in the bin
            bin_max_intensity[idx] = intensity
            mz_val[idx] = mz

    # Normalize to 0-1 range
    intensity_val = (intensity_val - intensity_val.min()) / (
        intensity_val.max() - intensity_val.min()
    )

    # Stack the arrays horizontally
    stacked_ms = np.column_stack((intensity_val, mz_val))

    return True, x, y, stacked_ms


def remove_precursor_isotopic_peaks(x, y, precursor_mz, charge, tolerance=0.1):
    """Remove precursor and its isotopic peaks from an MS/MS spectrum.

    Args:
        x: m/z array of fragment peaks.
        y: Intensity array of fragment peaks.
        precursor_mz: Precursor ion m/z.
        charge: Precursor charge state (determines isotope spacing = 1/|charge|).
        tolerance: m/z window (Da) to match a peak to a theoretical isotope.

    Returns:
        tuple[list, list]: Filtered (x, y) with isotopic peaks removed.
    """
    # Calculate the spacing between isotopic peaks
    spacing = 1 / abs(charge)

    # Generate theoretical isotopic peaks. Isotopologues carry EXTRA neutrons,
    # so they sit ABOVE the monoisotopic precursor m/z (M, M+1/z, M+2/z, ...);
    # a downward ladder would instead delete genuine neutral-loss fragments
    # just below the precursor while leaving the real isotope peaks in place.
    max_isotopes = (
        5  # Typically, we consider up to 5 isotopic peaks for large molecules
    )
    theoretical_isotopic_peaks = [
        precursor_mz + i * spacing for i in range(max_isotopes)
    ]

    # Identify isotopic peaks
    isotopic_peaks = []
    for value in x:
        for theoretical_peak in theoretical_isotopic_peaks:
            if abs(value - theoretical_peak) <= tolerance:
                isotopic_peaks.append(value)
                break

    # Remove isotopic peaks from x and y
    filtered_x = []
    filtered_y = []
    for xi, yi in zip(x, y):
        if xi not in isotopic_peaks:
            filtered_x.append(xi)
            filtered_y.append(yi)

    return filtered_x, filtered_y


def parse_collision_energy(ce_str, precursor_mz, charge=1):
    """Parse a free-text collision energy string into (ce, nce) values.

    Handles a wide range of formats from NIST, MassBank, and CASMI.
    If only one of ce/nce can be determined, the other is derived via the
    charge-factor formula. Returns (None, None) if the string is unparseable.

    Args:
        ce_str: Raw collision energy string from spectrum metadata.
        precursor_mz: Precursor m/z, used for ce↔nce conversion.
        charge: Precursor charge state (default 1).

    Returns:
        tuple[float | None, float | None]: (ce in eV, nce dimensionless).
    """
    # ratio constants for NCE
    # charge = int(charge.lstrip('+').lstrip('-'))
    charge_factor = {1: 1, 2: 0.9, 3: 0.85, 4: 0.8, 5: 0.75, 6: 0.75, 7: 0.75, 8: 0.75}

    ce = None
    nce = None

    # match collision energy (eV)
    matches_ev = {
        # NIST20
        r"^[\d]+[.]?[\d]*$": lambda x: float(x),
        r"^[\d]+[.]?[\d]*[ ]?eV$": lambda x: float(x.rstrip(" eV")),
        r"^[\d]+[.]?[\d]*[ ]?ev$": lambda x: float(x.rstrip(" ev")),
        r"^[\d]+[.]?[\d]*[ ]?v$": lambda x: float(x.rstrip(" v")),
        r"^[\d]+[.]?[\d]*[ ]?V$": lambda x: float(x.rstrip(" V")),
        r"^NCE=[\d]+[.]?[\d]*% [\d]+[.]?[\d]*eV$": lambda x: float(
            x.split()[1].rstrip("eV")
        ),
        r"^nce=[\d]+[.]?[\d]*% [\d]+[.]?[\d]*ev$": lambda x: float(
            x.split()[1].rstrip("ev")
        ),
        # MassBank
        r"^hcd[\d]+[.]?[\d]*$": lambda x: float(x.lstrip("hcd")),
        r"^[\d]+HCD$": lambda x: float(x.rstrip("HCD")),  # 35HCD
    }
    for k, v in matches_ev.items():
        if re.match(k, ce_str):
            ce = v(ce_str)
            break
    # match collision energy (NCE)
    matches_nce = {
        # MassBank
        r"^[\d]+[.]?[\d]*[ ]?[%]? \(nominal\)$": lambda x: float(
            x.rstrip("% (nominal)")
        ),
        r"^[\d]+[.]?[\d]*[ ]?nce$": lambda x: float(x.rstrip(" nce")),
        r"^[\d]+[.]?[\d]*[ ]?\(nce\)$": lambda x: float(x.rstrip(" (nce)")),
        r"^NCE=[\d]+\%$": lambda x: float(x.lstrip("NCE=").rstrip("%")),
        r"^[\d]+[.]?[\d]*\([Nn][Cc][Ee]\)$": lambda x: float(
            x.split("(")[0]
        ),  # 90(NCE)
        r"^HCD \(NCE [\d]+[.]?[\d]*%\)$": lambda x: float(
            x.split(" ")[-1].rstrip("%)")
        ),  # HCD (NCE 40%)
        # CASMI
        r"^[\d]+[.]?[\d]*[ ]?\(nominal\)$": lambda x: float(
            x.rstrip("(nominal)").rstrip(" ")
        ),
    }
    for k, v in matches_nce.items():
        if re.match(k, ce_str):
            # Keep NCE on the percent scale (e.g. 35.0, not 0.35): the
            # eV branch below derives nce = ce*500*cf/precursor_mz, which is
            # percent-scaled, and the ce inverse assumes the same units. A
            # 0.01 factor here put directly-parsed NCE ~100x below eV-derived
            # NCE in the env features and made the derived ce ~100x too small.
            nce = v(ce_str)
            break

    if ce_str == UNKNOWN_COLLISION_ENERGY:
        ce = UNKNOWN_COLLISION_ENERGY_EV

    if nce == None and ce != None:
        nce = ce * 500 * charge_factor[charge] / precursor_mz
    elif ce == None and nce != None:
        ce = nce * precursor_mz / (500 * charge_factor[charge])
    else:
        # raise Exception('Collision energy parse error: {}'.format(ce_str))
        return None, None
    return ce, nce


# An unknown collision energy is predicted at this assumed energy
UNKNOWN_COLLISION_ENERGY = "Unknown"
UNKNOWN_COLLISION_ENERGY_EV = 40


def melt_neutral_precursor(formula, precursor_type):
    """Fold neutral losses/adducts from the precursor type into the molecular formula.

    For example, '[M+H-H2O]+' removes H2O from the formula and returns '[M+H]+'.
    This normalizes the formula so it reflects the neutral molecule after accounting
    for common in-source fragmentations.

    Args:
        formula: Molecular formula string of the neutral compound.
        precursor_type: Adduct/loss string, e.g. '[M+H-H2O]+'.

    Returns:
        tuple[str, str]: (adjusted_formula, simplified_precursor_type).
    """
    precursor_type = unify_precursor_type(precursor_type)

    # Larger formulas first so e.g. 'H2O' never matches inside 'CH2O2'; no \b
    # word boundaries — '\d*\bH2O' can never match multi-count losses like
    # '-2H2O' (no boundary between '2' and 'H'), which left the formula
    # unadjusted while step 2 still rewrote the precursor type.
    neutrue_list = ["CH4O2", "CH2O2", "H2O", "NH3", "CO2"]
    neutrue_counts = {}

    # Step 1: Get the count of neutral losses/adducts
    for neutrue in neutrue_list:
        if neutrue in precursor_type:
            pattern = r"([-+]?\d*)" + neutrue
            matches = re.findall(pattern, precursor_type)
            if matches:
                count = matches[0]
                if count == "+":
                    count = 1
                elif count == "-":
                    count = -1
                else:
                    try:
                        count = int(count)
                    except Exception as e:
                        print("Get the count of neutral losses/adducts", e)
                        print(precursor_type, neutrue, matches, count)
                neutrue_counts[neutrue] = count
                break  # only one neutral adduct is allowed

    # Step 2: Remove neutral losses/adducts from the precursor type string
    pattern = r"([-+]?\d*)(?:" + "|".join(neutrue_list) + ")"
    adjust_precursor_type = re.sub(pattern, "", precursor_type)

    # Step 3: Add neutral losses/adducts to formula
    f_dict = formula_to_dict(formula)
    for neutrue, count in neutrue_counts.items():
        n_dict = formula_to_dict(neutrue)
        for k, v in n_dict.items():
            if k in f_dict.keys():
                try:
                    f_dict[k] += int(v) * count
                except Exception as e:
                    print("Add neutral losses/adducts to formula", e)
                    print(f_dict, int(v) * count)
            else:
                f_dict[k] = int(v) * count
    adjust_formula = dict_to_formula(f_dict)

    return adjust_formula, adjust_precursor_type


def unify_precursor_type(precursor_type):
    # +1+-neutrue
    # '[M+H-H2O]+', '[M-H2O+H]+', '[M+H-2H2O]+', '[M+H-NH3]+', '[M+H+NH3]+', '[M+NH4]+', '[M+H-CH2O2]+', '[M+H-CH4O2]+'
    # -1+-neutrue
    # '[M-H-CO2]-', '[M-CHO2]-', '[M-H-H2O]-'
    if precursor_type in ("[M+FA-H]-", "[M+HCOO]-", "[M+HCO2]-", "[M+HCOOH-H]-"):
        return "[M+CH2O2-H]-"  # formate adduct
    if precursor_type == "[M+NH4]+":
        return "[M+H+NH3]+"
    elif precursor_type == "[M-CHO2]-":
        return "[M-H-CO2]-"
    elif precursor_type == "[M-H2O+H]+":
        return "[M+H-H2O]+"
    else:
        return precursor_type
