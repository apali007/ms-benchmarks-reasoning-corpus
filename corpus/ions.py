# Peptide masses, theoretical b/y ions, and matching them to the observed peaks
import re

import numpy as np

from constants import MASS_PROTON, NEUTRAL_LOSS_MASSES, NEUTRAL_LOSS_RESIDUES, VARIABLE_MODS

# Compute theoretical b and y ions for a peptide sequence
def theoretical_ions(peptide, aa_masses, charge=1):
    b_ions, y_ions = {}, {}
    mass = 0.0
    for i in range(len(peptide) - 1):
        mass += aa_masses[peptide[i]]
        b_ions[f"b{i+1}"] = (mass + charge * MASS_PROTON) / charge
    mass = 0.0
    for i in range(len(peptide) - 1, 0, -1):
        mass += aa_masses[peptide[i]]
        y_ions[f"y{len(peptide)-i}"] = (mass + NEUTRAL_LOSS_MASSES['H2O'] + charge * MASS_PROTON) / charge
    return b_ions, y_ions

def match_ions(peptide, mz_list, intensity_list, aa_masses, fragment_tolerance, max_fragment_charge):
    # Each theoretical ion: (loss_rank, name, charge, loss, m/z). Intact ions have loss_rank 0, neutral losses 1.
    theoretical = []
    # sorted by m/z, so the peaks near each ion can be found with a binary search
    peaks = sorted(zip(mz_list, intensity_list))
    peak_mzs = np.array([mz for mz, _ in peaks])

    for charge in range(1, max_fragment_charge + 1):
        b_ions, y_ions = theoretical_ions(peptide, aa_masses, charge)
        for name, tmz in {**b_ions, **y_ions}.items():
            theoretical.append((0, name, charge, None, tmz))
            # b_i holds the first i residues, y_i the last i
            i = int(name[1:])
            # whole tokens: a modified residue losses nothing unless its token is listed here.
            residues = set(peptide[:i] if name[0] == 'b' else peptide[-i:])
            for loss, loss_mass in NEUTRAL_LOSS_MASSES.items():
                # a fragment can only lose H2O/NH3 if it has a residue whose side chain can lose it
                if residues & NEUTRAL_LOSS_RESIDUES[loss]:
                    theoretical.append((1, name, charge, loss, tmz - loss_mass / charge))

    # All (ion, charge, peak) pairs within tolerance: peaks[start:end] are the peaks within tolerance of each ion
    theoretical_mzs = np.array([ion[4] for ion in theoretical])
    starts = np.searchsorted(peak_mzs, theoretical_mzs - fragment_tolerance, side='left')
    ends = np.searchsorted(peak_mzs, theoretical_mzs + fragment_tolerance, side='right')

    candidates = []
    for (loss_rank, name, charge, loss, tmz), start, end in zip(theoretical, starts, ends):
        for peak_idx in range(start, end):
            mz, intensity = peaks[peak_idx]
            error = abs(mz-tmz)
            candidates.append((loss_rank, charge, error, -intensity, name, loss, peak_idx, tmz))

    # Intact before neutral loss, lower charge first, then closest, then most intense; 
    # each ion and each peak used at most once
    candidates.sort()
    assigned, assigned_peaks = {}, set()
    for loss_rank, charge, error, _, name, loss, peak_idx, tmz in candidates:
        if (name, charge, loss) in assigned or peak_idx in assigned_peaks:
            continue
        assigned[(name, charge, loss)] = (*peaks[peak_idx], tmz)
        assigned_peaks.add(peak_idx)

    # One peak per ladder position: prefer intact over neutral loss, then the lowest charge
    matched_b, matched_y = {}, {}
    for (name, charge, loss), (mz, intensity, tmz) in sorted(assigned.items(), key=lambda kv: (kv[0][2] is not None, kv[0][1])):
        target = matched_b if name.startswith('b') else matched_y
        if name not in target:
            target[name] = (mz, intensity, charge, loss, tmz)

    noise = [peak for idx, peak in enumerate(peaks) if idx not in assigned_peaks]

    return matched_y, matched_b, assigned, noise

def tokenize_peptide(modified_peptide):
    # One token per residue, keeping its modification, GM[15.9949]K -> ['G', 'M[15.9949]', 'K']
    return re.findall(r'[A-Z](?:\[[^\]]+\])*', modified_peptide)

def add_modified_residues(aa_masses, tokens):
    #Add a mass entry for each modified residue in this peptide
    masses = dict(aa_masses)
    for token in tokens:
        if '[' in token:
            deltas = re.findall(r'\[([^\]]+)\]', token)
            masses[token] = aa_masses[token[0]] + sum(VARIABLE_MODS[delta][1] for delta in deltas)

    return masses