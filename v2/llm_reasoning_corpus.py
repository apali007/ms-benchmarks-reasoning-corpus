import os
import json
import re
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import argparse
from collections import Counter, defaultdict
from datetime import datetime

from constants import (
    AA_MASSES, NEUTRAL_LOSS_MASSES, NEUTRAL_LOSS_RESIDUES, MASS_PROTON,
    DATASET_METADATA_ROOT, VARIABLE_MODS, SEARCH_OUTPUT_ROOT
)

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

def residue_parts(residue, fixed_mods):
    # Mass components of a residue: [(label, mass)], the unmodified residue first
    aa = residue[0]
    parts = [(aa, AA_MASSES[aa])]
    if aa in fixed_mods:
        parts.append(("its fixed modification", fixed_mods[aa]))
    for delta in re.findall(r'\[([^\]]+)\]', residue):
        name, mass = VARIABLE_MODS[delta]
        parts.append((name, mass))
    return parts
                            
def residue_text(residue, fixed_mods):
    # Spell out any modifications so the residue mass can be checked against the standard table.
    parts = residue_parts(residue, fixed_mods)
    if len(parts) == 1:
        return residue
    labels = [label for label, _ in parts[1:]]
    mass_text = " + ".join(f"{mass:.5f}" for _, mass in parts)
    return f"{parts[0][0]} with {' and '.join(labels)} ({mass_text} = {sum(m for _, m in parts):.5f} Da)"

def match_text(residues, fixed_mods):
    # One residue "matches" its mass; several are only "consistent with" their total mass
    if len(residues) == 1:
        return f"matches the residue mass of {residue_text(residues[0], fixed_mods)}"
    # a modified residue is named with its modification in brackets, and its masses join the sum
    names, masses = [], []
    for residue in residues:
        parts = residue_parts(residue, fixed_mods)
        labels = [label for label, _ in parts[1:]]
        names.append(parts[0][0] + (f" (with { ' and '.join(labels)})" if labels else ""))
        masses += [m for _, m in parts]
    return (f"is consistent with {', '.join(names[:-1])} and {names[-1]} "
            f"({' + '.join(f'{m:.5f}' for m in masses)} = {sum(masses):.5f} Da)")

def build_ladder(ion_type, matched_ion, label_peptide, precursor_mz, precursor_charge, fixed_mods):
    # Numbers only: one step per observed ion, plus one a precursor-derived terminal residue
    precursor_neutral_mass = precursor_mz * precursor_charge - precursor_charge * MASS_PROTON
    residues = list(reversed(label_peptide)) if ion_type == 'y' else list(label_peptide)
    n = len(residues)
    steps = []
    last_ion = None # (number, ion_mass) of the last observed ion
    ptms_explained = set()

    # Position from N-terminus (1-based), so y and b refer to the same residue numbering
    def to_pos(i):
        return n - i + 1 if ion_type == 'y' else i

    for i in range(1, n + 1):
        peak_information = matched_ion.get(f"{ion_type}{i}")

        if peak_information is None:
            # The full length ion is never observed; recover the last residue from the precursor
            # only if ion n-1 was observed: then exactly one residue is left
            if i == n and last_ion is not None and last_ion[0] == n - 1:
                prev_mass = last_ion[1]
                if ion_type == 'y':
                    aa_mass = precursor_neutral_mass - prev_mass + MASS_PROTON
                else:
                    aa_mass = precursor_neutral_mass - NEUTRAL_LOSS_MASSES['H2O'] - prev_mass + MASS_PROTON
                steps.append({
                    "method": "precursor", "ion_type": ion_type, "prev_ion": f"{ion_type}{n-1}",
                    "prev_mass": prev_mass, "precursor_mz": precursor_mz, "precursor_charge": precursor_charge,
                    "neutral_mass": precursor_neutral_mass, "residue_mass": aa_mass,
                    "residues": [residues[i-1]], "positions": [to_pos(i)] # always one residue 
                })
            continue

        (mz, intensity, charge, loss, tmz) = peak_information
        step = {
            "ion": f"{ion_type}{i}", "mz": float(mz), "theoretical_mz": float(tmz), 
            "intensity": float(intensity), "charge": charge, "loss": loss,
        }
        ion_mass = mz * charge - (charge - 1) * MASS_PROTON
        
        if charge > 1:
            step["singly_charged_mass"] = ion_mass

        if loss is not None:
            ion_mass += NEUTRAL_LOSS_MASSES[loss]
        step['ion_mass'] = ion_mass

        # Name the PTMs on the first observed ion that contains them, as later ions contain them too.
        new_ptms = []
        for j, token in enumerate(residues[:i], start=1):
            if j in ptms_explained:
                continue
            ptms_explained.add(j)
            new_ptms += re.findall(r'\[([^\]]+)\]', token)

        if new_ptms:
            step["ptms"] = [(VARIABLE_MODS[d][0], VARIABLE_MODS[d][1], c) for d, c in Counter(new_ptms).items()]

        # This ion covers the residues after ion j: one residue, or several if the ions in between are missing
        if last_ion is None:
            # first observed ion: from the terminus (j=0); y ions also carry H2O, both carry a proton
            j, base = 0, (NEUTRAL_LOSS_MASSES['H2O'] + MASS_PROTON if ion_type == 'y' else MASS_PROTON)
            step["method"] = "first"
        else:
            # later ion: difference to the last observed ion j
            j, base = last_ion
            step.update(method="diff", prev_ion=f"{ion_type}{j}", prev_mass=base)
        step.update(residue_mass = ion_mass - base, residues = residues[j:i],
                    positions=[to_pos(k) for k in range(j+1, i+1)])

        steps.append(step)
        last_ion = (i, ion_mass) # remembered across missing ions

    return steps


def render_ladder(steps, explain_precursor, fixed_mods):
    # Text only: every number comes from the steps
    traces = []
    for s in steps:
        if s["method"] == "precursor":
            if explain_precursor:
                precursor_text = (f"The neutral peptide mass is computed from the precursor m/z ({s['precursor_mz']:.5f}) and charge "
                                    f"({s['precursor_charge']}+): {s['precursor_mz']:.5f} x {s['precursor_charge']} - {s['precursor_charge']} x "
                                    f"{MASS_PROTON:.5f} = {s['neutral_mass']:.5f} Da. "
                                    )
            else:
                precursor_text = ""
            if s["ion_type"] == 'y':
                traces.append(
                    f"The remaining residue at the N-terminus comes from the precursor. {precursor_text}"
                    f"The neutral peptide mass ({s['neutral_mass']:.5f} Da) minus {s['prev_ion']} ({s['prev_mass']:.5f} Da) plus one proton "
                    f"({MASS_PROTON:.5f} Da) gives {s['residue_mass']:.5f} Da, which {match_text(s['residues'], fixed_mods)}."
                )
            else:
                traces.append(
                    f"The remaining residue at the C-terminus comes from the precursor. {precursor_text}"
                    f"The neutral peptide mass ({s['neutral_mass']:.5f} Da) minus H2O ({NEUTRAL_LOSS_MASSES['H2O']:.5f} Da), " 
                    f"minus {s['prev_ion']} ({s['prev_mass']:.5f} Da), plus one proton ({MASS_PROTON:.5f} Da) gives {s['residue_mass']:.5f} Da, "
                    f"which {match_text(s['residues'], fixed_mods)}."
                )
                    
            continue

        ion, mz, charge = s["ion"], s["mz"], s["charge"]
        if charge > 1:
            protons_text = f"{MASS_PROTON:.5f}" if charge == 2 else f"{charge-1} x {MASS_PROTON:.5f}"
            line = (f"{ion} is observed at m/z {mz:.5f} as a {charge}+ ion. "
                    f"Converting it to a singly charged ion gives {mz:.5f} x {charge} - {protons_text} = {s['singly_charged_mass']:.5f} Da.")
        else:
            line = f"{ion} is observed at m/z {mz:.5f}."
        
        if s["loss"] is not None:
            line += (f" This peak has lost {s['loss']} ({NEUTRAL_LOSS_MASSES[s['loss']]:.5f} Da), "
                     f"so adding it back gives {s['ion_mass']:.5f} Da.")

        if "ptms" in s:
            parts = []
            for name, mass, count in s["ptms"]:
                if count == 1:
                    parts.append(f"{name} (+{mass:.5f} Da)")
                else:
                    parts.append(f"{count} {name}s ({count} x {mass:.5f} = {count * mass:.5f} Da)")
            line += f" This ion carries {' and '.join(parts)}."
        
        k = len(s["residues"]) # residues this step adds; 1, or more at a gap
        matches = match_text(s["residues"], fixed_mods)
        if s["method"] == "first":
            # first observed ion: its residues are everything from the terminus
            if ion[0] == 'y':
                contains = "only the last residue" if k == 1 else f"the last {k} residues"
                line += (f" Since {ion} contains {contains} plus H2O and a proton, subtracting H2O "
                f"({NEUTRAL_LOSS_MASSES['H2O']:.5f} Da) and a proton ({MASS_PROTON:.5f} Da) leaves {s['residue_mass']:.5f} Da, "
                f"which {matches}.")
            else:
                contains = "only the first residue" if k == 1 else f"the first {k} residues"
                line += (f" Since {ion} contains {contains} plus a proton, subtracting the proton "
                f"({MASS_PROTON:.5f} Da) leaves {s['residue_mass']:.5f} Da, which {matches}.")
        elif s["method"] == "diff":
            # difference to the last observed ion; say how many residues it covers when more than one
            covers = f"covers {k} residues and " if k > 1 else ""
            line += (f" The mass difference between {s['prev_ion']} and {ion} is {s['ion_mass']:.5f} - {s['prev_mass']:.5f} = "
            f"{s['residue_mass']:.5f} Da, which {covers}{matches}.")

        traces.append(line)

    return traces

def round_floats(value, digits=5):
    
    # Round every float in the steps for savingl the calculations above keep full precision
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, (list, tuple)):
        return [round_floats(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k,v in value.items()}
    
    return value


def get_ions_from_steps(steps):
    # The record fields the stats already use, derived from the steps
    ions = [{"ion": s["ion"], "mz": round(s["mz"], 5), "theoretical_mz": round(s["theoretical_mz"], 5), 
            "intensity": round(s["intensity"], 5), "charge": s["charge"], "loss": s["loss"]}
            for s in steps if s["method"] != "precursor"]
    
    return ions    

def combine_ladders(y_steps, b_steps, label_peptide, precursor_mz, precursor_charge):
    # residues neither ladder reaches lie between last b ion and the last y ion; the precursor gives their total mass
    n = len(label_peptide)

    def reach(steps):
        # residues a ladder covers from its terminus, and its last ion step (None if it has no ions)
        if not steps:
            return 0, None
        if steps[-1]["method"] == "precursor":
            return n, None
        return int(steps[-1]["ion"][1:]), steps[-1]

    b_reach, last_b = reach(b_steps)
    y_reach, last_y = reach(y_steps)
    positions = list(range(b_reach+1, n - y_reach + 1))
    if not positions:
        return None

    neutral_mass = precursor_mz * precursor_charge - precursor_charge * MASS_PROTON
    # each ion is 1+, so subtracting it removes proton too much; with no y ion the C-terminal H2O is still left
    residue_mass = neutral_mass
    residue_mass -= (last_b["ion_mass"] - MASS_PROTON) if last_b else 0.0
    residue_mass -= (last_y["ion_mass"] - MASS_PROTON) if last_y else NEUTRAL_LOSS_MASSES['H2O']  

    step = {"method": "combine", "precursor_mz": precursor_mz, "precursor_charge": precursor_charge,
            "neutral_mass": neutral_mass}
    
    if last_b:
        step.update(b_ion=last_b["ion"], b_mass=last_b["ion_mass"])
    if last_y:
        step.update(y_ion=last_y["ion"], y_mass=last_y["ion_mass"])
    
    step.update(residue_mass = residue_mass, residues=[label_peptide[p-1] for p in positions], positions=positions)
    return step

def render_combine(s, fixed_mods):
    # Text for the combining step: which residues are left, then the precursor arithmetic
    k, p = len(s["residues"]), s["positions"]
    count = "1 residue" if k == 1 else f"{k} residues"
    where = f"position {p[0]}" if k == 1 else f"positions {p[0]}-{p[-1]}"
    if "b_ion" in s and "y_ion" in s:
        intro = f"{s['b_ion']} and {s['y_ion']} leave {count} between them ({where})."
    elif "y_ion" in s:
        intro = f"With no b ions, {s['y_ion']} leaves {count} at the N-terminus ({where})."
    elif "b_ion" in s:
        intro = f"With no y ions, {s['b_ion']} leaves {count} at the C-terminus ({where})."
    else:
        intro = f"With no b or y ions, all {count} come from the precursor."

    # no ladder used the precursor (it would have reached the end), so the conversion is explained here
    precursor_text = (f"The neutral peptide mass is computed from the precursor m/z ({s['precursor_mz']:.5f}) and charge "
                      f"({s['precursor_charge']}+): {s['precursor_mz']:.5f} x {s['precursor_charge']} - {s['precursor_charge']} x "
                      f"{MASS_PROTON:.5f} = {s['neutral_mass']:.5f} Da.")

    terms = []
    if "y_ion" not in s:
        terms.append(f"minus H2O ({NEUTRAL_LOSS_MASSES['H2O']:.5f} Da)")
    if "b_ion" in s:
        terms.append(f"minus {s['b_ion']} ({s['b_mass']:.5f} Da)")
    if "y_ion" in s:
        terms.append(f"minus {s['y_ion']} ({s['y_mass']:.5f} Da)")
    protons = ("b_ion" in s) + ("y_ion" in s) # one proton back for each ion subtracted
    if protons == 1:
        terms.append(f"plus one proton ({MASS_PROTON:.5f} Da)")
    elif protons == 2:
        terms.append(f"plus two protons (2 x {MASS_PROTON:.5f} Da)")
    covers = f"covers {k} residues and " if k > 1 else ""
    return (f"{intro} {precursor_text} The neutral peptide mass ({s['neutral_mass']:.5f} Da) {', '.join(terms)} "
            f"gives {s['residue_mass']:.5f} Da, which {covers}{match_text(s['residues'], fixed_mods)}.")

def derive_peptide(matched_y, matched_b, label_peptide, precursor_mz, precursor_charge, fixed_mods):
    y_steps = build_ladder('y', matched_y, label_peptide, precursor_mz, precursor_charge, fixed_mods)
    b_steps = build_ladder('b', matched_b, label_peptide, precursor_mz, precursor_charge, fixed_mods)

    # Explain the precursor conversion in the b ladder only if the y_ladder did not already use it.
    y_used_precursor = any(s['method'] == 'precursor' for s in y_steps)
    y_traces = render_ladder(y_steps, explain_precursor=True, fixed_mods=fixed_mods)
    b_traces = render_ladder(b_steps, explain_precursor=not y_used_precursor, fixed_mods=fixed_mods)
                    
    # first line of every trace: says how residues are found, including gaps and the precursor
    intro =(f"To determine the peptide sequence, I derive residues from the y-ion ladder, starting at the C-terminus, "
            "and then the b-ion ladder, starting at the N-terminus. Each residue is identified from the mass " 
            f"difference between ions; where ions are missing, the residues in between are only consistent with "
             "their total mass. Residues that neither ladder reaches come from the precursor mass.")

    if not y_traces:
        y_traces = ["No y ions were found in this spectrum."]
    if not b_traces:
        b_traces = ["No b ions were found in this spectrum."]

    # residue neither ladder reaches come from the precursor, after both ladders
    combine_step = combine_ladders(y_steps, b_steps, label_peptide, precursor_mz, precursor_charge)
    combine_traces = ["", render_combine(combine_step, fixed_mods)] if combine_step else []
    
    final_sequence = ''.join(label_peptide)
    reasoning_trace = (
        [intro, "", "Deriving residues from the y-ion ladder (C-terminus to N-terminus):"] + y_traces +
        ["", "Deriving residues from the b-ion ladder (N-terminus to C-terminus):"] + b_traces + combine_traces +
        ["", f"Combining the y-ion and b-ion ladders gives the final sequence {final_sequence}."]
    )

    ladder_info = {
        "y_steps": round_floats(y_steps),
        "b_steps": round_floats(b_steps),
        "combine_step": round_floats(combine_step), # None if both laddders reach every residue
    }

    return label_peptide, reasoning_trace, ladder_info
    
def spectrum_to_input_text(mz_list, intensity_list, precursor_mz, precursor_charge, fixed_mods, variable_mods, fragment_tolerance, precursor_window, precursor_window_type):
    unique_peaks = sorted(set(zip(mz_list, intensity_list)), key=lambda p: p[0])
    # peaks = sorted(zip(mz_list, intensity_list), key=lambda p: p[0])
    mods_text = ", ".join(f"{aa} +{delta:.5f} Da" for aa, delta in fixed_mods.items()) or "none"
    lines = [f"Precursor m/z: {precursor_mz:.5f}, Precursor charge: {precursor_charge}+"]
    lines.append(f"Fixed modifications: {mods_text}")
    lines.append(f"Variable modifications: {', '.join(variable_mods) or 'none'}")
    lines.append(f"Fragment mass tolerance: {fragment_tolerance:g} Da")
    precursor_unit = 'ppm' if precursor_window_type == 'ppm' else 'Da'
    lines.append(f"Precursor mass tolerance: {precursor_window:g} {precursor_unit}")
    lines += ["Experimental MS/MS spectrum (m/z, intensity):"]
    lines += [f"m/z {mz:.5f}, intensity {intensity:.5f}" for mz, intensity in unique_peaks]
    lines.append("Analyze this spectrum and identify the most likely peptide sequence.")
    return "\n".join(lines)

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

def load_variable_mods(dataset):
        # The metadata JSON has no variable modifications, so read them from the Tide search settings
    params_path = os.path.join(SEARCH_OUTPUT_ROOT, dataset, 'tide-output', 'combined', 'tide-search.params.txt')
    with open(params_path) as f:
        settings = dict(line.strip().split('=', 1) for line in f if '=' in line and not line.startswith('#'))

    sites = {
        'mods-spec': None,
        'nterm-peptide-mods-spec': 'N-terminus',
        'cterm-peptide-mods-spec': 'C-terminus',
        'nterm-protein-mods-spec': 'protein-N-terminus',
        'cterm-protein-mods-spec': 'protein C-terminus',
    }

    variable_mods = []
    for key, site in sites.items():
        for entry in settings.get(key, '').split(','):
            # A leading number marks a variable modification; without one it is static
            m = re.match(r'^\d+([A-Z]+)([+-][\d.]+)$', entry.strip())
            if m is None:
                continue
            residues, delta = m.groups()
            if site is None:
                target = residues
            else:
                target = site if residues == 'X' else f"{residues} at {site}"
            variable_mods.append(f"{target} {float(delta):+.5f} Da")

    return variable_mods

def load_search_params(dataset):

    metadata_path = os.path.join(DATASET_METADATA_ROOT, f"{dataset}.json")
    with open(metadata_path) as f:
        metadata = json.load(f)

    aa_masses = dict(AA_MASSES)
    fixed_mods = {}
    for entry in metadata.get('modifications', '').split(','):
        entry = entry.strip()
        if not entry:
            continue
        m = re.match(r'^([A-Z]+)([+-][\d.]+)$', entry)
        if m is None:
            raise ValueError(f"Cannot parse modification '{entry}' in {metadata_path}")
        residues, delta = m.groups()
        for aa in residues:
            aa_masses[aa] += float(delta)
            fixed_mods[aa] = fixed_mods.get(aa, 0.0) + float(delta)


    return {
        'aa_masses': aa_masses,
        'fragment_tolerance': float(metadata['Fragment_Tolerance']),
        'precursor_window': float(metadata['Precursor_mz_Tolerance']),
        'precursor_window_type': metadata['Precursor_mz_Unit'].strip().lower(),
        'fixed_mods': fixed_mods,
        'variable_mods': load_variable_mods(dataset)
    }

# Parse PARQUET file and extract spectrum data
def parse_parquet(parquet_path, num_examples=100):

    columns = ['dataset', 'PSMId', 'peptide', 'modified_peptide', 'precursor_mz', 'charge', 'mz_array', 'intensity_array']
    pf = pq.ParquetFile(parquet_path)
    spectra = []
    n_selected = 0
    n_modified = 0

    for batch in pf.iter_batches(batch_size=10000, columns=columns):

        df = batch.to_pandas()

        for r in df.itertuples():
            if r.peptide != r.modified_peptide:
                n_modified += 1

            spectra.append({
                "dataset": r.dataset,
                "psmid": r.PSMId,
                "peptide": r.peptide,
                "modified_peptide": r.modified_peptide,
                "precursor_mz": r.precursor_mz,
                "precursor_charge": int(r.charge),
                "mz": r.mz_array.tolist(),
                "intensity": r.intensity_array.tolist(),
            })
            
            n_selected += 1

            if num_examples is not None and n_selected == num_examples:
                print(f"Selected {n_selected}, including {n_modified} modified peptides")
                return spectra

    print(f"Selected {n_selected}, including {n_modified} modified peptides")
    return spectra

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
            residues = {token[0] for token in (peptide[:i] if name[0] == 'b' else peptide[-i:])}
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

def spectrum_stats(modified_peptide, ladder_info):
    tokens = tokenize_peptide(modified_peptide)
    n = len(tokens)
    y_ions = get_ions_from_steps(ladder_info['y_steps'])
    b_ions = get_ions_from_steps(ladder_info['b_steps'])
    n_b, n_y = len(b_ions), len(y_ions)
    combine = ladder_info['combine_step']
    steps = ladder_info['y_steps'] + ladder_info['b_steps'] + ([combine] if combine else [])

    # each residue: size of the smallest group that names it (1 = on its own, 0 = never named)
    group = {}
    for s in steps:
        for p in s['positions']:
            group[p] = min(group.get(p,n), len(s['positions']))
    
    sizes = [group.get(p, 0) for p in range(1, n + 1)]

    # Which ladders name each residue (alone or in a group); combine = named by neither ladder
    y_named = {p for s in ladder_info['y_steps'] for p in s ['positions']}
    b_named = {p for s in ladder_info['b_steps'] for p in s ['positions']}
    combine_named = set(combine['positions']) - y_named - b_named if combine else set()

    errors = [abs(ion['mz'] - ion['theoretical_mz']) for ion in b_ions + y_ions]

    return {
        'b_coverage': 100 * n_b / (n-1),
        'y_coverage': 100 * n_y / (n-1),
        'ion_coverage': 100 * (n_b + n_y) / (2 * (n-1)),
        'named': 100 * sum(k > 0 for k in sizes) / n, # named at all
        'single': 100 * sizes.count(1) / n, # best naming: on its own
        'pair': 100 * sizes.count(2) / n, # best naming: in a pair
        'three_plus': 100 * sum(k >= 3 for k in sizes) / n, # best naming: in 3 or more
        'all_single': all( k== 1 for k in sizes), # best naming on its own
        'at_most_pairs': all(1 <= k <=2 for k in sizes), # every residue alone or in a pair
        'both': 100 * len(y_named & b_named) / n, # named by y and by b
        'y_only': 100 * len(y_named - b_named) / n, # named by y, not by b
        'b_only': 100 * len(b_named - y_named) / n, # named by b, not by y
        'combine_only': 100 * len(combine_named) / n, # named only by the combine step
        'fragment_errors': errors,
        'modified': '[' in modified_peptide,
    }

def print_tables(stats, rows):
    # rows: (label, key in stats) pairs, one table row each
    print("\nIon coverage (observed / expected b and y ions):")
    print(f"{'dataset':10s} {'n':>6s} {'b mean':>8s} {'b median':>9s} {'b complete':>11s} "
            f"{'y mean':>8s} {'y median':>9s} {'y complete':>11s} {'b+y mean':>9s}"
            )
    for label, key in rows:
        s = stats[key]
        b, y = np.array(s['b_coverage']), np.array(s['y_coverage'])
        print(f"{label:10s} {len(b):6d} {b.mean():7.1f}% {np.median(b):8.1f}% {100 * (b == 100).mean():10.1f}% "
                f"{y.mean():7.1f}% {np.median(y):8.1f}% {100 * (y == 100).mean():10.1f}% {np.mean(s['ion_coverage']):8.1f}%"          
                )

    print("\nResidues named (each residue counted once, by the smallest group that names it):")
    print(f"{'dataset':10s} {'n':>7s} {'named':>7s} {'alone':>7s} {'in 2':>7s} {'in 3+':>7s} "
          f"{'all alone':>10s} {'all <=2':>8s} {'err med':>8s} {'err p95':>8s}")
    for label, key in rows:
        s = stats[key]
        errors = np.array(s['fragment_errors'])
        # residues shares are averaged over spectra "all alone" / "all <=2" are shares of spectra
        print(f"{label:10s} {len(s['named']):7d} {np.mean(s['named']):6.1f}% {np.mean(s['single']):6.1f}% "
              f"{np.mean(s['pair']):6.1f}% {np.mean(s['three_plus']):6.1f}% "
              f"{100 * np.mean(s['all_single']):9.1f}% {100 * np.mean(s['at_most_pairs']):7.1f}% "
              f"{np.median(errors):8.4f} {np.percentile(errors, 95):8.4f}"
                )

    print("\nWhich ladders name each residue (alone or in a group; rows add up to 100%):")
    print(f"{'dataset':10s} {'n':>7s} {'both':>7s} {'y only':>7s} {'b only':>7s} {'combine':>8s}")
    
    for label, key in rows:
        s = stats[key]
        print(f"{label:10s} {len(s['both']):7d} {np.mean(s['both']):6.1f}% {np.mean(s['y_only']):6.1f}% " 
            f"{np.mean(s['b_only']):6.1f}% {np.mean(s['combine_only']):7.1f}%")

def print_stats(stats):
    datasets = sorted(k for k in stats if isinstance(k, str) and k != 'all')
    print_tables(stats, [(name, name) for name in datasets + ['all']])

    # Compared within a dataset only, because datasets differ in more than their PTMs
    for dataset in datasets:
        if (dataset, 'modified') not in stats:
            continue
        print(f"\n==== {dataset}: unmodified vs modified ====")
        groups = [group for group in ('unmodified', 'modified') if (dataset, group) in stats]
        print_tables(stats, [(group, (dataset, group)) for group in groups])

def add_stats(stats, dataset, spec_stats):
    group = 'modified' if spec_stats['modified'] else 'unmodified'
    for key in (dataset, 'all', (dataset, group)):
        for metric, value in spec_stats.items():
            if metric == 'fragment_errors':
                stats[key][metric].extend(value)
            else:
                stats[key][metric].append(value)


def process_input_data(input_data_path, output_path, num_examples, save_dataset):
    spectra = parse_parquet(input_data_path, num_examples)
    out = open(output_path, 'w') if save_dataset else None
    params_by_dataset = {}
    stats = defaultdict(lambda: defaultdict(list))

    for total, spec in enumerate(spectra, start=1):
        peptide = spec['peptide']
        dataset_name = spec['dataset']
        if dataset_name not in params_by_dataset:
            params_by_dataset[dataset_name] = load_search_params(dataset_name)
        params = params_by_dataset[dataset_name]

        tokens = tokenize_peptide(spec['modified_peptide'])
        aa_masses = add_modified_residues(params['aa_masses'], tokens)

        matched_y, matched_b, annotations, noise = match_ions(
            tokens, spec['mz'], spec['intensity'], 
            aa_masses, params['fragment_tolerance'], max(1, spec['precursor_charge']-1))
        
        final_sequence, reasoning_trace, ladder_info = derive_peptide(
            matched_y,
            matched_b,
            tokens,
            spec['precursor_mz'],
            spec['precursor_charge'],
            params['fixed_mods']
        )

        add_stats(stats, dataset_name, spectrum_stats(spec['modified_peptide'], ladder_info))

        if VERBOSE:
            print(f"\n==== {spec['psmid']} | {spec['modified_peptide']} ====")
            print('\n'.join(reasoning_trace))

        if save_dataset:
            record = {
            'id': spec['psmid'],
            'dataset': dataset_name,
            'spectrum': spectrum_to_input_text(
                spec['mz'], 
                spec['intensity'], 
                spec['precursor_mz'], 
                spec['precursor_charge'],
                params['fixed_mods'],
                params['variable_mods'],
                params['fragment_tolerance'],
                params['precursor_window'],
                params['precursor_window_type']
                ),
            'reasoning_trace': '\n'.join(reasoning_trace),
            'peptide': peptide,
            'modified_peptide': spec['modified_peptide'],
            **ladder_info,
            }
            out.write(json.dumps(record) + '\n')

        if total % 1000 == 0:
            print(f"Progress: {total} processed")

    print(f"\nProcessed {len(spectra)} spectra")
    if save_dataset:
        out.close()
        print(f"Saved {len(spectra)} training examples to {output_path}")

    print_stats(stats)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate the reasoning corpus for LLM to perform de novo peptide sequencing")
    parser.add_argument("--input_data_path",
                         default="/disk/raptor-array/mshab008/msbenchmarking/hardness_index_0/filtered_spectra/hardness_index_0.parquet")
    parser.add_argument("--output_dir",
                         default="v2/output")
    parser.add_argument("--num_examples", type=int, default=10,
                         help="Number of spectra to keep in the output dataset.")
    parser.add_argument("--no_save", action="store_true",
                         help="Process spectra without writing a dataset file (stats-only run).")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--final", action="store_true",
                        help="Name the output after the input parquet instead of a timestamp (for the full corpus).")
    args = parser.parse_args()

    input_data_path = args.input_data_path
    VERBOSE = args.verbose
    NUM_EXAMPLES = args.num_examples if args.num_examples > 0 else None
    SAVE_DATASET = not args.no_save
    os.makedirs(args.output_dir, exist_ok=True)
    if args.final:
        # Final corpus: name after the input parquet (hardness_index_0.parquet - > hardness_index_0.jsonl)
        name = os.path.splitext(os.path.basename(input_data_path))[0]
        OUTPUT_PATH = os.path.join(args.output_dir, f"{name}.jsonl")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        n_tag = "all" if NUM_EXAMPLES is None else NUM_EXAMPLES
        OUTPUT_PATH = os.path.join(args.output_dir, f"{timestamp}_{n_tag}_llm_reasoning_corpus.jsonl")

    process_input_data(input_data_path, OUTPUT_PATH, NUM_EXAMPLES, SAVE_DATASET)