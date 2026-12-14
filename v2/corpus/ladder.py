# Ladder steps: the numbers behind the trace (masses, residues, positions)
import re
from collections import Counter

from constants import MASS_PROTON, NEUTRAL_LOSS_MASSES, VARIABLE_MODS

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

def round_floats(value, digits=5):
    
    # Round every float in the steps for savingl the calculations above keep full precision
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, (list, tuple)):
        return [round_floats(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k,v in value.items()}
    
    return value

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
