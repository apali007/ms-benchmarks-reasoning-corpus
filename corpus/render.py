# The reasoning trace: writes the ladder steps as text, and the spectrum as the model's input
import re

from constants import AA_MASSES, MASS_PROTON, NEUTRAL_LOSS_MASSES, VARIABLE_MODS
from ladder import build_ladder, combine_ladders, round_floats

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