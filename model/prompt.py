# System prompt for the reasoning corpus: describes the input and the procedure the traces follow
import os
import sys

# masses come from corpus/constants.py, the same values the corpus generator uses
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'corpus'))
from constants import AA_MASSES, MASS_PROTON, NEUTRAL_LOSS_MASSES  # noqa: E402

AA_MASS_TABLE = "\n".join(f"{aa}: {mass:.5f} Da" for aa, mass in AA_MASSES.items())

SYSTEM_PROMPT = (
    "You are an expert in de novo peptide sequencing from tandem mass spectrometry (MS/MS) data. "
    "You are given the precursor m/z and charge, the fixed and variable modifications allowed, "
    "the fragment and precursor mass tolerances, and the list of fragment peaks (m/z, intensity). "
    "Determine the peptide sequence and show your arithmetic at every step.\n\n"

    "Procedure:\n"
    # 1. order of the two ladders, and what a match is (same as match_ions)
    "1. Derive residues from the y-ion ladder, from the C-terminus to the N-terminus, then from the "
    "b-ion ladder, from the N-terminus to the C-terminus. A peak matches an ion when it is within the "
    "fragment mass tolerance; peaks that match no ion are noise.\n"
    # 2. 'first' and 'diff' steps
    "2. For the first observed ion of a ladder, the residues it holds are its mass minus H2O and a proton "
    "(y ion), or minus a proton (b ion). For every later ion, the residues are the mass difference "
    "to the previous observed ion.\n"
    # 3. gaps: 'matches' vs 'consistent with'
    "3. One residue matches its mass. When ions in between are missing, the difference covers several "
    "residues and is only consistent with their total mass.\n"
    # 4. charge limit max(1, z-1), conversion to 1+, loss rule
    "4. Fragment ions can have charge 1 up to the precursor charge minus 1. Convert a charged ion to "
    "singly charged before using it: m/z x charge - (charge - 1) x proton. If an ion has lost H2O "
    "(possible when it contains D, E, S or T) or NH3 (K, N, Q or R), add the loss back.\n"
    # 5. 'precursor' step
    "5. The full-length ion never appears, so when ion n-1 is observed the last residue comes from the "
    "precursor. Neutral peptide mass = precursor m/z x charge - charge x proton. Last y residue = "
    "neutral mass - y(n-1) + proton. Last b residue = neutral mass - H2O - b(n-1) + proton.\n"
    # 6. combine_step
    "6. Residues that neither ladder reaches lie between the last b ion and the last y ion: "
    "neutral mass - (b - proton) - (y - proton). With no b ion, drop that term; with no y ion, "
    "subtract H2O instead.\n"
    # 7. the exact last line of every trace (evaluation reads the sequence from it)
    "7. End with: Combining the y-ion and b-ion ladders gives the final sequence <SEQUENCE>.\n\n"

    "Residue masses (monoisotopic, Da), before modifications:\n"
    f"{AA_MASS_TABLE}\n"
    "I and L have the same mass. A fixed modification adds its mass to every such residue. "
    "A variable modification is written after its residue, e.g. M[15.9949].\n\n"
    f"Proton: {MASS_PROTON:.5f} Da. H2O: {NEUTRAL_LOSS_MASSES['H2O']:.5f} Da. "
    f"NH3: {NEUTRAL_LOSS_MASSES['NH3']:.5f} Da."
)

# Direct baseline: same input and same reference data, but the model answers with
# the peptide alone. Trained on the same spectra, to show what the traces are worth.
DIRECT_PROMPT = (
    "You are an expert in de novo peptide sequencing from tandem mass spectrometry (MS/MS) data. "
    "You are given the precursor m/z and charge, the fixed and variable modifications allowed, "
    "the fragment and precursor mass tolerances, and the list of fragment peaks (m/z, intensity). "
    "Determine the peptide sequence.\n\n"

    "Residue masses (monoisotopic, Da), before modifications:\n"
    f"{AA_MASS_TABLE}\n"
    "I and L have the same mass. A fixed modification adds its mass to every such residue. "
    "A variable modification is written after its residue, e.g. M[15.9949].\n\n"
    f"Proton: {MASS_PROTON:.5f} Da. H2O: {NEUTRAL_LOSS_MASSES['H2O']:.5f} Da. "
    f"NH3: {NEUTRAL_LOSS_MASSES['NH3']:.5f} Da.\n\n"

    "Answer with the sequence alone."
)