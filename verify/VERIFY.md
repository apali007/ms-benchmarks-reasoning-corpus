# Verifying the corpus

`verify_corpus.py` checks every record of a generated corpus: that each
matched ion is real and correctly named, and that every number in
`y_steps`, `b_steps` and `combine_step` is right.

It is **independent of the generator**: it imports nothing from `corpus/`.
Masses, theoretical ions, losses and PTM masses come from
[OpenMS](https://openms.de) (pyopenms), not from `corpus/constants.py`. The
precursor, tolerances, mods and peaks are read back from the `spectrum`
text the model sees. A bug in the generator therefore cannot hide itself
here.

## Run

```bash
conda activate ms-benchmarks
python verify/verify_corpus.py <corpus.jsonl>     # local, any corpus file
sbatch jobs/verify_corpus.sbatch 1                # full corpus of hardness 1 on Slurm (default 0; h0 ~12 min)
```

## Output

The first 5 failures per dataset are printed as
`FAIL <check> <dataset> <record id> <modified peptide> <step>`, then one table
per dataset:

```
PXD062610
 peak_in_spectrum          1622502 / 1622504  passed
 ...
```

Each line is: how many times the check ran, and how many passed.

A record id is only unique within its dataset, so the FAIL line names both.
That makes it directly usable with the review script:

```
python analysis/show_record.py target_51_3546_2_1 PXD038241 --hardness 2
```

The run ends with every failure in one place, so the tables above don't have to
be read line by line — or `All checks passed.` when there are none:

```
FAILED PXD038241 residue_vs_openms            531 of 9438      (5.63%)
FAILED PXD038241 precursor_vs_openms          683 of 1057      (64.62%)
```

## The checks

### Ions (`check_ions`), for every matched ion

| Check | Passes when |
|---|---|
| `peak_in_spectrum` | the step's (m/z, intensity) is a peak in the `spectrum` text |
| `within_tolerance` | the peak is within the fragment tolerance of the step's `theoretical_mz` |
| `openms_same_ion` | OpenMS generates the same ion (type, number, loss, charge 1 to max(1, z−1)) for the label peptide, within tolerance of the peak |
| `theoretical_mz` | OpenMS's m/z for that ion equals the step's `theoretical_mz` (to 1e-4) |

### Steps (`check_steps`), every number recomputed from the step itself

| Check | Passes when |
|---|---|
| `singly_charged_mass` | charge > 1: `mz × z − (z−1) × p` |
| `ion_mass` | singly charged mass + the loss (H2O, NH3 or H3PO4) |
| `residue_mass` | first y: `ion_mass − H2O − p`; first b: `ion_mass − p`; diff: `ion_mass − prev_mass`; precursor y: `neutral − prev_mass + p`; precursor b: `neutral − H2O − prev_mass + p` |
| `neutral_mass` | precursor step: `precursor_mz × z − z × p` |
| `prev_ion` | a first step has no earlier ion; a diff step's `prev_ion`/`prev_mass` are the last observed ion of the ladder; a precursor step follows ion n−1 |
| `residue_label` | `positions` are exactly the residues between the previous ion and this one (counted from the N-terminus), and `residues` are those label tokens |
| `residue_vs_openms` | `residue_mass` agrees with the OpenMS mass of those residues (with fixed and variable mods), within the allowed error below |

### PTMs (`check_ptms`)

| Check | Passes when |
|---|---|
| `ptm_mass_unimod` | each named PTM's mass equals its Unimod mass |
| `ptm_placement` | each PTM is named once, on the first observed ion that covers its residue |

Known PTMs (`UNIMOD_NAMES`): oxidation (M), acetylation (N-term),
phosphorylation (S/T/Y, same mass). A new PTM needs an entry there, and a new
neutral loss needs one in `LOSSES` and `OPENMS_LOSSES` (OpenMS writes formulas
in element order, e.g. H3PO4 is `-H3O4P1`).

### Combine step (`check_combine`)

| Check | Passes when |
|---|---|
| `combine_needed` | the step exists exactly when some residues are reached by neither ladder |
| `combine_ions` | it uses each ladder's last ion, with the same mass as in the ladder |
| `neutral_mass`, `residue_mass` | `neutral − (b_mass − p) − (y_mass − p)`; no b ion: drop that term; no y ion: `− H2O` instead |
| `residue_label`, `residue_vs_openms` | as for steps |

### Precursor (`check_precursor`), once per record

| Check | Passes when |
|---|---|
| `precursor_vs_openms` | the neutral precursor mass agrees with the OpenMS mass of the label peptide, within the precursor tolerance (ppm or Da). Catches isotope picks (~+1.003 Da), wrong charges, wrong labels |

## Allowed errors

- **Rounding**: steps are saved to 5 decimals, so recomputed numbers must
  match within 3e-5.
- **Residue mass vs OpenMS**: each ion's m/z can be off by the fragment
  tolerance, which becomes tolerance × charge in mass:
  - first step: `tol × z`
  - diff step: `tol × (z + z_prev)`
  - precursor step: `tol × z_prev` + precursor error
  - combine step: `tol × (z_b + z_y)` + precursor error

  The precursor error is `neutral_mass × ppm × 1e-6`, or the Da value.

## Latest result: full h0

Job 42362 (2026-12-04), 1,060,148 records: every check passes except 6
records, all at a tolerance edge.

| Check | Failures | Why |
|---|---|---|
| `openms_same_ion` | 2 | fragment ion exactly 0.02 Da from OpenMS (the tolerance edge) |
| `precursor_vs_openms` | 4 | −10.04 ppm at a 10 ppm limit (2), −20.03 and −20.05 ppm at 20 ppm (2) |

## Latest result: h1–h4

2026-12-14. All failures are at a tolerance edge, except PXD038241 (h2).

| Level | Verify job | Records | Failures |
|---|---|---|---|
| h1 | 44210 | 278,310 | 2 `openms_same_ion` (0.02 Da edge) |
| h2 | 44212 | 104,222 | PXD038241: 683 `precursor_vs_openms`, 531 `residue_vs_openms` |
| h3 | 44214 | 415,035 | 2 `openms_same_ion`; 50 `precursor_vs_openms` (~4.52 ppm at 4.5 ppm) |
| h4 | 44216 | 286,857 | 1 `openms_same_ion`; 1 `precursor_vs_openms` (20.06 ppm at 20 ppm) |

PXD038241: most precursors don't match their peptide in the input data, so
the spectra belong to other peptides. Leave it out until the input is fixed.

## What it does not check

- **The trace text.** It checks the steps, not the sentences in
  `reasoning_trace`. The text is written from the steps by
  `corpus/render.py`.
- **Whether a matched peak is a real fragment or noise** that happens to
  fall within tolerance. This matters most for PXD053477 (0.5 Da tolerance).
- **Whether the label peptide is right**, beyond agreeing with the
  precursor mass. Labels come from the Tide search and FDR filtering.

These are left to manual review.
