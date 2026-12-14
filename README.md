# MS Benchmarks: LLM Reasoning Corpus

Generates step-by-step de novo peptide sequencing traces (b/y ion ladders)
from labeled PSMs, for training LLMs. Input is Bilal's filtered PSM parquet
for a hardness level (`--hardness N`; 0 and 1 are supported).

## Layout

```
corpus/                    the generator
├── generate_corpus.py     main script: parquet → reasoning corpus (.jsonl) + stats
├── data.py                read the parquet, search settings per dataset
├── ions.py                peptide masses, theoretical b/y ions, matching peaks
├── ladder.py              ladder steps: the numbers behind the trace
├── render.py              the trace text, and the spectrum text the model sees
├── stats.py               coverage and residue tables
├── corpus_stats.py        re-print stats from a generated .jsonl
├── constants.py           residue / PTM masses, data paths
└── CORPUS.md              format reference: every field and formula
verify/
├── verify_corpus.py       independent check of a corpus against OpenMS
└── VERIFY.md              every check, its formula and allowed error, latest result
model/                     fine-tuning: prompt, data split, train, inference, evaluate
analysis/                  one-off looks at the input data (parquet schema, PTMs)
jobs/                      Slurm jobs: generate_corpus, verify_corpus, and generate_and_verify.sh (both, chained)
output/                    local test runs (git-ignored)
```

## How a trace is built

1. `data.parse_parquet`: read spectra, peptides and modified peptides.
2. `data.load_search_params`: per-dataset tolerances and fixed and variable
   mods, all from the metadata JSON.
3. `ions.tokenize_peptide` / `ions.add_modified_residues`: split the modified
   peptide into residues, each with its own mass (e.g. `M[15.9949]`).
4. `ions.match_ions`: match observed peaks to b/y ions (charge 1 to
   max(1, precursor charge − 1), H2O/NH3/H3PO4 losses).
5. `ladder.build_ladder`: every number for the y and b ladders (charge
   conversion, losses, residue masses), one step per observed ion, plus the
   last residue from the precursor when ion n−1 is observed.
   `ladder.combine_ladders`: residues neither ladder reaches, from the precursor.
6. `render.derive_peptide`: writes the trace text from those steps only.
7. `stats.spectrum_stats` / `stats.print_stats`: ion coverage, how each
   residue is named, which ladders name it, per dataset.

See `corpus/CORPUS.md` for every field and formula.

## Run

Test locally:
```bash
python corpus/generate_corpus.py --num_examples 100               # h0, writes output/<timestamp>_100_llm_reasoning_corpus.jsonl
python corpus/generate_corpus.py --hardness 1 --num_examples 100  # h1
```

Full corpus, then verify it (argument = hardness, default 0):
```bash
bash jobs/generate_and_verify.sh 1    # submits both; verify starts only if generation succeeds
```

Or one at a time:
```bash
sbatch jobs/generate_corpus.sbatch 1
sbatch jobs/verify_corpus.sbatch 1
```

Logs: `/disk/raptor-array/apali007/msbenchmarking/slurm_logs/hardness_index_<N>/<job>-<id>.out`
(through `generate_and_verify.sh`; a plain `sbatch` writes to `slurm_logs/`).

See `verify/VERIFY.md` for what the verifier checks and how to read its output.

Re-print stats from an existing corpus:
```bash
python corpus/corpus_stats.py <corpus.jsonl>
```

## Output record (one JSON object per line)

`id`, `dataset`, `spectrum` (precursor, mods, tolerances, peak list),
`reasoning_trace`, `peptide`, `modified_peptide`, `y_steps` / `b_steps`
(every number behind the trace), `combine_step` (residues neither ladder
reaches, or null).
