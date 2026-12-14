# MS Benchmarks: LLM Reasoning Corpus

Generates step-by-step de novo peptide sequencing traces (b/y ion ladders)
from labeled PSMs, for training LLMs. Input is the `hardness_index_0` PSM
parquet file.

## Layout

```
v1/                          first prototype (spectrum descriptions), not maintained
v2/
├── corpus/                  the generator
│   ├── generate_corpus.py   main script: parquet → reasoning corpus (.jsonl) + stats
│   ├── data.py              read the parquet, search settings per dataset
│   ├── ions.py              peptide masses, theoretical b/y ions, matching peaks
│   ├── ladder.py            ladder steps: the numbers behind the trace
│   ├── render.py            the trace text, and the spectrum text the model sees
│   ├── stats.py             coverage and residue tables
│   ├── corpus_stats.py      re-print stats from a generated .jsonl
│   ├── constants.py         residue / PTM masses, data paths
│   └── CORPUS.md            format reference: every field and formula
├── verify/
│   └── verify_corpus.py     independent check of a corpus against OpenMS
├── model/                   fine-tuning: prompt, data split, train, inference, evaluate
├── analysis/                one-off looks at the input data (parquet schema, PTMs)
├── jobs/                    Slurm jobs: generate_corpus, verify_corpus
└── output/                  local test runs (git-ignored)
```

## How a trace is built

1. `data.parse_parquet`: read spectra, peptides and modified peptides.
2. `data.load_search_params`: per-dataset fragment tolerance and fixed mods from
   the metadata JSON; variable mods from the Tide search settings.
3. `ions.tokenize_peptide` / `ions.add_modified_residues`: split the modified
   peptide into residues, each with its own mass (e.g. `M[15.9949]`).
4. `ions.match_ions`: match observed peaks to b/y ions (charge 1 to
   max(1, precursor charge − 1), H2O/NH3 losses).
5. `ladder.build_ladder`: every number for the y and b ladders (charge
   conversion, losses, residue masses), one step per observed ion, plus the
   last residue from the precursor when ion n−1 is observed.
   `ladder.combine_ladders`: residues neither ladder reaches, from the precursor.
6. `render.derive_peptide`: writes the trace text from those steps only.
7. `stats.spectrum_stats` / `stats.print_stats`: ion coverage, how each
   residue is named, which ladders name it, per dataset.

See `v2/corpus/CORPUS.md` for every field and formula.

## Run

Test locally:
```bash
python v2/corpus/generate_corpus.py --num_examples 100   # writes v2/output/<timestamp>_100_llm_reasoning_corpus.jsonl
```

Full corpus, then verify it:
```bash
sbatch v2/jobs/generate_corpus.sbatch
sbatch v2/jobs/verify_corpus.sbatch
```

Re-print stats from an existing corpus:
```bash
python v2/corpus/corpus_stats.py <corpus.jsonl>
```

## Output record (one JSON object per line)

`id`, `dataset`, `spectrum` (precursor, mods, tolerances, peak list),
`reasoning_trace`, `peptide`, `modified_peptide`, `y_steps` / `b_steps`
(every number behind the trace), `combine_step` (residues neither ladder
reaches, or null).
