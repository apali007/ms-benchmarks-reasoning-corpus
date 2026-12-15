# Check that the upstream train/val/test split shares no peptide between splits.
# Usage: python analysis/check_split.py --hardness 0
import argparse

import pyarrow.parquet as pq

PARQUET = "/disk/raptor-array/mshab008/msbenchmarking/hardness_index_{h}/filtered_spectra/hardness_index_{h}_{split}.parquet"

parser = argparse.ArgumentParser()
parser.add_argument("--hardness", type=int, default=0)
args = parser.parse_args()

# The set of peptides in each split
peptides = {}
for split in ('train', 'val', 'test'):
    table = pq.read_table(PARQUET.format(h=args.hardness, split=split), columns=['peptide'])
    peptides[split] = set(table['peptide'].to_pylist())
    print(f"{split}: {len(peptides[split])} peptides")

# Peptides shared by two splits: exact, and counting I and L as the same (same mass)
for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
    exact = peptides[a] & peptides[b]
    il = {p.replace('I', 'L') for p in peptides[a]} & {p.replace('I', 'L') for p in peptides[b]}
    print(f"{a} / {b}: {len(exact)} shared, {len(il)} shared with I=L")