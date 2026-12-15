# Build the train/val/test files that model/train.py and model/inference.py read,
# from one hardness level of the reasoning corpus.
#
# - The split (train/val/test) of every PSM comes from the upstream split parquets,
#   which already keep each peptide in only one split, so the test set has no peptide
#   the model was trained on.
# - The corpus has many spectra of the same peptide (about 26 per peptide in h0 train).
#   Training on all of them would take weeks, so we keep at most N spectra per peptide
#   for train (--per_peptide), and one per peptide for val and test.
#
# Usage: python model/prepare_data.py --hardness 0 --per_peptide 1
import argparse
import json
import os
import random

import pyarrow.parquet as pq

# Input and output paths; {h} is the hardness level, {split} is train/val/test
PARQUET = "/disk/raptor-array/mshab008/msbenchmarking/hardness_index_{h}/filtered_spectra/hardness_index_{h}_{split}.parquet"
CORPUS = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_{h}/reasoning_corpus/hardness_index_{h}.jsonl"
OUTPUT = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_{h}/model_data"
SPLITS = ('train', 'val', 'test')

parser = argparse.ArgumentParser(description="Train/val/test files for the model")
parser.add_argument("--hardness", type=int, default=0)
parser.add_argument("--per_peptide", type=int, default=1,
                    help="Max spectra per peptide in train (val and test always keep 1)")
parser.add_argument("--n_val", type=int, default=1000,
                    help="Validation only monitors training, so a small random sample is enough")
args = parser.parse_args()
h = args.hardness

# 1. Look up which split each PSM is in.
#   A PSM is identified by (dataset, PSMId); the corpus stores PSMId as 'id'.
split_of = {} # (dataset, PSMId) -> 'train' / 'val' / 'test'
for split in SPLITS:
    table = pq.read_table(PARQUET.format(h=h, split=split), columns=['dataset', 'PSMId'])
    for dataset, psm_id in zip(table['dataset'].to_pylist(), table['PSMId'].to_pylist()):
        split_of[(dataset, psm_id)] = split

# 2. Read the corpus once and keep the first spectra of each peptide, per split.
#    records[split][peptide] is the list of kept records for that peptide.
records = {split: {} for split in SPLITS}
with open(CORPUS.format(h=h)) as f:
    for line in f:
        r = json.loads(line)
        split = split_of[(r['dataset'], r['id'])]
        limit = args.per_peptide if split == 'train' else 1 # val/test: one spectrum per peptide
        kept =  records[split].setdefault(r['modified_peptide'], [])
        if len(kept) < limit:
            # The fields train.py and inference.py use
            kept.append({
                "spectrum": r['spectrum'],
                "reasoning_trace": r['reasoning_trace'],
                "modified_peptide": r['modified_peptide'],
                "dataset": r['dataset'],
                "id": r['id'],
            })

# 3. write one JSON file per split (a JSON list, which both train.py and inference.py can load)
os.makedirs(OUTPUT.format(h=h), exist_ok=True)
for split in SPLITS:
    rows = [record for kept in records[split].values() for record in kept] # flatten all peptides' records
    if split == 'val':
        rows = random.Random(42).sample(rows, min(args.n_val, len(rows))) # fixed seed: same sample every run
    path = os.path.join(OUTPUT.format(h=h), f"{split}.json")
    with open(path, 'w') as f:
        json.dump(rows, f)

    n_peptides = len({record['modified_peptide'] for record in rows})
    print(f"{split}: {len(rows)} spectra, {n_peptides} peptides -> {path}")


