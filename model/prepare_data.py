# # Build train/val/test from the reasoning corpus, in the format train.py and inference.py read.
# # Split by peptide (no peptide in two splits), then pick spectra so that as many peptides as possible are seen.
# import argsparse
# import hashlib
# import json
# import os
# import random
# from collections import Counter, defaultdict

# SPLITS = ('train', 'val', 'test')


# def split_of(peptide):
#     # md5 of the peptide decides its split: same peptide -> same split in every run and corpus (h0..h5)
#     # same peptide -> same split, every run and every corpus (h0..h5). I and L have same mass, so they count as one.
#     bucket = int(hashlib.md5(peptide.replace('I', 'L').encode()).hexdigest(), 16) % 10
#     return 'train' if bucket < 8 else 'val' if bucket == 8 else 'test'

# def main():
#     parser = argsparse.ArgumentParser(description="Peptide-disjoint train/val/test from a reasoning corpus")
#     parser.add_argument("--corpus", required=True)
#     parser.add_argument("--output_dir", required=True)
#     parser.add_argument("--n_train", type=int, default=50000)
#     parser.add_argument("--n_val", type=int, default=1000)
#     parser.add_argument("--seed", type=int, default=42)
#     args = parser.parse_args()
#     rng = random.Random(args.seed)

#     # 1. Line numbers if each peptide's spectra, per split
#     groups = {'train': defaultdict(list), 'val': defaultdict(list), 'test': defaultdict(list)}
#     with open(args.corpus) as f:
#         for line_no, line in enumerate(f):
#             peptide = json.loads(line)['peptide']
#             groups[split_of(peptide)][peptide].append(line_no)


# TO DO LATER

# TODO (training setup, paused until the corpus is verified)
# 1. prepare_data.py: split h0 by peptide (md5, I=L), no peptide in two splits.
#    Keep it simple: one spectrum per peptide (~32k train / 1k val / ~4k test).
#    Output: /disk/raptor-array/apali007/msbenchmarking/hardness_index_0/model_data
# 2. config.py + jobs/*.sbatch: point at the h0 data, and checkpoints/logs on raptor-array.
#    max_seq_length 12288 is enough (longest record 11,761 tokens).
# 3. evaluate.py: read "...gives the final sequence X." (not "Final predicted sequence:"),
#    "Precursor charge:" (lowercase c), no mass analyzer field.
# 4. Smoke test: short training run, then inference on ~10 test spectra.
# 5. Full run: 2 epochs on 2 GPUs, then inference on test, merge_results.py, evaluate.py.
# 6. Later: compare with Casanovo on the same test set; try verify-then-choose sampling.