# Score predicted traces against the label peptide, with Casanovo's own matching code
# Usage: python model/evaluate.py --input <merged_results.json> --mode output
#        python model/evaluate.py --input <model_data/test.json> --mode corpus (sanity check: must be 100%)
import argparse
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'corpus'))
from constants import AA_MASSES
from casanovo_eval import aa_match_batch, aa_match_metrics

# the trace ends: "... gives the final sequence PEPTIDEK." Brackets allow h1+ mods, e.g. S[79.9663]
FINAL_SEQUENCE = re.compile(r"gives the final sequence ((?:[A-Z](?:\[[\d.]+\])*)+)\.")

DIRECT_SEQUENCE = re.compile(r"((?:[A-Z](?:\[[\d.]+\])*){4,})")

def tokenize(peptide):
    # One token per residue, with its mods attached: 'S[79.9663]' is one token, not five
      return re.findall(r"[A-Z](?:\[[\d.]+\])*", peptide)

def token_masses(token_lists):
    
    # Casanovo matches by mass, so every token seen needs a mass: residue + its mods
    masses = {}
    for tokens in token_lists:
        for token in tokens:
            if token in masses:
                continue
            mass = AA_MASSES.get(token[0])
            for mod in re.findall(r"\[([\d.]+)\]", token):
                mass = None if mass is None else mass + float(mod)
            masses[token] = mass if mass is not None else float('nan') # nan never matches
    
    return masses

def report(name, rows):
    true_tokens = [tokenize(true) for true, _ in rows]
    pred_tokens = [tokenize(pred) if pred else [] for _, pred in rows] # unparsed counts as empty
    matches, n_true, n_pred = aa_match_batch(true_tokens, pred_tokens, token_masses(true_tokens + pred_tokens))
    # I and L have the same mass, so the mass-based match counts them as equal
    precision, recall, peptide = aa_match_metrics(matches, n_true, n_pred)
    parsed = sum(1 for _, pred in rows if pred)
    print(f"{name:24s} {len(rows):6d}  parsed {100*parsed/len(rows):5.1f}%  peptide {100*peptide:5.1f}%  "
          f"residue recall {100*recall:5.1f}%  precision {100*precision:5.1f}%")

parser = argparse.ArgumentParser(description="Peptide and residue accuracy of predicted traces")
parser.add_argument("--input", required=True, help="merged_results.json, or model_data/test.json with --mode corpus")
parser.add_argument("--mode", choices=["output", "corpus", "direct"], default="output")
args = parser.parse_args()
             
with open(args.input) as f:
    items = json.load(f)

trace_field = 'reasoning_trace' if args.mode == 'corpus' else 'predicted_trace'
rows, by_dataset, by_charge = [], defaultdict(list), defaultdict(list)
for item in items:
    text = item.get(trace_field) or ''
    # the direct baseline answers with the sequence alone; 4+ residues avoids stray capitals
    found = (DIRECT_SEQUENCE.search(text) if args.mode == 'direct'
            else FINAL_SEQUENCE.search(text))
    row = (item['modified_peptide'], found.group(1) if found else None)
    rows.append(row)
    by_dataset[item['dataset']].append(row)
    charge = re.search(r"Precursor charge: (\d+)", item.get('spectrum', ''))
    by_charge[charge.group(1) + '+' if charge else '?'].append(row)

report('all', rows)
print()
for dataset in sorted(by_dataset):
    report(dataset, by_dataset[dataset])
print()
for charge in sorted(by_charge):
    report('charge ' + charge, by_charge[charge])