# Save one random record of a given kind to output/review/, for manual review.
# Usage: python analysis/show_record.py <kind> [dataset] [--hardness N]
#   e.g. python analysis/show_record.py gap
#        python analysis/show_record.py combine_1 PXD053477 --hardness 2
#        python analysis/show_record.py target_14_62525_3_1
#
# Kinds:
#   general:  simple, gap, combine, charge, loss, no_b, no_y
#   specific: h2o, nh3, charge2, charge3, charge_loss,
#             b_first_1, b_first_gap, b_diff_1, b_diff_gap, b_precursor (same for y_),
#             combine_1, combine_gap, combine_only_y, combine_only_b,
#             fixed_c_1, fixed_c_gap, var_1, var_gap, var_combine
#   or a record ID (target_... / decoy_...)
import json
import os
import argparse
import random
import sys

CORPUS = "/disk/raptor-array/apali007/msbenchmarking/hardness_index_{h}/reasoning_corpus/hardness_index_{h}.jsonl"

parser = argparse.ArgumentParser(description="Save one random record of a given kind, for manual review")
parser.add_argument("kind")
parser.add_argument("dataset", nargs="?", default=None)
parser.add_argument("--hardness", type=int, default=0)
args = parser.parse_args()

kind = args.kind
dataset = args.dataset
seed = 42

def is_kind(r):
    if dataset and r['dataset'] != dataset:
        return False

    b, y, c = r['b_steps'], r['y_steps'], r['combine_step']
    steps = y + b

    # one record by ID, e.g. the verifier's edge failures
    if kind.startswith('target_') or kind.startswith('decoy_'):
        return r['id'] == kind

    # general (precursor steps have no 'loss' or 'charge', hence .get)
    if kind == 'simple':
        return c is None and all(len(s['residues']) == 1 for s in steps)
    if kind == 'gap':
        return any(len(s['residues']) > 1 for s in steps)
    if kind == 'combine':
        return c is not None
    if kind == 'charge':
        return any(s.get('charge', 1) > 1 for s in steps)
    if kind == 'loss':
        return any(s.get('loss') for s in steps)
    if kind == 'no_b':
        return not b
    if kind == 'no_y':
        return not y

    # neutral loss and charge
    if kind == 'h2o':
        return any(s.get('loss') == 'H2O' for s in steps)
    if kind == 'nh3':
        return any(s.get('loss') == 'NH3' for s in steps)
    if kind == 'charge2':
        return any(s.get('charge') == 2 for s in steps)
    if kind == 'charge3':
        return any(s.get('charge', 1) >= 3 for s in steps)
    if kind == 'charge_loss':
        return any(s.get('charge', 1) > 1 and s.get('loss') for s in steps)

    # ladder steps, e.g. b_first_1, b_diff_gap, y_precursor
    for side, ladder in (('b', b), ('y', y)):
        for method in ('first', 'diff'):
            if kind == f'{side}_{method}_1':
                return any(s['method'] == method and len(s['residues']) == 1 for s in ladder)
            if kind == f'{side}_{method}_gap':
                return any(s['method'] == method and len(s['residues']) > 1 for s in ladder)
        if kind == f'{side}_precursor':
            return any(s['method'] == 'precursor' for s in ladder)

    # combine step
    if kind == 'combine_1':
        return c is not None and b and y and len(c['residues']) == 1
    if kind == 'combine_gap':
        return c is not None and b and y and len(c['residues']) > 1
    if kind == 'combine_only_y':
        return c is not None and not b
    if kind == 'combine_only_b':
        return c is not None and not y

    # fixed mod C (carbamidomethyl), alone or inside a gap
    if kind == 'fixed_c_1':
        return any(len(s['residues']) == 1 and s['residues'][0].startswith('C') for s in steps)
    if kind == 'fixed_c_gap':
        return any(len(s['residues']) > 1 and any(t.startswith('C') for t in s['residues']) for s in steps)

    # variable mod (phosphorylation in h1+), alone or inside a gap
    if kind == 'var_1':
        return any(len(s['residues']) == 1 and '[' in s['residues'][0] for s in steps)
    if kind == 'var_gap':
        return any(len(s['residues']) > 1 and any('[' in t for t in s['residues']) for s in steps)
    if kind == 'var_combine':
        return c is not None and any('[' in t for t in c['residues'])

    raise ValueError(f"unknown kind: {kind}")


# Collect up to 100 matching records (enough to choose from)
matches = []
with open(CORPUS.format(h=args.hardness)) as f:
    for line in f:
        r = json.loads(line)
        if is_kind(r):
            matches.append(r)
        if len(matches) >= 100:
            break

if not matches:
    sys.exit(f"No record of kind {kind}" + (f" in {dataset}" if dataset else ""))

r = random.Random(seed).choice(matches)

# Save to output/review/<kind>_<dataset>.txt, to read in VS Code
os.makedirs('output/review', exist_ok=True)
path = f"output/review/h{args.hardness}_{kind}_{dataset or 'any'}.txt"
with open(path, 'w') as f:
    f.write(f"ID: {r['id']} | dataset: {r['dataset']} | peptide: {r['modified_peptide']}\n")
    f.write('\n--- SPECTRUM ---\n' + r['spectrum'] + '\n')
    f.write('\n--- TRACE ---\n' + r['reasoning_trace'] + '\n')
print('Saved', path)