# Stats tables: ion coverage, how each residue is named, which ladders name it
import numpy as np

from ions import tokenize_peptide

def get_ions_from_steps(steps):
    # The record fields the stats already use, derived from the steps
    ions = [{"ion": s["ion"], "mz": round(s["mz"], 5), "theoretical_mz": round(s["theoretical_mz"], 5), 
            "intensity": round(s["intensity"], 5), "charge": s["charge"], "loss": s["loss"]}
            for s in steps if s["method"] != "precursor"]
    
    return ions    

def spectrum_stats(modified_peptide, ladder_info):
    tokens = tokenize_peptide(modified_peptide)
    n = len(tokens)
    y_ions = get_ions_from_steps(ladder_info['y_steps'])
    b_ions = get_ions_from_steps(ladder_info['b_steps'])
    n_b, n_y = len(b_ions), len(y_ions)
    combine = ladder_info['combine_step']
    steps = ladder_info['y_steps'] + ladder_info['b_steps'] + ([combine] if combine else [])

    # each residue: size of the smallest group that names it (1 = on its own, 0 = never named)
    group = {}
    for s in steps:
        for p in s['positions']:
            group[p] = min(group.get(p,n), len(s['positions']))
    
    sizes = [group.get(p, 0) for p in range(1, n + 1)]

    # Which ladders name each residue (alone or in a group); combine = named by neither ladder
    y_named = {p for s in ladder_info['y_steps'] for p in s ['positions']}
    b_named = {p for s in ladder_info['b_steps'] for p in s ['positions']}
    combine_named = set(combine['positions']) - y_named - b_named if combine else set()

    errors = [abs(ion['mz'] - ion['theoretical_mz']) for ion in b_ions + y_ions]

    return {
        'b_coverage': 100 * n_b / (n-1),
        'y_coverage': 100 * n_y / (n-1),
        'ion_coverage': 100 * (n_b + n_y) / (2 * (n-1)),
        'named': 100 * sum(k > 0 for k in sizes) / n, # named at all
        'single': 100 * sizes.count(1) / n, # best naming: on its own
        'pair': 100 * sizes.count(2) / n, # best naming: in a pair
        'three_plus': 100 * sum(k >= 3 for k in sizes) / n, # best naming: in 3 or more
        'all_single': all( k== 1 for k in sizes), # best naming on its own
        'at_most_pairs': all(1 <= k <=2 for k in sizes), # every residue alone or in a pair
        'both': 100 * len(y_named & b_named) / n, # named by y and by b
        'y_only': 100 * len(y_named - b_named) / n, # named by y, not by b
        'b_only': 100 * len(b_named - y_named) / n, # named by b, not by y
        'combine_only': 100 * len(combine_named) / n, # named only by the combine step
        'fragment_errors': errors,
        'modified': '[' in modified_peptide,
    }

def print_tables(stats, rows):
    # rows: (label, key in stats) pairs, one table row each
    print("\nIon coverage (observed / expected b and y ions):")
    print(f"{'dataset':10s} {'n':>6s} {'b mean':>8s} {'b median':>9s} {'b complete':>11s} "
            f"{'y mean':>8s} {'y median':>9s} {'y complete':>11s} {'b+y mean':>9s}"
            )
    for label, key in rows:
        s = stats[key]
        b, y = np.array(s['b_coverage']), np.array(s['y_coverage'])
        print(f"{label:10s} {len(b):6d} {b.mean():7.1f}% {np.median(b):8.1f}% {100 * (b == 100).mean():10.1f}% "
                f"{y.mean():7.1f}% {np.median(y):8.1f}% {100 * (y == 100).mean():10.1f}% {np.mean(s['ion_coverage']):8.1f}%"          
                )

    print("\nResidues named (each residue counted once, by the smallest group that names it):")
    print(f"{'dataset':10s} {'n':>7s} {'named':>7s} {'alone':>7s} {'in 2':>7s} {'in 3+':>7s} "
          f"{'all alone':>10s} {'all <=2':>8s} {'err med':>8s} {'err p95':>8s}")
    for label, key in rows:
        s = stats[key]
        errors = np.array(s['fragment_errors'])
        # residues shares are averaged over spectra "all alone" / "all <=2" are shares of spectra
        print(f"{label:10s} {len(s['named']):7d} {np.mean(s['named']):6.1f}% {np.mean(s['single']):6.1f}% "
              f"{np.mean(s['pair']):6.1f}% {np.mean(s['three_plus']):6.1f}% "
              f"{100 * np.mean(s['all_single']):9.1f}% {100 * np.mean(s['at_most_pairs']):7.1f}% "
              f"{np.median(errors):8.4f} {np.percentile(errors, 95):8.4f}"
                )

    print("\nWhich ladders name each residue (alone or in a group; rows add up to 100%):")
    print(f"{'dataset':10s} {'n':>7s} {'both':>7s} {'y only':>7s} {'b only':>7s} {'combine':>8s}")
    
    for label, key in rows:
        s = stats[key]
        print(f"{label:10s} {len(s['both']):7d} {np.mean(s['both']):6.1f}% {np.mean(s['y_only']):6.1f}% " 
            f"{np.mean(s['b_only']):6.1f}% {np.mean(s['combine_only']):7.1f}%")

def print_stats(stats):
    datasets = sorted(k for k in stats if isinstance(k, str) and k != 'all')
    print_tables(stats, [(name, name) for name in datasets + ['all']])

    # Compared within a dataset only, because datasets differ in more than their PTMs
    for dataset in datasets:
        if (dataset, 'modified') not in stats:
            continue
        print(f"\n==== {dataset}: unmodified vs modified ====")
        groups = [group for group in ('unmodified', 'modified') if (dataset, group) in stats]
        print_tables(stats, [(group, (dataset, group)) for group in groups])

def add_stats(stats, dataset, spec_stats):
    group = 'modified' if spec_stats['modified'] else 'unmodified'
    for key in (dataset, 'all', (dataset, group)):
        for metric, value in spec_stats.items():
            if metric == 'fragment_errors':
                stats[key][metric].extend(value)
            else:
                stats[key][metric].append(value)