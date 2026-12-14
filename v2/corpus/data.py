# Reading the data: PSMs from the parquet, search settings per dataset
import json
import os
import re

import pyarrow.parquet as pq

from constants import AA_MASSES, DATASET_METADATA_ROOT, SEARCH_OUTPUT_ROOT

def load_variable_mods(dataset):
        # The metadata JSON has no variable modifications, so read them from the Tide search settings
    params_path = os.path.join(SEARCH_OUTPUT_ROOT, dataset, 'tide-output', 'combined', 'tide-search.params.txt')
    with open(params_path) as f:
        settings = dict(line.strip().split('=', 1) for line in f if '=' in line and not line.startswith('#'))

    sites = {
        'mods-spec': None,
        'nterm-peptide-mods-spec': 'N-terminus',
        'cterm-peptide-mods-spec': 'C-terminus',
        'nterm-protein-mods-spec': 'protein-N-terminus',
        'cterm-protein-mods-spec': 'protein C-terminus',
    }

    variable_mods = []
    for key, site in sites.items():
        for entry in settings.get(key, '').split(','):
            # A leading number marks a variable modification; without one it is static
            m = re.match(r'^\d+([A-Z]+)([+-][\d.]+)$', entry.strip())
            if m is None:
                continue
            residues, delta = m.groups()
            if site is None:
                target = residues
            else:
                target = site if residues == 'X' else f"{residues} at {site}"
            variable_mods.append(f"{target} {float(delta):+.5f} Da")

    return variable_mods

def load_search_params(dataset):

    metadata_path = os.path.join(DATASET_METADATA_ROOT, f"{dataset}.json")
    with open(metadata_path) as f:
        metadata = json.load(f)

    aa_masses = dict(AA_MASSES)
    fixed_mods = {}
    for entry in metadata.get('modifications', '').split(','):
        entry = entry.strip()
        if not entry:
            continue
        m = re.match(r'^([A-Z]+)([+-][\d.]+)$', entry)
        if m is None:
            raise ValueError(f"Cannot parse modification '{entry}' in {metadata_path}")
        residues, delta = m.groups()
        for aa in residues:
            aa_masses[aa] += float(delta)
            fixed_mods[aa] = fixed_mods.get(aa, 0.0) + float(delta)


    return {
        'aa_masses': aa_masses,
        'fragment_tolerance': float(metadata['Fragment_Tolerance']),
        'precursor_window': float(metadata['Precursor_mz_Tolerance']),
        'precursor_window_type': metadata['Precursor_mz_Unit'].strip().lower(),
        'fixed_mods': fixed_mods,
        'variable_mods': load_variable_mods(dataset)
    }

# Parse PARQUET file and extract spectrum data
def parse_parquet(parquet_path, num_examples=100):

    columns = ['dataset', 'PSMId', 'peptide', 'modified_peptide', 'precursor_mz', 'charge', 'mz_array', 'intensity_array']
    pf = pq.ParquetFile(parquet_path)
    spectra = []
    n_selected = 0
    n_modified = 0

    for batch in pf.iter_batches(batch_size=10000, columns=columns):

        df = batch.to_pandas()

        for r in df.itertuples():
            if r.peptide != r.modified_peptide:
                n_modified += 1

            spectra.append({
                "dataset": r.dataset,
                "psmid": r.PSMId,
                "peptide": r.peptide,
                "modified_peptide": r.modified_peptide,
                "precursor_mz": r.precursor_mz,
                "precursor_charge": int(r.charge),
                "mz": r.mz_array.tolist(),
                "intensity": r.intensity_array.tolist(),
            })
            
            n_selected += 1

            if num_examples is not None and n_selected == num_examples:
                print(f"Selected {n_selected}, including {n_modified} modified peptides")
                return spectra

    print(f"Selected {n_selected}, including {n_modified} modified peptides")
    return spectra