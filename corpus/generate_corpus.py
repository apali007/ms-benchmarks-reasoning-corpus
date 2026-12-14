import argparse
import json
import os
from collections import defaultdict
from datetime import datetime

from data import load_search_params, parse_parquet
from ions import tokenize_peptide, add_modified_residues, match_ions
from render import derive_peptide, spectrum_to_input_text
from stats import spectrum_stats, add_stats, print_stats

def process_input_data(input_data_path, output_path, num_examples, save_dataset, hardness):
    spectra = parse_parquet(input_data_path, num_examples)
    out = open(output_path, 'w') if save_dataset else None
    params_by_dataset = {}
    stats = defaultdict(lambda: defaultdict(list))

    for total, spec in enumerate(spectra, start=1):
        peptide = spec['peptide']
        dataset_name = spec['dataset']
        if dataset_name not in params_by_dataset:
            params_by_dataset[dataset_name] = load_search_params(dataset_name, hardness)
        params = params_by_dataset[dataset_name]

        tokens = tokenize_peptide(spec['modified_peptide'])
        aa_masses = add_modified_residues(params['aa_masses'], tokens)

        matched_y, matched_b, annotations, noise = match_ions(
            tokens, spec['mz'], spec['intensity'], 
            aa_masses, params['fragment_tolerance'], max(1, spec['precursor_charge']-1))
        
        final_sequence, reasoning_trace, ladder_info = derive_peptide(
            matched_y,
            matched_b,
            tokens,
            spec['precursor_mz'],
            spec['precursor_charge'],
            params['fixed_mods']
        )

        add_stats(stats, dataset_name, spectrum_stats(spec['modified_peptide'], ladder_info))

        if VERBOSE:
            print(f"\n==== {spec['psmid']} | {spec['modified_peptide']} ====")
            print('\n'.join(reasoning_trace))

        if save_dataset:
            record = {
            'id': spec['psmid'],
            'dataset': dataset_name,
            'spectrum': spectrum_to_input_text(
                spec['mz'], 
                spec['intensity'], 
                spec['precursor_mz'], 
                spec['precursor_charge'],
                params['fixed_mods'],
                params['variable_mods'],
                params['fragment_tolerance'],
                params['precursor_window'],
                params['precursor_window_type']
                ),
            'reasoning_trace': '\n'.join(reasoning_trace),
            'peptide': peptide,
            'modified_peptide': spec['modified_peptide'],
            **ladder_info,
            }
            out.write(json.dumps(record) + '\n')

        if total % 1000 == 0:
            print(f"Progress: {total} processed")

    print(f"\nProcessed {len(spectra)} spectra")
    if save_dataset:
        out.close()
        print(f"Saved {len(spectra)} training examples to {output_path}")

    print_stats(stats)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Generate the reasoning corpus for LLM to perform de novo peptide sequencing")
    parser.add_argument("--hardness", type=int,
                         default=0)
    parser.add_argument("--input_data_path",default=None,
                         help="Default: filtered parquet for --hardness")
    parser.add_argument("--output_dir",
                         default="output")
    parser.add_argument("--num_examples", type=int, default=10,
                         help="Number of spectra to keep in the output dataset.")
    parser.add_argument("--no_save", action="store_true",
                         help="Process spectra without writing a dataset file (stats-only run).")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--final", action="store_true",
                        help="Name the output after the input parquet instead of a timestamp (for the full corpus).")
    args = parser.parse_args()

    input_data_path = args.input_data_path or (
    f"/disk/raptor-array/mshab008/msbenchmarking/hardness_index_{args.hardness}"
    f"/filtered_spectra/hardness_index_{args.hardness}.parquet")
    VERBOSE = args.verbose
    NUM_EXAMPLES = args.num_examples if args.num_examples > 0 else None
    SAVE_DATASET = not args.no_save
    os.makedirs(args.output_dir, exist_ok=True)
    if args.final:
        # Final corpus: name after the input parquet (hardness_index_0.parquet - > hardness_index_0.jsonl)
        name = os.path.splitext(os.path.basename(input_data_path))[0]
        OUTPUT_PATH = os.path.join(args.output_dir, f"{name}.jsonl")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        n_tag = "all" if NUM_EXAMPLES is None else NUM_EXAMPLES
        OUTPUT_PATH = os.path.join(args.output_dir, f"{timestamp}_{n_tag}_llm_reasoning_corpus.jsonl")

    process_input_data(input_data_path, OUTPUT_PATH, NUM_EXAMPLES, SAVE_DATASET, args.hardness)