#!/bin/bash
#SBATCH --job-name=generate_corpus
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/%x-%j.out
#SBATCH --error=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/%x-%j.err

# Usage: sbatch jobs/generate_corpus.sbatch <hardness> (default 0)
HARDNESS=${1:-0}
PROJECT=/disk/dragon-storage/homes/apali007/projects/ms-benchmarks
PYTHON=/disk/dragon-storage/homes/apali007/miniconda3/envs/ms-benchmarks/bin/python
INPUT=/disk/raptor-array/mshab008/msbenchmarking/hardness_index_$HARDNESS/filtered_spectra/hardness_index_$HARDNESS.parquet
OUT=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/reasoning_corpus

export PYTHONUNBUFFERED=1

cd $PROJECT
echo "hardness $HARDNESS"
date
srun $PYTHON corpus/generate_corpus.py \
    --hardness $HARDNESS \
    --num_examples 0 \
    --output_dir $OUT \
    --final
date
