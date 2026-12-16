#!/bin/bash
#SBATCH --job-name=token_lengths
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.out
#SBATCH --error=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.err

# Token lengths of every example in a split: the definitive check against max_seq_length.
# Usage: sbatch model/jobs/token_lengths.sbatch <hardness> <split>   (defaults 0 train)
HARDNESS=${1:-0}
SPLIT=${2:-train}
PROJECT=/disk/dragon-storage/homes/apali007/projects/ms-benchmarks
PYTHON=/disk/dragon-storage/homes/apali007/miniconda3/envs/ms-benchmarks/bin/python

export HF_HOME=/disk/dragon-storage/homes/apali007/.cache/huggingface
export PYTHONUNBUFFERED=1

cd $PROJECT
date
srun $PYTHON model/token_lengths.py --hardness $HARDNESS --split $SPLIT --sample 0
date