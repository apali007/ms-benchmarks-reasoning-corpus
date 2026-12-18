#!/bin/bash
#SBATCH --job-name=inference_smoke
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.out
#SBATCH --error=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.err

# Inference on 10 test spectra, then merge and evaluate: checks the whole chain.
# Usage: sbatch model/jobs/inference_smoke.sbatch <checkpoint_dir> [hardness]
CHECKPOINT=$1
HARDNESS=${2:-0}
PROJECT=/disk/dragon-storage/homes/apali007/projects/ms-benchmarks
DATA=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_data
OUT=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_runs/inference_smoke-$SLURM_JOB_ID

if [ -z "$CHECKPOINT" ]; then
    echo "Usage: sbatch model/jobs/inference_smoke.sbatch <checkpoint_dir> [hardness]"
    exit 1
fi

source /lclhome/apali007/miniconda3/etc/profile.d/conda.sh
conda activate spectra
export LD_LIBRARY_PATH=/lclhome/apali007/miniconda3/envs/spectra/lib:$LD_LIBRARY_PATH
export HF_HOME=/disk/dragon-storage/homes/apali007/.cache/huggingface
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 # compute nodes have no internet; use the cached snapshot

mkdir -p $OUT
cd $PROJECT/model
date

python inference.py \
    --checkpoint $CHECKPOINT \
    --batch $DATA/test.json \
    --output $OUT/shard0_results.json \
    --num_examples 10

python merge_results.py --run_dir $OUT
python evaluate.py --input $OUT/merged_results.json --mode output
date