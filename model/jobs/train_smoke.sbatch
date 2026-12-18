#!/bin/bash
#SBATCH --job-name=train_smoke
#SBATCH --partition=compute
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=04:00:00
#SBATCH --output=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.out
#SBATCH --error=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.err

# Usage: sbatch model/jobs/train_smoke.sbatch <hardness>   (default 0)
EXTRA=${2:-}
HARDNESS=${1:-0}
PROJECT=/disk/dragon-storage/homes/apali007/projects/ms-benchmarks
DATA=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_data
OUT=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_runs/smoke-$SLURM_JOB_ID

source /lclhome/apali007/miniconda3/etc/profile.d/conda.sh
conda activate spectra
export LD_LIBRARY_PATH=/lclhome/apali007/miniconda3/envs/spectra/lib:$LD_LIBRARY_PATH
export HF_HOME=/disk/dragon-storage/homes/apali007/.cache/huggingface
export PYTHONUNBUFFERED=1

mkdir -p $OUT
# 20 training and 5 validation spectra, so the run takes minutes
python -c "
import json
rows = json.load(open('$DATA/train.json'))
json.dump(rows[:20], open('$OUT/smoke_train.json', 'w'))
json.dump(rows[20:25], open('$OUT/smoke_val.json', 'w'))"

cd $PROJECT/model
date
torchrun --nproc_per_node 2 train.py \
    --epochs 1 \
    --train_set_dir $OUT/smoke_train.json \
    --val_set_dir $OUT/smoke_val.json \
    --output_dir $OUT $EXTRA
date