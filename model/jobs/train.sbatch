#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=compute
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=5-00:00:00
#SBATCH --output=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.out
#SBATCH --error=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.err

# Usage: sbatch model/jobs/train.sbatch <hardness>   (default 0)
EXTRA=${2:-}
HARDNESS=${1:-0}
PROJECT=/disk/dragon-storage/homes/apali007/projects/ms-benchmarks
DATA=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_data
OUT=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_runs/train-$SLURM_JOB_ID

source /lclhome/apali007/miniconda3/etc/profile.d/conda.sh
conda activate spectra
export LD_LIBRARY_PATH=/lclhome/apali007/miniconda3/envs/spectra/lib:$LD_LIBRARY_PATH
export HF_HOME=/disk/dragon-storage/homes/apali007/.cache/huggingface
export PYTHONUNBUFFERED=1

mkdir -p $OUT

# Compute nodes have no outbound internet; wandb hangs trying to reach
# api.wandb.ai and kills the job. Log locally, sync from the login node after.
export WANDB_MODE=offline
export WANDB_DIR=$OUT

cd $PROJECT/model
nvidia-smi
date
torchrun --nproc_per_node 2 train.py \
    --train_set_dir $DATA/train.json \
    --val_set_dir $DATA/val.json \
    --output_dir $OUT $EXTRA
date