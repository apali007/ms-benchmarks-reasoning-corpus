#!/bin/bash
#SBATCH --job-name=inference
#SBATCH --partition=compute
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=3-00:00:00
#SBATCH --output=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.out
#SBATCH --error=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/model/%x-%j.err

# Usage: sbatch model/jobs/inference.sbatch <checkpoint_dir> [hardness] [num_examples]
CHECKPOINT=$1
HARDNESS=${2:-0}
NUM=${3:-}            # empty = the whole test set
PROJECT=/disk/dragon-storage/homes/apali007/projects/ms-benchmarks
DATA=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_data
OUT=/disk/raptor-array/apali007/msbenchmarking/hardness_index_$HARDNESS/model_runs/inference-$SLURM_JOB_ID

if [ -z "$CHECKPOINT" ]; then
    echo "Usage: sbatch model/jobs/inference.sbatch <checkpoint_dir> [hardness] [num_examples]"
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

# Both GPUs read the same test file; --shard_index splits it into two halves
for SHARD in 0 1; do
    CUDA_VISIBLE_DEVICES=$SHARD python inference.py \
        --checkpoint $CHECKPOINT \
        --batch $DATA/test.json \
        --output $OUT/shard${SHARD}_results.json \
        --shard_index $SHARD --num_shards 2 \
        ${NUM:+--num_examples $NUM} &
    PIDS="$PIDS $!"
done

# Only merge and score if both shards finished; a partial merge would give
# metrics on half the test set and look like a real result
for PID in $PIDS; do
    wait $PID || { echo "A shard failed; not merging. Rerun to resume."; date; exit 1; }
done

python merge_results.py --run_dir $OUT
python evaluate.py --input $OUT/merged_results.json --mode output
date