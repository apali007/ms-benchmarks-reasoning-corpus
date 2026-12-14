#!/bin/bash
# Generate a corpus, then verify it once generation succeeds.
# Usage: bash jobs/generate_and_verify.sh <hardness>   (default 0)
HARDNESS=${1:-0}
LOGS=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/hardness_index_$HARDNESS
mkdir -p $LOGS

JOB=$(sbatch --parsable --output=$LOGS/%x-%j.out --error=$LOGS/%x-%j.err \
    jobs/generate_corpus.sbatch $HARDNESS)
sbatch --dependency=afterok:$JOB --output=$LOGS/%x-%j.out --error=$LOGS/%x-%j.err \
    jobs/verify_corpus.sbatch $HARDNESS
echo "generate: $JOB, verify waits for it; logs in $LOGS"