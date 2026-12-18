#!/bin/bash
# Generate a corpus, then verify it once generation succeeds.
# Usage: bash jobs/generate_and_verify.sh <hardness> [verify]
#   no second argument: generate, then verify when generation succeeds
#   "verify":           verify an existing corpus only
HARDNESS=${1:-0}
LOGS=/disk/raptor-array/apali007/msbenchmarking/slurm_logs/hardness_index_$HARDNESS
mkdir -p $LOGS

if [ "$2" = "verify" ]; then
    sbatch --output=$LOGS/%x-%j.out --error=$LOGS/%x-%j.err \
        jobs/verify_corpus.sbatch $HARDNESS
    echo "verify only; logs in $LOGS"
else
    JOB=$(sbatch --parsable --output=$LOGS/%x-%j.out --error=$LOGS/%x-%j.err \
        jobs/generate_corpus.sbatch $HARDNESS)
    sbatch --dependency=afterok:$JOB --output=$LOGS/%x-%j.out --error=$LOGS/%x-%j.err \
        jobs/verify_corpus.sbatch $HARDNESS
    echo "generate: $JOB, verify waits for it; logs in $LOGS"
fi