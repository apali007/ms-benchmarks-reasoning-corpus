#!/bin/bash
# Generate a corpus, then verify it once generation succeeds.
# Usage: bash jobs/generate_and_verify.sh <hardness>   (default 0)
HARDNESS=${1:-0}
JOB=$(sbatch --parsable jobs/generate_corpus.sbatch $HARDNESS)
sbatch --dependency=afterok:$JOB jobs/verify_corpus.sbatch $HARDNESS
echo "generate: $JOB, verify waits for it"