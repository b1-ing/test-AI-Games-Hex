#!/bin/bash
# Submit N chained copies of hpc/train.sh; each starts after the previous ends (afterany),
# and resumes from the last completed round. Extra jobs after the run is finished resume,
# find nothing to do (round == rounds) and exit within a minute or two.
# Usage (from the repo root):  bash hpc/submit_chain.sh [N=2]      ROUNDS=75 by default (ROUNDS=N bash ... to change)
N=${1:-2}
jid=$(sbatch --parsable --export=ALL hpc/train.sh) || exit 1
echo "job 1: $jid"
for i in $(seq 2 $N); do
  jid=$(sbatch --parsable --export=ALL --kill-on-invalid-dep=yes --dependency=afterany:$jid hpc/train.sh) || exit 1
  echo "job $i: $jid (after previous)"
done
