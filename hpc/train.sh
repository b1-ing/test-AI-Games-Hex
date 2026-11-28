#!/bin/bash --login
#SBATCH --job-name=hex_full11
#SBATCH -p multicore
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -t 0-16
#SBATCH --mem=12G
#SBATCH --output=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex/runs/full11/slurm_%j.out
# Main 11x11 run. Always --resume (harmless on the first job), so chained jobs continue
# from the last completed round in OUT. Submit with hpc/submit_chain.sh, from the repo root.
# All checkpoints and logs live in the repo, under runs/full11 (home filesystem, not scratch).
# Memory: 12G total (timing run peaked at 8.5 GB MaxRSS / ~9 GB summed RSS, with 100 games/round).
ROUNDS=${ROUNDS:-75}
REPO=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex
OUT=$REPO/runs/full11
cd $REPO
mkdir -p $OUT
source hpc/env.sh
source hpc/memlog.sh
memlog $OUT/mem.log
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname) cpus=$SLURM_CPUS_PER_TASK rounds=$ROUNDS" | tee -a $OUT/train.log
python -m agents.Group004.training.coach --config full11 --resume \
    --set out_dir=$OUT --set rounds=$ROUNDS \
    --set games_per_round=128 --set sims=200 >> $OUT/train.log 2>&1
rc=$?
echo "$(date '+%F %T') job $SLURM_JOB_ID coach exit code: $rc" | tee -a $OUT/train.log
exit $rc
