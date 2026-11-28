#!/bin/bash --login
#SBATCH --job-name=hex_timing
#SBATCH -p multicore
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -t 0-2
#SBATCH --output=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex/runs/%x_%j.out
# Short timing run of full11 (5 rounds, fresh out_dir). Submit from the repo root:
#   sbatch hpc/timing.sh            (32 cores)
#   sbatch -c 64 hpc/timing.sh      (other core counts)
# Memory: multicore gives 8 GB/core by default, well above the ~0.6 GB/worker + 3 GB needed.
source hpc/env.sh
source hpc/memlog.sh
OUT=$PWD/runs/timing_c${SLURM_CPUS_PER_TASK}_${SLURM_JOB_ID}
mkdir -p $OUT
memlog $OUT/mem.log
echo "host $(hostname) cpus=$SLURM_CPUS_PER_TASK affinity=$(python -c 'import os;print(len(os.sched_getaffinity(0)))') out=$OUT"
python -m agents.Group004.training.coach --config full11 --set out_dir=$OUT --set rounds=5 >> $OUT/train.log 2>&1
echo "coach exit code: $?"
