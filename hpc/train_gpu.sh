#!/bin/bash --login
#SBATCH --job-name=hex_full11_gpu
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 0-12
#SBATCH --output=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex/runs/full11_gpu/slurm_%j.out
# Long 11x11 GPU run (one L40S, 12 self-play workers). Always --resume, so a chained job
# continues from the last completed round. Submit from the repo root:
#   jid=$(sbatch --parsable hpc/train_gpu.sh)
#   sbatch --kill-on-invalid-dep=yes --dependency=afterany:$jid hpc/train_gpu.sh
# Timing test (8 cores, 128 games, fast net off): ~95 s/round, 13.2 GB host RAM, ~5 GB GPU.
REPO=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex
OUT=$REPO/runs/full11_gpu
cd $REPO
mkdir -p $OUT
source hpc/env_gpu.sh
source hpc/memlog.sh
memlog $OUT/mem.log
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 >> $OUT/gpu.csv &
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname) cpus=$SLURM_CPUS_PER_TASK $(nvidia-smi --query-gpu=name --format=csv,noheader)" | tee -a $OUT/train.log
python -m agents.Group004.training.coach --config full11_gpu --resume \
    --set out_dir=$OUT --set selfplay_fast_net=false --set games_per_round=144 \
    --set buffer_positions=1000000 --set rounds=1000 >> $OUT/train.log 2>&1
rc=$?
echo "$(date '+%F %T') job $SLURM_JOB_ID coach exit code: $rc" | tee -a $OUT/train.log
exit $rc
