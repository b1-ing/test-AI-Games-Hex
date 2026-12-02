#!/bin/bash --login
#SBATCH --job-name=hex_train1
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 0-10
#SBATCH --output=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/COMP34111-AI-Games-Hex/runs/hex_train1/slurm_%j.out
REPO=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/COMP34111-AI-Games-Hex
OUT=$REPO/runs/hex_train1
cd $REPO
mkdir -p $OUT
source agents/Group004/training/jobs/env_gpu.sh
source agents/Group004/training/jobs/memlog.sh
memlog $OUT/mem.log
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 >> $OUT/gpu.csv &
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname) cpus=$SLURM_CPUS_PER_TASK $(nvidia-smi --query-gpu=name --format=csv,noheader)" | tee -a $OUT/train.log
python -u -m agents.Group004.training.coach --config 11x11_main --resume --rounds 1000 \
    >> $OUT/train.log 2>&1
rc=$?
echo "$(date '+%F %T') job $SLURM_JOB_ID coach exit code: $rc" | tee -a $OUT/train.log
exit $rc