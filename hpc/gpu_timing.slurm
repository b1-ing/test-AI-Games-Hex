#!/bin/bash --login
#SBATCH --job-name=hex_gpu_timing
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 0-1:30
#SBATCH --output=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex/runs/gpu_timing/slurm_%j.out
# GPU self-play timing for full11_gpu on one L40S + 8 cores, in ONE job:
#   a) env checks  b) GPU tests  c) 2 rounds fast net OFF  d) 2 rounds fast net ON (resume)
#   e) GPU utilisation sampled every 10 s into gpu.csv during c) and d).
# Fresh out_dir. Stops at the first failing step. Submit from anywhere: sbatch hpc/gpu_timing.slurm
REPO=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex
OUT=$REPO/runs/gpu_timing
cd $REPO
mkdir -p $OUT
source hpc/env_gpu.sh
source hpc/memlog.sh
step() { echo; echo "=== $(date '+%F %T') $*"; }

step "a) environment"
echo "host $(hostname) cpus=$SLURM_CPUS_PER_TASK affinity=$(python -c 'import os;print(len(os.sched_getaffinity(0)))') CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "FATAL: torch.cuda.is_available() is False"; exit 1; }

step "b) GPU tests"
python -m pytest tests/test_training.py -q -rs -k "gpu or cuda or graph" || { echo "FATAL: GPU tests failed"; exit 1; }

memlog $OUT/mem.log
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv -l 10 >> $OUT/gpu.csv &
SMI=$!

step "c) 2 rounds, fast net OFF"
python -m agents.Group004.training.coach --config full11_gpu --resume \
    --set out_dir=$OUT --set rounds=2 >> $OUT/train.log 2>&1 \
    || { rc=$?; echo "FATAL: coach (fast net off) exit $rc"; kill $SMI; exit 1; }
echo "$(date '+%F %T') --- fast net OFF done, switching ON ---" >> $OUT/gpu.csv

step "d) 2 more rounds, fast net ON"
python -m agents.Group004.training.coach --config full11_gpu --resume \
    --set out_dir=$OUT --set rounds=4 --set selfplay_fast_net=true >> $OUT/train.log 2>&1 \
    || { rc=$?; echo "FATAL: coach (fast net on) exit $rc"; kill $SMI; exit 1; }

kill $SMI
step "done"
grep -E "self-play:|self-play|epoch|resumed|Warning|Error|Traceback" $OUT/train.log
