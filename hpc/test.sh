#!/bin/bash --login
#SBATCH --job-name=hex_test
#SBATCH -p multicore_small
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 0-1
#SBATCH --output=/mnt/iusers01/fse-ugpgt01/compsci01/x77599jl/test-AI-Games-Hex/runs/%x_%j.out
# Run the pytest suite. Submit from the repo root: sbatch hpc/test.sh
source hpc/env.sh
echo "host $(hostname)  cpus $(nproc)  python $(python -V 2>&1)  torch $(python -c 'import torch;print(torch.__version__)')"
python -m pytest tests -q
