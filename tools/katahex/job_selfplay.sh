#!/bin/bash --login
#SBATCH --job-name=katahex_sp
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 0-8
#SBATCH --output=runs/katahex/slurm_%j.out
# KataHex teacher-data generation. From the repo root:
#   mkdir -p runs/katahex && sbatch tools/katahex/job_selfplay.sh
# Override settings with e.g.  sbatch --export=ALL,GAMES=40,CHUNK=40 tools/katahex/job_selfplay.sh   (quick test)
GAMES=${GAMES:-20000}      # total games; one .npz per CHUNK games, so a timeout loses at most one chunk
CHUNK=${CHUNK:-2000}
PROCS=${PROCS:-8}          # KataHex processes sharing the GPU
VISITS=${VISITS:-100}
# The same modules you loaded for build.sh (the CUDA build needs CUDA + cuDNN at run time; OpenCL needs none):
KATAHEX_MODULES=${KATAHEX_MODULES:-""}

cd "$SLURM_SUBMIT_DIR"
source agents/Group004/training/jobs/env_gpu.sh          # conda env with numpy (does module purge)
[ -n "$KATAHEX_MODULES" ] && module load $KATAHEX_MODULES
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 60 > runs/katahex/gpu_$SLURM_JOB_ID.csv &

python -u tools/katahex/selfcheck.py || { echo "selfcheck failed, not generating"; exit 1; }
for ((i = 0; i < GAMES / CHUNK; i++)); do
  out="runs/katahex/kata_${SLURM_JOB_ID}_$(printf %03d $i).npz"
  python -u tools/katahex/kata_selfplay.py "$out" "$CHUNK" "$PROCS" "$VISITS" "$(( (SLURM_JOB_ID % 10000) * 100 + i ))"
done
echo "$(date '+%F %T') done: $(ls runs/katahex/kata_${SLURM_JOB_ID}_*.npz | wc -l) files"
