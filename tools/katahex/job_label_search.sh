#!/bin/bash --login
#SBATCH --job-name=kata_label2
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 0-8
#SBATCH --array=0-3
#SBATCH --output=runs/kata_labels/r2_%A_%a.out
# Round-2 labelling, split over a job array: shard i of n = SLURM_ARRAY_TASK_COUNT. From the repo root:
#   mkdir -p runs/kata_labels && KATAHEX_MODULES="libs/cuda/12.2.2 libs/cuDNN/8.9.7" \
#     sbatch --export=ALL,POOL="/path/to/label_pool_12x96/*.npz" tools/katahex/job_label_search.sh
# Positions KataHex's raw net calls undecided (|v| < SEARCH_BELOW) get a VISITS-visit search, plus SEARCH_FRAC of
# the rest; everything else gets raw-net labels. Each task writes runs/kata_labels/r2_<jobid>_<i>.npz.
POOL=${POOL:?set POOL to the buffer copies, e.g. POOL="runs/label_pool_12x96/*.npz"}
VISITS=${VISITS:-100}
SEARCH_BELOW=${SEARCH_BELOW:-0.9}
SEARCH_FRAC=${SEARCH_FRAC:-0.2}
EARLY=${EARLY:-20}; LATE=${LATE:-0.35}
PROCS=${PROCS:-6}                          # searches batch better with several KataHex processes per GPU
KATAHEX_MODULES=${KATAHEX_MODULES:-""}
I=${SLURM_ARRAY_TASK_ID:-0}; NT=${SLURM_ARRAY_TASK_COUNT:-1}

cd "$SLURM_SUBMIT_DIR"
source agents/Group004/training/jobs/env_gpu.sh
[ -n "$KATAHEX_MODULES" ] && module load $KATAHEX_MODULES
echo "$(date '+%F %T') job ${SLURM_ARRAY_JOB_ID}_$I (shard $I/$NT) on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"

FILES=$(ls $POOL)
python -u tools/katahex/selfcheck.py || { echo "selfcheck failed"; exit 1; }
python -u tools/katahex/kata_label.py "runs/kata_labels/r2_${SLURM_ARRAY_JOB_ID:-x}_$I.npz" $FILES --procs "$PROCS" \
    --early-stones "$EARLY" --late-frac "$LATE" --visits "$VISITS" --search-below "$SEARCH_BELOW" \
    --search-frac "$SEARCH_FRAC" --shard "$I/$NT" --seed 0 2>&1 | grep -v "^  worker [1-9]"
echo "$(date '+%F %T') done"
