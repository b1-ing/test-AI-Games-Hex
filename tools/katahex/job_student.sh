#!/bin/bash --login
#SBATCH --job-name=kata_student
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 0-8
#SBATCH --output=runs/kata_labels/slurm_%j.out
# Label our self-play positions with KataHex, then train a new student net on them. From the repo root:
#   mkdir -p runs/kata_labels && sbatch tools/katahex/job_student.sh
# Quick test:  sbatch --export=ALL,LIMIT=2000,STEPS=500 tools/katahex/job_student.sh
POOL=${POOL:-"runs/label_pool/*.npz"}     # buffer copies; falls back to the live buffer if the pool is empty
PROCS=${PROCS:-2}                          # KataHex processes (1 per GPU is usually best; 2 hides the Python overhead)
EARLY=${EARLY:-20}; LATE=${LATE:-1.0}      # LATE=0.35 -> stratified sample (all early + 35% of later positions)
LIMIT=${LIMIT:-0}
DST=${DST:-12x96}; BLOCKS=${BLOCKS:-12}; CHANNELS=${CHANNELS:-96}
STEPS=${STEPS:-60000}; KATA_V=${KATA_V:-0.3}; EXTRA_FRAC=${EXTRA_FRAC:-0.25}
REF=${REF:-runs/best_backups/best_r4549.pt}
KATAHEX_MODULES=${KATAHEX_MODULES:-""}     # same modules as for build.sh / job_selfplay.sh

cd "$SLURM_SUBMIT_DIR"
source agents/Group004/training/jobs/env_gpu.sh
[ -n "$KATAHEX_MODULES" ] && module load $KATAHEX_MODULES
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"

FILES=$(ls $POOL 2>/dev/null); [ -z "$FILES" ] && FILES=runs/11x11_exp/buffer.npz
LABELS=runs/kata_labels/labels_${SLURM_JOB_ID}.npz
python -u tools/katahex/selfcheck.py || { echo "selfcheck failed"; exit 1; }
python -u tools/katahex/kata_label.py --check $FILES --limit 60 || { echo "label check failed"; exit 1; }
python -u tools/katahex/kata_label.py "$LABELS" $FILES --procs "$PROCS" --early-stones "$EARLY" --late-frac "$LATE" \
    --limit "$LIMIT" || exit 1

[ -f "$REF" ] || REF=""
python -u -m agents.Group004.training.kata_student --labels "$LABELS" --extra "runs/katahex/kata_2641*.npz" \
    --extra-frac "$EXTRA_FRAC" --kata-v "$KATA_V" --dst "$DST" --blocks "$BLOCKS" --channels "$CHANNELS" \
    --steps "$STEPS" ${REF:+--ref "$REF"} --force
echo "$(date '+%F %T') done"
