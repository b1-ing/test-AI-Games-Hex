#!/bin/bash --login
#SBATCH --job-name=katahex_distill
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 0-4
#SBATCH --output=runs/distill/slurm_%j.out
# Fine-tune a checkpoint on all KataHex teacher data, then arena it against the base. From the repo root:
#   mkdir -p runs/distill && sbatch --export=ALL,BASE=runs/11x11_exp/round_3099.pt,TAG=v1 tools/katahex/job_distill.sh
BASE=${BASE:?set BASE=path/to/round_XXXX.pt}
TAG=${TAG:-v1}
STEPS=${STEPS:-10000}
EVAL_EVERY=${EVAL_EVERY:-1000}
MIX=${MIX:-0.5}
VALUE=${VALUE:-mix}
TEACHER=${TEACHER:-"runs/katahex/kata_*.npz"}
ARENA_GAMES=${ARENA_GAMES:-40}

cd "$SLURM_SUBMIT_DIR"
source agents/Group004/training/jobs/env_gpu.sh
OUT=runs/distill/distill_${TAG}.pt
echo "$(date '+%F %T') job $SLURM_JOB_ID: base $BASE, teacher files: $(ls $TEACHER | wc -l)"

python -u -m agents.Group004.training.distill --base "$BASE" --selfplay runs/11x11_exp/buffer.npz \
    --teacher $TEACHER --steps "$STEPS" --eval-every "$EVAL_EVERY" --mix "$MIX" --value "$VALUE" \
    --out "$OUT" 2>&1 | grep -v "^train "

python -u tools/katahex/arena_pair.py "$OUT" "$BASE" --games "$ARENA_GAMES" --procs 6 --threads 2
echo "$(date '+%F %T') done"
