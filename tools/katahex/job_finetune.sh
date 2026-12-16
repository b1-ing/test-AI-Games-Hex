#!/bin/bash --login
#SBATCH --job-name=kata_ft
#SBATCH -p gpuL
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 0-4
#SBATCH --output=runs/kata_labels/ft_%j.out
# Fine-tune a self-play checkpoint on the round-2 KataHex labels (after job_label_search.sh). From the repo root:
#   sbatch --export=ALL,LABELS="runs/kata_labels/r2_<jobid>_*.npz",INIT=/path/to/runs/12x96/round_XXXX.pt,BUFFER=/path/to/runs/12x96/buffer.npz \
#     tools/katahex/job_finetune.sh
# Writes runs/<DST>/round_<ROUND>.pt: arena it against INIT at equal sims before using it anywhere.
LABELS=${LABELS:?set LABELS to the round-2 label files}
INIT=${INIT:?set INIT to the checkpoint to fine-tune}
BUFFER=${BUFFER:?set BUFFER to the run buffer.npz (its own self-play targets are mixed in)}
BUFFER_FRAC=${BUFFER_FRAC:-0.3}
DST=${DST:-12x96_ft}
ROUND=${ROUND:-$(basename "$INIT" .pt | sed 's/round_0*//')}
STEPS=${STEPS:-20000}; LR=${LR:-3e-4}; KATA_V=${KATA_V:-0.3}

cd "$SLURM_SUBMIT_DIR"
source agents/Group004/training/jobs/env_gpu.sh
echo "$(date '+%F %T') job $SLURM_JOB_ID on $(hostname): fine-tune $INIT on $(ls $LABELS | wc -l) label file(s)"
python -u -m agents.Group004.training.kata_student --labels $LABELS --init "$INIT" --buffer "$BUFFER" \
    --buffer-frac "$BUFFER_FRAC" --extra-frac 0 --kata-v "$KATA_V" --lr "$LR" --steps "$STEPS" \
    --dst "$DST" --round "$ROUND" --force
echo "$(date '+%F %T') done"
