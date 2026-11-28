# Source this from GPU job scripts (and interactively) to get the CUDA Hex env.
# gpuL nodes: NVIDIA L40S, driver 595.112.07 (checked 2026-11-28), enough for CUDA 13.2.
# Env created once with:
#   module load apps/binapps/conda/miniforge3/26.9.4-0
#   conda create -n hex-gpu python=3.12 pip
#   conda activate hex-gpu
#   pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0   # 2.15.0+cu132
#   pip install numpy pytest
# The CPU env (hex, torch 2.15.0+cpu) is separate: see hpc/env.sh.
module purge
module load apps/binapps/conda/miniforge3/26.9.4-0
conda activate hex-gpu
