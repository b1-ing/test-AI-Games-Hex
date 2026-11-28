# Source this from job scripts (and interactively) to get the Hex training env.
# Env created once with:
#   module load apps/binapps/conda/miniforge3/26.9.4-0
#   conda create -n hex python=3.12 pip
#   conda activate hex
#   pip install --index-url https://download.pytorch.org/whl/cpu torch   # 2.15.0+cpu
#   pip install numpy pytest
module purge
module load apps/binapps/conda/miniforge3/26.9.4-0
conda activate hex
