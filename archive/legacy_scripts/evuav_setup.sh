#!/usr/bin/env bash
set -ex
source "$HOME/miniconda3/etc/profile.d/conda.sh"

echo "=== STEP1: create env evuav (python 3.10, conda-forge, bypass defaults ToS) ==="
conda create -n evuav python=3.10 -c conda-forge --override-channels -y
conda activate evuav

echo "=== STEP2: cuda-toolkit 12.8 (nvidia) + compilers (conda-forge) ==="
conda install -c nvidia -c conda-forge --override-channels cuda-toolkit=12.8 -y
conda install -c conda-forge --override-channels "gxx_linux-64=12.*" "gcc_linux-64=12.*" cmake make -y

echo "=== STEP3: pip install torch cu128 (native Blackwell sm_120) ==="
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo "=== STEP4: pip install spconv-cu128 + deps (tuna mirror) ==="
pip install spconv-cu128 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy pandas opencv-python tqdm mlflow pyyaml scipy -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "=== STEP5: verify ==="
echo "--- which ---"
which python nvcc gcc g++ 2>&1 || true
echo "--- torch + spconv + gpu ---"
export CUDA_HOME="$CONDA_PREFIX"
python - <<'PY'
import torch, spconv.pytorch as spconv
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu_avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    print("capability", torch.cuda.get_device_capability(0))
PY
echo "=== ALL DONE ==="
