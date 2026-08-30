#!/usr/bin/env bash
set -ex
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate evuav

# sparsehash (google/dense_hash_map) required by HAIS datatype.h
conda install -c conda-forge --override-channels sparsehash -y

# locate conda compiler, create plain gcc/g++ symlinks so nvcc finds them
GCC_BIN=$(ls "$CONDA_PREFIX"/bin/x86_64-conda-linux-gnu-gcc "$CONDA_PREFIX"/bin/x86_64-conda_cos7-linux-gnu-gcc 2>/dev/null | head -1)
GXX_BIN=$(ls "$CONDA_PREFIX"/bin/x86_64-conda-linux-gnu-g++ "$CONDA_PREFIX"/bin/x86_64-conda_cos7-linux-gnu-g++ 2>/dev/null | head -1)
test -x "$GCC_BIN" || { echo "NO GCC FOUND"; exit 1; }
ln -sf "$GCC_BIN" "$CONDA_PREFIX/bin/gcc"
ln -sf "$GCC_BIN" "$CONDA_PREFIX/bin/cc"
ln -sf "$GXX_BIN" "$CONDA_PREFIX/bin/g++"
ln -sf "$GXX_BIN" "$CONDA_PREFIX/bin/c++"
export CC="$CONDA_PREFIX/bin/gcc"
export CXX="$CONDA_PREFIX/bin/g++"
export CUDA_HOST_COMPILER="$CONDA_PREFIX/bin/gcc"

export CUDA_HOME="$CONDA_PREFIX"
export TORCH_CUDA_ARCH_LIST="12.0+PTX"
export CPLUS_INCLUDE_PATH="$CONDA_PREFIX/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"

ls "$CONDA_PREFIX/include/google/dense_hash_map" || { echo "sparsehash header missing"; exit 1; }
echo "gcc: $(gcc --version | head -1)"; echo "nvcc: $(nvcc --version | tail -1)"

cd "$HOME/EV-UAV/lib/hais_ops"
rm -rf build *.egg-info
python setup.py build_ext develop

echo "=== import HAIS_OP ==="
cd "$HOME/EV-UAV"
python -c "import HAIS_OP; print('HAIS_OP import OK')"
echo "=== HAIS_BUILD_DONE ==="
