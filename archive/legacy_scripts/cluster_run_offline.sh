#!/bin/bash
# ========== EV-UAV 集群任务启动脚本(离线版) ==========
# 适用于集群禁止联网 pip install 的情况。
# 前提: spconv_cu118-*.whl 和 cumm_cu118-*.whl 已随代码一起上传到集群。
set -e
export CUBLAS_WORKSPACE_CONFIG=":16:8"
CONFIG=/path/to/EV-UAV/configs/evisseg_cluster.yaml   # <-- 改集群实际路径
cd /path/to/EV-UAV   # <-- 改代码目录

echo "========== [1/4] 离线安装依赖 =========="
# 离线安装 spconv/cumm(cp38, cu118)
pip install ./wheels/cumm_cu118*.whl
pip install ./wheels/spconv_cu118*.whl
# 其余依赖(若镜像已带 numpy/pyyaml 等可省略; 缺失则需一并离线安装)
pip install numpy pandas opencv-python tqdm pyyaml scipy || echo "部分依赖可能已存在"

echo "========== [2/4] 编译 HAIS 算子 =========="
cd lib/hais_ops
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH
python setup.py build_ext develop
cd ../..

echo "========== [3/4] 验证环境 =========="
python cluster_check.py --config "$CONFIG"

echo "========== [4/4] 正式训练 =========="
python train.py --config "$CONFIG"
echo "训练完成"
