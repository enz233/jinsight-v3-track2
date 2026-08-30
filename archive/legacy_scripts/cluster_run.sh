#!/bin/bash
# ========== EV-UAV 集群任务启动脚本 ==========
# 假设: 代码在 <工作空间>/EV-UAV, 数据在 <工作空间>/EV-UAV-dataset
# 用法: 上传本文件到代码目录, 任务里 "Python代码路径" 填 /path/to/EV-UAV/cluster_run.sh
# 或把下面的 python 命令作为任务的启动命令。
set -e
export CUBLAS_WORKSPACE_CONFIG=":16:8"
CONFIG=/path/to/EV-UAV/configs/evisseg_cluster.yaml   # <-- 改集群实际路径

cd /path/to/EV-UAV   # <-- 改代码目录

echo "========== [1/4] 安装依赖 =========="
# 若平台禁止联网, 注释掉下面这行, 改为本地已上传的 wheel: pip install /path/to/spconv_cu118*.whl cumm_cu118*.whl
pip install spconv-cu118 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install numpy pandas opencv-python tqdm pyyaml scipy -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "========== [2/4] 编译 HAIS 算子 =========="
cd lib/hais_ops
# 需要 nvcc 在 PATH (用集群 cuda 环境)
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH
python setup.py build_ext develop
cd ../..

echo "========== [3/4] 验证环境 =========="
python cluster_check.py --config "$CONFIG"

echo "========== [4/4] 正式训练 =========="
python train.py --config "$CONFIG"
echo "训练完成"
