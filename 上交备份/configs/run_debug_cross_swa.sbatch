#!/bin/bash
#SBATCH --job-name=dbg_crossswa
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/debug_cross_swa_%j.log

# 224865 跨谱系 SWA 全 0 的诊断(5min 内): 键集合 / NaN / 小前向输出分布。
# 单模型正常但平均后输出全 0 -> 定位是键不匹配还是数值问题。

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python cluster_pack/debug_cross_swa.py
