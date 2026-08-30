#!/bin/bash
#SBATCH --job-name=ctx2v2_b128
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_ctx2v2b128_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# base128 + 10通道: ctx2v2 已验证 10通道在 base32 上 ep9 就超单箱满轮(0.9444 vs 0.9426)
# 把 10通道输入搬到最终提交载体 base128(线上最佳 0.9137 是 base128 单箱 ep16)
# base128 特点: 开始优秀晚、过拟合早 -> save_every 3 密存, 评测扫全轮次选峰值
# 15-20min/轮 x 30 轮 ~ 10h, 给 14h
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2b128 \
    --epochs 30 --batch_size 16 --base 128 --context 2 \
    --workers 2 --save_every 3
