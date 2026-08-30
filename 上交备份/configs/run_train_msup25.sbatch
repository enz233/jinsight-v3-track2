#!/bin/bash
#SBATCH --job-name=msup25_b32
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=30:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_msup25_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 组合主线: 25ms 细桶(320箱) + 10通道(5箱=125ms窗口) + 多箱监督 + STC 一致性
# 25ms 数据量是 50ms 的 2 倍, 估 ~50min/轮, 30 轮 ~25h, 给 30h
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames25 \
    --save_dir /public/home/gaojie007/tep_26summer_/output_msup25 \
    --epochs 30 --batch_size 32 --base 32 --context 2 --bin_ms 25 \
    --multi_sup --stc_weight 0.1 \
    --workers 2 --save_every 5
