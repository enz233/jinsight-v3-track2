#!/bin/bash
#SBATCH --job-name=ctx2v2_b32
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_ctx2v2_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 222020 重跑: base32 + 10通道(50ms) 30轮
# 上次 --time=02:00:00 超时被杀(24min/轮 x 30 = 12h), 这次 14h
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2 \
    --epochs 30 --batch_size 16 --base 32 --context 2 \
    --workers 0 --save_every 5
