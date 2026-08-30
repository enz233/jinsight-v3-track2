#!/bin/bash
#SBATCH --job-name=b128x
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=14:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_b128x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# b128 续训: 从 ep30(final, 0.9661)接着训 20 轮, ep27->ep30 还在涨, 看能否冲 0.97
# 低 lr(1e-4)微调防破坏已收敛权重; save_every 2 密存捕捉峰值
# 新 save_dir output_ctx2v2b128x, 不覆盖原轮次文件
python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2b128x \
    --resume /public/home/gaojie007/tep_26summer_/output_ctx2v2b128/unet_ep30.pt \
    --epochs 20 --lr 1e-4 --batch_size 16 --base 128 --context 2 \
    --workers 2 --save_every 2
