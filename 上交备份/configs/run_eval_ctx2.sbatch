#!/bin/bash
#SBATCH --job-name=eval_ctx2
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_ctx2_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 222020 结果: base32 + 10通道(50ms) 30轮
# 阈值 0.10 是 sweep 定标(基线最优档)
python frame_unet/eval_multi.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir /public/home/gaojie007/tep_26summer_/output_ctx2 \
    --base 32 --thresh 0.10 --context 2 \
    --patterns unet_ep5.pt unet_ep10.pt unet_ep15.pt unet_ep20.pt unet_ep25.pt unet_ep30.pt unet_latest.pt
