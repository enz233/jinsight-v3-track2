#!/bin/bash
#SBATCH --job-name=eval_ctx2v2
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_ctx2v2_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# ctx2v2(222104)训练完成: 10通道 vs 单箱 0.9426, 全轮次曲线
# unet_latest.pt 每轮更新, 可随时重跑看趋势
python frame_unet/eval_multi.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2 \
    --base 32 --thresh 0.10 --context 2 --pd_scale 0.966 \
    --patterns unet_ep5.pt unet_ep10.pt unet_ep15.pt unet_ep20.pt unet_ep25.pt unet_ep30.pt unet_latest.pt
