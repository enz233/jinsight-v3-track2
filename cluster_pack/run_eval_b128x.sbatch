#!/bin/bash
#SBATCH --job-name=eval_b128x
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_b128x_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# b128x(222491) 续训结果: 从 ep30 再训 20 轮(save_every 2), 看能否冲 0.97
# 续训 epoch 0-19 -> unet_ep2/4/.../20(等价原 ep32/34/.../50) + latest
python frame_unet/eval_multi.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2b128x \
    --base 128 --thresh 0.10 --context 2 --pd_scale 0.966 \
    --patterns unet_ep2.pt unet_ep4.pt unet_ep6.pt unet_ep8.pt unet_ep10.pt \
              unet_ep12.pt unet_ep14.pt unet_ep16.pt unet_ep18.pt unet_ep20.pt unet_latest.pt
