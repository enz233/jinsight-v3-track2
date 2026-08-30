#!/bin/bash
#SBATCH --job-name=eval_attn
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_attn_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 222010 结果: base128 + attention 续训 ep3->ep15(COMPLETED, training done)
python frame_unet/eval_multi.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir /public/home/gaojie007/tep_26summer_/output_attn30 \
    --base 128 --attention --thresh 0.10 \
    --patterns unet_ep3.pt unet_ep6.pt unet_ep9.pt unet_ep12.pt unet_ep15.pt unet_latest.pt
