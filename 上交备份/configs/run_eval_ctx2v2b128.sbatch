#!/bin/bash
#SBATCH --job-name=eval_b128
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_b128_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# ctx2v2b128(222297) 训练中/完成: base128+10通道(最终提交载体)
# base128 峰值窗口窄(开始优秀晚/过拟合早), 扫全轮次选峰值
# save_every 3 -> ep3/6/9/12/15/18/21/24/27/30 + latest
python frame_unet/eval_multi.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir /public/home/gaojie007/tep_26summer_/output_ctx2v2b128 \
    --base 128 --thresh 0.10 --context 2 --pd_scale 0.966 \
    --patterns unet_ep3.pt unet_ep6.pt unet_ep9.pt unet_ep12.pt unet_ep15.pt \
              unet_ep18.pt unet_ep21.pt unet_ep24.pt unet_ep27.pt unet_ep30.pt unet_latest.pt
