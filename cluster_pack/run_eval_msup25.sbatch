#!/bin/bash
#SBATCH --job-name=eval_msup25
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_msup25_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# msup25(222117)训练完成(30轮): 25ms细桶+10通道+多箱监督+STC 全曲线收尾
# 25ms 评测 320 箱/序列, 比 50ms 慢一倍, 约 10-15 分钟
python frame_unet/eval_multi.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir /public/home/gaojie007/tep_26summer_/output_msup25 \
    --base 32 --thresh 0.10 --context 2 --bin_ms 25 --multi_sup --pd_scale 0.966 \
    --patterns unet_ep5.pt unet_ep10.pt unet_ep15.pt unet_ep20.pt unet_ep25.pt unet_ep30.pt unet_latest.pt
