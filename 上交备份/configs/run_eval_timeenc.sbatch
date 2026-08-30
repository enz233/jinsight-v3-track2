#!/bin/bash
#SBATCH --job-name=eval_timeenc
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_timeenc_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# time_enc 全曲线: 与 ctx2v2 唯一变量对照(只多 --time_enc 输入)
# 对照: ctx2v2 ep20 本地 0.9661 / 线上预估 0.9527
# 注意: --time_enc 必带(否则 in_ch 对不上, 模型加载报错)
python frame_unet/eval_multi.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --ckpt_dir /public/home/gaojie007/tep_26summer_/output_timeenc \
    --base 32 --thresh 0.10 --context 2 --pd_scale 0.966 --time_enc \
    --patterns unet_ep5.pt unet_ep10.pt unet_ep15.pt unet_ep20.pt unet_ep25.pt unet_ep30.pt unet_latest.pt
