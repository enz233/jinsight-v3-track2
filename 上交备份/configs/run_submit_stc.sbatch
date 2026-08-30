#!/bin/bash
#SBATCH --job-name=submit_stc
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/submit_stc_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 提交用权重: STC 峰值轮次 ep25 (val 0.9665, 线上预估 0.9531) —— 不是 ep30(过拟合回落 0.9589)
# 10通道 base32, thresh 0.10, 50ms, 单输出(不带 time_enc, STC 训练没用)
sed -i "s|/home/enz/EV-UAV|/public/home/gaojie007/tep_26summer_/EV-UAV|" frame_unet/frame_submit.py
python frame_unet/frame_submit.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --model_path /public/home/gaojie007/tep_26summer_/output_stc/unet_ep25.pt \
    --out_dir /public/home/gaojie007/tep_26summer_/val-pred-stc-ep25 \
    --base 32 --context 2 --bin_ms 50 --thresh 0.10

# 打包: 所有 txt 直接压 zip(不要子文件夹)
cd /public/home/gaojie007/tep_26summer_/val-pred-stc-ep25
zip -j /public/home/gaojie007/tep_26summer_/val-pred-stc-ep25.zip *.txt
echo "zip done:" $(ls /public/home/gaojie007/tep_26summer_/val-pred-stc-ep25.zip)
