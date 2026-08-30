#!/bin/bash
#SBATCH --job-name=submit_ctx2v2
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/submit_ctx2v2_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# 提交用权重: ctx2v2 最优轮次 ep20 (val 0.9661)
# 10通道 base32, thresh 0.10, 50ms
sed -i "s|/home/enz/EV-UAV|/public/home/gaojie007/tep_26summer_/EV-UAV|" frame_unet/frame_submit.py
python frame_unet/frame_submit.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --model_path /public/home/gaojie007/tep_26summer_/output_ctx2v2/unet_ep20.pt \
    --out_dir /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2-ep20 \
    --base 32 --context 2 --bin_ms 50 --thresh 0.10

# 打包: 所有 txt 直接压 zip(不要子文件夹)
cd /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2-ep20
zip -j /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2-ep20.zip *.txt
echo "zip done:" $(ls /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2-ep20.zip)
