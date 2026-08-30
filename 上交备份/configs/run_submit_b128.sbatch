#!/bin/bash
#SBATCH --job-name=submit_b128
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/submit_b128_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# b128 峰值轮次 ep30(final), 与 ctx2v2 ep20 同分(0.9661), 提交验证线上
sed -i "s|/home/enz/EV-UAV|/public/home/gaojie007/tep_26summer_/EV-UAV|" frame_unet/frame_submit.py
python frame_unet/frame_submit.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --model_path /public/home/gaojie007/tep_26summer_/output_ctx2v2b128/unet_ep30.pt \
    --out_dir /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2b128-ep30 \
    --base 128 --context 2 --bin_ms 50 --thresh 0.10

cd /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2b128-ep30
zip -j /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2b128-ep30.zip *.txt
echo "zip done:" $(ls /public/home/gaojie007/tep_26summer_/val-pred-ctx2v2b128-ep30.zip)
