#!/bin/bash
#SBATCH --job-name=ctx2_b32
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/train_ctx2_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/train_frame.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --frame_dir /public/home/gaojie007/tep_26summer_/EV-UAV-frames \
    --save_dir /public/home/gaojie007/tep_26summer_/output_ctx2 \
    --epochs 30 --batch_size 16 --base 32 --context 2 \
    --workers 0 --save_every 5
