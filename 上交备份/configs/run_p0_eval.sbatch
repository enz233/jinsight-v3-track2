#!/bin/bash
#SBATCH --job-name=p0_eval
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/p0_eval_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

python frame_unet/frame_p0_recover.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --model_path /public/home/gaojie007/tep_26summer_/output_attn/unet_latest.pt \
    --base 128 --attention \
    --threshs 0.3 0.5
