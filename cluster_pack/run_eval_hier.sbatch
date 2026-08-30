#!/bin/bash
#SBATCH --job-name=eval_hier
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_hier_%j.log
source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_
HIER=$1
python frame_unet/compare_ckpts.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --base 32 --thresh 0.10 --context 2 --pd_scale 0.966 \
    --bin_ms 5 --hier $HIER \
    --ckpts "out_${HIER}/unet_ep15.pt,out_${HIER}/unet_ep20.pt,out_${HIER}/unet_ep25.pt,out_${HIER}/unet_ep30.pt" \
    --names "${HIER}_ep15,${HIER}_ep20,${HIER}_ep25,${HIER}_ep30"
