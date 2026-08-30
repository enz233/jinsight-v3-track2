#!/bin/bash
#SBATCH --job-name=eval_cmp
#SBATCH --gres=gpu:1
#SBATCH --partition=batch
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/gaojie007/tep_26summer_/eval_cmp_%j.log

source ~/miniconda3/etc/profile.d/conda.sh
conda activate evuav
cd /public/home/gaojie007/tep_26summer_

# per-seq 并排: ctx2v2 ep20 vs 223102 ep10/15/20/25
# ⚠️ 若 stctopo 的 save_dir 不叫 output_stctopo, 先 ls 确认再改下面路径
python frame_unet/compare_ckpts.py \
    --root /public/home/gaojie007/tep_26summer_/EV-UAV-dataset \
    --evuav /public/home/gaojie007/tep_26summer_/EV-UAV \
    --base 32 --thresh 0.10 --context 2 --pd_scale 0.966 \
    --ckpts "output_ctx2v2/unet_ep20.pt,output_stctopo/unet_ep10.pt,output_stctopo/unet_ep15.pt,output_stctopo/unet_ep20.pt,output_stctopo/unet_ep25.pt" \
    --names "ctx2v2_ep20,223_ep10,223_ep15,223_ep20,223_ep25"
